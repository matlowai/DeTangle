#!/usr/bin/env python3
"""Exp 69 — MiniMax-H3 Round-Trip Upscale (480p -> 768p) Motion/Clock Alignment & Anti-Jitter Shootout.

Directly tests Dylan's core 2-stage upscale/DeRoPE problem:
  - High denoise pixel round-trip is sharp, but drifts off Pass-1 motion & effective speed.
  - Pure latent-only upscale (`H3LatentUpscale` + `H3AddLatentGuide`) locks speed, but loses ~12% sharpness.
  - `H3TrueClock` locks world speed, but introduces seam flash & background screen jitter.

Compares 7 falsifiable arms head-to-head on `swordswoman_cartwheel` (anime) + `knight_sword_arc` (35mm photoreal),
ALL starting from the IDENTICAL 480p Pass-1 clip & `H3JerkOracle` hold_map, upscaled to 1280x704 (768p):
  1. ctrl_pix_hi_denoise           — Standard Pixel Round-Trip High Denoise (inject=0.72)
  2. ctrl_lat_up_full_guide        — Pure Latent Upscale + Full-Schedule H3AddLatentGuide (speed-locked baseline)
  3. arm1_fused_sigma_guide        — ★ HYBRID 1: Sigma-Gated H3AddLatentGuide (detach < σ=0.45 -> fused Pass2+3!)
  4. arm2_fused_lp_guide_inv_dyr   — ★ HYBRID 2: Low-Pass Sigma-Gated Guide + Inverted DyRoPE (Early B00-27 Physical -> Late B28-49 Compact!)
  5. arm3_holdmap_softmask_guide   — ★ HYBRID 3: Latent Upscale + Holdmap Motion-Band Soft noise_mask + 4.0MB Guide v2
  6. arm4_lowfreq_anchor_hi_den    — ★ HYBRID 4: Fast Single-Seq High-Denoise Latent Upscale + Early Low-Pass Prior-Latent Trajectory Anchor
  7. arm5_pass3_low_denoise        — Dylan's Pass-3 Polish: Control B + tiny σ=0.28 native-73f Pass 3 + 4.0MB Guide v2

Quantifies on EVERY arm:
  - p1_speed_corr  (Pearson corr of per-frame motion curve vs Pass 1 — effective speed & beat fidelity!)
  - p1_struct_cos  (mean frame-by-frame low-freq structural correlation vs upscaled Pass 1 — choreography lock!)
  - bg_jitter_L1   (frame-to-frame L1 diff strictly outside subject bbox — screen jitter / shimmer!)
  - bg_hf_flicker  (frame-to-frame Laplacian flicker on static background!)
  - burst_lapRMS, 1:1 crop_lapRMS, full_lapRMS, tCos (DINOv2), and exact wall_s!
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer, sharpness_metrics  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import comfyui_h3_onepass_antispaghetti as onepass_nodes  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.patcher_extension as pe  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


W_P1, H_P1 = 832, 480
W_HD, H_HD = 1280, 704
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def apply_sigma_gated_guide(mp_in, sigma_cut: float):
    """Wrap DIFFUSION_MODEL to cleanly detach H3AddLatentGuide keyframes when sigma < sigma_cut!

    Zero core edits: builds a shallow copy of minimax_payload with keyframes stripped and layout=None
    so _forward rebuilds the compact guide-free PackedLayout on late sharpening steps (actually FASTER!).
    """
    mp = mp_in.clone()

    def wrapper(executor, *args, **kwargs):
        ts = args[1] if len(args) > 1 else kwargs.get("timestep")
        sval = float(ts.flatten()[0].item()) / 1000.0 if ts is not None else 1.0
        payload = kwargs.get("minimax_payload")
        if sval < sigma_cut and payload is not None and (payload.get("keyframes") or payload.get("cond_video_latents")):
            p_clean = dict(payload)
            p_clean["keyframes"] = []
            p_clean["cond_video_latents"] = []
            p_clean["cond_audio_latents"] = []
            p_clean["layout"] = None
            kwargs = dict(kwargs)
            kwargs["minimax_payload"] = p_clean
        return executor(*args, **kwargs)

    mp.add_wrapper(pe.WrappersMP.DIFFUSION_MODEL, wrapper)
    return mp


def apply_lowfreq_prior_anchor(
    mp_in,
    z_prior_hd: torch.Tensor,
    hold_per_token: torch.Tensor,
    sigma_min: float = 0.42,
    alpha_base: float = 0.42,
    pool_k: int = 4,
):
    """Early-step low-pass prior-latent trajectory anchor via UNET wrapper (ZERO extra tokens!).

    At steps sigma >= sigma_min, blends ONLY the spatially low-pass (4x avg-pooled) component of x0_pred
    toward lowpass(z_prior_hd) weighted by 1/hold_per_token (quiet frames lock tight; hot bursts stay free),
    leaving 100% of high spatial frequencies untouched so HD detail sharpens freely with zero jitter inheritance!
    """
    mp = mp_in.clone()
    zp_cpu = z_prior_hd.detach().float()
    # Precompute spatial lowpass of z_prior_hd: [1, 24, T, H, W]
    B, C, T, H, W = zp_cpu.shape
    zp_flat = zp_cpu.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    lp_small = F.avg_pool2d(zp_flat, kernel_size=pool_k, stride=pool_k, ceil_mode=True)
    zp_lp_cpu = F.interpolate(lp_small, size=(H, W), mode="bilinear", align_corners=False)
    zp_lp_cpu = zp_lp_cpu.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
    # Per-token weight: hold=1 -> alpha_base, hold=4 -> alpha_base * 0.35
    w_tok_cpu = (alpha_base / hold_per_token.float().clamp(min=1.0).pow(0.75)).clamp(0.05, 0.75).view(1, 1, T, 1, 1)

    def unet_wrapper(apply_model, params):
        out = apply_model(params["input"], params["timestep"], **params["c"])
        ts = params["timestep"]
        raw_t = float(ts.flatten()[0].item()) if ts.numel() > 0 else 0.0
        sval = raw_t / 1000.0 if raw_t > 1.5 else raw_t
        if sval < sigma_min:
            return out
        x_in = params["input"]
        if not (hasattr(x_in, "tensors") and hasattr(out, "tensors")):
            return out
        xv = x_in.tensors[0].float()
        vv = out.tensors[0].float()
        if tuple(xv.shape) != tuple(zp_lp_cpu.shape):
            return out
        # In flow matching: x0_pred = x_t - sigma * v_pred
        x0 = xv - sval * vv
        x0_flat = x0.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        x0_lp = F.interpolate(
            F.avg_pool2d(x0_flat, kernel_size=pool_k, stride=pool_k, ceil_mode=True),
            size=(H, W), mode="bilinear", align_corners=False,
        ).reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        zp_lp = zp_lp_cpu.to(device=xv.device)
        w_tok = w_tok_cpu.to(device=xv.device)
        # Replace ONLY low-frequency delta; keep 100% of x0's high-frequency residual!
        x0_new = x0 + w_tok * (zp_lp - x0_lp)
        v_new = ((xv - x0_new) / max(sval, 1e-4)).to(out.tensors[0].dtype)
        return type(out)((v_new, out.tensors[1]))

    mp.set_model_unet_function_wrapper(unet_wrapper)
    return mp


def build_holdmap_motion_soft_mask(
    z_prior_hd: torch.Tensor,
    hold_per_token: torch.Tensor,
    bg_min: float = 0.45,
    fg_max: float = 0.92,
) -> torch.Tensor:
    """Build smooth spatiotemporal soft noise_mask [1, 1, T, H, W] from hold_map + latent temporal motion!

    Quiet background / hold==1 -> bg_min (crisp upscale detail, ZERO background jitter!).
    Hot jerk moving limbs / hold>1 -> fg_max (full high-denoise sharpening!).
    """
    z = z_prior_hd.float()  # [1, 24, T, H, W]
    _, _, T, H, W = z.shape
    if T < 2:
        return torch.full((1, 1, T, H, W), fg_max, dtype=torch.float32)
    dz = (z[:, :, 1:] - z[:, :, :-1]).norm(dim=1, keepdim=True)  # [1, 1, T-1, H, W]
    mot = torch.zeros((1, 1, T, H, W), dtype=torch.float32)
    mot[:, :, 0] = dz[:, :, 0]
    mot[:, :, -1] = dz[:, :, -1]
    mot[:, :, 1:-1] = 0.5 * (dz[:, :, :-1] + dz[:, :, 1:])
    # Subtract per-frame spatial median to isolate subject motion from static bg
    med = mot.flatten(3).median(dim=3).values.view(1, 1, T, 1, 1)
    rel = (mot - med).clamp(min=0.0)
    std = rel.std().clamp(min=1e-5)
    m_sp = ((rel / std) - 0.5).clamp(0.0, 2.0) / 2.0  # [0, 1]
    # Smooth spatially (5x5 avg pool) so mask edges never create grid seams
    m_sp_f = m_sp.permute(0, 2, 1, 3, 4).reshape(T, 1, H, W)
    m_sp_f = F.avg_pool2d(m_sp_f, kernel_size=5, stride=1, padding=2).reshape(1, T, 1, H, W).permute(0, 2, 1, 3, 4)
    # Combine with hold_map intensity [0..1]
    h_norm = ((hold_per_token.float() - 1.0) / 3.0).clamp(0.0, 1.0).view(1, 1, T, 1, 1)
    act = (0.65 * m_sp_f + 0.35 * h_norm * (0.35 + 0.65 * m_sp_f)).clamp(0.0, 1.0)
    return (bg_min + (fg_max - bg_min) * act).contiguous()


def score_roundtrip_clip(
    u8_hd: np.ndarray,
    u8_p1_up: np.ndarray,
    burst_idxs: list[int],
    bbox_hd: tuple[int, int, int, int],
    dino: DinoScorer,
) -> dict[str, float]:
    """Compute sharpness, tCos, Pass-1 speed/structure fidelity, AND background screen jitter!"""
    base = e63.score_clip(u8_hd, burst_idxs, bbox_hd, dino)
    n = min(len(u8_hd), len(u8_p1_up))
    f_hd = u8_hd[:n].astype(np.float32)
    f_p1 = u8_p1_up[:n].astype(np.float32)

    # 1. Effective speed / timing alignment: Pearson correlation of per-frame motion curves!
    m_hd = np.abs(f_hd[1:] - f_hd[:-1]).mean(axis=(1, 2, 3))
    m_p1 = np.abs(f_p1[1:] - f_p1[:-1]).mean(axis=(1, 2, 3))
    if np.std(m_hd) > 1e-5 and np.std(m_p1) > 1e-5:
        speed_corr = float(np.corrcoef(m_hd, m_p1)[0, 1])
    else:
        speed_corr = 0.0

    # 2. Macroscopic choreography lock: cosine correlation of 16x16 low-pass frames vs Pass 1!
    t_hd = torch.from_numpy(f_hd).permute(0, 3, 1, 2)
    t_p1 = torch.from_numpy(f_p1).permute(0, 3, 1, 2)
    lp_hd = F.adaptive_avg_pool2d(t_hd, (16, 28)).reshape(n, -1)
    lp_p1 = F.adaptive_avg_pool2d(t_p1, (16, 28)).reshape(n, -1)
    lp_hd = lp_hd - lp_hd.mean(dim=-1, keepdim=True)
    lp_p1 = lp_p1 - lp_p1.mean(dim=-1, keepdim=True)
    struct_cos = float(F.cosine_similarity(lp_hd, lp_p1, dim=-1).mean().item())

    # 3. Background screen jitter & high-freq shimmer strictly OUTSIDE subject bbox!
    x0, y0, x1, y1 = bbox_hd
    H, W = f_hd.shape[1], f_hd.shape[2]
    bg_mask = np.ones((H, W), dtype=bool)
    # Expand subject exclusion slightly so limbs don't bleed into bg jitter score
    ex0, ey0 = max(0, x0 - 48), max(0, y0 - 48)
    ex1, ey1 = min(W, x1 + 48), min(H, y1 + 48)
    bg_mask[ey0:ey1, ex0:ex1] = False
    bg_diff = np.abs(f_hd[1:] - f_hd[:-1]).mean(axis=-1)  # [n-1, H, W]
    bg_jitter_l1 = float(bg_diff[:, bg_mask].mean())

    # High-frequency background flicker (spatial Laplacian difference between adjacent frames)
    gray = f_hd.mean(axis=-1)  # [n, H, W]
    lap = (
        gray[:, 2:, 1:-1] + gray[:, :-2, 1:-1] + gray[:, 1:-1, 2:] + gray[:, 1:-1, :-2]
        - 4.0 * gray[:, 1:-1, 1:-1]
    )
    bg_in = bg_mask[1:-1, 1:-1]
    bg_hf_flicker = float(np.abs(lap[1:] - lap[:-1])[:, bg_in].mean())

    base.update({
        "p1_speed_corr": round(speed_corr, 4),
        "p1_struct_cos": round(struct_cos, 4),
        "bg_jitter_L1": round(bg_jitter_l1, 3),
        "bg_hf_flicker": round(bg_hf_flicker, 3),
    })
    return base


def holds_to_token_holds(holds: list[int], t_dil: int) -> torch.Tensor:
    """Map per-world-frame hold_map onto per-dilated-token hold strength [t_dil]."""
    expanded: list[int] = []
    for h in holds:
        expanded.extend([int(h)] * int(h))
    # Map each token's covered pixel frames using (1,4,4,4,4)
    out = []
    pos = 0
    for k in range(t_dil):
        sz = (1, 4, 4, 4, 4)[k % 5]
        seg = expanded[pos : pos + sz]
        out.append(float(np.mean(seg)) if seg else 1.0)
        pos += sz
    return torch.tensor(out, dtype=torch.float32)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp69_h3_roundtrip_upscale_hybrid"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 69 Round-Trip Upscale Hybrid | MemAvailable = {e63.check_ram_gb():.1f} GiB", flush=True)
    render_mod, dials_nodes = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_asmear = motion_mod.H3AudioSmear()
    n_recover = motion_mod.H3ExactRecover()
    n_arecover = motion_mod.H3AudioRecover()
    n_v2v = motion_mod.H3V2VInit()
    n_tins = motion_mod.H3TemporalInsert()
    n_latup = motion_mod.H3LatentUpscale()
    n_guide = motion_mod.H3AddLatentGuide()
    n_dyrope = motion_mod.H3DyRoPE()

    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))

    lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
    m_pika_r4 = dials_nodes.TurboUnclamp.execute(
        model=base_shifted, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=0,
        max_rank=4, min_block=20,
    ).result[0]

    # Use our packaged Exp 68 4.0 MiB Unified Multi-Domain Mini Neural Jerk-Guide v2 via the real ComfyUI V3 node!
    v2_ckpt = str(models_root / "loras/dials/jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors")
    assert Path(v2_ckpt).exists(), f"Missing packaged Guide v2 checkpoint: {v2_ckpt}"
    def attach_v2(mp_in, strength: float = 0.85):
        return onepass_nodes.H3MiniJerkGuide.execute(
            model=mp_in, guide_file=v2_ckpt, strength=strength, bell_anneal=False, max_rel_norm=0.40,
        ).result[0]

    ms_pika = m_pika_r4.get_model_object("model_sampling")
    sig_pika_full = render_mod.stage_sigmas(ms_pika, "manual", PIKA_SIGMAS, 6)
    sig_hi72 = render_mod.derope_sigmas(ms_pika, sig_pika_full, 0.65, steps=0)  # high denoise (~0.957 -> 0.0, 5 steps)
    sig_hi82 = render_mod.derope_sigmas(ms_pika, sig_pika_full, 0.75, steps=0)  # higher denoise (~0.973 -> 0.0, 5-6 steps)
    # Explicit tiny 2-step late polish on shift=12 schedule: linear denoise ~0.10-0.14 (sigma 0.571 -> 0.333 -> 0.0)
    sig_p3_28 = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)

    print(f"  Sigmas full={sig_pika_full.tolist()}", flush=True)
    print(f"  Sigmas hi72={sig_hi72.tolist()} | hi82={sig_hi82.tolist()} | p3_polish={sig_p3_28.tolist()}", flush=True)

    dino = DinoScorer(device=mm.get_torch_device())
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"
    results: dict[str, Any] = {}

    @torch.no_grad()
    def sample_and_recover(mp, cond, lat_in, seed: int, sampler_obj, sigmas_t, hold_used: str, p1_aud, tag: str):
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler_obj, sigmas=sigmas_t, latent_image=lat_in,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mm.soft_empty_cache()
        dil_imgs_t = vae_dec.decode(vae=vvae, samples=out_lat)[0]
        dil_aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0]
        rec_imgs_t = n_recover.recover(images=dil_imgs_t, hold_map=hold_used)[0]
        rec_aud = n_arecover.recover(
            audio=dil_aud, hold_map=hold_used, fps=FPS, reference=p1_aud, reference_mix=1.0,
            audio_source="keep the original performance (safe default)",
        )[0]
        u8 = (rec_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del dil_imgs_t, dil_aud, out_lat
        mm.soft_empty_cache()
        return u8, rec_imgs_t, rec_aud, dt

    sampler_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    sampler_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        print(f"\n================ SCENE: {pk} (480p -> 768p 1280x704) ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
        seed_p1 = e63.PROMPTS[pk]["seed"]
        seed_p2 = seed_p1 + 77

        # --- Shared Pass 1 (480p, 73f) ---
        with torch.no_grad():
            lat_p1_init, actual_len = _empty_av_latent(W_P1, H_P1, LENGTH)
            noise1 = n_cs.RandomNoise.execute(noise_seed=seed_p1).result[0]
            guider1 = n_cs.BasicGuider.execute(model=m_pika_r4, conditioning=cond).result[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            p1_lat, _ = n_cs.SamplerCustomAdvanced.execute(
                noise=noise1, guider=guider1, sampler=sampler_euler, sigmas=sig_pika_full, latent_image=lat_p1_init,
            ).result
            torch.cuda.synchronize()
            t_p1 = time.perf_counter() - t0
            p1_imgs_t = vae_dec.decode(vae=vvae, samples=p1_lat)[0]
            p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_lat, vae=avae).result[0]
            u8_p1 = (p1_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
            p1_mp4 = vid_dir / f"{pk}__p1_480p_baseline.mp4"
            e63.write_mp4(u8_p1, p1_aud, p1_mp4, fps=FPS)

            # Upscaled P1 frames for reference speed/structure metrics & bbox
            u8_p1_up = np.stack([
                np.array(Image.fromarray(u8_p1[i]).resize((W_HD, H_HD), Image.Resampling.LANCZOS))
                for i in range(len(u8_p1))
            ], axis=0)
            peak_f, burst, bbox_hd = e63.find_peak_burst_and_bbox(u8_p1_up, count=6, step=2, crop_sz=384)
            print(f"  [P1 480p] {t_p1:.1f}s | peak_f={peak_f} burst={burst} bbox_hd={bbox_hd}", flush=True)

            # Shared JerkOracle + TimeSmear + AudioSmear
            hold_map, _, _, _, _, _ = n_oracle.read(
                samples=p1_lat, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8,
            )
            smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                images=p1_imgs_t, dilation=4, hold_map=hold_map, expand_to_end=True,
            )
            smeared_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=FPS)[0]
            dil_alat = n_aud.VAEEncodeAudio.execute(audio=smeared_aud, vae=avae).result[0]

            # Path A init: Pixel Lanczos 768p -> VAEEncode
            sm_u8 = (smeared_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            sm_hd_t = torch.from_numpy(np.stack([
                np.array(Image.fromarray(sm_u8[i]).resize((W_HD, H_HD), Image.Resampling.LANCZOS))
                for i in range(len(sm_u8))
            ], axis=0).astype(np.float32) / 255.0)
            dil_vlat_pix = vae_enc.encode(vae=vvae, pixels=sm_hd_t)[0]
            v2v_pix = n_v2v.build(
                samples=dil_vlat_pix, audio_latent=dil_alat,
                audio_mode="follow the original performance (0.5)", audio_strength=0.5,
            )[0]
            del sm_u8, sm_hd_t, smeared_imgs, smeared_aud
            gc.collect()
            mm.soft_empty_cache()

            # Path B init: Pure Latent-Resident Upscale! H3TemporalInsert(p1_lat, lerp) -> H3LatentUpscale(768p)
            tins_lat, _tins_mask, hold_tins, _ = n_tins.insert(
                samples=p1_lat, hold_map=hold_map, init_mode="lerp", expand_to_end=True,
            )
            latup_dict, _ = n_latup.upscale(samples=tins_lat, scale=1.0, mode="bilinear", width=W_HD, height=H_HD)
            z_prior_hd = latup_dict["samples"].tensors[0]  # [1, 24, T_dil, H_hd/16, W_hd/16]
            v2v_latup = n_v2v.build(
                samples={"samples": z_prior_hd}, audio_latent=dil_alat,
                audio_mode="follow the original performance (0.5)", audio_strength=0.5,
            )[0]
            # Empty noise target for Aligned Latent Guide arms (start from pure noise, guided by z_prior_hd!)
            empty_dil_hd, _ = _empty_av_latent(W_HD, H_HD, int(dil_f))
            empty_dil_hd = n_v2v.build(
                samples={"samples": empty_dil_hd["samples"].tensors[0]}, audio_latent=dil_alat,
                audio_mode="follow the original performance (0.5)", audio_strength=0.5,
            )[0]

            # Check exact T_dil alignment
            t_dil = int(z_prior_hd.shape[2])
            assert int(v2v_pix["samples"].tensors[0].shape[2]) == t_dil, f"T_dil mismatch {v2v_pix['samples'].tensors[0].shape} vs {z_prior_hd.shape}"
            holds_list = json.loads(hold_used)["holds"]
            hold_per_tok = holds_to_token_holds(holds_list, t_dil)
            print(f"  [Init Ready] dil_f={dil_f} ({dil_f/LENGTH:.2f}x) | z_prior_hd={tuple(z_prior_hd.shape)} | Mem={e63.check_ram_gb():.1f} GiB", flush=True)

            # Build low-pass version of z_prior_hd for Hybrid 2 (anti-jitter smooth prior guide!)
            B, C, T, H, W = z_prior_hd.shape
            zp_lp = F.avg_pool2d(
                z_prior_hd.float().permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W),
                kernel_size=3, stride=1, padding=1,
            ).reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4).to(z_prior_hd.dtype)

            # Conditionings with H3AddLatentGuide
            cond_guide_full, _ = n_guide.add(positive=cond, latent=empty_dil_hd, guide={"samples": z_prior_hd}, token_idx=0, noise_aug=0.999)
            cond_guide_lp, _   = n_guide.add(positive=cond, latent=empty_dil_hd, guide={"samples": zp_lp}, token_idx=0, noise_aug=0.995)

        scene_arms: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        # Include P1 upscaled Lanczos reference as Row 0 on contact sheets!
        m_p1 = score_roundtrip_clip(u8_p1_up, u8_p1_up, burst, bbox_hd, dino)
        strip_rows.append((f"Ref: Pass-1 480p Lanczos->768p\n({t_p1:.1f}s | CropL {m_p1['crop_lapRMS']:.1f})", [Image.fromarray(u8_p1_up[i]) for i in burst]))
        crop_rows.append((f"Ref: Pass-1 480p Lanczos->768p\nCropL {m_p1['crop_lapRMS']:.1f} | Jitter {m_p1['bg_jitter_L1']:.2f}", [Image.fromarray(u8_p1_up[i]).crop(bbox_hd) for i in burst]))

        ctrl_b_cache: dict[str, Any] = {}

        def record_arm(ak: str, lbl: str, u8: np.ndarray, aud, dt_s: float):
            mp4_p = vid_dir / f"{pk}__{ak}.mp4"
            e63.write_mp4(u8, aud, mp4_p, fps=FPS)
            m = score_roundtrip_clip(u8, u8_p1_up, burst, bbox_hd, dino)
            m.update({
                "label": lbl,
                "mp4": f"exp69_h3_roundtrip_upscale_hybrid/videos/{mp4_p.name}",
                "wall_s": round(dt_s, 2),
                "p1_s": round(t_p1, 2),
                "total_s": round(t_p1 + dt_s, 2),
                "dilated_frames": int(dil_f),
                "dilation_ratio": round(dil_f / float(LENGTH), 2),
                "peak_frame": int(peak_f),
            })
            scene_arms[ak] = m
            print(
                f"  [{ak:28s}] {dt_s:5.1f}s | CropL={m['crop_lapRMS']:5.2f} BurstL={m['burst_lapRMS']:5.2f} "
                f"| SpdCorr={m['p1_speed_corr']:+.3f} Struct={m['p1_struct_cos']:.3f} | BGJit={m['bg_jitter_L1']:.2f} HFFlk={m['bg_hf_flicker']:.2f} tCos={m['tCos']:.4f}",
                flush=True,
            )
            strip_rows.append((
                f"{lbl}\n{dt_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | Spd {m['p1_speed_corr']:+.2f} | Jit {m['bg_jitter_L1']:.2f}",
                [Image.fromarray(u8[i]) for i in burst],
            ))
            crop_rows.append((
                f"{lbl}\nCropL {m['crop_lapRMS']:.1f} | Spd {m['p1_speed_corr']:+.2f} | Jit {m['bg_jitter_L1']:.2f}",
                [Image.fromarray(u8[i]).crop(bbox_hd) for i in burst],
            ))

        # --- ARM 1: Control A — Standard Pixel Round-Trip High Denoise (inject=0.72) ---
        u8, _, aud, dt = sample_and_recover(m_pika_r4, cond, v2v_pix, seed_p2, sampler_lcm, sig_hi72, hold_used, p1_aud, "ctrl_pix_hi_denoise")
        record_arm("ctrl_pix_hi_denoise", "Ctrl A: Pixel Round-Trip High Denoise (0.72)", u8, aud, dt)

        # --- ARM 2: Control B — Pure Latent Upscale + Full-Schedule H3AddLatentGuide ---
        u8, rec_b_imgs, aud, dt = sample_and_recover(m_pika_r4, cond_guide_full, empty_dil_hd, seed_p2, sampler_euler, sig_pika_full, hold_used, p1_aud, "ctrl_lat_up_full_guide")
        record_arm("ctrl_lat_up_full_guide", "Ctrl B: Latent-Up + Full H3AddLatentGuide", u8, aud, dt)
        ctrl_b_cache["imgs_t"] = rec_b_imgs
        ctrl_b_cache["aud"] = aud
        ctrl_b_cache["dt"] = dt

        # --- ARM 3: HYBRID 1 — Fused Pass 2+3: Sigma-Gated H3AddLatentGuide (detach < σ=0.65 -> last 2 of 6 steps FREE!) ---
        mp_h1 = apply_sigma_gated_guide(m_pika_r4, sigma_cut=0.65)
        u8, _, aud, dt = sample_and_recover(mp_h1, cond_guide_full, empty_dil_hd, seed_p2, sampler_euler, sig_pika_full, hold_used, p1_aud, "arm1_fused_sigma_guide")
        record_arm("arm1_fused_sigma_guide", "★ Hybrid 1: Sigma-Gated Guide (Detach <0.65)", u8, aud, dt)

        # --- ARM 4: HYBRID 2 — Low-Pass Sigma-Gated Guide + Inverted H3DyRoPE (Early B00-27 Phys -> Late B28-49 Compact!) ---
        mp_h2_base = apply_sigma_gated_guide(m_pika_r4, sigma_cut=0.65)
        mp_h2, samp_h2, _ = n_dyrope.wrap(
            model=mp_h2_base, sampler=sampler_euler, hold_map=hold_used,
            mode="fade_physical_blocks", block_lo=0, block_hi=27, fade_end=0.65, preset="custom",
        )
        u8, _, aud, dt = sample_and_recover(mp_h2, cond_guide_lp, empty_dil_hd, seed_p2, samp_h2, sig_pika_full, hold_used, p1_aud, "arm2_fused_lp_guide_inv_dyr")
        record_arm("arm2_fused_lp_guide_inv_dyr", "★ Hybrid 2: LP-Guide + Inv-DyRoPE (B00-27 Phys)", u8, aud, dt)

        # --- ARM 5: HYBRID 3 — Latent Upscale + Holdmap Motion-Band Soft noise_mask + 4.0MB Guide v2 ---
        soft_m = build_holdmap_motion_soft_mask(z_prior_hd, hold_per_tok, bg_min=0.45, fg_max=0.92)
        v2v_soft = dict(v2v_latup)
        # Keep audio noise_mask intact while setting video noise_mask to soft_m
        nm_orig = v2v_latup.get("noise_mask")
        if nm_orig is not None and getattr(nm_orig, "is_nested", False):
            v2v_soft["noise_mask"] = comfy.nested_tensor.NestedTensor((soft_m.to(nm_orig.tensors[0].dtype), nm_orig.tensors[1]))
        else:
            v2v_soft["noise_mask"] = soft_m
        mp_h3 = attach_v2(m_pika_r4, strength=0.85)
        u8, _, aud, dt = sample_and_recover(mp_h3, cond, v2v_soft, seed_p2, sampler_lcm, sig_hi82, hold_used, p1_aud, "arm3_holdmap_softmask_guide")
        record_arm("arm3_holdmap_softmask_guide", "★ Hybrid 3: Holdmap Soft-Mask + 4.0MB Guide v2", u8, aud, dt)

        # --- ARM 6: HYBRID 4 — Single-Seq High-Denoise Latent-Up + Early Low-Pass Prior Anchor (+ 4.0MB Guide v2) ---
        mp_h4 = apply_lowfreq_prior_anchor(m_pika_r4, z_prior_hd, hold_per_tok, sigma_min=0.65, alpha_base=0.45, pool_k=4)
        mp_h4 = attach_v2(mp_h4, strength=0.85)
        u8, _, aud, dt = sample_and_recover(mp_h4, cond, v2v_latup, seed_p2, sampler_lcm, sig_hi82, hold_used, p1_aud, "arm4_lowfreq_anchor_hi_den")
        record_arm("arm4_lowfreq_anchor_hi_den", "★ Hybrid 4: Low-Pass Prior Anchor (1-Seq Fast!)", u8, aud, dt)

        # --- ARM 7: Dylan's Pass-3 Idea — Ctrl B + Tiny 2-Step (σ=0.57->0.33->0) Native-73f Pass 3 + 4.0MB Guide v2! ---
        with torch.no_grad():
            p3_vlat = vae_enc.encode(vae=vvae, pixels=ctrl_b_cache["imgs_t"][:LENGTH])[0]
            p3_alat = n_aud.VAEEncodeAudio.execute(audio=p1_aud, vae=avae).result[0]
            v2v_p3 = n_v2v.build(
                samples=p3_vlat, audio_latent=p3_alat,
                audio_mode="pin the original outright (0.0)", audio_strength=0.0,
            )[0]
            mp_p3 = attach_v2(m_pika_r4, strength=0.85)
            noise3 = n_cs.RandomNoise.execute(noise_seed=seed_p2 + 33).result[0]
            guider3 = n_cs.BasicGuider.execute(model=mp_p3, conditioning=cond).result[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_p3, _ = n_cs.SamplerCustomAdvanced.execute(
                noise=noise3, guider=guider3, sampler=sampler_lcm, sigmas=sig_p3_28, latent_image=v2v_p3,
            ).result
            torch.cuda.synchronize()
            dt_p3 = time.perf_counter() - t0
            p3_imgs = vae_dec.decode(vae=vvae, samples=out_p3)[0]
            u8_p3 = (p3_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
            del p3_vlat, p3_alat, v2v_p3, out_p3, p3_imgs
            mm.soft_empty_cache()
        record_arm("arm5_pass3_low_denoise", f"★ Pass 3 Polish: Ctrl B + 2-Step 73f (+{dt_p3:.1f}s!)", u8_p3, p1_aud, ctrl_b_cache["dt"] + dt_p3)

        col_lbls = [f"f{fi}" for fi in burst]
        e63.save_strip_sheet(
            strip_rows, col_lbls, out_dir / f"exp69_{pk}_burst.jpg",
            f"Exp 69 ({pk}) · 480p->768p Round-Trip Upscale Hybrid Shootout (Speed Lock vs Sharpness vs Anti-Jitter!)",
            tw=280, th=158,
        )
        e63.save_strip_sheet(
            crop_rows, col_lbls, out_dir / f"exp69_{pk}_crop1to1.jpg",
            f"Exp 69 ({pk}) · 1:1 Peak-Jerk 384px Zoom Crop (Sharpness vs Speed Fidelity vs Anti-Jitter!)",
            tw=220, th=220,
        )
        results[pk] = {
            "p1_480p_mp4": f"exp69_h3_roundtrip_upscale_hybrid/videos/{p1_mp4.name}",
            "p1_metrics": m_p1,
            "peak_frame": int(peak_f),
            "burst_frames": burst,
            "bbox_hd": list(bbox_hd),
            "arms": scene_arms,
        }
        del p1_lat, p1_imgs_t, p1_aud, u8_p1, u8_p1_up, v2v_pix, v2v_latup, empty_dil_hd, z_prior_hd, ctrl_b_cache
        gc.collect()
        mm.soft_empty_cache()

    summary = {
        "exp": "exp69_h3_roundtrip_upscale_hybrid",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scenes": results,
    }
    (out_dir / "exp69_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP 69 COMPLETE in {summary['elapsed_s']}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
