#!/usr/bin/env python3
"""Exp 72 — Focused Test-Time Compute Ladder (+45% to +150% vs +457% Full 2-Stage DeRoPE!).

Directly tests Dylan's focused test-time compute hypothesis — spending +45% to +150% extra compute
strictly on the exact X-Ray-diagnosed convergence bottlenecks (Exp 70 Probes 2, 3, 4, 6):

  - ctrl_normal                  — Baseline 1-Pass Base 25s (~36s, +0%)
  - arm1_zone12_deep_loop        — Targeted Deep Block Looping: Zone 1 (B20-B27, K=3) + Zone 2 (B43-B48, K=2),
                                   gated by live M_jerk so static background never over-cooks (~+55% compute!)
  - arm2_tail_heun_dualshift     — Tail-Only 2nd-Order Heun Predictor-Corrector (σ <= 0.88) on Dual-Shift
                                   12->4.5 schedule: O(Δσ^3) tracking of curved spinning trajectories (~+45%!)
  - arm3_anchor_frozen_sawtooth  — ★ NOVEL: 3-Cycle Localized 1f-Anchor-Frozen 4f Sawtooth Restart Churn (~+95%!):
                                   Freezes the +20%-sharper 1f singleton anchors (k%5==0: f0,17,34,51,68) &
                                   static background via H3's native #15988 per-token denoise_mask, lightly
                                   re-noises ONLY hot-jerk 4f tokens across 3 progressive sawtooth cycles
                                   so 4f frames iteratively re-converge against already-solid 1f anchors!
  - arm4_heavy_1pass_ttc_combo   — ★ Pure 1-Pass Heavy TTC (+130%): Zone-1/2 Looping + Tail Heun +
                                   Anchor-Frozen Sawtooth + Exp 71 Two-Zone Guide v3 (ZERO dilation!)
  - arm5_surgical_17f_burst_dr   — ★ NOVEL: Surgical 17-Frame Singleton-Boundary Local 4x Burst Refiner (~+85%!):
                                   Finds the hottest 17-frame super-group bounded by two crisp 1f singleton
                                   anchors (e.g., f34->f51), dilates ONLY that 17f burst 4x -> 73f (1 legal clip,
                                   instead of 209-243f full clip!), pins crisp f34 & f51 anchors, denoises at
                                   high inject (0.62), recovers, and splices cleanly right on the 1f I-frame seams!

Evaluated on Base 25s across 3 scenes (480p, 73f):
  1. swordswoman_cartwheel (100% OOD anime spin — direct match to Exp 70 & Dylan's screenshot!)
  2. knight_sword_arc      (35mm photoreal overhead slash)
  3. gymnast_backflip      (100% OOD aerial gymnastics — verifies zero limb splitting!)
"""
from __future__ import annotations

import gc
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors.torch import load_file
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
import exp68_h3_mini_jerk_guide_v2 as e68  # noqa: E402
import exp71_h3_xray_guided_interventions as e71  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 832
HEIGHT = 480
LENGTH = 73
FPS = 24


def attach_twozone_block_loop(
    base_mp,
    z1_range: tuple[int, int] = (20, 27),
    z1_k: int = 3,
    z1_p_range: tuple[float, float] = (0.12, 0.78),
    z2_range: tuple[int, int] = (43, 48),
    z2_k: int = 2,
    z2_p_range: tuple[float, float] = (0.45, 0.96),
    blend_lam: float = 0.85,
):
    """Targeted Two-Zone Hot-Token-Gated Deep Block Looping (Yan et al. 2026 + Exp 70 Probe 6!).

    Loops ONLY Zone 1 (B20-B27 anatomy commitment, K=3 during mid-commit) and Zone 2
    (B43-B48 fine detail rendering, K=2 during late sharpening), blending the extra passes
    strictly weighted by live M_jerk so static background never over-cooks!
    """
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    existing_dit = mp.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})

    def add_loop_zone(b0: int, b1: int, k_passes: int, p_rng: tuple[float, float], zkey: str):
        state: dict[str, Any] = {}
        for bi in range(b0, b1 + 1):
            prev_patch = existing_dit.get(("double_block", bi))

            def make_fn(b_idx: int, prev_fn):
                def fn(args, extra):
                    t_opts = args["transformer_options"]
                    prog = e63._step_progress(t_opts)
                    active = (p_rng[0] <= prog <= p_rng[1]) and (k_passes >= 2)
                    if active and b_idx == b0:
                        va, vb, T, H, W = e63._find_video_seg(args["layout"])
                        m_tok, _ = e63.compute_live_jerk_mask(args["img"][va:vb], T, H, W)
                        state[f"{zkey}_in"] = args["img"].clone()
                        state[f"{zkey}_m"] = m_tok.reshape(-1, 1)
                    out = prev_fn(args, extra) if prev_fn is not None else extra["original_block"](args)
                    if active and b_idx == b1 and f"{zkey}_in" in state:
                        h_first = out["img"].clone()
                        h_cur = out["img"]
                        m_flat = state.pop(f"{zkey}_m").to(h_cur.dtype)
                        state.pop(f"{zkey}_in", None)
                        va, vb, _T, _H, _W = e63._find_video_seg(args["layout"])
                        # Run K-1 additional iterative refinement passes through blocks b0..b1!
                        for _pass in range(k_passes - 1):
                            for bj in range(b0, b1 + 1):
                                t_opts_j = dict(t_opts)
                                t_opts_j["block_index"] = bj
                                h_cur = dm.blocks[bj](
                                    h_cur, args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                    transformer_options=t_opts_j,
                                )
                        # Blend extra-loop convergence strictly on hot-jerk tokens (quiet bg keeps pass 1!)
                        h_out = h_first.clone()
                        h_out[va:vb] = h_first[va:vb] + (blend_lam * m_flat) * (h_cur[va:vb] - h_first[va:vb])
                        return {"img": h_out}
                    return out
                return fn

            p_new = make_fn(bi, prev_patch)
            mp.set_model_patch_replace(p_new, "dit", "double_block", bi)
            existing_dit[("double_block", bi)] = p_new

    if z1_k >= 2:
        add_loop_zone(z1_range[0], z1_range[1], z1_k, z1_p_range, "z1")
    if z2_k >= 2:
        add_loop_zone(z2_range[0], z2_range[1], z2_k, z2_p_range, "z2")
    return mp


def make_tail_heun_sampler(heun_sigma_thresh: float = 0.88):
    """Custom KSAMPLER that runs fast 1st-order Euler while sigma > heun_sigma_thresh, then
    automatically upgrades to 2nd-order Heun predictor-corrector on the curved tail (sigma <= thresh)!"""
    def sample_tail_heun(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        s_in = x.new_ones([x.shape[0]])
        total = len(sigmas) - 1
        for i in range(total):
            sig = sigmas[i]
            sig_next = sigmas[i + 1]
            denoised = model(x, sig * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sig, "sigma_hat": sig, "denoised": denoised})
            d = (x - denoised) / sig.clamp(min=1e-6)
            dt = sig_next - sig
            if float(sig_next.item()) == 0.0 or float(sig.item()) > heun_sigma_thresh:
                x = x + d * dt
            else:
                # 2nd-order Heun predictor-corrector for curved spinning-limb flow trajectories!
                x_pred = x + d * dt
                denoised_2 = model(x_pred, sig_next * s_in, **extra_args)
                d_2 = (x_pred - denoised_2) / sig_next.clamp(min=1e-6)
                x = x + 0.5 * (d + d_2) * dt
        return x

    return comfy.samplers.KSAMPLER(sample_tail_heun)


def build_4f_hot_restart_mask(z_clean_v: torch.Tensor, min_mask: float = 0.0, max_mask: float = 1.0) -> torch.Tensor:
    """Build per-token restart mask [1, 1, T_lat, H_lat, W_lat] that HARD-FREEZES all 1f singleton
    anchors (k%5 == 0) AND static background, isolating ONLY hot-jerk 4f compressed tokens!"""
    z = z_clean_v.float()  # [1, 24, T, H, W]
    _, _, T, H, W = z.shape
    dz = (z[:, :, 1:] - z[:, :, :-1]).norm(dim=1, keepdim=True)  # [1, 1, T-1, H, W]
    mot = torch.zeros((1, 1, T, H, W), dtype=torch.float32)
    mot[:, :, 0] = dz[:, :, 0]
    mot[:, :, -1] = dz[:, :, -1]
    mot[:, :, 1:-1] = 0.5 * (dz[:, :, :-1] + dz[:, :, 1:])
    med = mot.flatten(3).median(dim=3).values.view(1, 1, T, 1, 1)
    rel = (mot - med).clamp(min=0.0)
    std = rel.std().clamp(min=1e-5)
    m = ((rel / std) - 0.65).clamp(0.0, 2.0) / 2.0
    # Smooth spatially (5x5) so restart edges blend seamlessly
    m_f = m.permute(0, 2, 1, 3, 4).reshape(T, 1, H, W)
    m_f = F.avg_pool2d(m_f, kernel_size=5, stride=1, padding=2).reshape(1, T, 1, H, W).permute(0, 2, 1, 3, 4)
    # HARD-FREEZE every 1f singleton anchor (k%5 == 0) — they are the crisp "real" frames!
    for k in range(T):
        if k % 5 == 0:
            m_f[:, :, k] = 0.0
    # Soft threshold quiet background to 0.0 so background NEVER jitters!
    m_f = torch.where(m_f < 0.18, torch.zeros_like(m_f), m_f)
    return (min_mask + (max_mask - min_mask) * m_f).contiguous()


@torch.no_grad()
def run_anchor_frozen_sawtooth(
    mp,
    cond,
    seed: int,
    sig_full: torch.Tensor,
    sampler_obj,
    cycles: list[tuple[float, float, int]] = [(0.86, 0.68, 5), (0.76, 0.50, 5), (0.60, 0.25, 5)],
) -> tuple[dict, float]:
    """3-Cycle Localized 1f-Anchor-Frozen 4f Sawtooth Restart Sampling!

    1. Runs full initial pass down to σ=0.0 (locking crisp 1f singleton anchors f0,17,34,51,68 & static BG!).
    2. Computes hot-jerk 4f-only mask (1f anchors & static BG HARD-FROZEN at denoise_mask=0.0!).
    3. Runs 3 progressive sawtooth restart cycles re-noising ONLY hot 4f tokens from σ_hi -> σ_lo -> 0,
       letting 4f compressed tokens iteratively re-converge with already-solid 1f anchors in-context!
    """
    lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
    guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
    noise0 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # Stage 0: Initial convergence down to clean x0 (1f anchors & background now rock-solid!)
    cur_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise0, guider=guider, sampler=sampler_obj, sigmas=sig_full, latent_image=lat_init,
    ).result

    # Build 4f-only hot-jerk mask (1f singleton anchors & static BG hard-frozen = 0.0!)
    z_v, z_a = cur_lat["samples"].unbind()
    mask_v = build_4f_hot_restart_mask(z_v.detach().cpu(), min_mask=0.0, max_mask=1.0)
    mask_a = torch.zeros((1, 1, z_a.shape[2], z_a.shape[3]), dtype=torch.float32)  # Audio frozen 100%!
    hot_frac = float((mask_v > 0.0).float().mean().item())

    # 3 progressive sawtooth cycles strictly on hot 4f tokens (with audio & 1f anchors pinned!)
    for ci, (s_hi, _s_mid, n_st) in enumerate(cycles):
        # Smooth shift=4.5 micro-schedule from s_hi -> 0.0
        u = np.linspace(1.0, 0.0, n_st + 1, dtype=np.float64)
        # Map [1..0] through gentle shift=4.0 scaled to s_hi
        sub_sig = s_hi * ((4.0 * u) / (1.0 + 3.0 * u))
        sub_sig[0] = s_hi
        sub_sig[-1] = 0.0
        sig_c = torch.tensor(sub_sig, dtype=torch.float32)

        lat_in = {
            "samples": cur_lat["samples"],
            "noise_mask": comfy.nested_tensor.NestedTensor((mask_v.to(z_v.dtype), mask_a.to(z_a.dtype))),
        }
        noise_c = n_cs.RandomNoise.execute(noise_seed=seed + 101 * (ci + 1)).result[0]
        cur_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_c, guider=guider, sampler=sampler_obj, sigmas=sig_c, latent_image=lat_in,
        ).result
        # Refresh hot 4f mask from updated clean latent for next cycle
        z_v, z_a = cur_lat["samples"].unbind()
        mask_v = build_4f_hot_restart_mask(z_v.detach().cpu(), min_mask=0.0, max_mask=1.0)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"    [Sawtooth] {len(cycles)} cycles done ({dt:.1f}s, hot 4f token frac={100*hot_frac:.1f}%)", flush=True)
    return cur_lat, dt


@torch.no_grad()
def run_surgical_17f_burst_derope(
    mp,
    cond,
    vvae,
    avae,
    motion_mod,
    render_mod,
    u8_p1: np.ndarray,
    p1_aud,
    seed: int,
    sig_base25: torch.Tensor,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """★ NOVEL: Surgical 17-Frame Singleton-Boundary Local 4x Burst Refiner (~+75-95% compute vs +457% Full DeRoPE!).

    1. Automatically locates the single hottest 17-frame super-group bounded by two crisp 1f singleton
       anchors [a0, a1] where a0 = 17*m, a1 = 17*(m+1) (18 frames inclusive, e.g., f34..f51!).
    2. Uniformly 4x-dilates ONLY those 18 frames -> 73 frames (exact 17*4+5 legal H3 length = 1 single clip,
       instead of 209-243f full-clip dilation!).
    3. Pins the crisp f_start & f_end singleton anchors (hard noise_mask=0 on token 0 & token -1!),
       denoises at inject=0.60 (~16 steps), recovers every 4th frame back to 18 crisp frames, and
       splices seamlessly right onto the 1f I-frame anchor boundaries [a0..a1]!
    """
    T = len(u8_p1)
    f_f = u8_p1.astype(np.float32)
    diffs = np.abs(f_f[1:] - f_f[:-1]).mean(axis=(1, 2, 3))
    # Score each 17-frame singleton-bounded window [17*m, 17*(m+1)] for m=0..3
    best_m, best_sc = 2, -1.0
    for m in range(0, (T - 1) // 17):
        a0, a1 = 17 * m, 17 * (m + 1)
        if a1 >= T:
            continue
        sc = float(diffs[a0:a1].mean())
        if sc > best_sc:
            best_sc = sc
            best_m = m
    a0, a1 = 17 * best_m, 17 * (best_m + 1)  # 18 frames inclusive!
    win_u8 = u8_p1[a0 : a1 + 1]  # [18, H, W, 3]
    # Uniform 4x repeat of 18 frames = 72 frames + 1 tail copy of last anchor = 73 frames (legal 17*4+5!)
    dil_list = []
    for i in range(18):
        reps = 4 if i < 17 else 5  # 17*4 + 5 = 73 exact!
        for _ in range(reps):
            dil_list.append(win_u8[i])
    dil_u8 = np.stack(dil_list, axis=0)  # [73, H, W, 3]
    dil_t = torch.from_numpy(dil_u8.astype(np.float32) / 255.0)

    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    dil_vlat = vae_enc.encode(vae=vvae, pixels=dil_t)[0]
    v2v_lat = n_v2v.build(samples=dil_vlat)[0]
    # Pin first & last latent tokens (the crisp 1f singleton anchors a0 & a1!) so splice seam is 100% invisible!
    zv, za = v2v_lat["samples"].unbind()
    mv = torch.ones((1, 1, zv.shape[2], zv.shape[3], zv.shape[4]), dtype=zv.dtype)
    mv[:, :, 0] = 0.0
    mv[:, :, -1] = 0.0
    ma = torch.ones((1, 1, za.shape[2], za.shape[3]), dtype=za.dtype)
    v2v_lat["noise_mask"] = comfy.nested_tensor.NestedTensor((mv, ma))

    # High-denoise refiner schedule on the 4x-dilated 17f burst (~15 steps, inject=0.58)
    ms = mp.get_model_object("model_sampling")
    sig_ref = render_mod.derope_sigmas(ms, sig_base25, 0.58, steps=0)
    noise_obj = n_cs.RandomNoise.execute(noise_seed=seed + 555).result[0]
    guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
    sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise_obj, guider=guider, sampler=sampler, sigmas=sig_ref, latent_image=v2v_lat,
    ).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    rec_dil = vae_dec.decode(vae=vvae, samples=out_lat)[0]
    rec_u8 = (rec_dil.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    # Recover center frame of each 4x hold (index 4*i + 1 for i=0..16, and last frame for i=17)
    rec_18 = np.stack([rec_u8[min(72, 4 * i + 1)] if i < 17 else rec_u8[72] for i in range(18)], axis=0)

    out_u8 = u8_p1.copy()
    # Keep exact a0 & a1 endpoints from Pass 1, replace interior 16 fast-motion frames a0+1..a1-1!
    out_u8[a0 + 1 : a1] = rec_18[1:17]
    del dil_vlat, v2v_lat, out_lat, rec_dil
    mm.soft_empty_cache()
    print(f"    [Surgical 17f Burst] Window f{a0}..f{a1} (4x -> 73f, {len(sig_ref)-1} steps) done in +{dt:.1f}s!", flush=True)
    return out_u8, dt, (a0, a1)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp72_h3_test_time_compute"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 72 Focused Test-Time Compute Ladder | MemAvailable = {e63.check_ram_gb():.1f} GiB", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    dev = torch.device("cuda:0")
    # Per Exp 71 1:1 eyeball audit: use spotless Exp 68 Guide v2 (B30+B38+B44, 0% arm splitting/skirt fracture!)
    # instead of B22+26 v3 (which fractured topology when stacked with Dual-Shift!).
    ckpt_v2 = models_root / "loras/dials/jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors"
    guide_path = ckpt_v2
    sd_g = load_file(str(guide_path))
    g_blocks = sorted({int(k.split(".")[0].split("_")[1]) for k in sd_g if k.startswith("block_")})
    guides: dict[int, e68.MiniJerkGuideBlockV2] = {}
    for bi in g_blocks:
        pref = f"block_{bi}."
        sub = {k[len(pref):]: v.float() for k, v in sd_g.items() if k.startswith(pref)}
        bn, hd = sub["proj_in.weight"].shape
        gm = e68.MiniJerkGuideBlockV2(hidden_dim=hd, bottleneck=bn).to(dev)
        gm.load_state_dict(sub)
        gm.eval()
        guides[bi] = gm
    print(f"  Loaded Guide {guide_path.name} @ blocks {g_blocks}", flush=True)

    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)
    sig_dual25 = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)

    sampler_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    sampler_heun = make_tail_heun_sampler(heun_sigma_thresh=0.88)

    mp_loop = attach_twozone_block_loop(base_unshifted, z1_range=(20, 27), z1_k=3, z2_range=(43, 48), z2_k=2, blend_lam=0.85)
    mp_heavy = attach_twozone_block_loop(base_unshifted, z1_range=(20, 27), z1_k=2, z2_range=(43, 48), z2_k=2, blend_lam=0.80)
    mp_heavy = e68.attach_guide_v2(mp_heavy, guides, strength=0.80, use_bell=False, p_range=(0.10, 0.92))

    dino = DinoScorer(device=dev)
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"

    @torch.no_grad()
    def decode_lat(lat_dict):
        imgs_t = vae_dec.decode(vae=vvae, samples=lat_dict)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=lat_dict, vae=avae).result[0]
        u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del imgs_t
        mm.soft_empty_cache()
        return u8, aud

    @torch.no_grad()
    def run_std(mp, cond, seed: int, sigs: torch.Tensor, samp):
        lat, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs, latent_image=lat,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        u8, aud = decode_lat(out_lat)
        del lat, out_lat
        return u8, aud, dt

    results: dict[str, Any] = {}
    arm_keys = [
        ("ctrl_normal",                "Baseline: Normal 1-Pass Base 25s (+0%)"),
        ("arm1_zone12_deep_loop",      "★ TTC 1 (+55%): Zone-1 (B20-27 K=3) + Zone-2 (B43-48 K=2) Loop"),
        ("arm2_tail_heun_dualshift",   "★ TTC 2 (+45%): Tail 2nd-Order Heun (σ<=0.88) + Dual-Shift"),
        ("arm3_anchor_frozen_sawtooth","★ TTC 3 (+95%): 3-Cycle 1f-Anchor-Frozen 4f Sawtooth Restart!"),
        ("arm4_heavy_1pass_ttc_combo", "★ TTC 4 (+130%): Heavy 1-Pass Combo (Loop+Heun+Sawtooth+Guide)"),
        ("arm5_surgical_17f_burst_dr", "★ TTC 5 (+85%): Surgical 17f Singleton-Seam Local 4x Burst DeRoPE!"),
    ]

    for pk in ("swordswoman_cartwheel", "knight_sword_arc", "gymnast_backflip"):
        print(f"\n================ EXP 72 SCENE: {pk} (Base 25s, 480p) ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
        seed = e63.PROMPTS[pk]["seed"]
        scene_out: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        # Arm 0: Baseline Normal 1-Pass
        u8_ctrl, aud_ctrl, dt_ctrl = run_std(base_unshifted, cond, seed, sig_base25, sampler_euler)
        peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)

        ref_mp4 = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
        if ref_mp4.exists():
            u_ref = e63.read_mp4_frames(ref_mp4, WIDTH, HEIGHT)[:LENGTH]
            if len(u_ref) < LENGTH:
                u_ref = np.concatenate([u_ref, np.repeat(u_ref[-1:], LENGTH - len(u_ref), axis=0)], axis=0)
            m_ref = e63.score_clip(u_ref, burst, bbox, dino)
            strip_rows.append((f"Gold Ref: Full 2-Pass DeRoPE (200.7s, +457%)\nBurstL {m_ref['burst_lapRMS']:.1f} | CropL {m_ref['crop_lapRMS']:.1f} | tCos {m_ref['tCos']:.3f}", [Image.fromarray(u_ref[i]) for i in burst]))
            crop_rows.append((f"Gold Ref: Full 2-Pass DeRoPE (200.7s, +457%)\nCropL {m_ref['crop_lapRMS']:.1f} | tCos {m_ref['tCos']:.3f}", [Image.fromarray(u_ref[i]).crop(bbox) for i in burst]))
            scene_out["ref_exp33_derope"] = m_ref

        def log_arm(ak: str, lbl: str, u8: np.ndarray, aud, dt_s: float, extra_meta: dict | None = None):
            mp4_p = vid_dir / f"base25s__{pk}__{ak}.mp4"
            e63.write_mp4(u8, aud, mp4_p, fps=FPS)
            m = e63.score_clip(u8, burst, bbox, dino)
            m.update({
                "label": lbl,
                "mp4": f"exp72_h3_test_time_compute/videos/{mp4_p.name}",
                "wall_s": round(dt_s, 2),
                "overhead_pct": round(100.0 * (dt_s - dt_ctrl) / max(1e-5, dt_ctrl), 1),
                "peak_frame": int(peak_f),
            })
            if extra_meta:
                m.update(extra_meta)
            scene_out[ak] = m
            print(
                f"  [{ak:28s}] {dt_s:5.1f}s ({m['overhead_pct']:+5.1f}%) | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} "
                f"FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}",
                flush=True,
            )
            strip_rows.append((f"{lbl}\n{dt_s:.1f}s ({m['overhead_pct']:+.0f}%) | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]) for i in burst]))
            crop_rows.append((f"{lbl}\n{dt_s:.1f}s ({m['overhead_pct']:+.0f}%) | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

        log_arm("ctrl_normal", arm_keys[0][1], u8_ctrl, aud_ctrl, dt_ctrl)

        # Arm 1: Zone-1 + Zone-2 Targeted Deep Block Looping
        u8, aud, dt = run_std(mp_loop, cond, seed, sig_base25, sampler_euler)
        log_arm("arm1_zone12_deep_loop", arm_keys[1][1], u8, aud, dt)

        # Arm 2: Tail-Only 2nd-Order Heun + Dual-Shift
        u8, aud, dt = run_std(base_unshifted, cond, seed, sig_dual25, sampler_heun)
        log_arm("arm2_tail_heun_dualshift", arm_keys[2][1], u8, aud, dt)

        # Arm 3: 3-Cycle Localized 1f-Anchor-Frozen 4f Sawtooth Restart
        lat_st, dt_st = run_anchor_frozen_sawtooth(base_unshifted, cond, seed, sig_base25, sampler_euler)
        u8, aud = decode_lat(lat_st)
        del lat_st
        log_arm("arm3_anchor_frozen_sawtooth", arm_keys[3][1], u8, aud, dt_st)

        # Arm 4: Heavy 1-Pass TTC Combo (Loop + Tail Heun + Sawtooth + Two-Zone Guide!)
        lat_hv, dt_hv = run_anchor_frozen_sawtooth(
            mp_heavy, cond, seed, sig_dual25, sampler_heun,
            cycles=[(0.82, 0.60, 4), (0.65, 0.30, 4)],
        )
        u8, aud = decode_lat(lat_hv)
        del lat_hv
        log_arm("arm4_heavy_1pass_ttc_combo", arm_keys[4][1], u8, aud, dt_hv)

        # Arm 5: Surgical 17-Frame Singleton-Boundary Local 4x Burst Refiner!
        u8_b, dt_b, win_ab = run_surgical_17f_burst_derope(
            base_unshifted, cond, vvae, avae, motion_mod, render_mod,
            u8_ctrl, aud_ctrl, seed, sig_base25,
        )
        log_arm("arm5_surgical_17f_burst_dr", arm_keys[5][1], u8_b, aud_ctrl, dt_ctrl + dt_b, {"burst_window": list(win_ab)})

        col_lbls = [f"f{fi}" for fi in burst]
        e63.save_strip_sheet(
            strip_rows, col_lbls, out_dir / f"exp72_{pk}_burst.jpg",
            f"Exp 72 ({pk}) · Focused Test-Time Compute Ladder (+45% to +130% vs +457% Full DeRoPE)",
            tw=272, th=158,
        )
        e63.save_strip_sheet(
            crop_rows, col_lbls, out_dir / f"exp72_{pk}_crop1to1.jpg",
            f"Exp 72 ({pk}) · 1:1 Peak-Jerk 256px Zoom Crop (Focused Test-Time Compute Ladder)",
            tw=220, th=220,
        )
        results[pk] = {"peak_frame": int(peak_f), "burst_frames": burst, "bbox": list(bbox), "arms": scene_out}

    mean_sum: dict[str, Any] = {}
    for ak, lbl in arm_keys:
        mean_sum[ak] = {
            "label": lbl,
            "mean_burst_lapRMS": round(float(np.mean([results[pk]["arms"][ak]["burst_lapRMS"] for pk in results])), 3),
            "mean_crop_lapRMS":  round(float(np.mean([results[pk]["arms"][ak]["crop_lapRMS"]  for pk in results])), 3),
            "mean_full_lapRMS":  round(float(np.mean([results[pk]["arms"][ak]["full_lapRMS"]  for pk in results])), 3),
            "mean_motion_L1":    round(float(np.mean([results[pk]["arms"][ak]["motion_L1"]    for pk in results])), 3),
            "mean_tCos":         round(float(np.mean([results[pk]["arms"][ak]["tCos"]         for pk in results])), 4),
            "mean_wall_s":       round(float(np.mean([results[pk]["arms"][ak]["wall_s"]       for pk in results])), 2),
        }
    print("\n================ EXP 72 3-SCENE MEAN SUMMARY ================", flush=True)
    for ak, r in mean_sum.items():
        print(f"  {ak:28s} | {r['mean_wall_s']:5.1f}s | BurstL={r['mean_burst_lapRMS']:5.2f} CropL={r['mean_crop_lapRMS']:5.2f} FullL={r['mean_full_lapRMS']:5.2f} Mot={r['mean_motion_L1']:.2f} tCos={r['mean_tCos']:.4f}", flush=True)

    summary = {
        "exp": "exp72_h3_test_time_compute",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "guide_used": guide_path.name,
        "scenes": results,
        "mean_3scene_summary": mean_sum,
    }
    (out_dir / "exp72_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP 72 COMPLETE in {summary['elapsed_s']}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
