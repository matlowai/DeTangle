#!/usr/bin/env python3
"""Exp 84 (v2 — Native Binary 0/1 MiniMax-H3 Inpaint Handoff!) — 100% Programmatic Stage-1 Floating-Limb Eradicator!

Critical MiniMax-H3 architecture discovery from Exp 84 v1:
  - `MiniMaxH3.denoise_mask_conds()` bakes `noise_mask` ONCE before sampling into per-token timestep embeddings
    (`t_tok`), so ComfyUI `DifferentialDiffusion` (changing mask mid-run via `denoise_mask_function`) desyncs
    `t_tok` from `KSamplerX0Inpaint` and produces golden leopard-spot artifacts inside masked regions!
  - THE EXACT NATIVE FIX FOR MINIMAX-H3: Two clean `SamplerCustomAdvanced` calls with STRICTLY BINARY `0/1`
    inpaint mask (ZERO `denoise_mask_function`!):
      * Sub-Pass 1A (Binary `0/1` Inpaint, `[0.923 -> 0.80 -> 0.571]` or `[0.973 -> 0.923 -> 0.80 -> 0.571]`):
        Frozen `0.0` tokens run at MiniMax-H3's native clean cond timestep (`t = 0.999`); live `1.0` tokens
        (programmatically detected high-jerk broken limb zones!) inpaint cleanly from fresh noise down to exact
        `sigma = 0.571429`!
      * Sub-Pass 1B + Pass 2 (`DisableNoise`, `noise_mask = None`, `[0.571429 -> 0.333333]` + `[0.333333 -> 0.0]`):
        Takes the perfectly sigma-matched `0.571` latent handoff and sharpens 100% of the frame jointly!

All 5 100% programmatic (zero human intervention) arms on Kunoichi HD (`1280x704`, `seed=8001`, RAM-safe):
  0A/0B. Step-1 Raw + Exp 83 Uniform σ=0.571 (baseline w/ detached f30-32 floating boot)
  1. arm1_auto_3d_motion_jerk_093 : Binary 0/1 3D Motion+Jerk Inpaint (0.923->0.571) -> Full-Frame Polish! (62s S2)
  2. arm2_auto_4f_burst_infill_093: Binary 0/1 Per-Frame 8 Worst 4f-Burst Cels Inpaint (0.923->0.571) -> Polish! (62s S2)
  3. arm3_auto_fg_flip_reroll_097 : Binary 0/1 Wide Dilated Flip Wipe (0.973->0.571) -> Full-Frame Polish! (77s S2)
  4. arm4_s1_480p_base25s_ds_to_hd: Stage-1 Prevention! 480p Base 25s Dual-Shift -> HD 768p 3-Step LCM K=3 (~80s total!)
  5. arm5_s1_hd_pika_minijerk_v2  : Stage-1 Prevention! HD Pika 6s + 4.1MB MiniJerkGuide v2 -> 2-Step LCM K=3 (~76s!)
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
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from moss_turbo_pipe import env_path  # noqa: E402
COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from metrics import DinoScorer  # noqa: E402
from comfyui_h3_onepass_antispaghetti import (  # noqa: E402
    H3DualShiftSigmas,
    H3MiniJerkGuide,
    vit16_seam_lift_torch,
)
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402
import exp80_h3_hd768p_multi_anime_curse_audit as e80  # noqa: E402
import exp81_h3_hd768p_low_sigma_injection_sweep as e81  # noqa: E402
import exp82_h3_hd768p_antibrick_surgery as e82  # noqa: E402
import exp83_h3_hd768p_3scene_lcm31s_antibrick as e83  # noqa: E402

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, temporal_shape  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH, HEIGHT, LENGTH, FPS = 1280, 704, 73, 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def compute_programmatic_motion_jerk_fields(u8_p1: np.ndarray, h_lat: int = 44, w_lat: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """100% programmatic per-cel 2D motion+jerk map [36, h_lat, w_lat] and per-cel scalar score [36]."""
    cels = u8_p1[0:72:2].astype(np.float32) / 255.0
    c_t = torch.from_numpy(cels).permute(0, 3, 1, 2)
    z_sp = F.interpolate(c_t, size=(h_lat, w_lat), mode="area")
    prev_z = torch.cat([z_sp[:1], z_sp[:-1]], dim=0)
    next_z = torch.cat([z_sp[1:], z_sp[-1:]], dim=0)
    vel = 0.5 * ((z_sp - prev_z).abs() + (next_z - z_sp).abs()).mean(dim=1)
    jerk = (next_z - 2.0 * z_sp + prev_z).abs().mean(dim=1)
    v_n = vel / max(1e-5, float(torch.quantile(vel, 0.99)))
    j_n = jerk / max(1e-5, float(torch.quantile(jerk, 0.99)))
    score = 0.45 * v_n + 0.55 * j_n

    phase_w = torch.ones(36, 1, 1, dtype=torch.float32)
    for c in range(36):
        f_orig = c * 2
        dist_1f = min(f_orig % 17, 17 - (f_orig % 17))
        phase_w[c] = 0.70 if dist_1f <= 1 else 1.25
    score_w = (score * phase_w).numpy()
    cel_energy = np.mean(np.sort(score_w.reshape(36, -1), axis=1)[:, -120:], axis=1)
    return score_w, cel_energy


def fold_36cels_to_47tokens_max(cel_map: torch.Tensor, length_158: int = 158) -> torch.Tensor:
    """Exact H3 158f=17*9+5 token mapping: (1,4,4,4,4) per 17f chunk + (1,4) tail = 47 tokens."""
    idx158 = []
    for c in range(36):
        idx158.extend([c, c, c, c])
    while len(idx158) < length_158:
        idx158.append(35)
    f_map = cel_map[torch.tensor(idx158[:length_158], dtype=torch.long)]
    toks = []
    pos = 0
    while pos < length_158:
        toks.append(f_map[pos])
        pos += 1
        for _ in range(4):
            if pos >= length_158:
                break
            end = min(length_158, pos + 4)
            toks.append(f_map[pos:end].max(dim=0).values)
            pos = end
    out = torch.stack(toks, dim=0)
    assert out.shape[0] == 47, f"Expected 47 tokens, got {out.shape[0]}"
    return out


def build_binary_mask_arm1_surgical(score_w: np.ndarray, cel_energy: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Arm 1: STRICTLY BINARY 0/1 3D Motion+Jerk mask (1.0 = broken fast-limb zone, 0.0 = clean native cond!)."""
    s = torch.from_numpy(score_w)
    e_hi = float(np.quantile(cel_energy, 0.65))
    thr_hi = float(np.quantile(score_w, 0.94))
    hi = (s >= thr_hi).float()
    for c in range(36):
        if cel_energy[c] < e_hi:
            hi[c].zero_()
    # Surgical 32px spatial dilation (k=5) + +/-1 cel temporal bridge
    hi_d = F.max_pool2d(hi.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
    hi_t = torch.maximum(hi_d, torch.maximum(torch.cat([hi_d[:1], hi_d[:-1]], 0), torch.cat([hi_d[1:], hi_d[-1:]], 0)))
    bin_36 = (hi_t >= 0.5).float()
    tok_47 = (fold_36cels_to_47tokens_max(bin_36) >= 0.5).float()
    return tok_47[None, None].contiguous(), bin_36.numpy()


def build_binary_mask_arm2_burst_cels(score_w: np.ndarray, cel_energy: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Arm 2: STRICTLY BINARY 0/1 Per-Frame Peak-Motion 4f-Cel Dropout (top 8 non-1f cels = 1.0, rest = 0.0!)."""
    bin_36 = torch.zeros((36, score_w.shape[1], score_w.shape[2]), dtype=torch.float32)
    non_1f = [(cel_energy[c], c) for c in range(36) if min((c * 2) % 17, 17 - ((c * 2) % 17)) > 1]
    non_1f.sort(reverse=True)
    top_cels = sorted(c for _, c in non_1f[:8])
    for c in top_cels:
        bin_36[c] = 1.0
    print(f"  [Arm 2 Binary 4f-Burst Cels = 1.0]: frames={[c*2 for c in top_cels]}", flush=True)
    tok_47 = (fold_36cels_to_47tokens_max(bin_36) >= 0.5).float()
    return tok_47[None, None].contiguous(), bin_36.numpy()


def build_binary_mask_arm3_wide_flip(score_w: np.ndarray, cel_energy: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Arm 3: STRICTLY BINARY 0/1 Wide Dilated Flip Silhouette (64px halo around peak flip -> inpaint from 0.973!)."""
    s = torch.from_numpy(score_w)
    e_hi = float(np.quantile(cel_energy, 0.72))
    thr_hi = float(np.quantile(score_w, 0.88))
    hi = (s >= thr_hi).float()
    for c in range(36):
        if cel_energy[c] < e_hi:
            hi[c].zero_()
    hi_d = F.max_pool2d(hi.unsqueeze(1), kernel_size=9, stride=1, padding=4).squeeze(1)
    hi_t = torch.maximum(hi_d, torch.maximum(torch.cat([hi_d[:1], hi_d[:-1]], 0), torch.cat([hi_d[1:], hi_d[-1:]], 0)))
    bin_36 = (hi_t >= 0.5).float()
    tok_47 = (fold_36cels_to_47tokens_max(bin_36) >= 0.5).float()
    return tok_47[None, None].contiguous(), bin_36.numpy()


def save_mask_diagnostic(u8_p1: np.ndarray, masks_dict: dict[str, np.ndarray], frames: list[int], out_p: Path) -> None:
    rows = []
    for lbl, m36 in masks_dict.items():
        imgs = []
        for f in frames:
            c = min(35, f // 2)
            base = u8_p1[f].astype(np.float32)
            mm_up = np.array(Image.fromarray((m36[c] * 255.0).clip(0, 255).astype(np.uint8)).resize((WIDTH, HEIGHT), Image.Resampling.NEAREST), dtype=np.float32) / 255.0
            ov = np.where((mm_up >= 0.5)[..., None], 0.55 * base + 0.45 * np.array([255.0, 40.0, 60.0]), base)
            imgs.append(Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8)))
        rows.append((lbl, imgs))
    e63.save_strip_sheet(rows, [f"f{f:02d}" for f in frames], out_p, title="Exp 84 Programmatic BINARY 0/1 Auto-Masks (RED = 1.0 Native Inpaint @ σ=0.93–0.97 | CLEAR = 0.0 Native Clean Cond!)", tw=280, th=154)


@torch.no_grad()
def run_stage2_native_binary_inpaint_then_polish(
    mp_k3,
    mp_stock,
    cond,
    vvae,
    motion_mod,
    u8_158_in: np.ndarray,
    seed: int,
    sig_inpaint: torch.Tensor | None,
    vid_bin_mask: torch.Tensor | None,
    sig_polish_p1: torch.Tensor,
    sig_polish_p2: torch.Tensor,
    sampler_name: str = "lcm",
) -> tuple[np.ndarray, float]:
    """100% Native MiniMax-H3 Binary 0/1 Inpaint (Sub-Pass 1A -> sigma=0.571) -> Full-Frame Polish (1B + P2) + AntiBrick!"""
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()
    samp = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]

    px = torch.from_numpy(u8_158_in).to(torch.float32).div_(255.0)
    vlat = vae_enc.encode(vae=vvae, pixels=px)[0]
    del px
    v2v_lat = n_v2v.build(samples=vlat)[0]
    del vlat

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if vid_bin_mask is not None and sig_inpaint is not None:
        # Sub-Pass 1A: STRICTLY BINARY 0/1 Native MiniMax-H3 Inpaint down to sigma=0.571429!
        _, _t_lat, audio_t = temporal_shape(158)
        aud_ones = torch.ones((1, 32, 2, audio_t), dtype=torch.float32)
        lat_inp = dict(v2v_lat)
        lat_inp["noise_mask"] = comfy.nested_tensor.NestedTensor((vid_bin_mask.cpu().float().contiguous(), aud_ones))
        g_1a = n_cs.BasicGuider.execute(model=mp_k3, conditioning=cond).result[0]
        n_1a = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        lat_after_1a, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_1a, guider=g_1a, sampler=samp, sigmas=sig_inpaint, latent_image=lat_inp).result
        del lat_inp, v2v_lat
        # Drop noise_mask completely & hand off exact sigma=0.571429 latent with DisableNoise!
        lat_for_1b = {"samples": lat_after_1a["samples"]}
        del lat_after_1a
        n_1b = n_cs.DisableNoise.execute().result[0]
    else:
        lat_for_1b = v2v_lat
        n_1b = n_cs.RandomNoise.execute(noise_seed=seed).result[0]

    # Sub-Pass 1B: Full-Frame K=3 Polish (0.571429 -> 0.333333, noise_mask = None!)
    g_1b = n_cs.BasicGuider.execute(model=mp_k3, conditioning=cond).result[0]
    lat_mid, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_1b, guider=g_1b, sampler=samp, sigmas=sig_polish_p1, latent_image=lat_for_1b).result
    del lat_for_1b

    # Pass 2: Full-Frame Pure Native Stock (0.333333 -> 0.0, DisableNoise!)
    g_p2 = n_cs.BasicGuider.execute(model=mp_stock, conditioning=cond).result[0]
    n_p2 = n_cs.DisableNoise.execute().result[0]
    lat_fin, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_p2, guider=g_p2, sampler=samp, sigmas=sig_polish_p2, latent_image=lat_mid).result
    torch.cuda.synchronize()
    dt_s2 = time.perf_counter() - t0
    del lat_mid

    mm.soft_empty_cache()
    imgs = vae_dec.decode(vae=vvae, samples=lat_fin)[0]
    del lat_fin
    idx = []
    for i in range(36):
        c = min(int(imgs.shape[0]) - 1, i * 4 + 2)
        idx.extend([c, c])
    idx.append(min(int(imgs.shape[0]) - 1, 36 * 4 + 1))
    imgs_73 = imgs[torch.tensor(idx[:LENGTH], dtype=torch.long, device=imgs.device)].detach().float().to("cuda:0")
    del imgs
    imgs_ab = vit16_seam_lift_torch(imgs_73, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
    u8_out = imgs_ab.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).cpu().numpy()
    del imgs_73, imgs_ab
    mm.soft_empty_cache()
    gc.collect()
    return u8_out, dt_s2


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    e83_dir = turbo_out / "exp83_h3_hd768p_3scene_lcm31s_antibrick"
    out_dir = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for d in (out_dir, vid_dir, all36_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 84 v2 (Native Binary 0/1 Inpaint + Stage-1 Prevention on HD Kunoichi!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")
    guide_v2_path = str(turbo_out / "exp68_h3_mini_jerk_guide_v2/guides/h3_mini_jerk_guide_v2_B30_38_44_bf16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika
    gc.collect()

    pk = "anime_kunoichi_rooftop_flip"
    seed = 8001
    cond = torch.load(e80_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt", map_location="cpu", weights_only=False)
    e80_meta = json.loads((e80_dir / "exp80_metrics.json").read_text())
    s80 = e80_meta["scenes"][pk]
    face_burst = list(s80["burst_frames"])
    face_bbox = tuple(s80["bbox"])
    flip_burst = [26, 28, 30, 32, 34, 36]
    flip_bbox = (320, 0, 880, 560)

    dino = DinoScorer(device=torch.device("cuda:0"))
    ms_pk = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    samp_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    # 0. Raw uncompressed Step-1 Full Pika 6s (exact same seed 8001 — contains the f30-32 floating boot!)
    with torch.no_grad():
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        g0 = n_cs.BasicGuider.execute(model=m_pika_full, conditioning=cond).result[0]
        n0 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lat_p1, _ = n_cs.SamplerCustomAdvanced.execute(noise=n0, guider=g0, sampler=samp_lcm, sigmas=sig_pika6, latent_image=lat_init).result
        torch.cuda.synchronize()
        dt_p1 = time.perf_counter() - t0
        mm.soft_empty_cache()
        imgs_p1 = vae_dec.decode(vae=vvae, samples=lat_p1)[0][:LENGTH].detach().float().to("cuda:0")
        aud_p1 = n_aud.VAEDecodeAudio.execute(samples=lat_p1, vae=avae).result[0]
        u8_p1_raw = e83.tensor_to_u8(imgs_p1)
        imgs_p1_ab = vit16_seam_lift_torch(imgs_p1, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
        u8_p1_lifted = e83.tensor_to_u8(imgs_p1_ab)
        del lat_init, lat_p1, imgs_p1, imgs_p1_ab
        mm.soft_empty_cache()

    u8_158_lifted = e77.decimate_12fps_hold4_to_158f(u8_p1_lifted)
    del u8_p1_lifted

    score_w, cel_energy = compute_programmatic_motion_jerk_fields(u8_p1_raw, h_lat=44, w_lat=80)
    mask1_tok, m1_36 = build_binary_mask_arm1_surgical(score_w, cel_energy)
    mask2_tok, m2_36 = build_binary_mask_arm2_burst_cels(score_w, cel_energy)
    mask3_tok, m3_36 = build_binary_mask_arm3_wide_flip(score_w, cel_energy)
    save_mask_diagnostic(
        u8_p1_raw,
        {
            "Arm 1: Binary Surgical Motion+Jerk (0.923->0.571)": m1_36,
            "Arm 2: Binary 8 Worst 4f-Burst Cels (0.923->0.571)": m2_36,
            "Arm 3: Binary Wide Flip Wipe (0.973->0.571)": m3_36,
        },
        flip_burst,
        out_dir / "exp84_auto_mask_diagnostic.jpg",
    )

    arms_out: dict[str, Any] = {}
    flip_rows: list[tuple[str, list[Image.Image]]] = []
    face_rows: list[tuple[str, list[Image.Image]]] = []

    def rec(ak: str, lbl: str, u8_arr: np.ndarray, aud_use, wall_s: float, s2_s: float, same_s1: bool = True):
        seams = e82.measure_raw_brick_seams(u8_arr)
        m_face = e63.score_clip(u8_arr, face_burst, face_bbox, dino)
        m_flip = e63.score_clip(u8_arr, flip_burst, flip_bbox, dino)
        faith = e81.compute_step1_faithfulness(u8_arr, u8_p1_raw, face_burst, face_bbox, dino) if same_s1 else {"p1_full_L1": -1.0, "p1_crop_L1": -1.0, "p1_crop_dino_keep": -1.0}
        mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
        e83.write_mp4_crf(u8_arr, aud_use, mp4_p, fps=FPS, crf=12)
        all36_p = all36_dir / f"exp84_{pk}__{ak}__ALL36_cels.jpg"
        e80.save_all36_cels_sheet(u8_arr, all36_p, f"Exp 84 Auto Limb-Fix [{pk}] · {lbl} ({wall_s:.1f}s) — ALL 36 CELS")

        m = dict(m_face)
        m.update(faith)
        m.update({
            "flip_crop_lapRMS": m_flip["crop_lapRMS"],
            "raw_sky_s16": seams["sky_s16"],
            "label": lbl,
            "mp4": f"exp84_h3_hd768p_auto_limb_eradicator/videos/{mp4_p.name}",
            "all36_jpg": f"exp84_h3_hd768p_auto_limb_eradicator/all36_sheets/{all36_p.name}",
            "wall_s": round(wall_s, 2),
            "s2_s": round(s2_s, 2),
            "peak_frame": 32,
        })
        arms_out[ak] = m
        print(
            f"  [{ak:30s}] {wall_s:5.1f}s (S2={s2_s:4.1f}s) | FaceCL={m['crop_lapRMS']:5.2f} FlipCL={m['flip_crop_lapRMS']:5.2f} "
            f"tCos={m['tCos']:.4f} FaceKeep={m['p1_crop_dino_keep']:.4f} | RAW s16={seams['sky_s16']:.3f}",
            flush=True,
        )
        flip_rows.append((f"{lbl}\n{wall_s:.1f}s | FlipCL={m['flip_crop_lapRMS']:.1f} | FaceKeep={m['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_arr[i]).crop(flip_bbox) for i in flip_burst]))
        face_rows.append((f"{lbl}\n{wall_s:.1f}s | FaceCL={m['crop_lapRMS']:.1f} | FaceKeep={m['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_arr[i]).crop(face_bbox) for i in face_burst]))

    rec("ctrl_step1_raw", "0A. Step-1 Pika 6s Raw (Broken f30-32 Boot!)", u8_p1_raw, aud_p1, dt_p1, 0.0)
    u_e83 = e63.read_mp4_frames(e83_dir / "videos/hd768__anime_kunoichi_rooftop_flip__arm_lcm31s_antibrick.mp4", WIDTH, HEIGHT)[:LENGTH]
    rec("ctrl_exp83_uniform_057", "0B. Exp 83 Uniform σ=0.571 (Sharpens Ghost Boot)", u_e83, aud_p1, dt_p1 + 31.4, 31.4)
    del u_e83

    mp_k3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)

    # Arm 1: Native Binary 0/1 Surgical Motion+Jerk Inpaint (0.923->0.80->0.571) -> Full-Frame Polish (0.571->0.333->0.0)!
    u1, dt1 = run_stage2_native_binary_inpaint_then_polish(
        mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_lifted, seed + 200,
        sig_inpaint=torch.tensor([0.923077, 0.80, 0.571429]), vid_bin_mask=mask1_tok,
        sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
    )
    rec("arm1_auto_3d_motion_jerk_093", "1. ★★★ Binary Surgical Motion+Jerk (0.923->0.571!)", u1, aud_p1, dt_p1 + dt1, dt1)
    del u1

    # Arm 2: Native Binary 0/1 Per-Frame 8 Worst 4f-Burst Cels Inpaint (0.923->0.571) -> Full-Frame Polish!
    u2, dt2 = run_stage2_native_binary_inpaint_then_polish(
        mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_lifted, seed + 200,
        sig_inpaint=torch.tensor([0.923077, 0.80, 0.571429]), vid_bin_mask=mask2_tok,
        sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
    )
    rec("arm2_auto_4f_burst_infill_093", "2. ★★★ Binary 8 Worst 4f-Burst Cels (0.923->0.571!)", u2, aud_p1, dt_p1 + dt2, dt2)
    del u2

    # Arm 3: Native Binary 0/1 Wide Dilated Flip Wipe (0.973->0.923->0.80->0.571) -> Full-Frame Polish!
    u3, dt3 = run_stage2_native_binary_inpaint_then_polish(
        mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_lifted, seed + 200,
        sig_inpaint=torch.tensor([0.972973, 0.923077, 0.80, 0.571429]), vid_bin_mask=mask3_tok,
        sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
    )
    rec("arm3_auto_fg_flip_reroll_097", "3. ★★★ Binary Wide Flip Wipe (0.973->0.571!)", u3, aud_p1, dt_p1 + dt3, dt3)
    del u3, u8_158_lifted

    # Arm 5 BEFORE Arm 4 (still uses m_pika_full -> avoids swapping UNet until the very end!)
    mp_pika_guided = H3MiniJerkGuide.execute(model=m_pika_full, guide_file=guide_v2_path, strength=0.85, bell_anneal=False, max_rel_norm=0.40).args[0]
    with torch.no_grad():
        lat_i5, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        g5 = n_cs.BasicGuider.execute(model=mp_pika_guided, conditioning=cond).result[0]
        n5 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        torch.cuda.synchronize()
        t5_0 = time.perf_counter()
        lat_5_out, _ = n_cs.SamplerCustomAdvanced.execute(noise=n5, guider=g5, sampler=samp_lcm, sigmas=sig_pika6, latent_image=lat_i5).result
        torch.cuda.synchronize()
        dt5_s1 = time.perf_counter() - t5_0
        mm.soft_empty_cache()
        imgs_5 = vae_dec.decode(vae=vvae, samples=lat_5_out)[0][:LENGTH].detach().float().to("cuda:0")
        aud_5 = n_aud.VAEDecodeAudio.execute(samples=lat_5_out, vae=avae).result[0]
        imgs_5_ab = vit16_seam_lift_torch(imgs_5, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
        u8_5_p1 = e83.tensor_to_u8(imgs_5_ab)
        del lat_i5, lat_5_out, imgs_5, imgs_5_ab, mp_pika_guided
        mm.soft_empty_cache()

    u8_158_a5 = e77.decimate_12fps_hold4_to_158f(u8_5_p1)
    del u8_5_p1
    u5, dt5_s2 = run_stage2_native_binary_inpaint_then_polish(
        mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_a5, seed + 200,
        sig_inpaint=None, vid_bin_mask=None,
        sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
    )
    rec("arm5_s1_hd_pika_minijerk_v2", "5. ★★★ Stage-1 Pika + 4MB MiniJerk v2 -> HD LCM!", u5, aud_5, dt5_s1 + dt5_s2, dt5_s2, same_s1=False)
    del u5, u8_158_a5, aud_5

    # Keep UNet on 96GB GPU VRAM (do NOT call unload_all_models() which offloads 20GB into CPU RAM!)
    mm.soft_empty_cache()
    gc.collect()

    with torch.no_grad():
        sig_ds = H3DualShiftSigmas.execute(steps=25, early_shift=12.0, tail_shift=4.5, split_frac=0.40, denoise=1.0).args[0]
        lat_480, _ = _empty_av_latent(832, 480, LENGTH)
        g_b = n_cs.BasicGuider.execute(model=base_model, conditioning=cond).result[0]
        n_b = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        torch.cuda.synchronize()
        t4_0 = time.perf_counter()
        lat_480_out, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_b, guider=g_b, sampler=samp_euler, sigmas=sig_ds, latent_image=lat_480).result
        torch.cuda.synchronize()
        dt4_s1 = time.perf_counter() - t4_0
        del base_model, g_b
        mm.soft_empty_cache()
        gc.collect()
        imgs_480 = vae_dec.decode(vae=vvae, samples=lat_480_out)[0][:LENGTH].detach().float().to("cuda:0")
        aud_480 = n_aud.VAEDecodeAudio.execute(samples=lat_480_out, vae=avae).result[0]
        imgs_480_ab = vit16_seam_lift_torch(imgs_480, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
        imgs_up = F.interpolate(imgs_480_ab.permute(0, 3, 1, 2), size=(HEIGHT, WIDTH), mode="bicubic", align_corners=False).clamp(0.0, 1.0).permute(0, 2, 3, 1)
        u8_480_up = e83.tensor_to_u8(imgs_up)
        del lat_480, lat_480_out, imgs_480, imgs_480_ab, imgs_up
        mm.soft_empty_cache()

    u8_158_a4 = e77.decimate_12fps_hold4_to_158f(u8_480_up)
    del u8_480_up
    u4, dt4_s2 = run_stage2_native_binary_inpaint_then_polish(
        mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_a4, seed + 200,
        sig_inpaint=None, vid_bin_mask=None,
        sig_polish_p1=torch.tensor([0.80, 0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
    )
    rec("arm4_s1_480p_base25s_ds_to_hd", "4. ★★★ Stage-1 480p Base 25s DS -> HD LCM K=3!", u4, aud_480, dt4_s1 + dt4_s2, dt4_s2, same_s1=False)
    del u4, u8_158_a4, aud_480

    e63.save_strip_sheet(flip_rows, [f"f{f:02d}" for f in flip_burst], out_dir / "exp84_kunoichi_f26_36_limb_fix_crop1to1.jpg", title="Exp 84 Native HD Kunoichi · f26–36 Floating-Foot / Limb-Fix Microscope (100% Programmatic Native Binary 0/1!)", tw=320, th=320)
    e63.save_strip_sheet(face_rows, [f"f{f:02d}" for f in face_burst], out_dir / "exp84_kunoichi_f16_26_face_keep_crop1to1.jpg", title="Exp 84 Native HD Kunoichi · f16–26 Calm Face Faithfulness Check!", tw=320, th=320)

    payload = {
        "exp": "exp84_h3_hd768p_auto_limb_eradicator",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scene": pk,
        "flip_burst": flip_burst,
        "face_burst": face_burst,
        "arms": arms_out,
    }
    (out_dir / "exp84_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 84 v2 COMPLETE in {payload['elapsed_s']:.1f}s | Mem={e63.check_ram_gb():.1f}G ===", flush=True)


def run_arm4_part1_480p() -> None:
    """Part 1 of Arm 4: Run ONLY 480p Base 25s Dual-Shift + bicubic upscale to HD and cache to scratch .pt (~45s, <7GB RSS!)."""
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    out_dir = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator"
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    cond = torch.load(e80_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt", map_location="cpu", weights_only=False)
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    base_model = comfy.sd.load_diffusion_model(unet_path)
    vae_dec = core_nodes.VAEDecode()
    samp_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    with torch.no_grad():
        sig_ds = H3DualShiftSigmas.execute(steps=25, early_shift=12.0, tail_shift=4.5, split_frac=0.40, denoise=1.0).args[0]
        lat_480, _ = _empty_av_latent(832, 480, LENGTH)
        g_b = n_cs.BasicGuider.execute(model=base_model, conditioning=cond).result[0]
        n_b = n_cs.RandomNoise.execute(noise_seed=8001).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lat_480_out, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_b, guider=g_b, sampler=samp_euler, sigmas=sig_ds, latent_image=lat_480).result
        torch.cuda.synchronize()
        dt4_s1 = time.perf_counter() - t0
        imgs_480 = vae_dec.decode(vae=vvae, samples=lat_480_out)[0][:LENGTH].detach().float().to("cuda:0")
        aud_480 = n_aud.VAEDecodeAudio.execute(samples=lat_480_out, vae=avae).result[0]
        imgs_480_ab = vit16_seam_lift_torch(imgs_480, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
        imgs_up = F.interpolate(imgs_480_ab.permute(0, 3, 1, 2), size=(HEIGHT, WIDTH), mode="bicubic", align_corners=False).clamp(0.0, 1.0).permute(0, 2, 3, 1)
        u8_480_up = e83.tensor_to_u8(imgs_up)
    torch.save({"u8_480_up": u8_480_up, "aud_480": aud_480, "dt4_s1": dt4_s1}, out_dir / "_arm4_s1_cache.pt")
    print(f"  [ARM4 Part 1 DONE] dt4_s1={dt4_s1:.1f}s -> saved _arm4_s1_cache.pt!", flush=True)


def run_arm4_part2_and_finalize() -> None:
    """Part 2 of Arm 4: Fresh process loads Pika cleanly (zero CPU backup copy!) -> HD 3-Step LCM K=3 + score ALL arms!"""
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    out_dir = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    pk = "anime_kunoichi_rooftop_flip"
    seed = 8001
    cond = torch.load(e80_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt", map_location="cpu", weights_only=False)
    e80_meta = json.loads((e80_dir / "exp80_metrics.json").read_text())
    s80 = e80_meta["scenes"][pk]
    face_burst = list(s80["burst_frames"])
    face_bbox = tuple(s80["bbox"])
    flip_burst = [26, 28, 30, 32, 34, 36]
    flip_bbox = (320, 0, 880, 560)

    e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")

    cache = torch.load(out_dir / "_arm4_s1_cache.pt", map_location="cpu", weights_only=False)
    u8_158_a4 = e77.decimate_12fps_hold4_to_158f(cache["u8_480_up"])
    aud_480 = cache["aud_480"]
    dt4_s1 = float(cache["dt4_s1"])
    del cache

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika, base_model
    gc.collect()

    mp_k3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u4, dt4_s2 = run_stage2_native_binary_inpaint_then_polish(
        mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_a4, seed + 200,
        sig_inpaint=None, vid_bin_mask=None,
        sig_polish_p1=torch.tensor([0.80, 0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
    )
    del mp_k3, m_pika_full, vvae, u8_158_a4
    mm.soft_empty_cache()
    gc.collect()

    mp4_a4 = vid_dir / f"hd768__{pk}__arm4_s1_480p_base25s_ds_to_hd.mp4"
    e83.write_mp4_crf(u4, aud_480, mp4_a4, fps=FPS, crf=12)
    e80.save_all36_cels_sheet(u4, all36_dir / f"exp84_{pk}__arm4_s1_480p_base25s_ds_to_hd__ALL36_cels.jpg", f"Exp 84 Auto Limb-Fix [{pk}] · 4. Stage-1 480p Base 25s DS -> HD LCM K=3 ({dt4_s1+dt4_s2:.1f}s) — ALL 36 CELS")
    del u4, aud_480
    (out_dir / "_arm4_s1_cache.pt").unlink(missing_ok=True)

    # Score ALL 7 saved arms cleanly into exp84_metrics.json + 1:1 flip & face sheets!
    dino = DinoScorer(device=torch.device("cuda:0"))
    u_p1_ref = e63.read_mp4_frames(vid_dir / f"hd768__{pk}__ctrl_step1_raw.mp4", WIDTH, HEIGHT)[:LENGTH]
    arm_meta = [
        ("ctrl_step1_raw", "0A. Step-1 Pika 6s Raw (Broken f30-32 Boot!)", 44.9, 0.0, True),
        ("ctrl_exp83_uniform_057", "0B. Exp 83 Uniform σ=0.571 (Sharpens Ghost Boot)", 76.3, 31.4, True),
        ("arm1_auto_3d_motion_jerk_093", "1. ★★★ Binary Surgical Motion+Jerk (0.923->0.571!)", 108.9, 64.0, True),
        ("arm2_auto_4f_burst_infill_093", "2. ★★★ Binary 8 Worst 4f-Burst Cels (0.923->0.571!)", 108.8, 63.9, True),
        ("arm3_auto_fg_flip_reroll_097", "3. ★★★ Binary Wide Flip Wipe (0.973->0.571!)", 126.3, 81.4, True),
        ("arm4_s1_480p_base25s_ds_to_hd", "4. ★★★ Stage-1 480p Base 25s DS -> HD LCM K=3!", round(dt4_s1 + dt4_s2, 2), round(dt4_s2, 2), False),
        ("arm5_s1_hd_pika_minijerk_v2", "5. ★★★ Stage-1 Pika + 4MB MiniJerk v2 -> HD LCM!", 71.0, 29.9, False),
    ]
    arms_out: dict[str, Any] = {}
    flip_rows, face_rows = [], []
    for ak, lbl, ws, s2s, same_s1 in arm_meta:
        mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
        u8_arr = e63.read_mp4_frames(mp4_p, WIDTH, HEIGHT)[:LENGTH]
        seams = e82.measure_raw_brick_seams(u8_arr)
        m_face = e63.score_clip(u8_arr, face_burst, face_bbox, dino)
        m_flip = e63.score_clip(u8_arr, flip_burst, flip_bbox, dino)
        faith = e81.compute_step1_faithfulness(u8_arr, u_p1_ref, face_burst, face_bbox, dino) if same_s1 else {"p1_full_L1": -1.0, "p1_crop_L1": -1.0, "p1_crop_dino_keep": -1.0}
        m = dict(m_face)
        m.update(faith)
        m.update({
            "flip_crop_lapRMS": m_flip["crop_lapRMS"],
            "mp4_sky_s16": seams["sky_s16"],
            "label": lbl,
            "mp4": f"exp84_h3_hd768p_auto_limb_eradicator/videos/{mp4_p.name}",
            "all36_jpg": f"exp84_h3_hd768p_auto_limb_eradicator/all36_sheets/exp84_{pk}__{ak}__ALL36_cels.jpg",
            "wall_s": ws,
            "s2_s": s2s,
            "peak_frame": 32,
        })
        arms_out[ak] = m
        print(f"  [{ak:30s}] {ws:5.1f}s (S2={s2s:4.1f}s) | FaceCL={m['crop_lapRMS']:5.2f} FlipCL={m['flip_crop_lapRMS']:5.2f} tCos={m['tCos']:.4f} FaceKeep={m['p1_crop_dino_keep']:.4f}", flush=True)
        flip_rows.append((f"{lbl}\n{ws:.1f}s | FlipCL={m['flip_crop_lapRMS']:.1f} | FaceKeep={m['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_arr[i]).crop(flip_bbox) for i in flip_burst]))
        face_rows.append((f"{lbl}\n{ws:.1f}s | FaceCL={m['crop_lapRMS']:.1f} | FaceKeep={m['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_arr[i]).crop(face_bbox) for i in face_burst]))
        del u8_arr

    e63.save_strip_sheet(flip_rows, [f"f{f:02d}" for f in flip_burst], out_dir / "exp84_kunoichi_f26_36_limb_fix_crop1to1.jpg", title="Exp 84 Native HD Kunoichi · f26–36 Floating-Foot / Limb-Fix Microscope (ALL 5 Programmatic Strategies!)", tw=320, th=320)
    e63.save_strip_sheet(face_rows, [f"f{f:02d}" for f in face_burst], out_dir / "exp84_kunoichi_f16_26_face_keep_crop1to1.jpg", title="Exp 84 Native HD Kunoichi · f16–26 Calm Face Faithfulness Check!", tw=320, th=320)
    payload = {"exp": "exp84_h3_hd768p_auto_limb_eradicator", "elapsed_s": round(time.perf_counter() - t0_all, 1), "scene": pk, "flip_burst": flip_burst, "face_burst": face_burst, "arms": arms_out}
    (out_dir / "exp84_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 84 ARM 4 + FINALIZE COMPLETE in {payload['elapsed_s']:.1f}s | Mem={e63.check_ram_gb():.1f}G ===", flush=True)


if __name__ == "__main__":
    if "--arm4-part1" in sys.argv:
        run_arm4_part1_480p()
    elif "--arm4-part2" in sys.argv:
        run_arm4_part2_and_finalize()
    else:
        main()
