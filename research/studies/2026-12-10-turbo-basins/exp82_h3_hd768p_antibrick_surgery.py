#!/usr/bin/env python3
"""Exp 82 — Native HD 1280x704 Anti-Brick Microscope & In-Model De-Bricking Surgery!

Root-cause diagnosis from Exp 81 2D Seam Microscope (`anime_kunoichi_rooftop_flip`, 1280x704):
  - MiniMax-H3's Video VAE is a pure `ViT3DDecoder` with disjoint `unpatchify(patch_size=16)`
    (ZERO overlapping output convolutions!).
  - On the EXACT same `int8_convrot` UNet + `fp16` ViT3DDecoder:
      * Undistilled `Base 25s Normal` (NO Pika): `seam16x = 1.038` (nearly grid-free!)
      * `Pika 6s` distill: `seam16x = 1.461` (+42% visible 16x16/32x32 brick grid!)
  - That proves the bricky grid is IN-MODEL (Pika's distilled latent statistics hitting ViT3D's
    disjoint 16x16 unpatchify, amplified when re-encoded on the same aligned 16px pixel grid!).

Exp 82 measures `seam4 / seam8 / seam16 / seam32` DIRECTLY ON RAW UNCOMPRESSED UINT8 DECODED
FRAMES (ZERO H.264 MP4 compression in the loop!) and saves a lossless PNG 3x pixel-zoom microscope
sheet + full 36-cel sheets on `anime_kunoichi_rooftop_flip` (1280x704 HD) across 8 surgical arms (~11 min!):
  0. ctrl_raw_pika_step1        : Uncompressed Step-1 Full Pika 6s (LCM) — baseline BEFORE any MP4!
  1. arm1_raw_pika_k3_060_euler : Lossless in-memory Step-1 -> Pika K=3 NO-RYS @ 0.60 (Euler)
  2. arm2_raw_pika_k3_057_lcm   : Lossless Step-1 -> Pika K=3 NO-RYS @ 0.571 w/ LCM on exact knots!
  3. arm3_base_tail_033         : ★★★ HYBRID! Pass 1 Pika K=3 (0.60->0.333) -> Pass 2 PURE BASE (NO Pika! 5 steps 0.333->0.0)!
  4. arm4_base_tail_045         : ★★★ HYBRID! Pass 1 Pika K=3 (0.62->0.45)  -> Pass 2 PURE BASE (NO Pika! 7 steps 0.45->0.0)!
  5. arm5_halfpatch_shift_8px   : ★★★ ZERO-COST +8px Half-Patch Spatial Shift (Step-1 16px seams land dead-center!)
  6. arm6_base_tail_plus_shift8 : ★★★ DREAM COMBO! +8px Shift + Pass 1 Pika K=3 (0.60->0.333) + Pass 2 PURE BASE (0.333->0.0)!
  7. arm7_pika_drop_B40_49_p2   : ★★★ WHITE-BOX LoRA SURGERY! Zero Pika LoRA on late blocks B40-49 during Pass 2 (fast Pika speed!)
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402
import exp80_h3_hd768p_multi_anime_curse_audit as e80  # noqa: E402
import exp81_h3_hd768p_low_sigma_injection_sweep as e81  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 1280
HEIGHT = 704
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def measure_raw_brick_seams(u8: np.ndarray) -> dict[str, float]:
    """Measure exact 4/8/16/32px brick seam ratios DIRECTLY on uncompressed uint8 frames (ZERO H.264!)."""
    # 1. Smooth dark sky patch (y=16..176, x=400..656 — zero buildings, pure brick visibility!)
    sky = u8[[16, 18, 20, 22, 24, 50, 54, 58, 62, 66], 16:176, 400:656].astype(np.float32).mean(axis=-1)
    dx_s = np.abs(np.diff(sky, axis=2))
    dy_s = np.abs(np.diff(sky, axis=1))
    out: dict[str, float] = {}
    for P in (4, 8, 16):
        ix = np.arange(P - 1, dx_s.shape[2], P)
        iy = np.arange(P - 1, dy_s.shape[1], P)
        mx = np.ones(dx_s.shape[2], bool); mx[ix] = False
        my = np.ones(dy_s.shape[1], bool); my[iy] = False
        out[f"sky_s{P}"] = round(0.5 * (float(dx_s[:, :, ix].mean() / max(1e-6, dx_s[:, :, mx].mean())) +
                                        float(dy_s[:, iy, :].mean() / max(1e-6, dy_s[:, my, :].mean()))), 4)
    # Explicitly check +8px shifted 16px boundaries (x=7 mod 16) so half-patch shift can NEVER hide a translated grid!
    ix8 = np.arange(7, dx_s.shape[2], 16)
    iy8 = np.arange(7, dy_s.shape[1], 16)
    mx8 = np.ones(dx_s.shape[2], bool); mx8[ix8] = False
    my8 = np.ones(dy_s.shape[1], bool); my8[iy8] = False
    out["sky_s16_off8"] = round(0.5 * (float(dx_s[:, :, ix8].mean() / max(1e-6, dx_s[:, :, mx8].mean())) +
                                       float(dy_s[:, iy8, :].mean() / max(1e-6, dy_s[:, my8, :].mean()))), 4)
    out["sky_s16_max"] = round(max(out["sky_s16"], out["sky_s16_off8"]), 4)
    # 2. Full-frame interior (cropped by 16px) for 16px & 32px DiT patch seams!
    full = u8[[16, 20, 24, 34, 50, 60], 16:-16, 16:-16].astype(np.float32).mean(axis=-1)
    dx_f = np.abs(np.diff(full, axis=2))
    dy_f = np.abs(np.diff(full, axis=1))
    for P in (16, 32):
        off = 0 if P == 16 else 16
        ix = np.arange(P - 1 - (off % P), dx_f.shape[2], P)
        iy = np.arange(P - 1 - (off % P), dy_f.shape[1], P)
        ix = ix[(ix >= 0) & (ix < dx_f.shape[2])]
        iy = iy[(iy >= 0) & (iy < dy_f.shape[1])]
        mx = np.ones(dx_f.shape[2], bool); mx[ix] = False
        my = np.ones(dy_f.shape[1], bool); my[iy] = False
        out[f"full_s{P}"] = round(0.5 * (float(dx_f[:, :, ix].mean() / max(1e-6, dx_f[:, :, mx].mean())) +
                                         float(dy_f[:, iy, :].mean() / max(1e-6, dy_f[:, my, :].mean()))), 4)
    return out


def shift_frames_reflect(u8: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift [T, H, W, 3] by (+dy, +dx) using clean reflect padding (for +8px half-patch shift!)."""
    pad_y = abs(dy)
    pad_x = abs(dx)
    p = np.pad(u8, ((0, 0), (pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="reflect")
    H, W = u8.shape[1], u8.shape[2]
    y0 = pad_y - dy
    x0 = pad_x - dx
    return np.ascontiguousarray(p[:, y0 : y0 + H, x0 : x0 + W, :])


@torch.no_grad()
def run_stage2_custom(
    mp_pass1,
    mp_pass2,
    cond,
    vvae,
    motion_mod,
    u8_158_in: np.ndarray,
    seed: int,
    sig_p1: torch.Tensor,
    sig_p2: torch.Tensor,
    sampler_p1_name: str = "euler",
    sampler_p2_name: str = "euler",
    shift_8px: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Stage-2 K=3 runner supporting custom Pass-1/Pass-2 models, samplers (euler/lcm), and +8px half-patch shift!"""
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()
    s1 = n_cs.KSamplerSelect.execute(sampler_name=sampler_p1_name).result[0]
    s2 = n_cs.KSamplerSelect.execute(sampler_name=sampler_p2_name).result[0]

    u8_enc = shift_frames_reflect(u8_158_in, +8, +8) if shift_8px else u8_158_in
    vlat = vae_enc.encode(vae=vvae, pixels=torch.from_numpy(u8_enc.astype(np.float32) / 255.0))[0]
    v2v_lat = n_v2v.build(samples=vlat)[0]

    g1 = n_cs.BasicGuider.execute(model=mp_pass1, conditioning=cond).result[0]
    n1 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lat_mid, _ = n_cs.SamplerCustomAdvanced.execute(noise=n1, guider=g1, sampler=s1, sigmas=sig_p1, latent_image=v2v_lat).result
    torch.cuda.synchronize()
    dt1 = time.perf_counter() - t0

    g2 = n_cs.BasicGuider.execute(model=mp_pass2, conditioning=cond).result[0]
    n2 = n_cs.DisableNoise.execute().result[0]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    lat_fin, _ = n_cs.SamplerCustomAdvanced.execute(noise=n2, guider=g2, sampler=s2, sigmas=sig_p2, latent_image=lat_mid).result
    torch.cuda.synchronize()
    dt2 = time.perf_counter() - t1

    mm.soft_empty_cache()
    imgs = vae_dec.decode(vae=vvae, samples=lat_fin)[0]
    u8_dec = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    if shift_8px:
        u8_dec = shift_frames_reflect(u8_dec, -8, -8)
    del vlat, v2v_lat, lat_mid, lat_fin, imgs
    mm.soft_empty_cache()
    return e77.recover_158f_hold4_to_73f_ontwos(u8_dec), dt1, dt2


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    out_dir = turbo_out / "exp82_h3_hd768p_antibrick_surgery"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for d in (out_dir, vid_dir, all36_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 82 (Native HD 1280x704 Anti-Brick In-Model Surgery!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    # White-box surgery model: Pika LoRA with late blocks B40-49 zeroed out (tests if late unpatchify blocks brick!)
    sd_pika_no_late = {
        k: v for k, v in sd_pika.items()
        if not any(f"blocks_{bi}_" in k or f"blocks.{bi}." in k for bi in range(40, 50))
    }
    print(f"  [White-Box Pika Surgery] Full keys={len(sd_pika)} -> Drop B40-49 keys={len(sd_pika_no_late)}", flush=True)
    m_pika_no_late, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika_no_late, 1.0, 0.0)
    del sd_pika, sd_pika_no_late

    pk = "anime_kunoichi_rooftop_flip"
    seed = 8001
    cond = torch.load(e80_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt", map_location="cpu", weights_only=False)
    e80_meta = json.loads((e80_dir / "exp80_metrics.json").read_text())
    s80 = e80_meta["scenes"][pk]
    peak_f = int(s80["peak_frame"])
    burst = list(s80["burst_frames"])
    bbox = tuple(s80["bbox"])
    dino = DinoScorer(device=torch.device("cuda:0"))

    # 0. Render RAW UNCOMPRESSED Step-1 Full Pika 6s (ZERO MP4 compression!)
    ms_pk = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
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
        imgs_p1 = vae_dec.decode(vae=vvae, samples=lat_p1)[0]
        aud_p1 = n_aud.VAEDecodeAudio.execute(samples=lat_p1, vae=avae).result[0]
        u8_p1_raw = (imgs_p1.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del lat_init, lat_p1, imgs_p1
        mm.soft_empty_cache()

    u8_158_raw = e77.decimate_12fps_hold4_to_158f(u8_p1_raw)

    arms_out: dict[str, Any] = {}
    strip_rows: list[tuple[str, list[Image.Image]]] = []
    crop_rows: list[tuple[str, list[Image.Image]]] = []
    zoom_tiles: list[Image.Image] = []

    def rec(ak: str, lbl: str, u8_raw: np.ndarray, wall_s: float, s2_s: float = 0.0):
        # Measure brick seams DIRECTLY ON UNCOMPRESSED RAW UINT8 BEFORE ANY FFMPEG ENCODE!
        seams_raw = measure_raw_brick_seams(u8_raw)
        m = e63.score_clip(u8_raw, burst, bbox, dino)
        faith = e81.compute_step1_faithfulness(u8_raw, u8_p1_raw, burst, bbox, dino)
        m.update(faith)
        m.update({f"raw_{k}": v for k, v in seams_raw.items()})

        mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
        e63.write_mp4(u8_raw, aud_p1, mp4_p, fps=FPS)
        # Measure post-MP4 seams too so we separate in-model bricking from H.264 delta!
        u8_mp4 = e63.read_mp4_frames(mp4_p, WIDTH, HEIGHT)[:LENGTH]
        seams_mp4 = measure_raw_brick_seams(u8_mp4)
        m.update({f"mp4_{k}": v for k, v in seams_mp4.items()})
        del u8_mp4
        all36_p = all36_dir / f"exp82_{pk}__{ak}__ALL36_cels.jpg"
        e80.save_all36_cels_sheet(u8_raw, all36_p, f"Exp 82 Anti-Brick [{pk}] · {lbl} ({wall_s:.1f}s)")

        m.update({
            "label": lbl,
            "mp4": f"exp82_h3_hd768p_antibrick_surgery/videos/{mp4_p.name}",
            "all36_jpg": f"exp82_h3_hd768p_antibrick_surgery/all36_sheets/{all36_p.name}",
            "wall_s": round(wall_s, 2),
            "s2_s": round(s2_s, 2),
            "peak_frame": peak_f,
        })
        arms_out[ak] = m
        print(
            f"  [{ak:28s}] {wall_s:5.1f}s (S2={s2_s:4.1f}s) | CropL={m['crop_lapRMS']:5.2f} tCos={m['tCos']:.4f} "
            f"Keep={m['p1_crop_dino_keep']:.4f} | RAW s16={seams_raw['sky_s16']:.3f} off8={seams_raw['sky_s16_off8']:.3f} "
            f"max16={seams_raw['sky_s16_max']:.3f} full32={seams_raw['full_s32']:.3f} | MP4 max16={seams_mp4['sky_s16_max']:.3f}",
            flush=True,
        )
        strip_rows.append((f"{lbl}\n{wall_s:.1f}s | max16={seams_raw['sky_s16_max']:.3f} | CropL={m['crop_lapRMS']:.1f}", [Image.fromarray(u8_raw[i]) for i in burst]))
        crop_rows.append((f"{lbl}\nmax16={seams_raw['sky_s16_max']:.3f} | L1={m['p1_crop_L1']:.1f} | CropL={m['crop_lapRMS']:.1f}", [Image.fromarray(u8_raw[i]).crop(bbox) for i in burst]))
        # Lossless 3x pixel zoom of f22 face + dark sky (160x160 -> 480x480)!
        tile = Image.fromarray(u8_raw[22, 40:200, 560:720]).resize((480, 480), Image.Resampling.NEAREST)
        dr = ImageDraw.Draw(tile)
        dr.rectangle([0, 0, 480, 26], fill=(0, 0, 0))
        dr.text((6, 5), f"{lbl} | max16={seams_raw['sky_s16_max']:.3f} (0:{seams_raw['sky_s16']:.2f}/8:{seams_raw['sky_s16_off8']:.2f})", fill=(255, 220, 120))
        zoom_tiles.append(tile)

    rec("ctrl_raw_pika_step1", "0. RAW Step-1 Pika 6s (LCM, ZERO MP4!)", u8_p1_raw, dt_p1, 0.0)

    # 1. Lossless in-memory Step-1 -> Pika K=3 NO-RYS @ 0.60 (Euler)
    mp1 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u1, d1a, d1b = run_stage2_custom(mp1, m_pika_full, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.60, 0.46, 0.333333]), torch.tensor([0.333333, 0.16, 0.0]), "euler", "euler")
    del mp1
    rec("arm1_raw_pika_k3_060_euler", "1. Lossless Pika K=3 NO-RYS @ 0.60 (Euler)", u1, dt_p1 + d1a + d1b, d1a + d1b)

    # 2. Lossless Step-1 -> Pika K=3 NO-RYS @ 0.571 w/ LCM on exact knots!
    mp2 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u2, d2a, d2b = run_stage2_custom(mp2, m_pika_full, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.571429, 0.333333]), torch.tensor([0.333333, 0.0]), "lcm", "lcm")
    del mp2
    rec("arm2_raw_pika_k3_057_lcm", "2. Lossless Pika K=3 @ 0.571 (LCM Exact Knots)", u2, dt_p1 + d2a + d2b, d2a + d2b)

    # 3. ★★★ HYBRID! Pass 1 Pika K=3 (0.60->0.333) -> Pass 2 PURE UNDISTILLED BASE (NO Pika! 5 steps 0.333->0.0)!
    mp3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u3, d3a, d3b = run_stage2_custom(mp3, base_model, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.60, 0.46, 0.333333]), torch.tensor([0.333333, 0.265, 0.20, 0.135, 0.07, 0.0]), "euler", "euler")
    del mp3
    rec("arm3_base_tail_033", "3. ★★★ HYBRID Pika K=3 -> PURE BASE Tail (<=0.33!)", u3, dt_p1 + d3a + d3b, d3a + d3b)

    # 4. ★★★ HYBRID! Pass 1 Pika K=3 (0.62->0.45) -> Pass 2 PURE UNDISTILLED BASE (NO Pika! 7 steps 0.45->0.0)!
    mp4 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.449, rys_alpha=0.0)
    u4, d4a, d4b = run_stage2_custom(mp4, base_model, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.62, 0.53, 0.45]), torch.tensor([0.45, 0.385, 0.32, 0.255, 0.19, 0.125, 0.06, 0.0]), "euler", "euler")
    del mp4
    rec("arm4_base_tail_045", "4. ★★★ HYBRID Pika K=3 -> PURE BASE Tail (<=0.45!)", u4, dt_p1 + d4a + d4b, d4a + d4b)

    # 5. ★★★ ZERO-COST +8px Half-Patch Spatial Shift (Pika K=3 @ 0.60)!
    mp5 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u5, d5a, d5b = run_stage2_custom(mp5, m_pika_full, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.60, 0.46, 0.333333]), torch.tensor([0.333333, 0.16, 0.0]), "euler", "euler", shift_8px=True)
    del mp5
    rec("arm5_halfpatch_shift_8px", "5. ★★★ +8px Half-Patch Spatial Shift (Pika @ 0.60!)", u5, dt_p1 + d5a + d5b, d5a + d5b)

    # 6. ★★★ DREAM COMBO: +8px Shift + Pass 1 Pika K=3 (0.60->0.333) + Pass 2 PURE BASE (0.333->0.0)!
    mp6 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u6, d6a, d6b = run_stage2_custom(mp6, base_model, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.60, 0.46, 0.333333]), torch.tensor([0.333333, 0.265, 0.20, 0.135, 0.07, 0.0]), "euler", "euler", shift_8px=True)
    del mp6
    rec("arm6_base_tail_plus_shift8", "6. ★★★ DREAM COMBO: +8px Shift + PURE BASE Tail!", u6, dt_p1 + d6a + d6b, d6a + d6b)

    # 7. ★★★ WHITE-BOX LoRA SURGERY: Zero Pika LoRA on Late Blocks B40-49 during Pass 2 (fast Pika speed!)
    mp7 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    u7, d7a, d7b = run_stage2_custom(mp7, m_pika_no_late, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                                     torch.tensor([0.60, 0.46, 0.333333]), torch.tensor([0.333333, 0.16, 0.0]), "euler", "euler")
    del mp7
    rec("arm7_pika_drop_B40_49_p2", "7. ★★★ White-Box Surgery: Drop Pika B40-49 on Pass 2!", u7, dt_p1 + d7a + d7b, d7a + d7b)

    # Save LOSSLESS PNG 3x pixel zoom microscope (ZERO JPEG compression artifacts!)
    zoom_grid = Image.new("RGB", (4 * 480, 2 * 480), (15, 15, 20))
    for i, t in enumerate(zoom_tiles):
        zoom_grid.paste(t, ((i % 4) * 480, (i // 4) * 480))
    zoom_grid.save(out_dir / "exp82_antibrick_3x_zoom_LOSSLESS.png")

    col_lbls = [f"f{f:02d}" for f in burst]
    e63.save_strip_sheet(strip_rows, col_lbls, out_dir / "exp82_antibrick_burst.jpg", title="Exp 82 Native HD Kunoichi · Anti-Brick In-Model Surgery (Raw Uncompressed Seam Audit!)", tw=280, th=154)
    e63.save_strip_sheet(crop_rows, col_lbls, out_dir / "exp82_antibrick_crop1to1.jpg", title="Exp 82 Native HD Kunoichi · 1:1 384px Anti-Brick Comparison!", tw=320, th=320)

    payload = {
        "exp": "exp82_h3_hd768p_antibrick_surgery",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scene": pk,
        "peak_frame": peak_f,
        "burst_frames": burst,
        "bbox": list(bbox),
        "arms": arms_out,
    }
    (out_dir / "exp82_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 82 ANTI-BRICK SURGERY COMPLETE in {payload['elapsed_s']:.1f}s | Mem={e63.check_ram_gb():.1f}G ===", flush=True)


if __name__ == "__main__":
    main()
