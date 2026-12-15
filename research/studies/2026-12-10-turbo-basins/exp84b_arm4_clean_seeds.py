#!/usr/bin/env python3
"""Exp 84B: Multi-Seed SFW Audit for Exp 84 Arm 4 (`480p Base 25s Dual-Shift -> HD LCM K=3`)!

Dylan flagged Exp 84 Arm 4 (seed 8001) as accidentally NSFW during the inverted flip (`f32-34`).
Runs 3 fresh seeds (`8002`, `8003`, `8004`) cleanly in two RAM-safe stages:
  --stage s1 : Load Base H3 int8 UNet ONCE -> run 480p Base 25s Dual-Shift for seeds 8002, 8003, 8004
               -> AntiBrick + bicubic HD upscale -> cache to scratch .pt + save quick 36-cel preview sheets.
  --stage s2 : Fresh process loads Pika HD ONCE -> run HD 3-Step LCM K=3 (0.80->0.571->0.333->0.0)
               for all 3 seeds -> write CRF-12 MP4s, ALL-36 cel sheets, 1:1 flip/face comparison sheets,
               and metrics JSON so we can eyeball-verify SFW cleanliness and pick the best seed for the deck!
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from moss_turbo_pipe import env_path

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from comfy.cli_args import args as comfy_args
comfy_args.use_pytorch_cross_attention = True
comfy_args.gpu_only = True
comfy_args.disable_pinned_memory = True

import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths
import nodes as core_nodes
from comfy_extras import nodes_audio as n_aud
from comfy_extras import nodes_custom_sampler as n_cs
from comfy_extras.nodes_minimax_h3 import _empty_av_latent

import exp63_h3_1pass_antispaghetti as e63
import exp77_h3_k3_anime48fps_2step_benchmark as e77
import exp80_h3_hd768p_multi_anime_curse_audit as e80
import exp82_h3_hd768p_antibrick_surgery as e82
import exp83_h3_hd768p_3scene_lcm31s_antibrick as e83
import exp84_h3_hd768p_auto_limb_eradicator as e84
from comfyui_h3_onepass_antispaghetti import H3DualShiftSigmas, vit16_seam_lift_torch
from metrics import DinoScorer
from moss_turbo_pipe import env_path


WIDTH = 1280
HEIGHT = 704
LENGTH = 73
FPS = 24
SEEDS = [8002, 8003, 8004]


def run_s1(out_dir: Path) -> None:
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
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
    sig_ds = H3DualShiftSigmas.execute(steps=25, early_shift=12.0, tail_shift=4.5, split_frac=0.40, denoise=1.0).args[0]

    cache_dir = out_dir / "s1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    prev_dir = out_dir / "s1_previews"
    prev_dir.mkdir(parents=True, exist_ok=True)

    for seed in SEEDS:
        cp = cache_dir / f"s1_seed{seed}.pt"
        if cp.is_file():
            print(f"  [S1 seed={seed}] CACHED -> {cp}")
            continue
        with torch.no_grad():
            lat_480, _ = _empty_av_latent(832, 480, LENGTH)
            g_b = n_cs.BasicGuider.execute(model=base_model, conditioning=cond).result[0]
            n_b = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lat_480_out, _ = n_cs.SamplerCustomAdvanced.execute(noise=n_b, guider=g_b, sampler=samp_euler, sigmas=sig_ds, latent_image=lat_480).result
            torch.cuda.synchronize()
            dt_s1 = time.perf_counter() - t0
            imgs_480 = vae_dec.decode(vae=vvae, samples=lat_480_out)[0][:LENGTH].detach().float().to("cuda:0")
            aud_480 = n_aud.VAEDecodeAudio.execute(samples=lat_480_out, vae=avae).result[0]
            imgs_480_ab = vit16_seam_lift_torch(imgs_480, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
            imgs_up = F.interpolate(imgs_480_ab.permute(0, 3, 1, 2), size=(HEIGHT, WIDTH), mode="bicubic", align_corners=False).clamp(0.0, 1.0).permute(0, 2, 3, 1)
            u8_up = e83.tensor_to_u8(imgs_up)
            del lat_480, lat_480_out, imgs_480, imgs_480_ab, imgs_up
            mm.soft_empty_cache()
        torch.save({"u8_480_up": u8_up, "aud_480": aud_480, "dt_s1": dt_s1, "seed": seed}, cp)
        e80.save_all36_cels_sheet(u8_up, prev_dir / f"s1_480p_seed{seed}__ALL36_cels.jpg", f"Exp 84B Stage-1 480p Base 25s DS (seed={seed}, {dt_s1:.1f}s)")
        print(f"  [S1 seed={seed}] DONE in {dt_s1:.1f}s -> {cp}", flush=True)


def run_s2(out_dir: Path) -> None:
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    pk = "anime_kunoichi_rooftop_flip"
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

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika, base_model
    gc.collect()

    mp_k3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    vid_dir.mkdir(parents=True, exist_ok=True)
    all36_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "s1_cache"

    rendered: list[tuple[int, Path, float, float]] = []
    for seed in SEEDS:
        cache = torch.load(cache_dir / f"s1_seed{seed}.pt", map_location="cpu", weights_only=False)
        u8_158 = e77.decimate_12fps_hold4_to_158f(cache["u8_480_up"])
        aud = cache["aud_480"]
        dt_s1 = float(cache["dt_s1"])
        del cache
        u_hd, dt_s2 = e84.run_stage2_native_binary_inpaint_then_polish(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158, seed + 200,
            sig_inpaint=None, vid_bin_mask=None,
            sig_polish_p1=torch.tensor([0.80, 0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        mp4_p = vid_dir / f"hd768__{pk}__arm4_480p_base25s_ds_to_hd_s{seed}.mp4"
        e83.write_mp4_crf(u_hd, aud, mp4_p, fps=FPS, crf=12)
        e80.save_all36_cels_sheet(u_hd, all36_dir / f"exp84b_arm4_s{seed}__ALL36_cels.jpg", f"Exp 84B Arm 4 (480p Base 25s DS -> HD LCM K=3, seed={seed}, {dt_s1+dt_s2:.1f}s) — ALL 36 CELS")
        rendered.append((seed, mp4_p, dt_s1, dt_s2))
        del u_hd, u8_158, aud
        mm.soft_empty_cache()
        print(f"  [S2 seed={seed}] DONE in {dt_s2:.1f}s (Total={dt_s1+dt_s2:.1f}s) -> {mp4_p.name}", flush=True)

    del mp_k3, m_pika_full, vvae
    mm.soft_empty_cache()
    gc.collect()

    dino = DinoScorer(device=torch.device("cuda:0"))
    results: dict[str, Any] = {}
    flip_rows, face_rows = [], []
    for seed, mp4_p, dt_s1, dt_s2 in rendered:
        u8_arr = e63.read_mp4_frames(mp4_p, WIDTH, HEIGHT)[:LENGTH]
        seams = e82.measure_raw_brick_seams(u8_arr)
        m_face = e63.score_clip(u8_arr, face_burst, face_bbox, dino)
        m_flip = e63.score_clip(u8_arr, flip_burst, flip_bbox, dino)
        m = dict(m_face)
        m.update({
            "seed": seed,
            "flip_crop_lapRMS": m_flip["crop_lapRMS"],
            "mp4_sky_s16": seams["sky_s16"],
            "wall_s": round(dt_s1 + dt_s2, 2),
            "s1_s": round(dt_s1, 2),
            "s2_s": round(dt_s2, 2),
            "mp4": f"exp84b_arm4_clean_seeds/videos/{mp4_p.name}",
            "all36_jpg": f"exp84b_arm4_clean_seeds/all36_sheets/exp84b_arm4_s{seed}__ALL36_cels.jpg",
        })
        results[f"seed_{seed}"] = m
        lbl = f"Arm 4 · seed {seed}\n{m['wall_s']}s | FaceCL={m['crop_lapRMS']:.1f} | FlipCL={m['flip_crop_lapRMS']:.1f} | tCos={m['tCos']:.3f}"
        flip_rows.append((lbl, [Image.fromarray(u8_arr[i]).crop(flip_bbox) for i in flip_burst]))
        face_rows.append((lbl, [Image.fromarray(u8_arr[i]).crop(face_bbox) for i in face_burst]))
        print(f"  [seed {seed}] {m['wall_s']:5.1f}s | FaceCL={m['crop_lapRMS']:5.2f} | FlipCL={m['flip_crop_lapRMS']:5.2f} | FullL={m['full_lapRMS']:5.2f} | tCos={m['tCos']:.4f}", flush=True)
        del u8_arr

    e63.save_strip_sheet(flip_rows, [f"f{f:02d}" for f in flip_burst], out_dir / "exp84b_arm4_seeds_flip_crop1to1.jpg", title="Exp 84B Arm 4 (480p Base 25s DS -> HD LCM K=3) · Fresh Seeds 8002/8003/8004 Flip Check!", tw=320, th=320)
    e63.save_strip_sheet(face_rows, [f"f{f:02d}" for f in face_burst], out_dir / "exp84b_arm4_seeds_face_crop1to1.jpg", title="Exp 84B Arm 4 (480p Base 25s DS -> HD LCM K=3) · Fresh Seeds 8002/8003/8004 Face Check!", tw=320, th=320)
    (out_dir / "exp84b_metrics.json").write_text(json.dumps({"exp": "exp84b_arm4_clean_seeds", "seeds": results}, indent=2))
    # Cleanup large scratch cache once MP4s are saved
    for p in cache_dir.glob("*.pt"):
        p.unlink(missing_ok=True)
    print(f"=== EXP 84B COMPLETE -> {out_dir} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["s1", "s2"], required=True)
    args = parser.parse_args()
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp84b_arm4_clean_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "s1":
        run_s1(out_dir)
    else:
        run_s2(out_dir)


if __name__ == "__main__":
    main()
