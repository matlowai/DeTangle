#!/usr/bin/env python3
"""Exp 75 — Fast Static 12fps Anime-Clock Speedups (Euler 70s, +4MB Guide v2, & 22s 6s-Pika R4!)
+ Zero-Shot Generalization of Exp 73/74 Swordswoman Breakthroughs to Knight & Unseen OOD Gymnast!

ZERO baseline regens (reuses verified Exp 71 ctrl_normal MP4s across all 3 scenes = 0.0s wasted!).
Runs in ~9 min TOTAL on GPU 1 via `slot_broker.py wrap --ram-gb 14 --gpu 1`.

Part A — Fast Static 12fps "On-Twos" 1-Pass Anime Clock (swordswoman_cartwheel, 121f = 36 tok, t*0.58):
  1. sw_anime12fps_euler_fast     : Base 25s Euler Dual-Shift (~72s = 2x faster than Exp 74 Heun, 0 MB!)
  2. sw_anime12fps_euler_guide_v2 : Base 25s Euler Dual-Shift + spotless 4.0MB Guide v2 @ 0.65x (~73s!)
  3. sw_anime12fps_pika6s_turbo   : ★ WILD 22-SECOND ANIME SAKUGA! 6s Pika R4 (21MB) + t*0.58 (121f -> 12fps on twos!)

Part B — Zero-Shot Generalization to Knight & Unseen OOD Gymnast (Base 25s, 0 MB weights!):
  1. arm1_1stage_reroll_antientropy  : Pure 1-Stage Dream (1f-Only 0.96 Re-Roll + Gentle +0.55 Anti-Entropy, NO dilation!)
  2. arm2_surg17f_1f_only_zero_smear : Stage-2 1x-Only Surg 17f 4x DyRoPE (endpoints ONLY pinned, inject=0.96 Zero-Smear!)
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
import exp71_h3_xray_guided_interventions as e71  # noqa: E402
import exp72_h3_test_time_compute as e72  # noqa: E402
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp74_h3_1stage_breakthrough_and_anime_clock as e74  # noqa: E402
import comfyui_h3_onepass_antispaghetti as onepass_nodes  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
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
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp75_h3_fast_anime12fps_and_generalization"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 75 Fast 12fps Anime Clock + Knight/Gymnast Generalization | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    v2_ckpt = str(models_root / "loras/dials/jerk_guides/h3_mini_jerk_guide_v2_B30_38_44_multidomain_bf16.safetensors")
    pika_r4_path = str(turbo_out / "exp32_h3_video_shrink/h3_pika6s_r4_unclamp_m0_bf16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sig_dual25 = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)
    sampler_euler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    sampler_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    dino = DinoScorer(device=torch.device("cuda:0"))
    cond_dir = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache"
    e71_meta = json.loads((turbo_out / "exp71_h3_xray_guided_interventions/exp71_metrics.json").read_text())

    @torch.no_grad()
    def sample_and_decode(mp, cond, seed: int, length_f: int, sigs, samp, with_audio: bool = False):
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, length_f)
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=samp, sigmas=sigs, latent_image=lat_init,
        ).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mm.soft_empty_cache()
        imgs = vae_dec.decode(vae=vvae, samples=out_lat)[0]
        u8 = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:length_f]
        aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0] if with_audio else None
        del imgs
        mm.soft_empty_cache()
        return out_lat, u8, aud, dt

    results: dict[str, Any] = {"part_a_anime12fps": {}, "part_b_generalization": {}}

    # ==========================================================================
    #  PART A: FAST STATIC 12FPS "ON-TWOS" ANIME CLOCK (swordswoman_cartwheel)
    # ==========================================================================
    print("\n================ PART A: FAST STATIC 12FPS ANIME CLOCK (SWORDSWOMAN) ================", flush=True)
    pk_sw = "swordswoman_cartwheel"
    seed_sw = 20260813
    cond_sw = torch.load(cond_dir / f"{pk_sw}.pt", map_location="cpu", weights_only=False)
    ds_c = torch.load(turbo_out / "_swordswoman_base25s_cache/dual_shift_12_4p5_p1.pt", map_location="cpu", weights_only=False)
    aud_sw = ds_c["aud"]

    e71_sw_ctrl = turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"
    u8_sw_ctrl = e63.read_mp4_frames(e71_sw_ctrl, WIDTH, HEIGHT)[:LENGTH]
    peak_sw, burst_sw, bbox_sw = e63.find_peak_burst_and_bbox(u8_sw_ctrl, count=6, step=2, crop_sz=256)

    strip_a: list[tuple[str, list[Image.Image]]] = []
    crop_a: list[tuple[str, list[Image.Image]]] = []
    ref_sw = turbo_out / f"exp33_h3_temporal_derope/videos/{pk_sw}_base_25s_derope.mp4"
    if ref_sw.exists():
        u8_ref = e63.read_mp4_frames(ref_sw, WIDTH, HEIGHT)[:LENGTH]
        mr = e63.score_clip(u8_ref, burst_sw, bbox_sw, dino)
        strip_a.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {mr['burst_lapRMS']:.1f} | CropL {mr['crop_lapRMS']:.1f}", [Image.fromarray(u8_ref[i]) for i in burst_sw]))
        crop_a.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {mr['crop_lapRMS']:.1f} | tCos {mr['tCos']:.3f}", [Image.fromarray(u8_ref[i]).crop(bbox_sw) for i in burst_sw]))

    mc_sw = e63.score_clip(u8_sw_ctrl, burst_sw, bbox_sw, dino)
    strip_a.append((f"Baseline Normal 1-Pass (38.4s)\nBurstL {mc_sw['burst_lapRMS']:.1f} | CropL {mc_sw['crop_lapRMS']:.1f}", [Image.fromarray(u8_sw_ctrl[i]) for i in burst_sw]))
    crop_a.append((f"Baseline Normal 1-Pass (38.4s)\nCropL {mc_sw['crop_lapRMS']:.1f} | tCos {mc_sw['tCos']:.3f}", [Image.fromarray(u8_sw_ctrl[i]).crop(bbox_sw) for i in burst_sw]))
    results["part_a_anime12fps"]["ctrl_normal"] = {**mc_sw, "wall_s": 38.35, "mp4": "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"}

    def rec_a(ak: str, lbl: str, u8: np.ndarray, wall_s: float):
        mp4_p = vid_dir / f"anime12fps__{pk_sw}__{ak}.mp4"
        e63.write_mp4(u8, aud_sw, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst_sw, bbox_sw, dino)
        m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst_sw, bbox_sw)
        m.update({"label": lbl, "mp4": f"exp75_h3_fast_anime12fps_and_generalization/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "peak_frame": int(peak_sw)})
        results["part_a_anime12fps"][ak] = m
        print(f"  [{ak:30s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}", flush=True)
        strip_a.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | Mot {m['motion_L1']:.1f}", [Image.fromarray(u8[i]) for i in burst_sw]))
        crop_a.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox_sw) for i in burst_sw]))

    # A1: Base 25s Euler Dual-Shift + Static 12fps t*0.58 (~70s, 0 MB!)
    mp_12 = e74.attach_uniform_temporal_rope_scale(base_model, t_scale=0.58)
    lat_a1, u8_a1_raw, _, dt_a1 = sample_and_decode(mp_12, cond_sw, seed_sw, 121, sig_dual25, sampler_euler)
    del lat_a1
    u8_a1 = e74.extract_token_center_cels(u8_a1_raw, target_len=LENGTH)
    del u8_a1_raw
    rec_a("sw_anime12fps_euler_fast", "★ 12fps Anime Clock (Base 25s Euler, 0 MB!)", u8_a1, dt_a1)

    # A2: Base 25s Euler Dual-Shift + Static 12fps t*0.58 + 4.0MB Guide v2 @ 0.65x (~71s!)
    mp_12_v2 = onepass_nodes.H3MiniJerkGuide.execute(
        model=mp_12, guide_file=v2_ckpt, strength=0.65, bell_anneal=False, max_rel_norm=0.40,
    ).result[0]
    lat_a2, u8_a2_raw, _, dt_a2 = sample_and_decode(mp_12_v2, cond_sw, seed_sw, 121, sig_dual25, sampler_euler)
    del lat_a2, mp_12_v2, mp_12
    u8_a2 = e74.extract_token_center_cels(u8_a2_raw, target_len=LENGTH)
    del u8_a2_raw
    rec_a("sw_anime12fps_euler_guide_v2", "★ 12fps Anime Clock + 4.0MB Guide v2 (Base 25s Euler!)", u8_a2, dt_a2)

    # A3: 6s Pika R4 (21MB) + Static 12fps t*0.58 (~22s TOTAL FOR 3s 12fps SAKUGA!!)
    if Path(pika_r4_path).exists():
        sd_pika = comfy.utils.load_torch_file(pika_r4_path)
        m_pika_r4, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
        del sd_pika
        ms_pk = m_pika_r4.get_model_object("model_sampling")
        sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
        mp_pika_12 = e74.attach_uniform_temporal_rope_scale(m_pika_r4, t_scale=0.58)
        lat_a3, u8_a3_raw, _, dt_a3 = sample_and_decode(mp_pika_12, cond_sw, seed_sw, 121, sig_pika6, sampler_lcm)
        del lat_a3, mp_pika_12, m_pika_r4
        u8_a3 = e74.extract_token_center_cels(u8_a3_raw, target_len=LENGTH)
        del u8_a3_raw
        rec_a("sw_anime12fps_pika6s_turbo", "★★ 22-SEC 12fps SAKUGA! 6s Pika R4 (21MB) + t*0.58", u8_a3, dt_a3)

    col_a = [f"f{f:02d}" for f in burst_sw]
    e63.save_strip_sheet(strip_a, col_a, out_dir / "exp75_partA_anime12fps_burst.jpg", title="Exp 75A (Swordswoman) · Fast 1-Pass Static 12fps Anime Clock (Euler 70s, +Guide v2, 22s 6s-Pika!)", tw=260, th=150)
    e63.save_strip_sheet(crop_a, col_a, out_dir / "exp75_partA_anime12fps_crop1to1.jpg", title="Exp 75A (Swordswoman) · 1:1 256px Crop (Fast Static 12fps On-Twos Anime Clock!)", tw=256, th=256)

    # ==========================================================================
    #  PART B: ZERO-SHOT GENERALIZATION ON KNIGHT & UNSEEN OOD GYMNAST!
    # ==========================================================================
    for pk, seed in (("knight_sword_arc", 20260814), ("gymnast_backflip", 20260917)):
        print(f"\n================ PART B GENERALIZATION: {pk} (Base 25s, 0 MB!) ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)
        e71_ctrl_p = turbo_out / f"exp71_h3_xray_guided_interventions/videos/base25s__{pk}__ctrl_normal.mp4"
        u8_ctrl = e63.read_mp4_frames(e71_ctrl_p, WIDTH, HEIGHT)[:LENGTH]
        dt_ctrl = float(e71_meta["scenes"][pk]["arms"]["ctrl_normal"]["wall_s"])
        peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)

        sc_out: dict[str, Any] = {}
        strip_b: list[tuple[str, list[Image.Image]]] = []
        crop_b: list[tuple[str, list[Image.Image]]] = []
        ref_p = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
        if ref_p.exists():
            u8_r = e63.read_mp4_frames(ref_p, WIDTH, HEIGHT)[:LENGTH]
            mr = e63.score_clip(u8_r, burst, bbox, dino)
            sc_out["ref_exp33_derope"] = mr
            strip_b.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {mr['burst_lapRMS']:.1f} | CropL {mr['crop_lapRMS']:.1f}", [Image.fromarray(u8_r[i]) for i in burst]))
            crop_b.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {mr['crop_lapRMS']:.1f} | tCos {mr['tCos']:.3f}", [Image.fromarray(u8_r[i]).crop(bbox) for i in burst]))

        mc = e63.score_clip(u8_ctrl, burst, bbox, dino)
        mc["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8_ctrl, burst, bbox)
        mc.update({"label": "Baseline: Normal 1-Pass (Cached)", "mp4": f"exp71_h3_xray_guided_interventions/videos/base25s__{pk}__ctrl_normal.mp4", "wall_s": dt_ctrl, "peak_frame": int(peak_f)})
        sc_out["ctrl_normal"] = mc
        strip_b.append((f"Baseline Normal 1-Pass ({dt_ctrl:.1f}s)\nBurstL {mc['burst_lapRMS']:.1f} | CropL {mc['crop_lapRMS']:.1f}", [Image.fromarray(u8_ctrl[i]) for i in burst]))
        crop_b.append((f"Baseline Normal 1-Pass ({dt_ctrl:.1f}s)\nCropL {mc['crop_lapRMS']:.1f} | tCos {mc['tCos']:.3f}", [Image.fromarray(u8_ctrl[i]).crop(bbox) for i in burst]))

        # Run Dual-Shift Pass-1 once for this scene (used by both 1-Stage Dream & Surg 17f Zero-Smear!)
        lat_ds, u8_ds, aud_ds, dt_ds = sample_and_decode(base_model, cond, seed, LENGTH, sig_dual25, sampler_euler, with_audio=True)
        lat_ds_samples = lat_ds["samples"]
        del lat_ds

        def rec_b(ak: str, lbl: str, u8: np.ndarray, wall_s: float):
            mp4_p = vid_dir / f"base25s__{pk}__{ak}.mp4"
            e63.write_mp4(u8, aud_ds, mp4_p, fps=FPS)
            m = e63.score_clip(u8, burst, bbox, dino)
            m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst, bbox)
            pct = 100.0 * (wall_s - dt_ctrl) / max(1e-5, dt_ctrl)
            m.update({"label": lbl, "mp4": f"exp75_h3_fast_anime12fps_and_generalization/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "overhead_pct": round(pct, 1), "peak_frame": int(peak_f)})
            sc_out[ak] = m
            print(f"  [{pk:16s} | {ak:28s}] {wall_s:5.1f}s ({pct:+5.1f}%) | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} tCos={m['tCos']:.4f} SpinCos={m['spin_min_vel_cos']:+.3f}", flush=True)
            strip_b.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
            crop_b.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

        # B1: Pure 1-Stage Dream (1f-Only 0.96 Re-Roll + Gentle +0.55 Anti-Entropy, NO dilation, 0 MB!)
        mode_box = {"mode": "sharp"}
        mp_ae = e73._make_moving_attention_patch(
            block_lo=20, block_hi=36, mode="sharp",
            anchor_bias=0.55, text_bias=0.55, neighbor4f_pen=-0.45, hot_temp=0.88, diffuse_temp=1.45,
            p_range=(0.08, 0.92), mode_box=mode_box,
        )(base_model)
        lat_b1, dt_b1 = e74.run_1stage_reroll_with_antientropy(
            mp_ae, mode_box, cond, seed, lat_ds_samples, dt_ds, reroll_sigma=0.96, reroll_steps=18, guide_scale=0.55,
        )
        del mp_ae
        mm.soft_empty_cache()
        with torch.no_grad():
            imgs_b1 = vae_dec.decode(vae=vvae, samples=lat_b1)[0]
        u8_b1 = (imgs_b1.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del imgs_b1, lat_b1
        mm.soft_empty_cache()
        rec_b("arm1_1stage_reroll_antientropy", "★★ 1-Stage Dream (0 MB, NO Dil!): 1f-Only 0.96 Re-Roll + Gentle AE", u8_b1, dt_b1)

        # B2: Stage-2 1x-Only Surgical 17f 4x Zero-Smear DyRoPE (0 MB, ~90s!)
        u8_b2, dt_b2_ref, win_b2 = e73.run_surgical_17f_dyrope_burst(
            base_model, cond, vvae, motion_mod, u8_ds, seed,
            inject_sigma=0.96, n_steps=18, zero_smear_interp=True, lowpass_hint_alpha=0.25,
        )
        rec_b("arm2_surg17f_1f_only_zero_smear", f"★★ Stage-2 1x-Only: Surg 17f 4x DyRoPE (f{win_b2[0]}&f{win_b2[1]} Zero-Smear!)", u8_b2, dt_ds + dt_b2_ref)

        col_b = [f"f{f:02d}" for f in burst]
        e63.save_strip_sheet(strip_b, col_b, out_dir / f"exp75_partB_{pk}_burst.jpg", title=f"Exp 75B ({pk}) · Zero-Shot Generalization: 1-Stage Dream vs Surg 17f 1x-Only Zero-Smear!", tw=260, th=150)
        e63.save_strip_sheet(crop_b, col_b, out_dir / f"exp75_partB_{pk}_crop1to1.jpg", title=f"Exp 75B ({pk}) · 1:1 256px Crop (Zero-Shot Generalization, 0 MB Weights!)", tw=256, th=256)
        results["part_b_generalization"][pk] = {"peak_frame": int(peak_f), "burst_frames": burst, "bbox": list(bbox), "arms": sc_out}
        del lat_ds_samples, u8_ds, aud_ds
        gc.collect()
        mm.soft_empty_cache()

    results["exp"] = "exp75_h3_fast_anime12fps_and_generalization"
    results["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
    (out_dir / "exp75_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== EXP 75 COMPLETE in {results['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
