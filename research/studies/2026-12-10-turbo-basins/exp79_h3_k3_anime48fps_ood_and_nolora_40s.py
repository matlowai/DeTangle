#!/usr/bin/env python3
"""Exp 79 — Multi-Scene OOD Anime Generalization (`anime_shonen_dash` + `parkour_rooftop_flip`)
AND Exact 0 MB No-LoRA 40s/74s A/B for Lightweight 2-Step 12fps <-> 48fps K=3 Anime DeRoPE!

Exp 78 proved on `swordswoman_cartwheel`:
  - `74.0s` (DS-Base + 26.3s Pika S2 @ sigma=0.80): CropL 27.11 (+25.5% > 200.7s DeRoPE!),
    #1 tCos 0.8710, #1 Mot 4.68, studio-anime crispness, untouched Step-1 native 24fps audio!
  - `40.5s` End-to-End Full Pika 6s (11.9s P1 + 28.6s S2 @ 0.80): 5x faster than DeRoPE,
    BurstL 19.78, CropL 24.47, full dynamic slash choreography, untouched native audio!
  - Base 25s No-LoRA A/B proved ~95% of quality comes ZERO-TRAINING (0 MB!) from 158f hold=4 +
    K=3 Fine-Band Splice + handoff=0.65 + Damped RYS (alpha=0.20), with MATLOWAI K=3 LoRA adding +0.009 tCos!

Exp 79 tests (~5.5 min TOTAL on GPU 1, zero text-encoder reload — reuses cached Exp 68 conds!):
  Part A (`swordswoman_cartwheel` 0 MB No-LoRA Fast A/B & sigma=0.72):
    - sw_dsbase_pika26s_nolora     : 74s (26s Pika S2 @ 0.80, ZERO clock LoRA!)
    - sw_fullpika40s_nolora        : 40s End-to-End Full Pika @ 0.80 (ZERO clock LoRA!)
    - sw_fullpika40s_sig072_lora   : 40s End-to-End Full Pika @ sigma=0.72 + K=3 LoRA (tests higher tCos!)
  Part B (`anime_shonen_dash`, seed=7501 — Brand-New 2nd High-Speed Anime Scene!):
    - ctrl_pika6s_normal (11s) vs arm_40s_fullpika_k3_48fps (40s, untouched native audio!)
    - ctrl_dsbase_normal (38s) vs arm_74s_dsbase_pika26s_k3 (74s, untouched native audio!)
  Part C (`parkour_rooftop_flip`, seed=7901 — Unseen Photoreal Action Stress Check!):
    - ctrl_pika6s_normal (11s) vs arm_40s_fullpika_k3_48fps (40s)
"""
from __future__ import annotations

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
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402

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


WIDTH = 832
HEIGHT = 480
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


@torch.no_grad()
def run_p1(mp, cond, seed: int, sigmas: torch.Tensor, sampler, vvae, avae, vae_dec) -> tuple[np.ndarray, Any, float]:
    lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
    g = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
    n = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lat_out, _ = n_cs.SamplerCustomAdvanced.execute(noise=n, guider=g, sampler=sampler, sigmas=sigmas, latent_image=lat_init).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mm.soft_empty_cache()
    imgs = vae_dec.decode(vae=vvae, samples=lat_out)[0]
    aud = n_aud.VAEDecodeAudio.execute(samples=lat_out, vae=avae).result[0]
    u8 = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
    del lat_init, lat_out, imgs
    mm.soft_empty_cache()
    return u8, aud, dt


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp79_h3_k3_anime48fps_ood_and_nolora_40s"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 79 (Multi-Scene OOD Anime & 0MB No-LoRA 40s/74s A/B!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_r4_path = str(models_root / "loras/minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")
    k3_lora_path = str(turbo_out / "hf_cache/minimax_h3_variable_clock_k3_hisigma_flow_step1000_lateattn_r16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sd_pika_r4 = comfy.utils.load_torch_file(pika_r4_path)
    m_pika_r4, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika_r4, 1.0, 0.0)
    del sd_pika_r4

    sd_pika_full = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika_full, 1.0, 0.0)
    del sd_pika_full

    sd_k3 = comfy.utils.load_torch_file(k3_lora_path)
    m_pika_r4_k3, _ = comfy.sd.load_lora_for_models(m_pika_r4, None, sd_k3, 1.0, 0.0)
    m_pika_full_k3, _ = comfy.sd.load_lora_for_models(m_pika_full, None, sd_k3, 1.0, 0.0)
    del sd_k3

    dino = DinoScorer(device=torch.device("cuda:0"))
    samp_eu = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    sig_ds = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)
    ms_pf = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pf, "manual", PIKA_SIGMAS, 6)

    sig_pk80_p1 = torch.tensor([0.80, 0.68, 0.571429], dtype=torch.float32)
    sig_pk72_p1 = torch.tensor([0.72, 0.64, 0.571429], dtype=torch.float32)
    sig_pk_p2 = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)

    all_results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # PART A: Swordswoman 0 MB No-LoRA 40s/74s A/B + sigma=0.72 Sweep
    # ------------------------------------------------------------------
    pk = "swordswoman_cartwheel"
    seed = 20260813
    cond_sw = torch.load(turbo_out / f"exp63_h3_1pass_antispaghetti/cond_cache/{pk}.pt", map_location="cpu", weights_only=False)
    ds_c = torch.load(turbo_out / "_swordswoman_base25s_cache/dual_shift_12_4p5_p1.pt", map_location="cpu", weights_only=False)
    u8_ds_sw, aud_ds_sw, dt_ds_sw = ds_c["u8"], ds_c["aud"], float(ds_c["dt"])
    u8_ctrl_sw = e63.read_mp4_frames(turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4", WIDTH, HEIGHT)[:LENGTH]
    peak_sw, burst_sw, bbox_sw = e63.find_peak_burst_and_bbox(u8_ctrl_sw, count=6, step=2, crop_sz=256)

    print(f"\n=== Part A [{pk}] 0 MB No-LoRA 40s/74s A/B + sigma=0.72 ===", flush=True)
    arms_a: dict[str, Any] = {}
    s_rows_a: list[tuple[str, list[Image.Image]]] = []
    c_rows_a: list[tuple[str, list[Image.Image]]] = []

    # Load Exp 78 WITH-LoRA references for direct visual A/B!
    for ref_fn, ref_lbl in (
        ("exp78_h3_k3_anime48fps_fast_recipe_and_ablation/videos/swordswoman_cartwheel__arm2_pika6s_s2_sig080_from_dsbase.mp4", "Exp 78 Ref: 74s DS->Pika26s WITH K=3 LoRA"),
        ("exp78_h3_k3_anime48fps_fast_recipe_and_ablation/videos/swordswoman_cartwheel__arm5_fullpika6s_end2end_sig080.mp4", "Exp 78 Ref: 40s FullPika WITH K=3 LoRA (0.80)"),
    ):
        u8_r = e63.read_mp4_frames(turbo_out / ref_fn, WIDTH, HEIGHT)[:LENGTH]
        mr = e63.score_clip(u8_r, burst_sw, bbox_sw, dino)
        s_rows_a.append((f"{ref_lbl}\nBurstL {mr['burst_lapRMS']:.1f} | CropL {mr['crop_lapRMS']:.1f}", [Image.fromarray(u8_r[i]) for i in burst_sw]))
        c_rows_a.append((f"{ref_lbl}\nCropL {mr['crop_lapRMS']:.1f} | tCos {mr['tCos']:.3f}", [Image.fromarray(u8_r[i]).crop(bbox_sw) for i in burst_sw]))

    def rec_a(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float):
        mp4_p = vid_dir / f"{pk}__{ak}.mp4"
        e63.write_mp4(u8, aud, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst_sw, bbox_sw, dino)
        m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst_sw, bbox_sw)
        m.update({"label": lbl, "mp4": f"exp79_h3_k3_anime48fps_ood_and_nolora_40s/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "peak_frame": int(peak_sw)})
        arms_a[ak] = m
        print(f"  [{pk}:{ak:28s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}", flush=True)
        s_rows_a.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst_sw]))
        c_rows_a.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox_sw) for i in burst_sw]))

    u8_158_ds_sw = e77.decimate_12fps_hold4_to_158f(u8_ds_sw)
    # 1. 74s DS-Base -> 26s Pika R4 S2 @ 0.80 WITHOUT K=3 LoRA (0 MB clock LoRA!)
    mp_a1 = e77.attach_k3_clock_and_damped_rys(m_pika_r4, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a1, d1_1, d1_2 = e77.run_twopass_k3_stage2(mp_a1, m_pika_r4, cond_sw, vvae, motion_mod, u8_158_ds_sw, seed + 200, sig_pk80_p1, sig_pk_p2)
    del mp_a1
    rec_a("sw_dsbase_pika26s_nolora", "A/B 0MB: 74s DS->Pika26s @ 0.80 WITHOUT K=3 LoRA!", u8_a1, aud_ds_sw, dt_ds_sw + d1_1 + d1_2)

    # Full Pika Step 1 (11s) for Arms 2 & 3
    u8_pf_sw, aud_pf_sw, dt_pf_sw = run_p1(m_pika_full, cond_sw, seed, sig_pika6, samp_lcm, vvae, avae, vae_dec)
    u8_158_pf_sw = e77.decimate_12fps_hold4_to_158f(u8_pf_sw)

    # 2. 40s Full Pika @ 0.80 WITHOUT K=3 LoRA (0 MB clock LoRA!)
    mp_a2 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a2, d2_1, d2_2 = e77.run_twopass_k3_stage2(mp_a2, m_pika_full, cond_sw, vvae, motion_mod, u8_158_pf_sw, seed + 200, sig_pk80_p1, sig_pk_p2)
    del mp_a2
    rec_a("sw_fullpika40s_nolora", "A/B 0MB: 40s FullPika @ 0.80 WITHOUT K=3 LoRA!", u8_a2, aud_pf_sw, dt_pf_sw + d2_1 + d2_2)

    # 3. 40s Full Pika @ sigma=0.72 WITH K=3 LoRA (tighter choreography lock + higher tCos?)
    mp_a3 = e77.attach_k3_clock_and_damped_rys(m_pika_full_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a3, d3_1, d3_2 = e77.run_twopass_k3_stage2(mp_a3, m_pika_full, cond_sw, vvae, motion_mod, u8_158_pf_sw, seed + 200, sig_pk72_p1, sig_pk_p2)
    del mp_a3
    rec_a("sw_fullpika40s_sig072_lora", "★★ 40s FullPika @ sigma=0.72 WITH K=3 LoRA (Tighter Lock!)", u8_a3, aud_pf_sw, dt_pf_sw + d3_1 + d3_2)

    col_sw = [f"f{f:02d}" for f in burst_sw]
    e63.save_strip_sheet(s_rows_a, col_sw, out_dir / "exp79_partA_sw_nolora_burst.jpg", title="Exp 79A (SW) · 0 MB No-LoRA 40s/74s A/B & sigma=0.72 Sweep!", tw=260, th=150)
    e63.save_strip_sheet(c_rows_a, col_sw, out_dir / "exp79_partA_sw_nolora_crop1to1.jpg", title="Exp 79A (SW) · 1:1 256px Crop (0 MB No-LoRA 40s/74s A/B & sigma=0.72!)", tw=256, th=256)
    all_results["part_a_sw_ab"] = {"scene": pk, "peak_frame": int(peak_sw), "burst_frames": burst_sw, "bbox": list(bbox_sw), "arms": arms_a}

    # ------------------------------------------------------------------
    # PART B & C: Unseen OOD Generalization (`anime_shonen_dash` + `parkour_rooftop_flip`)!
    # ------------------------------------------------------------------
    ood_scenes = [
        ("anime_shonen_dash", 7501, True),
        ("parkour_rooftop_flip", 7901, False),
    ]
    all_results["ood_scenes"] = {}
    for spk, sseed, run_ds_base in ood_scenes:
        cond_s = torch.load(turbo_out / f"exp68_h3_mini_jerk_guide_v2/cond_cache/{spk}.pt", map_location="cpu", weights_only=False)
        print(f"\n=== OOD Scene [{spk}] (seed={sseed}, ds_base={run_ds_base}) ===", flush=True)
        arms_s: dict[str, Any] = {}
        sr: list[tuple[str, list[Image.Image]]] = []
        cr: list[tuple[str, list[Image.Image]]] = []

        # 1. Full Pika 6s Normal 1-Pass (11s)
        u8_p1, aud_p1, dt_p1 = run_p1(m_pika_full, cond_s, sseed, sig_pika6, samp_lcm, vvae, avae, vae_dec)
        pkf, burst, bbox = e63.find_peak_burst_and_bbox(u8_p1, count=6, step=2, crop_sz=256)

        def rec_s(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float):
            mp4_p = vid_dir / f"{spk}__{ak}.mp4"
            e63.write_mp4(u8, aud, mp4_p, fps=FPS)
            m = e63.score_clip(u8, burst, bbox, dino)
            m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst, bbox)
            m.update({"label": lbl, "mp4": f"exp79_h3_k3_anime48fps_ood_and_nolora_40s/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "peak_frame": int(pkf)})
            arms_s[ak] = m
            print(f"  [{spk}:{ak:28s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}", flush=True)
            sr.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
            cr.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

        rec_s("ctrl_pika6s_normal", "Ctrl: Full Pika 6s Normal (11s, 1-Pass)", u8_p1, aud_p1, dt_p1)

        # 2. 40s End-to-End Full Pika 158f hold=4 K=3 + RYS + MATLOWAI HiSigma LoRA @ sigma=0.80 (Native Audio!)
        u8_158_p1 = e77.decimate_12fps_hold4_to_158f(u8_p1)
        mp_40 = e77.attach_k3_clock_and_damped_rys(m_pika_full_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
        u8_40, d40_1, d40_2 = e77.run_twopass_k3_stage2(mp_40, m_pika_full, cond_s, vvae, motion_mod, u8_158_p1, sseed + 200, sig_pk80_p1, sig_pk_p2)
        del mp_40
        rec_s("arm_40s_fullpika_k3_48fps", "★★ 40s 2-Step 158f hold=4 K=3+RYS+LoRA @ 0.80 (Native Audio!)", u8_40, aud_p1, dt_p1 + d40_1 + d40_2)

        # 3. Optional DS-Base Normal (38s) + 74s DS-Base -> 26s Pika S2 @ 0.80 (for anime_shonen_dash!)
        if run_ds_base:
            u8_db, aud_db, dt_db = run_p1(base_model, cond_s, sseed, sig_ds, samp_eu, vvae, avae, vae_dec)
            rec_s("ctrl_dsbase_normal", "Ctrl: Base 25s Dual-Shift Normal (38s)", u8_db, aud_db, dt_db)
            u8_158_db = e77.decimate_12fps_hold4_to_158f(u8_db)
            mp_74 = e77.attach_k3_clock_and_damped_rys(m_pika_r4_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
            u8_74, d74_1, d74_2 = e77.run_twopass_k3_stage2(mp_74, m_pika_r4, cond_s, vvae, motion_mod, u8_158_db, sseed + 200, sig_pk80_p1, sig_pk_p2)
            del mp_74
            rec_s("arm_74s_dsbase_pika26s_k3", "★★★ 74s DS-Base -> 26s Pika S2 K=3+RYS+LoRA @ 0.80 (Native Audio!)", u8_74, aud_db, dt_db + d74_1 + d74_2)

        col_s = [f"f{f:02d}" for f in burst]
        e63.save_strip_sheet(sr, col_s, out_dir / f"exp79_ood_{spk}_burst.jpg", title=f"Exp 79 OOD ({spk}) · 40s/74s Lightweight 2-Step 158f hold=4 K=3 Anime DeRoPE!", tw=260, th=150)
        e63.save_strip_sheet(cr, col_s, out_dir / f"exp79_ood_{spk}_crop1to1.jpg", title=f"Exp 79 OOD ({spk}) · 1:1 256px Crop (40s/74s K=3 48fps->12fps!)", tw=256, th=256)
        all_results["ood_scenes"][spk] = {"seed": sseed, "peak_frame": int(pkf), "burst_frames": burst, "bbox": list(bbox), "arms": arms_s}

    payload = {
        "exp": "exp79_h3_k3_anime48fps_ood_and_nolora_40s",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        **all_results,
    }
    (out_dir / "exp79_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 79 COMPLETE in {payload['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
