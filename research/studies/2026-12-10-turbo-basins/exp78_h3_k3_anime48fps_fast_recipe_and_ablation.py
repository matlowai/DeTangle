#!/usr/bin/env python3
"""Exp 78 — Fast Recipe & Exact Ablations for Lightweight 2-Step 12fps <-> 48fps Anime DeRoPE
(MATLOWAI K=3 Fine-Band Splice + handoff_sigma=0.65 + Damped RYS alpha=0.20)!

Exp 77 visual breakthroughs on `swordswoman_cartwheel`:
  - Arm 1 (20.1s 1-Pass Pika 12fps w/ K=3 + handoff=0.65): 100% CURED Exp 76's f41 white flash,
    full inverted handstand cartwheel in 20.1s!
  - Arm 4 (132.2s Base 25s 158f hold=4 K=3 + RYS + MATLOWAI k3_hisigma_lateattn): BEATS 200.7s
    Gold 2-Pass DeRoPE at 1:1 pixels (CropL 29.26 vs 21.61 = +35% sharper!), studio-anime solid
    limbs/katana/bows, zero ghosting, untouched Step-1 native 24fps audio!
  - Diagnosis on Exp 77 Arms 2-3 (46-49s Pika 6s Stage 2): entering at sigma=0.923 (92% noise!)
    on Rank-4 Pika overwrote motion into a stiff symmetric standing pose.

Exp 78 answers 5 razor-sharp craft questions (~4.5 min TOTAL on GPU 1, ZERO baseline regens!):
  1. arm1_base25s_hold4_k3_rys_NOLORA   : Exact A/B of Exp 77 Arm 4 WITHOUT `k3_hisigma_lateattn`!
                                          Quantifies exact pixel lift of Dylan's K=3 HiSigma LoRA!
  2. arm2_pika6s_s2_sig080_from_dsbase  : 24s Stage-2 Pika R4 K=3+RYS+LoRA entering at sigma=0.80
                                          (NOT 0.923!) on u8_ds_base -> fixes stiff pose freeze?
  3. arm3_end2end_45s_k3pika_to_sig080  : 45s END-TO-END Anime DeRoPE! Exp 77 Arm 1 (20s K=3 12fps
                                          full cartwheel!) -> 158f hold=4 -> 25s Pika Stage 2 @ 0.80!
  4. arm4_base_fast8step_s2_k3_lora     : Fast 8-step pure-Base Stage 2 (~48s S2, 0 Pika blur!)
                                          4 Pass-1 (0.86->0.65 K=3+RYS+LoRA) + 4 Pass-2 stock (0.65->0.0)!
  5. arm5_fullpika6s_end2end_sig080     : Full 1.96GB Pika 6s Step 1 (11s) -> 158f hold=4 ->
                                          25s Full Pika Stage 2 @ 0.80 (tests Full Pika vs R4 Step 1!)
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


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp78_h3_k3_anime48fps_fast_recipe_and_ablation"
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 78 (K=3 158f hold=4 Anime Fast Recipes & LoRA Ablation!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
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

    sd_k3 = comfy.utils.load_torch_file(k3_lora_path)
    m_pika_r4_k3, _ = comfy.sd.load_lora_for_models(m_pika_r4, None, sd_k3, 1.0, 0.0)
    m_base_k3, _ = comfy.sd.load_lora_for_models(base_model, None, sd_k3, 1.0, 0.0)
    del sd_k3

    pk = "swordswoman_cartwheel"
    seed = 20260813
    cond = torch.load(turbo_out / f"exp63_h3_1pass_antispaghetti/cond_cache/{pk}.pt", map_location="cpu", weights_only=False)
    ds_c = torch.load(turbo_out / "_swordswoman_base25s_cache/dual_shift_12_4p5_p1.pt", map_location="cpu", weights_only=False)
    u8_ds_base, aud_base, dt_ds_base = ds_c["u8"], ds_c["aud"], float(ds_c["dt"])

    u8_ctrl = e63.read_mp4_frames(turbo_out / "exp71_h3_xray_guided_interventions/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4", WIDTH, HEIGHT)[:LENGTH]
    u8_e77_a1 = e63.read_mp4_frames(turbo_out / "exp77_h3_k3_anime48fps_2step_benchmark/videos/swordswoman_cartwheel__arm1_k3_pika6s_1pass_12fps.mp4", WIDTH, HEIGHT)[:LENGTH]
    u8_e77_a4 = e63.read_mp4_frames(turbo_out / "exp77_h3_k3_anime48fps_2step_benchmark/videos/swordswoman_cartwheel__arm4_2step_anime48fps_base25s_k3_lora.mp4", WIDTH, HEIGHT)[:LENGTH]

    peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_ctrl, count=6, step=2, crop_sz=256)
    dino = DinoScorer(device=torch.device("cuda:0"))
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]

    u8_158_base = e77.decimate_12fps_hold4_to_158f(u8_ds_base)
    u8_158_a1 = e77.decimate_12fps_hold4_to_158f(u8_e77_a1)

    arms_out: dict[str, Any] = {}
    strip_rows: list[tuple[str, list[Image.Image]]] = []
    crop_rows: list[tuple[str, list[Image.Image]]] = []

    ref_p = turbo_out / f"exp33_h3_temporal_derope/videos/{pk}_base_25s_derope.mp4"
    if ref_p.exists():
        u8_ref = e63.read_mp4_frames(ref_p, WIDTH, HEIGHT)[:LENGTH]
        mr = e63.score_clip(u8_ref, burst, bbox, dino)
        strip_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nBurstL {mr['burst_lapRMS']:.1f} | CropL {mr['crop_lapRMS']:.1f}", [Image.fromarray(u8_ref[i]) for i in burst]))
        crop_rows.append((f"Gold Ref: 2-Pass DeRoPE (200.7s)\nCropL {mr['crop_lapRMS']:.1f} | tCos {mr['tCos']:.3f}", [Image.fromarray(u8_ref[i]).crop(bbox) for i in burst]))

    m_a4 = e63.score_clip(u8_e77_a4, burst, bbox, dino)
    strip_rows.append((f"Exp 77 Arm 4 WITH K=3 LoRA (132.2s)\nBurstL {m_a4['burst_lapRMS']:.1f} | CropL {m_a4['crop_lapRMS']:.1f}", [Image.fromarray(u8_e77_a4[i]) for i in burst]))
    crop_rows.append((f"Exp 77 Arm 4 WITH K=3 LoRA (132.2s)\nCropL {m_a4['crop_lapRMS']:.1f} | tCos {m_a4['tCos']:.3f}", [Image.fromarray(u8_e77_a4[i]).crop(bbox) for i in burst]))
    arms_out["ref_exp77_arm4_with_k3_lora"] = {**m_a4, "wall_s": 132.2, "mp4": "exp77_h3_k3_anime48fps_2step_benchmark/videos/swordswoman_cartwheel__arm4_2step_anime48fps_base25s_k3_lora.mp4"}

    def rec(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float):
        mp4_p = vid_dir / f"{pk}__{ak}.mp4"
        e63.write_mp4(u8, aud, mp4_p, fps=FPS)
        m = e63.score_clip(u8, burst, bbox, dino)
        m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst, bbox)
        m.update({"label": lbl, "mp4": f"exp78_h3_k3_anime48fps_fast_recipe_and_ablation/videos/{mp4_p.name}", "wall_s": round(wall_s, 2), "peak_frame": int(peak_f)})
        arms_out[ak] = m
        print(f"  [{ak:38s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f} SpinCos={m['spin_min_vel_cos']:+.3f}", flush=True)
        strip_rows.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
        crop_rows.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

    # 1. Arm 1: Exact A/B of Exp 77 Arm 4 WITHOUT `k3_hisigma_flow_step1000_lateattn_r16`!
    sig_full_ds = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)
    s_np = sig_full_ds.numpy()
    i_start = int(np.argmin(np.abs(s_np - 0.88)))
    i_mid = int(np.argmin(np.abs(s_np - 0.65)))
    sig_b_p1 = sig_full_ds[i_start : i_mid + 1]
    sig_b_p2 = sig_full_ds[i_mid:]
    mp_a1_p1 = e77.attach_k3_clock_and_damped_rys(base_model, t_scale=0.50, keep_fine_bands=3, handoff_sigma=float(sig_b_p1[-1].item()) - 1e-4, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a1, d1_1, d1_2 = e77.run_twopass_k3_stage2(mp_a1_p1, base_model, cond, vvae, motion_mod, u8_158_base, seed + 200, sig_b_p1, sig_b_p2)
    del mp_a1_p1
    rec("arm1_base25s_hold4_k3_rys_nolora", "A/B: Base 25s 158f K=3+RYS WITHOUT K=3 LoRA (0 MB!)", u8_a1, aud_base, dt_ds_base + d1_1 + d1_2)

    # 2. Arm 2: Fast 24s Pika R4 Stage 2 entering at sigma=0.80 (NOT 0.923!) on u8_ds_base!
    # Preserves cartwheel motion while running 2 Pass-1 K=3+RYS+LoRA + 2 Pass-2 pure stock!
    sig_pk80_p1 = torch.tensor([0.80, 0.68, 0.571429], dtype=torch.float32)
    sig_pk80_p2 = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)
    mp_a2_p1 = e77.attach_k3_clock_and_damped_rys(m_pika_r4_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a2, d2_1, d2_2 = e77.run_twopass_k3_stage2(mp_a2_p1, m_pika_r4, cond, vvae, motion_mod, u8_158_base, seed + 200, sig_pk80_p1, sig_pk80_p2)
    del mp_a2_p1
    rec("arm2_pika6s_s2_sig080_from_dsbase", "★★ Fast 24s Pika S2 @ sigma=0.80 (from DS-Base, K=3+RYS+LoRA!)", u8_a2, aud_base, dt_ds_base + d2_1 + d2_2)

    # 3. Arm 3: 45s END-TO-END! Exp 77 Arm 1 (20.1s 1-Pass K=3 Pika Full Cartwheel!) -> 25s Pika S2 @ sigma=0.80!
    mp_a3_p1 = e77.attach_k3_clock_and_damped_rys(m_pika_r4_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a3, d3_1, d3_2 = e77.run_twopass_k3_stage2(mp_a3_p1, m_pika_r4, cond, vvae, motion_mod, u8_158_a1, seed + 200, sig_pk80_p1, sig_pk80_p2)
    del mp_a3_p1
    rec("arm3_end2end_45s_k3pika_to_sig080", "★★ 45s END-TO-END! 20s K=3 Cartwheel -> 25s Pika S2 @ 0.80!", u8_a3, aud_base, 20.1 + d3_1 + d3_2)

    # 4. Arm 4: Fast 8-step pure-Base Stage 2 (~48s S2, 0 Pika blur!) on u8_ds_base!
    sig_fast8_p1 = torch.tensor([0.86, 0.81, 0.76, 0.705, 0.65], dtype=torch.float32)
    sig_fast8_p2 = torch.tensor([0.65, 0.50, 0.34, 0.17, 0.0], dtype=torch.float32)
    mp_a4_p1 = e77.attach_k3_clock_and_damped_rys(m_base_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.649, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a4, d4_1, d4_2 = e77.run_twopass_k3_stage2(mp_a4_p1, base_model, cond, vvae, motion_mod, u8_158_base, seed + 200, sig_fast8_p1, sig_fast8_p2)
    del mp_a4_p1
    rec("arm4_base_fast8step_s2_k3_lora", "★★ Fast 8-Step Pure-Base S2 (158f K=3+RYS+LoRA, ~95s Total!)", u8_a4, aud_base, dt_ds_base + d4_1 + d4_2)

    # 5. Arm 5: Full 1.96GB Pika 6s End-to-End (~38s!) Step 1 (11s) -> 158f hold=4 -> 25s Full Pika S2 @ 0.80!
    sd_pika_full = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika_full, 1.0, 0.0)
    del sd_pika_full
    sd_k3_2 = comfy.utils.load_torch_file(k3_lora_path)
    m_pika_full_k3, _ = comfy.sd.load_lora_for_models(m_pika_full, None, sd_k3_2, 1.0, 0.0)
    del sd_k3_2

    ms_pf = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pf, "manual", PIKA_SIGMAS, 6)
    with torch.no_grad():
        lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        g0 = n_cs.BasicGuider.execute(model=m_pika_full, conditioning=cond).result[0]
        n0 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lat_p1, _ = n_cs.SamplerCustomAdvanced.execute(noise=n0, guider=g0, sampler=samp_lcm, sigmas=sig_pika6, latent_image=lat_init).result
        torch.cuda.synchronize()
        dt_pf1 = time.perf_counter() - t0
        imgs_pf1 = vae_dec.decode(vae=vvae, samples=lat_p1)[0]
        aud_pf1 = n_aud.VAEDecodeAudio.execute(samples=lat_p1, vae=avae).result[0]
        u8_pf1 = (imgs_pf1.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del lat_init, lat_p1, imgs_pf1
        mm.soft_empty_cache()

    u8_158_pf1 = e77.decimate_12fps_hold4_to_158f(u8_pf1)
    mp_a5_p1 = e77.attach_k3_clock_and_damped_rys(m_pika_full_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
    u8_a5, d5_1, d5_2 = e77.run_twopass_k3_stage2(mp_a5_p1, m_pika_full, cond, vvae, motion_mod, u8_158_pf1, seed + 200, sig_pk80_p1, sig_pk80_p2)
    del mp_a5_p1, m_pika_full, m_pika_full_k3
    rec("arm5_fullpika6s_end2end_sig080", "★★ 38s END-TO-END Full Pika 6s (P1 -> 158f hold=4 K=3+RYS+LoRA @ 0.80!)", u8_a5, aud_pf1, dt_pf1 + d5_1 + d5_2)

    col_lbls = [f"f{f:02d}" for f in burst]
    e63.save_strip_sheet(strip_rows, col_lbls, out_dir / "exp78_k3_anime48fps_fast_burst.jpg", title="Exp 78 (SW) · K=3 158f hold=4 Anime DeRoPE: Fast 38-95s Recipes & Exact K=3 LoRA Ablation!", tw=260, th=150)
    e63.save_strip_sheet(crop_rows, col_lbls, out_dir / "exp78_k3_anime48fps_fast_crop1to1.jpg", title="Exp 78 (SW) · 1:1 256px Crop (K=3 LoRA Ablation & 38s-95s Fast Anime 48fps->12fps!)", tw=256, th=256)

    payload = {
        "exp": "exp78_h3_k3_anime48fps_fast_recipe_and_ablation",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "scene": pk,
        "peak_frame": int(peak_f),
        "burst_frames": burst,
        "bbox": list(bbox),
        "arms": arms_out,
    }
    (out_dir / "exp78_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n=== EXP 78 COMPLETE in {payload['elapsed_s']:.1f}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)


if __name__ == "__main__":
    main()
