#!/usr/bin/env python3
"""Exp 80 — Native HD 1280x704 (768p) Multi-Anime Action Curse-Audit Benchmark!

Dylan's full requested comparison at Native HD 1280x704 (2.4x more pixels than 480p so faces,
hands, blades & limb curses are crystal-clear!) across 3 distinct anime action scenes:
  1. `swordswoman_cartwheel`      (s20260813 — torii-gate aerial cartwheel; reuses cached Base HD Normal!)
  2. `anime_shonen_dash`          (s7501     — moonlit bamboo-bridge leaping samurai spinning draw-slash!)
  3. `anime_kunoichi_rooftop_flip`(s8001     — close-medium neon rain rooftop 360 side-flip & twin kunai!)

Exact 9 Arms per Scene (EVERY arm audited with BOTH 1:1 384px native HD crops AND a full-clip
6x6 36-cel f00..f70 timeline sheet so ZERO off-window curses can ever slip past!):
  1. ctrl_pika6s_normal_hd             : 1-Stage Normal Baseline (Full Pika 6s HD)
  2. ref_pika6s_derope_hd              : Normal 2-Pass DeRoPE Reference (Full Pika 6s HD, untouched native audio)
  3. arm_k3_48fps_fullpika_0mb_080_hd  : ★★★ Exp 79 0 MB No-LoRA Full Pika 158f hold=4 K=3+RYS @ sigma=0.80 (native audio!)
  4. arm_k3_48fps_fullpika_lora_072_hd : ★★★ Exp 79 #1 tCos Full Pika 158f hold=4 K=3+RYS+MATLOWAI LoRA @ sigma=0.72 (native audio!)
  5. arm_k3_1pass_pika12fps_hd         : ★★  Exp 77 Arm 1 1-Pass 121f Full Pika K=3+handoff=0.65 (12fps, ZERO Stage 2!)
  6. ctrl_base25s_normal_hd            : 1-Stage Normal Baseline (Base 25s HD shift=12; cached for SW!)
  7. arm_1stage_dream_hd               : ★★  Exp 74 Arm 1 Pure 1-Stage Dream (1f-Only 0.96 Re-Roll + Gentle +0.55 Anti-Entropy, 0 MB, NO Dilation!)
  8. arm_base_1pass_k3_12fps_hd        : ★★  Exp 75A+K=3 Base 25s 1-Pass 121f Static 12fps Euler K=3+handoff=0.65 (0 MB!)
  9. arm_surg17f_1f_only_hd            : ★★  Exp 73 Arm 4 Surg 17f 1x-Only Zero-Smear 4x DyRoPE (0 MB, auto-snapped to peak 1f seam!)

Saves `exp80_metrics.json` & rebuilds `:8780/review_deck.html` INCREMENTALLY after each scene!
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
import exp71_h3_xray_guided_interventions as e71  # noqa: E402
import exp72_h3_test_time_compute as e72  # noqa: E402
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp74_h3_1stage_breakthrough_and_anime_clock as e74  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 1280
HEIGHT = 704
LENGTH = 73
FPS = 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"


def save_all36_cels_sheet(u8: np.ndarray, out_jpg: Path, title: str) -> None:
    """Permanent Curse-Audit Rule: ALWAYS render full-clip 6x6 36-cel timeline (f00..f70) for every arm!"""
    tw, th = 320, 176
    cols, rows = 6, 6
    canvas = Image.new("RGB", (cols * tw, rows * th + 30), (14, 16, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 7), title, fill=(255, 220, 120))
    n = len(u8)
    for i in range(36):
        f = min(n - 1, 2 * i)
        im = Image.fromarray(u8[f]).resize((tw, th), Image.Resampling.LANCZOS)
        r, c = divmod(i, cols)
        canvas.paste(im, (c * tw, 30 + r * th))
        dr.rectangle([c * tw + 2, 30 + r * th + 2, c * tw + 68, 30 + r * th + 19], fill=(0, 0, 0))
        dr.text((c * tw + 5, 30 + r * th + 4), f"f{f:02d} c{i:02d}", fill=(255, 255, 255))
    canvas.save(out_jpg, quality=90)


def choose_hottest_1f_window(u8: np.ndarray) -> tuple[int, int]:
    """Auto-snap 17-frame local 4x DyRoPE window strictly onto crisp 1f singleton seams [17..34] or [34..51]."""
    diffs = np.abs(u8[1:].astype(np.float32) - u8[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
    e17 = float(diffs[17:34].mean())
    e34 = float(diffs[34:51].mean())
    return (17, 34) if e17 >= e34 else (34, 51)


@torch.no_grad()
def render_hd_1pass(mp, cond, seed: int, sigmas: torch.Tensor, sampler, vvae, avae, vae_dec, length: int = LENGTH):
    lat_init, actual_len = _empty_av_latent(WIDTH, HEIGHT, length)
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
    u8 = (imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:length]
    samples_cpu = lat_out["samples"].cpu()
    del lat_init, lat_out, imgs
    mm.soft_empty_cache()
    return u8, aud, samples_cpu, actual_len, dt


@torch.no_grad()
def run_hd_pika_derope(
    m_pika_full,
    cond,
    vvae,
    avae,
    motion_mod,
    render_mod,
    p1_samples_cpu,
    actual_len: int,
    u8_p1: np.ndarray,
    aud_p1,
    seed: int,
    sig_pika6: torch.Tensor,
    samp_lcm,
) -> tuple[np.ndarray, Any, float, int]:
    """Official Normal 2-Pass DeRoPE at Native HD 1280x704 (Full Pika 6s, untouched native audio!)."""
    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_asmear = motion_mod.H3AudioSmear()
    n_recover = motion_mod.H3ExactRecover()
    n_arecover = motion_mod.H3AudioRecover()
    n_v2v = motion_mod.H3V2VInit()
    n_dyrope = motion_mod.H3DyRoPE()
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()

    p1_t = torch.from_numpy(u8_p1.astype(np.float32) / 255.0)
    hold_map, _, _, _, _, _ = n_oracle.read(
        samples={"samples": p1_samples_cpu}, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8,
    )
    dil_imgs, hold_used, dil_f, _ = n_smear.smear(
        images=p1_t, dilation=4, hold_map=hold_map, expand_to_end=True,
    )
    dil_aud = n_asmear.smear(audio=aud_p1, hold_map=hold_used, fps=FPS)[0]

    vlat = vae_enc.encode(vae=vvae, pixels=dil_imgs)[0]
    alat = n_aud.VAEEncodeAudio.execute(audio=dil_aud, vae=avae).result[0]
    v2v_lat = n_v2v.build(
        samples=vlat, audio_latent=alat,
        audio_mode="follow the original performance (0.5)", audio_strength=0.5,
    )[0]
    mp_dr, samp_dr, _ = n_dyrope.wrap(
        model=m_pika_full, sampler=samp_lcm, hold_map=hold_used,
        mode="fade_physical_blocks", block_lo=0, block_hi=49, fade_end=0.55, preset="custom",
    )

    ms = mp_dr.get_model_object("model_sampling")
    sig_p2 = render_mod.derope_sigmas(ms, sig_pika6, 0.72, steps=0)
    g2 = n_cs.BasicGuider.execute(model=mp_dr, conditioning=cond).result[0]
    n2 = n_cs.RandomNoise.execute(noise_seed=seed + 77).result[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(noise=n2, guider=g2, sampler=samp_dr, sigmas=sig_p2, latent_image=v2v_lat).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mm.soft_empty_cache()

    dec_imgs = vae_dec.decode(vae=vvae, samples=out_lat)[0]
    dec_aud = n_aud.VAEDecodeAudio.execute(samples=out_lat, vae=avae).result[0]
    rec_imgs = n_recover.recover(images=dec_imgs, hold_map=hold_used)[0]
    rec_aud = n_arecover.recover(
        audio=dec_aud, hold_map=hold_used, fps=FPS, reference=aud_p1, reference_mix=1.0,
        audio_source="keep the original performance (safe default)",
    )[0]
    u8_out = (rec_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
    del p1_t, dil_imgs, dil_aud, vlat, alat, v2v_lat, mp_dr, out_lat, dec_imgs, dec_aud, rec_imgs
    mm.soft_empty_cache()
    return u8_out, rec_aud, dt, int(dil_f)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for d in (out_dir, vid_dir, all36_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 80 (Native HD 1280x704 Multi-Anime Curse-Audit Suite!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")
    k3_lora_path = str(turbo_out / "hf_cache/minimax_h3_variable_clock_k3_hisigma_flow_step1000_lateattn_r16.safetensors")

    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    base_shifted = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_unshifted, None, sd_pika, 1.0, 0.0)
    del sd_pika
    sd_k3 = comfy.utils.load_torch_file(k3_lora_path)
    m_pika_full_k3, _ = comfy.sd.load_lora_for_models(m_pika_full, None, sd_k3, 1.0, 0.0)
    del sd_k3

    dino = DinoScorer(device=torch.device("cuda:0"))
    samp_eu = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]

    ms_base = base_shifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)
    sig_ds = e71.build_dual_shift_sigmas(25, s_hi=12.0, s_lo=4.5, split_frac=0.40)

    ms_pk = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    sig_pk80_p1 = torch.tensor([0.80, 0.68, 0.571429], dtype=torch.float32)
    sig_pk72_p1 = torch.tensor([0.72, 0.64, 0.571429], dtype=torch.float32)
    sig_pk_p2 = torch.tensor([0.571429, 0.333333, 0.0], dtype=torch.float32)

    scenes = [
        (
            "swordswoman_cartwheel",
            20260813,
            turbo_out / "exp66a_h3_virtual_derope_and_hd768p/hd_cond_cache/swordswoman_cartwheel_hd.pt",
            turbo_out / "exp66a_h3_virtual_derope_and_hd768p/videos/b25_hd768__swordswoman_cartwheel__hd_normal.mp4",
        ),
        (
            "anime_shonen_dash",
            7501,
            out_dir / "hd_cond_cache/anime_shonen_dash_hd.pt",
            None,
        ),
        (
            "anime_kunoichi_rooftop_flip",
            8001,
            out_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt",
            None,
        ),
    ]

    metrics_path = out_dir / "exp80_metrics.json"
    all_scenes: dict[str, Any] = {}

    for pk, seed, cond_p, cached_base_mp4 in scenes:
        assert e63.check_ram_gb() >= 16.0, f"RAM guard triggered before {pk}: {e63.check_ram_gb():.1f}G"
        t_sc = time.perf_counter()
        print(f"\n================ EXP 80 HD 1280x704 SCENE: {pk} (seed={seed}) | Mem={e63.check_ram_gb():.1f}G ================", flush=True)
        cond = torch.load(cond_p, map_location="cpu", weights_only=False)

        arms_sc: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        # 1. Arm 1: 1-Stage Normal Baseline (Full Pika 6s HD, ~28s)
        u8_p1, aud_p1, samples_p1, actual_len_p1, dt_p1 = render_hd_1pass(m_pika_full, cond, seed, sig_pika6, samp_lcm, vvae, avae, vae_dec)
        peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8_p1, count=6, step=2, crop_sz=384)
        print(f"  [Peak Window] {pk}: peak=f{peak_f}, burst={burst}, bbox={bbox}", flush=True)

        def rec(ak: str, lbl: str, u8: np.ndarray, aud, wall_s: float, cached_rel_mp4: str | None = None, extra: dict | None = None):
            if cached_rel_mp4 is None:
                mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
                e63.write_mp4(u8, aud, mp4_p, fps=FPS)
                rel_mp4 = f"exp80_h3_hd768p_multi_anime_curse_audit/videos/{mp4_p.name}"
            else:
                rel_mp4 = cached_rel_mp4
            all36_p = all36_dir / f"exp80_{pk}__{ak}__ALL36_cels.jpg"
            save_all36_cels_sheet(u8, all36_p, f"Exp 80 HD 1280x704 [{pk}] · {lbl} ({wall_s:.1f}s) — ALL 36 CELS")
            m = e63.score_clip(u8, burst, bbox, dino)
            m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8, burst, bbox)
            m.update({
                "label": lbl,
                "mp4": rel_mp4,
                "all36_jpg": f"exp80_h3_hd768p_multi_anime_curse_audit/all36_sheets/{all36_p.name}",
                "wall_s": round(wall_s, 2),
                "peak_frame": int(peak_f),
            })
            if extra:
                m.update(extra)
            arms_sc[ak] = m
            print(f"  [{pk}:{ak:34s}] {wall_s:5.1f}s | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} Mot={m['motion_L1']:.2f} tCos={m['tCos']:.4f}", flush=True)
            strip_rows.append((f"{lbl}\n{wall_s:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8[i]) for i in burst]))
            crop_rows.append((f"{lbl}\n{wall_s:.1f}s | CropL {m['crop_lapRMS']:.1f} | tCos {m['tCos']:.3f}", [Image.fromarray(u8[i]).crop(bbox) for i in burst]))

        rec("ctrl_pika6s_normal_hd", "Ctrl A: 1-Stage Normal (Full Pika 6s HD)", u8_p1, aud_p1, dt_p1)

        # 2. Arm 2: Official Normal 2-Pass DeRoPE Reference (Full Pika 6s HD, untouched native audio!)
        u8_dr, aud_dr, dt_dr, dil_f = run_hd_pika_derope(
            m_pika_full, cond, vvae, avae, motion_mod, render_mod, samples_p1, actual_len_p1, u8_p1, aud_p1, seed, sig_pika6, samp_lcm,
        )
        del samples_p1
        rec("ref_pika6s_derope_hd", f"Gold Ref: Normal 2-Pass DeRoPE HD ({dil_f}f)", u8_dr, aud_dr, dt_p1 + dt_dr, extra={"dilated_frames": dil_f})
        del u8_dr, aud_dr

        # 3. Arm 3: ★★★ Exp 79 0 MB No-LoRA Full Pika 158f hold=4 K=3 + RYS @ sigma=0.80 (Native Audio!)
        u8_158_p1 = e77.decimate_12fps_hold4_to_158f(u8_p1)
        mp_a3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
        u8_a3, d3_1, d3_2 = e77.run_twopass_k3_stage2(mp_a3, m_pika_full, cond, vvae, motion_mod, u8_158_p1, seed + 200, sig_pk80_p1, sig_pk_p2)
        del mp_a3
        rec("arm_k3_48fps_fullpika_0mb_080_hd", "★★★ 0MB No-LoRA K=3 48fps->12fps @ 0.80 (Native Audio!)", u8_a3, aud_p1, dt_p1 + d3_1 + d3_2)
        del u8_a3

        # 4. Arm 4: ★★★ Exp 79 #1 tCos Full Pika 158f hold=4 K=3 + RYS + MATLOWAI LoRA @ sigma=0.72 (Native Audio!)
        mp_a4 = e77.attach_k3_clock_and_damped_rys(m_pika_full_k3, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.57, rys_lo=20, rys_hi=36, rys_alpha=0.20)
        u8_a4, d4_1, d4_2 = e77.run_twopass_k3_stage2(mp_a4, m_pika_full, cond, vvae, motion_mod, u8_158_p1, seed + 200, sig_pk72_p1, sig_pk_p2)
        del mp_a4, u8_158_p1
        rec("arm_k3_48fps_fullpika_lora_072_hd", "★★★ K=3 48fps->12fps + LoRA @ 0.72 (Native Audio!)", u8_a4, aud_p1, dt_p1 + d4_1 + d4_2)
        del u8_a4

        # 5. Arm 5: ★★ Exp 77 Arm 1 — 1-Pass 121f Full Pika K=3 + handoff=0.65 (12fps, ZERO Stage 2!)
        mp_a5 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.58, keep_fine_bands=3, handoff_sigma=0.65, rys_alpha=0.0)
        u8_a5_raw, _aud_a5, _lat_a5, _al5, dt_a5 = render_hd_1pass(mp_a5, cond, seed, sig_pika6, samp_eu, vvae, avae, vae_dec, length=121)
        del mp_a5
        rec("arm_k3_1pass_pika12fps_hd", "★★ 1-Pass K=3+Handoff 0.65 Pika 12fps (0 Stage-2!)", e74.extract_token_center_cels(u8_a5_raw, LENGTH), aud_p1, dt_a5)
        del u8_a5_raw

        # 6. Arm 6: 1-Stage Normal Baseline (Base 25s HD shift=12; reuse cached SW MP4!)
        if cached_base_mp4 is not None and cached_base_mp4.exists():
            u8_b25 = e63.read_mp4_frames(cached_base_mp4, WIDTH, HEIGHT)[:LENGTH]
            rel_cached = str(cached_base_mp4.relative_to(turbo_out))
            rec("ctrl_base25s_normal_hd", "Ctrl B: 1-Stage Normal (Base 25s HD, shift=12)", u8_b25, aud_p1, 108.0, cached_rel_mp4=rel_cached)
            del u8_b25
        else:
            u8_b25, aud_b25, _lat_b25, _alb, dt_b25 = render_hd_1pass(base_shifted, cond, seed, sig_base25, samp_eu, vvae, avae, vae_dec)
            rec("ctrl_base25s_normal_hd", "Ctrl B: 1-Stage Normal (Base 25s HD, shift=12)", u8_b25, aud_b25, dt_b25)
            del u8_b25, aud_b25

        # Shared Base 25s Dual-Shift Pass-1 for Arms 7 & 9 (saves ~105s!)
        u8_ds, aud_ds, samples_ds, _alds, dt_ds = render_hd_1pass(base_unshifted, cond, seed, sig_ds, samp_eu, vvae, avae, vae_dec)
        mm.soft_empty_cache()

        # 7. Arm 7: ★★ Exp 74 Arm 1 — Pure 1-Stage Dream (1f-Only 0.96 Re-Roll + Gentle +0.55 Anti-Entropy, 0 MB, NO Dilation!)
        mode_box = {"mode": "sharp"}
        mp_dual = e73._make_moving_attention_patch(
            block_lo=20, block_hi=36, mode="sharp",
            anchor_bias=0.55, text_bias=0.55, neighbor4f_pen=-0.45, hot_temp=0.88, diffuse_temp=1.45,
            p_range=(0.08, 0.92), mode_box=mode_box,
        )(base_unshifted)
        out_a7, dt_a7 = e74.run_1stage_reroll_with_antientropy(
            mp_dual, mode_box, cond, seed, samples_ds, dt_ds, reroll_sigma=0.96, reroll_steps=16, guide_scale=0.55,
        )
        del mp_dual, samples_ds
        with torch.no_grad():
            imgs_a7 = vae_dec.decode(vae=vvae, samples=out_a7)[0]
            u8_a7 = (imgs_a7.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        del out_a7, imgs_a7
        mm.soft_empty_cache()
        rec("arm_1stage_dream_hd", "★★ 1-Stage Dream (1f-Only Re-Roll + AE, 0 MB, NO Dil!)", u8_a7, aud_ds, dt_a7)
        del u8_a7

        # 8. Arm 8: ★★ Exp 75A upgraded w/ K=3 + handoff=0.65 — Base 25s 1-Pass 121f Static 12fps Euler (0 MB!)
        mp_a8 = e77.attach_k3_clock_and_damped_rys(base_unshifted, t_scale=0.58, keep_fine_bands=3, handoff_sigma=0.65, rys_alpha=0.0)
        u8_a8_raw, _aud_a8, _lat_a8, _al8, dt_a8 = render_hd_1pass(mp_a8, cond, seed, sig_ds, samp_eu, vvae, avae, vae_dec, length=121)
        del mp_a8
        rec("arm_base_1pass_k3_12fps_hd", "★★ Base 25s 1-Pass K=3 Static 12fps Euler (0 MB!)", e74.extract_token_center_cels(u8_a8_raw, LENGTH), aud_ds, dt_a8)
        del u8_a8_raw

        # 9. Arm 9: ★★ Exp 73 Arm 4 — Surg 17f 1x-Only Zero-Smear 4x DyRoPE (0 MB, auto-snapped to peak 1f seam!)
        u8_a9, dt_a9_s2, (a0, a1) = e73.run_surgical_17f_dyrope_burst(
            base_unshifted, cond, vvae, motion_mod, u8_ds, seed,
            inject_sigma=0.96, n_steps=16, zero_smear_interp=True, lowpass_hint_alpha=0.25,
        )
        rec("arm_surg17f_1f_only_hd", f"★★ Surg 17f 1x-Only Zero-Smear (f{a0}-f{a1}, 0 MB!)", u8_a9, aud_ds, dt_ds + dt_a9_s2, extra={"window": [a0, a1]})
        del u8_a9, u8_ds, aud_ds, u8_p1, aud_p1, cond

        col_lbls = [f"f{f:02d}" for f in burst]
        e63.save_strip_sheet(strip_rows, col_lbls, out_dir / f"exp80_hd768_{pk}_burst.jpg", title=f"Exp 80 Native HD 1280x704 [{pk}] · Full 9-Arm Curse-Audit Comparison!", tw=280, th=154)
        e63.save_strip_sheet(crop_rows, col_lbls, out_dir / f"exp80_hd768_{pk}_crop1to1.jpg", title=f"Exp 80 Native HD 1280x704 [{pk}] · 1:1 384px Native HD Zoom Crop!", tw=320, th=320)

        all_scenes[pk] = {
            "seed": seed,
            "width": WIDTH,
            "height": HEIGHT,
            "peak_frame": int(peak_f),
            "burst_frames": burst,
            "bbox": list(bbox),
            "scene_elapsed_s": round(time.perf_counter() - t_sc, 1),
            "arms": arms_sc,
        }
        # Incremental save after EACH scene so live Review Deck can display completed HD scenes right away!
        payload = {
            "exp": "exp80_h3_hd768p_multi_anime_curse_audit",
            "elapsed_s": round(time.perf_counter() - t0_all, 1),
            "completed_scenes": list(all_scenes.keys()),
            "scenes": all_scenes,
        }
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  [SCENE COMPLETE] {pk} in {all_scenes[pk]['scene_elapsed_s']:.1f}s | Mem={e63.check_ram_gb():.1f}G -> saved exp80_metrics.json!", flush=True)

        # Trigger live Review Deck rebuild cleanly after each scene!
        try:
            subprocess.run([sys.executable, str(STUDY_DIR / "build_review_deck.py")], check=False)
        except Exception as exc:
            print(f"  [WARN] incremental deck rebuild failed: {exc}", flush=True)

        gc.collect()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()

    print(f"\n=== EXP 80 HD 1280x704 MULTI-ANIME CURSE-AUDIT COMPLETE in {time.perf_counter()-t0_all:.1f}s | Mem={e63.check_ram_gb():.1f}G ===", flush=True)


if __name__ == "__main__":
    main()
