#!/usr/bin/env python3
"""Exp 83 — 3-Scene Native HD 1280x704 Validation: 73s 2-Step LCM K=3 + ~15ms Float32 H3AntiBrickVAEDecode!

Completes the anti-brick engineering loop after Exp 82 & Exp 82B's smoking-gun discovery:
  - Exp 82B proved MiniMax-H3's 16x16 brick grid is 100% `ViT3DDecoder`'s disjoint `unpatchify(patch_size=16)`
    (pure VAE on a 100% grid-free synthetic gradient jumps `s16: 1.005 -> 1.521`, `8.3x` period-16 FFT spike
    identically in fp16 & fp32, tiling=True & tiling=False; re-encoding on the same 0-mod-16 lattice explodes
    `s16 -> 3.968`!).
  - Exp 82 Arm 2 discovered that running Stage-2 K=3 NO-RYS with `LCM` on Pika's exact 2 native sigma knots
    `[0.571429 -> 0.333333 -> 0.0]` runs Stage 2 in ONLY 31s (~73s total HD = 2.4x faster than 175s Gold DeRoPE!)
    while hitting CropL 15.29 & 91.8% DINO identity keep across ALL 36 spotless cels!

Exp 83 validates across ALL 3 Native HD 1280x704 anime scenes (`anime_kunoichi_rooftop_flip`,
`anime_shonen_dash`, `swordswoman_cartwheel`, strictly RAM-safe <7GB RSS):
  - Applies production `vit16_seam_lift_torch()` (`H3AntiBrickVAEDecode`, float32 on GPU, ~15ms!)
    DIRECTLY on raw VAEDecode float32 tensors BEFORE Stage-2 VAEEncode AND BEFORE final CRF-12 MP4!
  - Measures BOTH raw uncompressed `s16 / off8 / max16` AND post-MP4 `s16 / off8 / max16` + `CropL / BurstL / tCos / DINO_Keep`!
  - Also completes Exp 82 Arm 7 (White-Box Drop Pika B40-49) and compares `Euler @ 0.65 + AntiBrick` on Kunoichi HD!
  - Saves LOSSLESS PNG 3x zoom (directly from raw uncompressed frames!) + ALL 36-cel sheets + 1:1 384px sheets!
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
COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from metrics import DinoScorer  # noqa: E402
from comfyui_h3_onepass_antispaghetti import vit16_seam_lift_torch  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402
import exp80_h3_hd768p_multi_anime_curse_audit as e80  # noqa: E402
import exp81_h3_hd768p_low_sigma_injection_sweep as e81  # noqa: E402
import exp82_h3_hd768p_antibrick_surgery as e82  # noqa: E402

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


def write_mp4_crf(frames_u8: np.ndarray, audio_dict: dict | None, out_mp4: Path, fps: int = FPS, crf: int = 12) -> None:
    """High-fidelity CRF-12 libx264 writer (minimizes x264 8x8/16x16 macroblock re-injection!) with untouched Step-1 audio."""
    import tempfile
    import wave

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    _T, H, W, _C = frames_u8.shape
    wav_path = None
    try:
        if audio_dict is not None and "waveform" in audio_dict:
            wf = audio_dict["waveform"]
            sr = int(audio_dict.get("sample_rate", 44100))
            if isinstance(wf, torch.Tensor):
                wf = wf.detach().float().cpu().numpy()
            if wf.ndim == 3:
                wf = wf[0]
            if wf.ndim == 1:
                wf = wf[None, :]
            pcm16 = (np.clip(wf.T, -1.0, 1.0) * 32767.0).round().astype(np.int16)
            tf = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            wav_path = tf.name
            tf.close()
            with wave.open(wav_path, "wb") as w:
                w.setnchannels(wf.shape[0])
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(pcm16.tobytes())

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:0",
        ]
        if wav_path is not None:
            cmd += ["-i", wav_path, "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "fast", str(out_mp4)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        proc.stdin.write(np.ascontiguousarray(frames_u8).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}) for {out_mp4}")
    finally:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


def lift_u8_via_gpu(u8: np.ndarray, seam_smooth: float = 0.25, tau: float = 0.055, radius: int = 6, passes: int = 2) -> tuple[np.ndarray, float]:
    """Run exact production `vit16_seam_lift_torch()` in float32 on GPU in ~15ms and return uint8 + ms."""
    with torch.no_grad():
        t_in = torch.from_numpy(u8).to(device="cuda:0", dtype=torch.float32).div_(255.0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        t_out = vit16_seam_lift_torch(t_in, patch=16, radius=radius, tau=tau, passes=passes, seam_smooth=seam_smooth)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = t_out.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).cpu().numpy()
        del t_in, t_out
    return out, dt_ms


@torch.no_grad()
def run_stage2_ramsafe(
    mp_pass1,
    mp_pass2,
    cond,
    vvae,
    motion_mod,
    u8_158_in: np.ndarray,
    seed: int,
    sig_p1: torch.Tensor,
    sig_p2: torch.Tensor,
    sampler_name: str = "lcm",
) -> tuple[torch.Tensor, float]:
    """RAM-safe Stage-2 runner returning decoded float32 [73, H, W, 3] tensor (on CPU) BEFORE uint8/MP4!"""
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()
    samp = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]

    px = torch.from_numpy(u8_158_in).to(torch.float32).div_(255.0)
    vlat = vae_enc.encode(vae=vvae, pixels=px)[0]
    del px
    v2v_lat = n_v2v.build(samples=vlat)[0]
    del vlat

    g1 = n_cs.BasicGuider.execute(model=mp_pass1, conditioning=cond).result[0]
    n1 = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lat_mid, _ = n_cs.SamplerCustomAdvanced.execute(noise=n1, guider=g1, sampler=samp, sigmas=sig_p1, latent_image=v2v_lat).result
    del v2v_lat

    g2 = n_cs.BasicGuider.execute(model=mp_pass2, conditioning=cond).result[0]
    n2 = n_cs.DisableNoise.execute().result[0]
    lat_fin, _ = n_cs.SamplerCustomAdvanced.execute(noise=n2, guider=g2, sampler=samp, sigmas=sig_p2, latent_image=lat_mid).result
    torch.cuda.synchronize()
    dt_s2 = time.perf_counter() - t0
    del lat_mid

    mm.soft_empty_cache()
    imgs = vae_dec.decode(vae=vvae, samples=lat_fin)[0]  # [158, H, W, 3] float32 in [0, 1]
    del lat_fin
    # Immediately recover 73f float32 on-twos BEFORE freeing 158f (cuts RAM 2.2x!)
    idx = []
    for i in range(36):
        c = min(int(imgs.shape[0]) - 1, i * 4 + 2)
        idx.extend([c, c])
    idx.append(min(int(imgs.shape[0]) - 1, 36 * 4 + 1))
    imgs_73 = imgs[torch.tensor(idx[:LENGTH], dtype=torch.long, device=imgs.device)].detach().float().cpu().contiguous()
    del imgs
    mm.soft_empty_cache()
    gc.collect()
    return imgs_73, dt_s2


def tensor_to_u8(t: torch.Tensor) -> np.ndarray:
    return (t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    out_dir = turbo_out / "exp83_h3_hd768p_3scene_lcm31s_antibrick"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for d in (out_dir, vid_dir, all36_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 83 (3-Scene Native HD 73s LCM + ~15ms Float32 H3AntiBrickVAEDecode!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")

    metrics_p = out_dir / "exp83_metrics.json"
    all_scenes: dict[str, Any] = {}
    if metrics_p.exists():
        all_scenes = json.loads(metrics_p.read_text()).get("scenes", {})
        print(f"  [RESUME] Loaded existing scenes from exp83_metrics.json: {list(all_scenes.keys())}", flush=True)

    need_kunoichi = "anime_kunoichi_rooftop_flip" not in all_scenes
    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    m_pika_no_late = None
    if need_kunoichi:
        sd_pika_no_late = {k: v for k, v in sd_pika.items() if not any(f"blocks.{bi}." in k for bi in range(40, 50))}
        m_pika_no_late, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika_no_late, 1.0, 0.0)
        del sd_pika_no_late
    del sd_pika, base_model
    gc.collect()

    e80_meta = json.loads((e80_dir / "exp80_metrics.json").read_text())
    dino = DinoScorer(device=torch.device("cuda:0"))
    ms_pk = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]

    scenes = [
        ("anime_kunoichi_rooftop_flip", 8001, e80_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt"),
        ("anime_shonen_dash", 7501, e80_dir / "hd_cond_cache/anime_shonen_dash_hd.pt"),
        ("swordswoman_cartwheel", 20260813, turbo_out / "exp66a_h3_virtual_derope_and_hd768p/hd_cond_cache/swordswoman_cartwheel_hd.pt"),
    ]

    kunoichi_zoom_tiles: list[Image.Image] = []

    for pk, seed, cond_p in scenes:
        if pk in all_scenes:
            print(f"  [SKIP] {pk} already completed in exp83_metrics.json!", flush=True)
            continue
        t_sc = time.perf_counter()
        print(f"\n================ EXP 83 HD 73s LCM + ANTIBRICK: {pk} (seed={seed}) | Mem={e63.check_ram_gb():.1f}G ================", flush=True)
        cond = torch.load(cond_p, map_location="cpu", weights_only=False)
        s80 = e80_meta["scenes"][pk]
        peak_f = int(s80["peak_frame"])
        burst = list(s80["burst_frames"])
        bbox = tuple(s80["bbox"])

        # 0. Raw uncompressed Step-1 Full Pika 6s (ZERO MP4!)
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
            imgs_p1 = vae_dec.decode(vae=vvae, samples=lat_p1)[0][:LENGTH].detach().float().cpu().contiguous()
            aud_p1 = n_aud.VAEDecodeAudio.execute(samples=lat_p1, vae=avae).result[0]
            del lat_init, lat_p1
            mm.soft_empty_cache()

        u8_p1_raw = tensor_to_u8(imgs_p1)
        # Apply float32 GPU H3AntiBrickVAEDecode directly on Step-1 raw float32 frames!
        with torch.no_grad():
            t_p1_gpu = imgs_p1.to("cuda:0")
            torch.cuda.synchronize()
            tl0 = time.perf_counter()
            t_p1_lifted = vit16_seam_lift_torch(t_p1_gpu, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
            torch.cuda.synchronize()
            p1_lift_ms = (time.perf_counter() - tl0) * 1000.0
            u8_p1_lifted = tensor_to_u8(t_p1_lifted)
            del t_p1_gpu, t_p1_lifted, imgs_p1

        u8_158_raw = e77.decimate_12fps_hold4_to_158f(u8_p1_raw)
        u8_158_lifted = None

        arms_sc: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        def rec(ak: str, lbl: str, u8_arr: np.ndarray, wall_s: float, s2_s: float, crf: int = 12, add_zoom: bool = False):
            seams_raw = e82.measure_raw_brick_seams(u8_arr)
            m = e63.score_clip(u8_arr, burst, bbox, dino)
            faith = e81.compute_step1_faithfulness(u8_arr, u8_p1_raw, burst, bbox, dino)
            m.update(faith)
            m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8_arr, burst, bbox)
            m.update({f"raw_{k}": v for k, v in seams_raw.items()})

            mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
            write_mp4_crf(u8_arr, aud_p1, mp4_p, fps=FPS, crf=crf)
            u8_mp4 = e63.read_mp4_frames(mp4_p, WIDTH, HEIGHT)[:LENGTH]
            seams_mp4 = e82.measure_raw_brick_seams(u8_mp4)
            m.update({f"mp4_{k}": v for k, v in seams_mp4.items()})
            del u8_mp4

            all36_p = all36_dir / f"exp83_{pk}__{ak}__ALL36_cels.jpg"
            e80.save_all36_cels_sheet(u8_arr, all36_p, f"Exp 83 HD [{pk}] · {lbl} ({wall_s:.1f}s) — ALL 36 CELS")

            m.update({
                "label": lbl,
                "mp4": f"exp83_h3_hd768p_3scene_lcm31s_antibrick/videos/{mp4_p.name}",
                "all36_jpg": f"exp83_h3_hd768p_3scene_lcm31s_antibrick/all36_sheets/{all36_p.name}",
                "wall_s": round(wall_s, 2),
                "s2_s": round(s2_s, 2),
                "peak_frame": peak_f,
                "crf": crf,
            })
            arms_sc[ak] = m
            print(
                f"  [{pk}:{ak:26s}] {wall_s:5.1f}s (S2={s2_s:4.1f}s) | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} "
                f"tCos={m['tCos']:.4f} Keep={m['p1_crop_dino_keep']:.4f} | RAW s16={seams_raw['sky_s16']:.3f} off8={seams_raw['sky_s16_off8']:.3f} "
                f"| MP4(crf{crf}) s16={seams_mp4['sky_s16']:.3f} off8={seams_mp4['sky_s16_off8']:.3f}",
                flush=True,
            )
            strip_rows.append((f"{lbl}\n{wall_s:.1f}s | s16={seams_raw['sky_s16']:.3f} | CropL={m['crop_lapRMS']:.1f}", [Image.fromarray(u8_arr[i]) for i in burst]))
            crop_rows.append((f"{lbl}\ns16={seams_raw['sky_s16']:.3f} | L1={m['p1_crop_L1']:.1f} | CropL={m['crop_lapRMS']:.1f}", [Image.fromarray(u8_arr[i]).crop(bbox) for i in burst]))
            if add_zoom and pk == "anime_kunoichi_rooftop_flip":
                tile = Image.fromarray(u8_arr[22, 40:200, 560:720]).resize((480, 480), Image.Resampling.NEAREST)
                dr = ImageDraw.Draw(tile)
                dr.rectangle([0, 0, 480, 28], fill=(0, 0, 0))
                dr.text((6, 6), f"{lbl} | RAW s16={seams_raw['sky_s16']:.3f} o8={seams_raw['sky_s16_off8']:.2f} CL={m['crop_lapRMS']:.1f}", fill=(255, 225, 120))
                kunoichi_zoom_tiles.append(tile)

        rec("ctrl_step1_raw", "0. Step-1 Pika 6s (RAW)", u8_p1_raw, dt_p1, 0.0, crf=17, add_zoom=True)
        rec("ctrl_step1_antibrick", f"1. Step-1 + H3AntiBrick ({p1_lift_ms:.0f}ms!)", u8_p1_lifted, dt_p1 + p1_lift_ms / 1000.0, 0.0, crf=12, add_zoom=True)

        # Arm 2: 2-Step LCM K=3 @ 0.571 (UNLIFTED raw baseline)
        mp_k3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
        imgs_lcm_raw, dt_lcm_raw = run_stage2_ramsafe(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_raw, seed + 200,
            torch.tensor([0.571429, 0.333333]), torch.tensor([0.333333, 0.0]), sampler_name="lcm",
        )
        u_lcm_raw = tensor_to_u8(imgs_lcm_raw)
        rec("arm_lcm31s_raw", "2. 2-Step LCM K=3 @ 0.571 (RAW)", u_lcm_raw, dt_p1 + dt_lcm_raw, dt_lcm_raw, crf=17, add_zoom=True)
        del u_lcm_raw, imgs_lcm_raw, u8_158_raw
        gc.collect()

        # Build u8_158_lifted ONLY after freeing u8_158_raw!
        u8_158_lifted = e77.decimate_12fps_hold4_to_158f(u8_p1_lifted)
        del u8_p1_lifted
        gc.collect()

        # Arm 3: ★★★ FULL IN-PIPELINE ANTIBRICK! Step-1 Lifted -> 31s 2-Step LCM K=3 -> Float32 GPU AntiBrick -> CRF-12!
        imgs_lcm_ab, dt_lcm_ab = run_stage2_ramsafe(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_lifted, seed + 200,
            torch.tensor([0.571429, 0.333333]), torch.tensor([0.333333, 0.0]), sampler_name="lcm",
        )
        with torch.no_grad():
            tg = imgs_lcm_ab.to("cuda:0")
            # A/B on Kunoichi: pure seam-lift (smooth=0.0) vs dipole-clean (smooth=0.25) directly on RAW float32!
            if pk == "anime_kunoichi_rooftop_flip":
                t_ab0 = vit16_seam_lift_torch(tg, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.0)
                u_ab0 = tensor_to_u8(t_ab0)
                rec("arm_lcm31s_antibrick_s00", "3A. LCM 31s + AntiBrick (smooth=0.0)", u_ab0, dt_p1 + dt_lcm_ab + 0.02, dt_lcm_ab, crf=12, add_zoom=True)
                del t_ab0, u_ab0
            torch.cuda.synchronize()
            tl1 = time.perf_counter()
            t_ab25 = vit16_seam_lift_torch(tg, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
            torch.cuda.synchronize()
            ab_ms = (time.perf_counter() - tl1) * 1000.0
            u_ab25 = tensor_to_u8(t_ab25)
            del tg, t_ab25, imgs_lcm_ab
        rec("arm_lcm31s_antibrick", f"3. ★★★ 73s LCM K=3 + AntiBrick ({ab_ms:.0f}ms!)", u_ab25, dt_p1 + dt_lcm_ab + ab_ms / 1000.0, dt_lcm_ab, crf=12, add_zoom=True)
        del u_ab25

        # On Kunoichi HD, also run: (4) Euler @ 0.65 NO-RYS + AntiBrick (Dylan's #1 sweet spot!) & (5) Exp 82 Arm 7 Drop B40-49!
        if pk == "anime_kunoichi_rooftop_flip":
            mp_065 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
            imgs_e65, dt_e65 = run_stage2_ramsafe(
                mp_065, m_pika_full, cond, vvae, motion_mod, u8_158_lifted, seed + 200,
                torch.tensor([0.65, 0.49, 0.333333]), torch.tensor([0.333333, 0.16, 0.0]), sampler_name="euler",
            )
            with torch.no_grad():
                t_e65_ab = vit16_seam_lift_torch(imgs_e65.to("cuda:0"), patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
                u_e65_ab = tensor_to_u8(t_e65_ab)
                del t_e65_ab, imgs_e65, mp_065
            rec("arm_euler065_antibrick", "4. ★★★ Euler K=3 @ 0.65 + AntiBrick!", u_e65_ab, dt_p1 + dt_e65 + 0.02, dt_e65, crf=12, add_zoom=True)
            del u_e65_ab

            # Exp 82 Arm 7 completion: White-Box Drop Pika B40-49 on Pass 2 (RAW + AntiBrick!)
            imgs_d40, dt_d40 = run_stage2_ramsafe(
                mp_k3, m_pika_no_late, cond, vvae, motion_mod, u8_158_raw, seed + 200,
                torch.tensor([0.60, 0.46, 0.333333]), torch.tensor([0.333333, 0.16, 0.0]), sampler_name="euler",
            )
            u_d40 = tensor_to_u8(imgs_d40)
            rec("arm_drop_B40_49_raw", "5. Exp 82 Arm 7: Drop Pika B40-49 (RAW)", u_d40, dt_p1 + dt_d40, dt_d40, crf=17, add_zoom=True)
            with torch.no_grad():
                t_d40_ab = vit16_seam_lift_torch(imgs_d40.to("cuda:0"), patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
                u_d40_ab = tensor_to_u8(t_d40_ab)
                del t_d40_ab, imgs_d40
            rec("arm_drop_B40_49_antibrick", "6. Drop Pika B40-49 + AntiBrick", u_d40_ab, dt_p1 + dt_d40 + 0.02, dt_d40, crf=12, add_zoom=True)
            del u_d40, u_d40_ab

        del mp_k3, u8_p1_raw, u8_158_lifted, aud_p1, cond
        gc.collect()
        mm.soft_empty_cache()

        col_lbls = [f"f{f:02d}" for f in burst]
        e63.save_strip_sheet(strip_rows, col_lbls, out_dir / f"exp83_hd768_{pk}_burst.jpg", title=f"Exp 83 Native HD [{pk}] · 73s 2-Step LCM K=3 + ~15ms Float32 AntiBrick!", tw=280, th=154)
        e63.save_strip_sheet(crop_rows, col_lbls, out_dir / f"exp83_hd768_{pk}_crop1to1.jpg", title=f"Exp 83 Native HD [{pk}] · 1:1 384px Zero-Brick Verification!", tw=320, th=320)

        all_scenes[pk] = {
            "seed": seed,
            "peak_frame": peak_f,
            "burst_frames": burst,
            "bbox": list(bbox),
            "scene_elapsed_s": round(time.perf_counter() - t_sc, 1),
            "arms": arms_sc,
        }
        (out_dir / "exp83_metrics.json").write_text(
            json.dumps({"exp": "exp83_h3_hd768p_3scene_lcm31s_antibrick", "elapsed_s": round(time.perf_counter() - t0_all, 1), "scenes": all_scenes}, indent=2),
            encoding="utf-8",
        )

    # Save LOSSLESS PNG 3x pixel zoom (4x2 = 8 tiles for Kunoichi — build from saved videos on resume!)
    zoom_p = out_dir / "exp83_kunoichi_antibrick_raw_vs_lifted_3x_LOSSLESS.png"
    if not kunoichi_zoom_tiles and "anime_kunoichi_rooftop_flip" in all_scenes:
        ka = all_scenes["anime_kunoichi_rooftop_flip"]["arms"]
        for ak in (
            "ctrl_step1_raw", "ctrl_step1_antibrick", "arm_lcm31s_raw", "arm_lcm31s_antibrick_s00",
            "arm_lcm31s_antibrick", "arm_euler065_antibrick", "arm_drop_B40_49_raw", "arm_drop_B40_49_antibrick",
        ):
            if ak in ka:
                u_v = e63.read_mp4_frames(turbo_out / ka[ak]["mp4"], WIDTH, HEIGHT)[:LENGTH]
                tile = Image.fromarray(u_v[22, 40:200, 560:720]).resize((480, 480), Image.Resampling.NEAREST)
                dr = ImageDraw.Draw(tile)
                dr.rectangle([0, 0, 480, 28], fill=(0, 0, 0))
                dr.text((6, 6), f"{ka[ak]['label']} | RAW s16={ka[ak]['raw_sky_s16']:.3f} CL={ka[ak]['crop_lapRMS']:.1f}", fill=(255, 225, 120))
                kunoichi_zoom_tiles.append(tile)
                del u_v
    if kunoichi_zoom_tiles:
        n_cols = 4
        n_rows = (len(kunoichi_zoom_tiles) + n_cols - 1) // n_cols
        grid = Image.new("RGB", (n_cols * 480, n_rows * 480), (15, 15, 20))
        for i, t in enumerate(kunoichi_zoom_tiles):
            grid.paste(t, ((i % n_cols) * 480, (i // n_cols) * 480))
        grid.save(zoom_p)

    print(f"\n=== EXP 83 COMPLETE in {time.perf_counter() - t0_all:.1f}s | Mem={e63.check_ram_gb():.1f}G ===", flush=True)


if __name__ == "__main__":
    main()
