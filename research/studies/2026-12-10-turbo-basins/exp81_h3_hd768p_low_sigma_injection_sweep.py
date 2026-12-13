#!/usr/bin/env python3
"""Exp 81 — Native HD 1280x704 Low-Sigma Injection Sweep (`0.65 -> 0.57 -> 0.48 -> 0.40 -> 0.33`)
+ `0.48` No-RYS & Base-8-Step A/B on 0 MB K=3 48fps->12fps Anime DeRoPE!

Dylan's exact observation on Exp 80 (`0MB K=3 48fps->12fps HD @ 0.80`):
  "it looks so promising but its got partially reimagined features in weird spots — is that the
   injection score? if so we need to try much lower .48 and less type things"

Yes! `@ 0.80` was `sigma_start = 0.80` (80% fresh noise replacing Step-1 pixels). Exp 81 reuses
Exp 80's exact cached Native HD 1280x704 Step-1 MP4s (ZERO Step-1 regens, exact Step-1 audio copied
untouched via ffmpeg!) across all 3 anime scenes (closest-up `anime_kunoichi_rooftop_flip` FIRST!),
scaling `handoff_sigma` cleanly below each `sigma_start` so K=3 + Damped RYS always runs on Pass 1
and pure native stock + DisableNoise finishes Pass 2:
  1. arm1_sig065_k3_rys      : Pika sigma=0.65 (P1 [0.65, 0.55, 0.45] K=3+RYS -> P2 [0.45, 0.25, 0.0] stock)
  2. arm2_sig057_k3_rys      : Pika sigma=0.571 (exact Pika knot! P1 [0.571, 0.45, 0.333] -> P2 [0.333, 0.16, 0.0])
  3. arm3_sig048_k3_rys      : Pika sigma=0.48 (Dylan's target! P1 [0.48, 0.36, 0.25] -> P2 [0.25, 0.12, 0.0])
  4. arm4_sig048_k3_norys    : Pika sigma=0.48 WITHOUT RYS (`rys_alpha=0.0`! Isolates if RYS reimagines features!)
  5. arm5_sig040_k3_rys      : Pika sigma=0.40 (P1 [0.40, 0.30, 0.20] -> P2 [0.20, 0.10, 0.0])
  6. arm6_sig033_k3_rys      : Pika sigma=0.333 (exact Pika knot! P1 [0.333, 0.22] -> P2 [0.22, 0.11, 0.0])
  7. arm7_sig048_base8s_k3   : Pure Base (non-Pika, 0 MB!) sigma=0.48 in 8 smooth Euler steps (4 K=3+RYS + 4 stock)

Measures BOTH sharpness (`BurstL`, `CropL`, `FullL`, `tCos`) AND faithfulness to Step 1 (`p1_L1_drift`,
`p1_struct_cos`), saves ALL 36-cel curse-audit sheets + 1:1 384px zoom crops, and auto-rebuilds
`:8780/review_deck.html` incrementally after EACH scene (~10 min/scene)!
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
import exp73_h3_swordswoman_ttc_and_1f_anchor_lab as e73  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402
import exp80_h3_hd768p_multi_anime_curse_audit as e80  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import folder_paths  # noqa: E402


WIDTH = 1280
HEIGHT = 704
LENGTH = 73
FPS = 24


def write_mp4_with_ref_audio(u8: np.ndarray, ref_audio_mp4: Path, out_mp4: Path, fps: int = FPS) -> None:
    """Encode uint8 [T, H, W, 3] video and mux untouched AAC audio straight from Step-1 reference MP4!"""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    h, w = u8.shape[1], u8.shape[2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(ref_audio_mp4),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "fast",
        "-c:a", "copy", "-shortest",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(u8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mux failed (rc={rc}) for {out_mp4}")


def compute_step1_faithfulness(u8: np.ndarray, u8_p1: np.ndarray, burst: list[int], bbox: tuple[int, int, int, int], dino: DinoScorer) -> dict[str, float]:
    """Quantify feature reimagination vs Step 1: lower L1 drift & higher DINO cosine = truer to Step 1!"""
    n = min(len(u8), len(u8_p1))
    full_l1 = float(np.abs(u8[:n].astype(np.float32) - u8_p1[:n].astype(np.float32)).mean())
    x0, y0, x1, y1 = bbox
    crop_l1 = float(np.mean([
        np.abs(u8[i, y0:y1, x0:x1].astype(np.float32) - u8_p1[i, y0:y1, x0:x1].astype(np.float32)).mean()
        for i in burst
    ]))
    # DINOv2 identity/feature cosine on the burst crops vs Step 1
    imgs_a = [Image.fromarray(u8[i]).crop(bbox) for i in burst]
    imgs_b = [Image.fromarray(u8_p1[i]).crop(bbox) for i in burst]
    ea = dino.embed_images(imgs_a)
    eb = dino.embed_images(imgs_b)
    crop_dino_keep = float((ea * eb).sum(dim=-1).mean().item())
    return {
        "p1_full_L1": round(full_l1, 2),
        "p1_crop_L1": round(crop_l1, 2),
        "p1_crop_dino_keep": round(crop_dino_keep, 4),
    }


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e80_dir = turbo_out / "exp80_h3_hd768p_multi_anime_curse_audit"
    out_dir = turbo_out / "exp81_h3_hd768p_low_sigma_injection_sweep"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for d in (out_dir, vid_dir, all36_dir):
        d.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 81 (Native HD 1280x704 Low-Sigma Injection Sweep 0.65->0.33!) | Mem={e63.check_ram_gb():.1f}G", flush=True)
    e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")

    base_model = comfy.sd.load_diffusion_model(unet_path)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika

    dino = DinoScorer(device=torch.device("cuda:0"))
    e80_meta = json.loads((e80_dir / "exp80_metrics.json").read_text())

    # Closest-up face/eyes scene FIRST (`anime_kunoichi_rooftop_flip`), then `anime_shonen_dash`, then `swordswoman_cartwheel`!
    scenes = [
        ("anime_kunoichi_rooftop_flip", 8001, e80_dir / "hd_cond_cache/anime_kunoichi_rooftop_flip_hd.pt"),
        ("anime_shonen_dash", 7501, e80_dir / "hd_cond_cache/anime_shonen_dash_hd.pt"),
        ("swordswoman_cartwheel", 20260813, turbo_out / "exp66a_h3_virtual_derope_and_hd768p/hd_cond_cache/swordswoman_cartwheel_hd.pt"),
    ]

    arm_specs = [
        ("arm1_sig065_k3_rys", "Pika 0MB K=3+RYS @ σ=0.65", m_pika_full, [0.65, 0.55, 0.45], [0.45, 0.25, 0.0], 0.449, 0.20),
        ("arm2_sig057_k3_rys", "Pika 0MB K=3+RYS @ σ=0.57 (Knot)", m_pika_full, [0.571429, 0.45, 0.333333], [0.333333, 0.16, 0.0], 0.332, 0.20),
        ("arm3_sig048_k3_rys", "★ Pika 0MB K=3+RYS @ σ=0.48", m_pika_full, [0.48, 0.36, 0.25], [0.25, 0.12, 0.0], 0.249, 0.20),
        ("arm4_sig048_k3_norys", "★ Pika 0MB K=3 NO-RYS @ σ=0.48", m_pika_full, [0.48, 0.36, 0.25], [0.25, 0.12, 0.0], 0.249, 0.00),
        ("arm5_sig040_k3_rys", "★ Pika 0MB K=3+RYS @ σ=0.40", m_pika_full, [0.40, 0.30, 0.20], [0.20, 0.10, 0.0], 0.199, 0.20),
        ("arm6_sig033_k3_rys", "Pika 0MB K=3 @ σ=0.33 (Knot)", m_pika_full, [0.333333, 0.22], [0.22, 0.11, 0.0], 0.219, 0.15),
        ("arm7_sig048_base8s_k3", "★ Pure Base 8-Step K=3+RYS @ σ=0.48 (0MB)", base_model, [0.48, 0.425, 0.37, 0.315, 0.26], [0.26, 0.195, 0.13, 0.065, 0.0], 0.259, 0.20),
    ]

    metrics_path = out_dir / "exp81_metrics.json"
    all_scenes: dict[str, Any] = {}

    for pk, seed, cond_p in scenes:
        assert e63.check_ram_gb() >= 16.0, f"RAM guard triggered before {pk}: {e63.check_ram_gb():.1f}G"
        t_sc = time.perf_counter()
        print(f"\n================ EXP 81 HD LOW-SIGMA SWEEP: {pk} (seed={seed}) | Mem={e63.check_ram_gb():.1f}G ================", flush=True)
        cond = torch.load(cond_p, map_location="cpu", weights_only=False)

        s80 = e80_meta["scenes"][pk]
        peak_f = int(s80["peak_frame"])
        burst = list(s80["burst_frames"])
        bbox = tuple(s80["bbox"])
        p1_rel = s80["arms"]["ctrl_pika6s_normal_hd"]["mp4"]
        p1_mp4 = turbo_out / p1_rel
        p1_s = float(s80["arms"]["ctrl_pika6s_normal_hd"]["wall_s"])
        r80_rel = s80["arms"]["arm_k3_48fps_fullpika_0mb_080_hd"]["mp4"]
        r80_mp4 = turbo_out / r80_rel
        r80_s = float(s80["arms"]["arm_k3_48fps_fullpika_0mb_080_hd"]["wall_s"])

        u8_p1 = e63.read_mp4_frames(p1_mp4, WIDTH, HEIGHT)[:LENGTH]
        u8_r80 = e63.read_mp4_frames(r80_mp4, WIDTH, HEIGHT)[:LENGTH]
        u8_158_p1 = e77.decimate_12fps_hold4_to_158f(u8_p1)

        arms_sc: dict[str, Any] = {}
        strip_rows: list[tuple[str, list[Image.Image]]] = []
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        # Row 1: Step-1 Normal HD Reference
        m_p1 = e63.score_clip(u8_p1, burst, bbox, dino)
        m_p1.update({"p1_full_L1": 0.0, "p1_crop_L1": 0.0, "p1_crop_dino_keep": 1.0, "wall_s": round(p1_s, 2), "mp4": p1_rel, "peak_frame": peak_f})
        arms_sc["ref_step1_normal_hd"] = m_p1
        strip_rows.append((f"Ref: Step-1 Normal HD ({p1_s:.1f}s)\nBurstL {m_p1['burst_lapRMS']:.1f} | CropL {m_p1['crop_lapRMS']:.1f}", [Image.fromarray(u8_p1[i]) for i in burst]))
        crop_rows.append((f"Ref: Step-1 Normal HD ({p1_s:.1f}s)\nCropL {m_p1['crop_lapRMS']:.1f} | L1=0.0 | Keep=1.000", [Image.fromarray(u8_p1[i]).crop(bbox) for i in burst]))

        # Row 2: Exp 80 @ 0.80 Reference (to compare feature reimagination directly!)
        m_80 = e63.score_clip(u8_r80, burst, bbox, dino)
        m_80.update(compute_step1_faithfulness(u8_r80, u8_p1, burst, bbox, dino))
        m_80.update({"wall_s": round(r80_s, 2), "mp4": r80_rel, "peak_frame": peak_f})
        arms_sc["ref_exp80_sig080"] = m_80
        print(f"  [{pk}:ref_exp80_sig080      ] {r80_s:5.1f}s | BurstL={m_80['burst_lapRMS']:5.2f} CropL={m_80['crop_lapRMS']:5.2f} tCos={m_80['tCos']:.4f} | P1_L1={m_80['p1_crop_L1']:5.2f} Keep={m_80['p1_crop_dino_keep']:.4f}", flush=True)
        strip_rows.append((f"Exp 80 Ref: 0MB K=3 @ σ=0.80 ({r80_s:.1f}s)\nBurstL {m_80['burst_lapRMS']:.1f} | CropL {m_80['crop_lapRMS']:.1f}", [Image.fromarray(u8_r80[i]) for i in burst]))
        crop_rows.append((f"Exp 80 Ref: @ σ=0.80 ({r80_s:.1f}s)\nCropL {m_80['crop_lapRMS']:.1f} | L1={m_80['p1_crop_L1']:.1f} | Keep={m_80['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_r80[i]).crop(bbox) for i in burst]))
        del u8_r80

        for ak, lbl, mp_base, s1_list, s2_list, handoff_s, rys_a in arm_specs:
            sig_p1 = torch.tensor(s1_list, dtype=torch.float32)
            sig_p2 = torch.tensor(s2_list, dtype=torch.float32)
            mp_p1 = e77.attach_k3_clock_and_damped_rys(
                mp_base, t_scale=0.50, keep_fine_bands=3, handoff_sigma=handoff_s, rys_lo=20, rys_hi=36, rys_alpha=rys_a,
            )
            u8_out, dt1, dt2 = e77.run_twopass_k3_stage2(mp_p1, mp_base, cond, vvae, motion_mod, u8_158_p1, seed + 200, sig_p1, sig_p2)
            del mp_p1

            wall_tot = p1_s + dt1 + dt2
            mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
            write_mp4_with_ref_audio(u8_out, p1_mp4, mp4_p, fps=FPS)
            all36_p = all36_dir / f"exp81_{pk}__{ak}__ALL36_cels.jpg"
            e80.save_all36_cels_sheet(u8_out, all36_p, f"Exp 81 HD [{pk}] · {lbl} ({wall_tot:.1f}s) — ALL 36 CELS")

            m = e63.score_clip(u8_out, burst, bbox, dino)
            m.update(compute_step1_faithfulness(u8_out, u8_p1, burst, bbox, dino))
            m["spin_min_vel_cos"] = e73.compute_spin_chirality_continuity(u8_out, burst, bbox)
            m.update({
                "label": lbl,
                "mp4": f"exp81_h3_hd768p_low_sigma_injection_sweep/videos/{mp4_p.name}",
                "all36_jpg": f"exp81_h3_hd768p_low_sigma_injection_sweep/all36_sheets/{all36_p.name}",
                "s2_s": round(dt1 + dt2, 2),
                "wall_s": round(wall_tot, 2),
                "peak_frame": peak_f,
            })
            arms_sc[ak] = m
            print(
                f"  [{pk}:{ak:22s}] {wall_tot:5.1f}s (S2={dt1+dt2:4.1f}s) | BurstL={m['burst_lapRMS']:5.2f} CropL={m['crop_lapRMS']:5.2f} "
                f"tCos={m['tCos']:.4f} | P1_L1={m['p1_crop_L1']:5.2f} Keep={m['p1_crop_dino_keep']:.4f}",
                flush=True,
            )
            strip_rows.append((f"{lbl}\n{wall_tot:.1f}s | BurstL {m['burst_lapRMS']:.1f} | CropL {m['crop_lapRMS']:.1f}", [Image.fromarray(u8_out[i]) for i in burst]))
            crop_rows.append((f"{lbl}\nCropL {m['crop_lapRMS']:.1f} | L1={m['p1_crop_L1']:.1f} | Keep={m['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_out[i]).crop(bbox) for i in burst]))
            del u8_out
            mm.soft_empty_cache()

        col_lbls = [f"f{f:02d}" for f in burst]
        e63.save_strip_sheet(strip_rows, col_lbls, out_dir / f"exp81_hd768_{pk}_burst.jpg", title=f"Exp 81 Native HD [{pk}] · Injection Sigma Sweep (0.80 -> 0.65 -> 0.57 -> 0.48 -> 0.40 -> 0.33 + Base 0.48!)", tw=280, th=154)
        e63.save_strip_sheet(crop_rows, col_lbls, out_dir / f"exp81_hd768_{pk}_crop1to1.jpg", title=f"Exp 81 Native HD [{pk}] · 1:1 384px Feature Faithfulness vs Sharpness Sweep!", tw=320, th=320)

        all_scenes[pk] = {
            "seed": seed,
            "peak_frame": peak_f,
            "burst_frames": burst,
            "bbox": list(bbox),
            "scene_elapsed_s": round(time.perf_counter() - t_sc, 1),
            "arms": arms_sc,
        }
        payload = {
            "exp": "exp81_h3_hd768p_low_sigma_injection_sweep",
            "elapsed_s": round(time.perf_counter() - t0_all, 1),
            "completed_scenes": list(all_scenes.keys()),
            "scenes": all_scenes,
        }
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  [SCENE COMPLETE] {pk} in {all_scenes[pk]['scene_elapsed_s']:.1f}s | Mem={e63.check_ram_gb():.1f}G -> saved exp81_metrics.json!", flush=True)
        try:
            subprocess.run([sys.executable, str(STUDY_DIR / "build_review_deck.py")], check=False)
        except Exception as exc:
            print(f"  [WARN] deck rebuild failed: {exc}", flush=True)
        del u8_p1, u8_158_p1, cond
        gc.collect()
        mm.soft_empty_cache()
        torch.cuda.empty_cache()

    print(f"\n=== EXP 81 LOW-SIGMA INJECTION SWEEP COMPLETE in {time.perf_counter()-t0_all:.1f}s | Mem={e63.check_ram_gb():.1f}G ===", flush=True)


if __name__ == "__main__":
    main()
