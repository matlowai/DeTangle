#!/usr/bin/env python3
"""Exp 88: Native HD 1280x704 Sweet-Spot Calibration (MiniJerk v2 Strength + Stage-2 Sigma + Grand Stack)
& 4 More Epic Over-the-Top Live-Action Fantasy + Sakuga Anime Showcase Scenes!

Follows up directly on Exp 87's breakthrough finding that Step-1 Pika + 4.1 MB MiniJerkGuide v2
-> 2-Step LCM K=3 + AntiBrick (`~57s` total Native HD!) lifted CropL +18%..+47% across ALL 6 scenes
(both Anime `12fps hold=4` AND Live-Action Fantasy `24fps hold=2`!).

Part A — Exact Sweet-Spot Calibration on 3 Exp 87 Scenes (reusing cached conds, zero re-encoding!):
  Scenes: `live_sorcerer_dragon_portal` (s8705, 24fps hold=2),
          `live_elf_blade_waterfall_leap` (s8706, 24fps hold=2),
          `anime_valkyrie_spear_dive` (s8701, 12fps hold=4).
  Arms:
    - cal_mj065_lcm57  : MiniJerk v2 @ 0.65 -> 2s LCM @ 0.571 + AB (~57s) [gentler guide check]
    - cal_mj085_lcm65  : MiniJerk v2 @ 0.85 -> 3s LCM @ 0.650 + AB (~72s) [higher S2 polish check]
    - cal_mj085_infill : GRAND STACK — MiniJerk v2 @ 0.85 -> Binary 8-Tok Infill (0.923->0.571) -> Polish + AB (~88s)
    - cal_mj105_lcm57  : MiniJerk v2 @ 1.05 -> 2s LCM @ 0.571 + AB (~57s) [upper-bound sharpness check]

Part B — 4 Brand-New Epic Native HD 1280x704 Scenes (2 Live-Action Fantasy + 2 Sakuga Anime):
  1. `live_lightning_paladin_hydra`    (s8801, 24fps hold=2) — Sky-island armored paladin cleaving crystal storm-hydra
  2. `live_phoenix_empress_ice_castle` (s8802, 24fps hold=2) — Empress mid-twirl erupting fiery phoenix in shattering ice hall
  3. `anime_samurai_cherry_moon_iaido` (s8803, 12fps hold=4) — 90s cel-anime 360° iaido whirlwind parting cherry-blossom storm
  4. `anime_witch_meteor_broom_dive`   (s8804, 12fps hold=4) — Theatrical anime sky-witch spiraling through meteors over cloud-city
  Arms:
    - arm0_s1_raw       : Baseline 1-Stage HD Pika 6s Raw (~26s)
    - arm1_exp83_lcm    : Exp 83 2s LCM K=3 + AntiBrick (~57s)
    - arm2_mj085_lcm    : ★ Exp 87 Champion — MiniJerk v2 @ 0.85 -> 2s LCM K=3 + AntiBrick (~57s)
    - arm3_mj085_infill : ★ Grand Stack — MiniJerk v2 @ 0.85 -> Binary 8-Tok Infill + AntiBrick (~88s)
"""
from __future__ import annotations

import argparse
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
COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from comfy.cli_args import args as comfy_args  # noqa: E402
comfy_args.use_pytorch_cross_attention = True
comfy_args.gpu_only = True
comfy_args.disable_pinned_memory = True

from metrics import DinoScorer  # noqa: E402
from comfyui_h3_onepass_antispaghetti import H3MiniJerkGuide, vit16_seam_lift_torch  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402
import exp77_h3_k3_anime48fps_2step_benchmark as e77  # noqa: E402
import exp80_h3_hd768p_multi_anime_curse_audit as e80  # noqa: E402
import exp81_h3_hd768p_low_sigma_injection_sweep as e81  # noqa: E402
import exp82_h3_hd768p_antibrick_surgery as e82  # noqa: E402
import exp83_h3_hd768p_3scene_lcm31s_antibrick as e83  # noqa: E402
import exp87_h3_hd768p_anime_and_fantasy_sweetspot as e87  # noqa: E402

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402

WIDTH, HEIGHT, LENGTH, FPS = 1280, 704, 73, 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

CAL_SCENES = [
    ("live_sorcerer_dragon_portal", "live_fantasy", 8705, "Cal 1 · Live Sorcerer & Dragon (24fps hold=2)"),
    ("live_elf_blade_waterfall_leap", "live_fantasy", 8706, "Cal 2 · Live Silver Elf Waterfall Leap (24fps hold=2)"),
    ("anime_valkyrie_spear_dive", "anime", 8701, "Cal 3 · Anime Cyber-Valkyrie Spear Dive (12fps hold=4)"),
]

NEW_SCENES: list[dict[str, Any]] = [
    {
        "key": "live_lightning_paladin_hydra",
        "genre": "live_fantasy",
        "seed": 8801,
        "title": "Live Fantasy 3 · Sky-Island Paladin vs Crystal Storm-Hydra",
        "prompt": (
            "Over-the-top Hollywood 35mm IMAX live-action high-fantasy epic blockbuster shot, crisp cinema shutter, "
            "storm-lit floating sky islands above sunlit clouds. A heroic paladin in gleaming engraved titanium-and-gold "
            "full plate armor and billowing cobalt cloak sprints off a crumbling floating rock bridge into a towering "
            "mid-air spin, swinging a colossal crackling blue-white lightning greatsword downward to cleave a roaring "
            "three-headed iridescent crystal storm-hydra rising from the clouds, blasting shattering crystal shards and "
            "forked lightning arcs across the frame. Sweeping IMAX camera, thunderous roar and lightning crack audio."
        ),
    },
    {
        "key": "live_phoenix_empress_ice_castle",
        "genre": "live_fantasy",
        "seed": 8802,
        "title": "Live Fantasy 4 · Crimson Phoenix Empress in Shattering Ice Hall",
        "prompt": (
            "Over-the-top Hollywood 35mm IMAX live-action fantasy spectacle, dramatic contrasting cold blue and molten "
            "gold lighting, crisp shutter detail. Inside a colossal vaulted palace made of translucent glacier ice, an "
            "armored empress in intricate crimson-and-gold filigree full battle armor and sweeping flame-embroidered "
            "cloak leaps into a fast rising aerial twirl with arms outstretched as a gigantic blazing golden phoenix "
            "erupts dynamically from her cape, shattering giant icicle pillars into glittering ice mist and swirling "
            "rivers of fire embers across the marble hall. Sweeping crane camera, shattering crystal and phoenix screech audio."
        ),
    },
    {
        "key": "anime_samurai_cherry_moon_iaido",
        "genre": "anime",
        "seed": 8803,
        "title": "Anime 5 · 90s Sakuga Samurai Blood-Moon Cherry Blossom Iaido",
        "prompt": (
            "High-budget 1990s theatrical Japanese hand-drawn 2D cel anime sakuga action sequence, razor-sharp ink "
            "outlines, giant glowing crimson full moon behind dark pagoda silhouettes. A lone master samurai in a dark "
            "indigo haori coat, full pleated charcoal hakama trousers, and flowing white scarf crouches low amid a dense "
            "swirling hurricane of pink cherry-blossom petals, then explodes into a blistering 360-degree spinning iaido "
            "draw-slash that sends a razor-sharp crescent silver shockwave cleaving the entire blossom storm clean in "
            "half. Crisp dynamic cel animation, razor steel ring and rushing wind audio."
        ),
    },
    {
        "key": "anime_witch_meteor_broom_dive",
        "genre": "anime",
        "seed": 8804,
        "title": "Anime 6 · Sky-Witch Meteor Slalom Over Floating Cloud-City",
        "prompt": (
            "High-budget modern theatrical Japanese 2D anime sakuga aerial action sequence, razor-sharp cel lineart, "
            "golden sunset sky above a sprawling steampunk floating cloud-city. A spirited young sky-witch wearing a "
            "wide-brimmed navy pointed hat, belted aviator tunic, full dark leggings, boots, and flowing amber scarf "
            "rides a glowing rune-etched brass broomstick plunging downward in a blistering corkscrew barrel-roll "
            "slalom, dodging blazing violet-and-gold falling meteors while blasting sparkling cyan starburst trails "
            "past spinning brass wind-turbines and billowing cumulus clouds. Fast tracking camera, wind roar and magic chime audio."
        ),
    },
]


def stage_encode(out_dir: Path) -> None:
    models_root = env_path("DETANGLE_MODELS_ROOT")
    cond_dir = out_dir / "hd_cond_cache"
    cond_dir.mkdir(parents=True, exist_ok=True)
    missing = [s for s in NEW_SCENES if not (cond_dir / f"{s['key']}.pt").is_file()]
    if not missing:
        print("All 4 Exp 88 new scene embeddings already cached!")
        return
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print(f"Loading Qwen3-VL-32B NVFP4 AWQ on GPU 1 to encode {len(missing)} Exp 88 scenes...", flush=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        for s in missing:
            c, _ = MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=None, prompt=s["prompt"], width=WIDTH, height=HEIGHT, length=LENGTH
            ).result
            torch.save(c, cond_dir / f"{s['key']}.pt")
            print(f"  [COND] Cached {s['key']}.pt ({s['genre']})", flush=True)
    print(f"Encoded {len(missing)} Exp 88 scenes in {time.perf_counter() - t0:.1f}s!", flush=True)


def stage_run(out_dir: Path) -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    e87_dir = turbo_out / "exp87_h3_hd768p_anime_and_fantasy_sweetspot"
    e87_metrics = json.loads((e87_dir / "exp87_metrics.json").read_text())
    cond_dir = out_dir / "hd_cond_cache"
    vid_dir = out_dir / "videos"
    all36_dir = out_dir / "all36_sheets"
    for d in (vid_dir, all36_dir):
        d.mkdir(parents=True, exist_ok=True)
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)
    motion_mod = importlib.import_module("mai_root.motion")

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    pika_full_path = str(models_root / "loras/pika_h3_flex_fl2va_comfy_bf16.safetensors")
    guide_v2_path = str(turbo_out / "exp68_h3_mini_jerk_guide_v2/guides/h3_mini_jerk_guide_v2_B30_38_44_bf16.safetensors")

    print(f"[SYS] Exp 88 loading Pika HD int8 + Video/Audio VAEs on GPU 1 | Mem={e63.check_ram_gb():.1f}G", flush=True)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    base_model = comfy.sd.load_diffusion_model(unet_path)
    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika, base_model
    gc.collect()

    mp_k3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    mp_mj065 = H3MiniJerkGuide.execute(model=m_pika_full, guide_file=guide_v2_path, strength=0.65, bell_anneal=False, max_rel_norm=0.40).args[0]
    mp_mj085 = H3MiniJerkGuide.execute(model=m_pika_full, guide_file=guide_v2_path, strength=0.85, bell_anneal=False, max_rel_norm=0.40).args[0]
    mp_mj105 = H3MiniJerkGuide.execute(model=m_pika_full, guide_file=guide_v2_path, strength=1.05, bell_anneal=False, max_rel_norm=0.40).args[0]

    ms_pk = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    dino = DinoScorer(device=torch.device("cuda:0"))

    metrics_path = out_dir / "exp88_metrics.json"
    all_results: dict[str, Any] = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {
        "exp": "exp88_h3_hd768p_sweetspot_calibration", "calibration": {}, "scenes": {},
    }

    @torch.no_grad()
    def run_step1(mp, cond, seed: int) -> tuple[np.ndarray, np.ndarray, Any, float]:
        lat_i, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        g = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        n = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lat_o, _ = n_cs.SamplerCustomAdvanced.execute(noise=n, guider=g, sampler=samp_lcm, sigmas=sig_pika6, latent_image=lat_i).result
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mm.soft_empty_cache()
        imgs = vae_dec.decode(vae=vvae, samples=lat_o)[0][:LENGTH].detach().float().to("cuda:0")
        aud = n_aud.VAEDecodeAudio.execute(samples=lat_o, vae=avae).result[0]
        u8_raw = e83.tensor_to_u8(imgs)
        imgs_ab = vit16_seam_lift_torch(imgs, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
        u8_ab = e83.tensor_to_u8(imgs_ab)
        del lat_i, lat_o, imgs, imgs_ab
        mm.soft_empty_cache()
        return u8_raw, u8_ab, aud, dt

    def prep_158(u8_ab: np.ndarray, mode: str) -> np.ndarray:
        return e77.decimate_12fps_hold4_to_158f(u8_ab) if mode == "hold4" else e87.expand_24fps_hold2_to_158f(u8_ab)

    # ==================== PART A: SWEET-SPOT CALIBRATION ====================
    for pk, genre, seed, title in CAL_SCENES:
        mode = "hold4" if genre == "anime" else "hold2"
        mode_tag = "12fps hold=4" if mode == "hold4" else "24fps hold=2"
        sc87 = e87_metrics["scenes"][pk]
        burst = sc87["burst_frames"]
        bbox = tuple(sc87["bbox"])
        peak_f = int(sc87["peak_frame"])
        print(f"\n================ EXP 88 PART A [CAL] {pk} ({mode_tag}) | Mem={e63.check_ram_gb():.1f}G ================", flush=True)
        cond = torch.load(e87_dir / "hd_cond_cache" / f"{pk}.pt", map_location="cpu", weights_only=False)

        cal_arms: dict[str, Any] = {}
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        def rec_cal(ak: str, label: str, u8_arr: np.ndarray, aud_obj, wall_s: float, s2_s: float) -> None:
            mp4_p = vid_dir / f"hd768__cal_{pk}__{ak}.mp4"
            e83.write_mp4_crf(u8_arr, aud_obj, mp4_p, fps=FPS, crf=12)
            all36_p = all36_dir / f"exp88_cal_{pk}__{ak}__ALL36_cels.jpg"
            e80.save_all36_cels_sheet(u8_arr, all36_p, f"Exp 88 Cal [{pk}] · {label} ({wall_s:.1f}s)")
            seams = e82.measure_raw_brick_seams(u8_arr)
            m = e63.score_clip(u8_arr, burst, bbox, dino)
            m.update({
                "label": label, "mode": mode, "wall_s": round(wall_s, 2), "s2_s": round(s2_s, 2),
                "peak_frame": peak_f, "mp4_sky_s16": seams["sky_s16"],
                "mp4": f"exp88_h3_hd768p_sweetspot_calibration/videos/{mp4_p.name}",
                "all36_jpg": f"exp88_h3_hd768p_sweetspot_calibration/all36_sheets/{all36_p.name}",
            })
            cal_arms[ak] = m
            crop_rows.append((f"{label}\n{wall_s:.1f}s | CropL={m['crop_lapRMS']:.1f} | FullL={m['full_lapRMS']:.1f} | tCos={m['tCos']:.3f}", [Image.fromarray(u8_arr[i]).crop(bbox) for i in burst]))
            print(f"  [{ak:20s}] {wall_s:5.1f}s (S2={s2_s:4.1f}s) | CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} tCos={m['tCos']:.4f} s16={seams['sky_s16']:.3f}", flush=True)

        # 1. MiniJerk 0.65 -> 2s LCM 0.571
        _, u065_ab, aud065, dt065_s1 = run_step1(mp_mj065, cond, seed)
        u158 = prep_158(u065_ab, mode)
        u_out, dt_s2 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_cal("cal_mj065_lcm57", f"1. MiniJerk 0.65 -> 2s LCM 0.57 ({mode_tag})", u_out, aud065, dt065_s1 + dt_s2, dt_s2)
        del u065_ab, aud065, u158, u_out

        # 2 & 3. MiniJerk 0.85 Step-1 shared between (a) 3s LCM @ 0.65 and (b) GRAND STACK Binary 8-Tok Infill!
        _, u085_ab, aud085, dt085_s1 = run_step1(mp_mj085, cond, seed)
        u158_85 = prep_158(u085_ab, mode)
        bin_mask_85, _ = e87.build_auto_burst_token_mask_158f(u158_85, top_k_tokens=8)

        u_out, dt_s2 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158_85, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.65, 0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_cal("cal_mj085_lcm65", f"2. MiniJerk 0.85 -> 3s LCM 0.65 ({mode_tag})", u_out, aud085, dt085_s1 + dt_s2, dt_s2)
        del u_out

        u_out, dt_s2 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158_85, seed + 200, mode=mode,
            vid_bin_mask=bin_mask_85, sig_inpaint=torch.tensor([0.923077, 0.80, 0.571429]),
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_cal("cal_mj085_infill", f"3. GRAND STACK: MiniJerk 0.85 + Binary Infill ({mode_tag})", u_out, aud085, dt085_s1 + dt_s2, dt_s2)
        del u085_ab, aud085, u158_85, bin_mask_85, u_out

        # 4. MiniJerk 1.05 -> 2s LCM 0.571
        _, u105_ab, aud105, dt105_s1 = run_step1(mp_mj105, cond, seed)
        u158 = prep_158(u105_ab, mode)
        u_out, dt_s2 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_cal("cal_mj105_lcm57", f"4. MiniJerk 1.05 -> 2s LCM 0.57 ({mode_tag})", u_out, aud105, dt105_s1 + dt_s2, dt_s2)
        del u105_ab, aud105, u158, u_out

        crop_jpg = out_dir / f"exp88_cal_{pk}_burst_crop1to1.jpg"
        e63.save_strip_sheet(crop_rows, [f"f{f:02d}" for f in burst], crop_jpg, title=f"Exp 88 Sweet-Spot Cal · {title} · 1:1 448px", tw=340, th=340)
        all_results["calibration"][pk] = {
            "title": title, "genre": genre, "mode": mode, "seed": seed, "peak_frame": peak_f,
            "burst_frames": burst, "bbox": list(bbox),
            "crop_jpg": f"exp88_h3_hd768p_sweetspot_calibration/{crop_jpg.name}",
            "arms": cal_arms,
        }
        all_results["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
        metrics_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        gc.collect()
        mm.soft_empty_cache()

    # ==================== PART B: 4 BRAND-NEW EPIC HD SCENES ====================
    for sc in NEW_SCENES:
        pk = sc["key"]
        genre = sc["genre"]
        seed = sc["seed"]
        mode = "hold4" if genre == "anime" else "hold2"
        mode_tag = "12fps hold=4" if mode == "hold4" else "24fps hold=2"
        print(f"\n================ EXP 88 PART B [{genre.upper()}] {pk} (seed={seed}, {mode_tag}) | Mem={e63.check_ram_gb():.1f}G ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)

        u0_raw, u0_ab, aud0, dt_s1 = run_step1(m_pika_full, cond, seed)
        burst, bbox, peak_f = e87.auto_detect_burst_and_bbox(u0_raw)
        print(f"  Auto-detected peak_f={peak_f}, burst={burst}, bbox={bbox}", flush=True)

        scene_arms: dict[str, Any] = {}
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        def rec_sc(ak: str, label: str, u8_arr: np.ndarray, aud_obj, wall_s: float, s2_s: float, same_s1: bool = True) -> None:
            mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
            e83.write_mp4_crf(u8_arr, aud_obj, mp4_p, fps=FPS, crf=12)
            all36_p = all36_dir / f"exp88_{pk}__{ak}__ALL36_cels.jpg"
            e80.save_all36_cels_sheet(u8_arr, all36_p, f"Exp 88 [{pk}] · {label} ({wall_s:.1f}s) — ALL 36 CELS")
            seams = e82.measure_raw_brick_seams(u8_arr)
            m = e63.score_clip(u8_arr, burst, bbox, dino)
            faith = e81.compute_step1_faithfulness(u8_arr, u0_raw, burst, bbox, dino) if same_s1 else {"p1_full_L1": -1.0, "p1_crop_L1": -1.0, "p1_crop_dino_keep": -1.0}
            m.update(faith)
            m.update({
                "label": label, "mode": mode, "wall_s": round(wall_s, 2), "s2_s": round(s2_s, 2),
                "peak_frame": peak_f, "mp4_sky_s16": seams["sky_s16"],
                "mp4": f"exp88_h3_hd768p_sweetspot_calibration/videos/{mp4_p.name}",
                "all36_jpg": f"exp88_h3_hd768p_sweetspot_calibration/all36_sheets/{all36_p.name}",
            })
            scene_arms[ak] = m
            crop_rows.append((f"{label}\n{wall_s:.1f}s | CropL={m['crop_lapRMS']:.1f} | FullL={m['full_lapRMS']:.1f} | tCos={m['tCos']:.3f}", [Image.fromarray(u8_arr[i]).crop(bbox) for i in burst]))
            print(f"  [{ak:20s}] {wall_s:5.1f}s (S2={s2_s:4.1f}s) | CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} tCos={m['tCos']:.4f} s16={seams['sky_s16']:.3f}", flush=True)

        rec_sc("arm0_s1_raw", "0. Step-1 Pika 6s Raw", u0_raw, aud0, dt_s1, 0.0, same_s1=True)

        u158_s1 = prep_158(u0_ab, mode)
        u1, dt1 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158_s1, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_sc("arm1_exp83_lcm", f"1. Exp83 2s LCM K=3 ({mode_tag}) + AB", u1, aud0, dt_s1 + dt1, dt1, same_s1=True)
        del u1, u158_s1, u0_ab

        _, u_mj_ab, aud_mj, dt_mj_s1 = run_step1(mp_mj085, cond, seed)
        u158_mj = prep_158(u_mj_ab, mode)
        bin_mask_mj, _ = e87.build_auto_burst_token_mask_158f(u158_mj, top_k_tokens=8)

        u2, dt2 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158_mj, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_sc("arm2_mj085_lcm", f"2. MiniJerk 0.85 -> 2s LCM ({mode_tag}) + AB", u2, aud_mj, dt_mj_s1 + dt2, dt2, same_s1=False)
        del u2

        u3, dt3 = e87.run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u158_mj, seed + 200, mode=mode,
            vid_bin_mask=bin_mask_mj, sig_inpaint=torch.tensor([0.923077, 0.80, 0.571429]),
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec_sc("arm3_mj085_infill", f"3. GRAND STACK: MiniJerk 0.85 + Infill ({mode_tag})", u3, aud_mj, dt_mj_s1 + dt3, dt3, same_s1=False)
        del u3, u_mj_ab, aud_mj, u158_mj, bin_mask_mj, u0_raw, aud0

        crop_jpg = out_dir / f"exp88_{pk}_burst_crop1to1.jpg"
        e63.save_strip_sheet(crop_rows, [f"f{f:02d}" for f in burst], crop_jpg, title=f"Exp 88 [{genre.upper()}] {sc['title']} ({mode_tag}) · 1:1 448px", tw=340, th=340)
        all_results["scenes"][pk] = {
            "title": sc["title"], "genre": genre, "mode": mode, "seed": seed, "peak_frame": peak_f,
            "burst_frames": burst, "bbox": list(bbox),
            "crop_jpg": f"exp88_h3_hd768p_sweetspot_calibration/{crop_jpg.name}",
            "arms": scene_arms,
        }
        all_results["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
        metrics_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        gc.collect()
        mm.soft_empty_cache()

    print(f"\n=== EXP 88 COMPLETE in {time.perf_counter() - t0_all:.1f}s -> {out_dir} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 88: Native HD Sweet-Spot Calibration + 4 More Epic Scenes")
    parser.add_argument("--stage", choices=["encode", "run"], required=True)
    args_cli = parser.parse_args()
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp88_h3_hd768p_sweetspot_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args_cli.stage == "encode":
        stage_encode(out_dir)
    else:
        stage_run(out_dir)


if __name__ == "__main__":
    main()
