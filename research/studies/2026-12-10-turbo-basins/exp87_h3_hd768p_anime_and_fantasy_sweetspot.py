#!/usr/bin/env python3
"""Exp 87: Native HD 1280x704 Multi-Genre Sweet-Spot Suite (4 Anime Action + 2 Over-the-Top Live-Action Fantasy!).

Stress-tests our Exp 83 + Exp 84 hero stack across 6 brand-new, high-motion Native HD 1280x704
scenes (73f @ 24fps w/ untouched native audio!) to lock down exact production sweet-spot defaults
for BOTH Anime (`hold=4` 12fps on twos) AND Over-the-Top Live-Action Fantasy (`hold=2` FULL 24fps
on exact legal 158f = 17*9+5 with K=3 Fine-Band Splice t_scale=0.50!):

4 Brand-New High-Action Anime Scenes:
  1. `anime_valkyrie_spear_dive`   (s8701) — Winged cyber-valkyrie corkscrew diving & hurling electric-blue spear
  2. `anime_kitsune_fire_fan_spin` (s8702) — Silver-tailed kitsune shrine dancer spinning blazing crimson fans
  3. `anime_mecha_pilot_grapple`   (s8703) — 90s cel-anime rooftop dash firing twin grappling hooks past explosions
  4. `anime_brawler_alley_uppercut`(s8704) — Neon rain back-alley tornado kick into dragon uppercut w/ shockwaves

2 Brand-New Over-the-Top Live-Action Fantasy Scenes:
  5. `live_sorcerer_dragon_portal`   (s8705) — 35mm IMAX armored battle-mage casting fire vortex as obsidian dragon swoops
  6. `live_elf_blade_waterfall_leap` (s8706) — 35mm fantasy silver-armored elf corkscrew leaping over glowing waterfall w/ rune blades

Arms per scene (all on single loaded Pika int8 UNet -> zero UNet swaps, RAM-safe!):
  - arm0_s1_raw          : Baseline 1-Stage HD Pika 6s Raw (~41s)
  - arm1_exp83_lcm       : Exp 83 Hero — 2-Step LCM K=3 (Anime: hold=4 12fps | Live: hold=2 FULL 24fps!) + AntiBrick (~72s)
  - arm2_exp84_burst_fix : Exp 84 Arm 2 — Auto Binary 0/1 8-Worst-4f-Token Infill (0.923->0.571) -> Polish + AntiBrick (~106s)
  - arm3_exp84_minijerk  : Exp 84 Arm 5 — Step-1 Pika + 4.1MB MiniJerkGuide v2 -> 2-Step LCM K=3 + AntiBrick (~71s)
  (+ Bonus arm4_live_hold4_12fps on Scene 5 to directly verify hold=2 24fps vs hold=4 12fps on live-action!)

Stages:
  --stage encode : Load Qwen3-VL-32B NVFP4 AWQ once on GPU 1, cache all 6 HD prompt embeddings, exit cleanly.
  --stage run    : Load Pika HD int8 + Video/Audio VAEs once on GPU 1, render all 6 scenes + ALL-36 cel sheets +
                   auto-detected peak-burst 1:1 crops + CRF-12 MP4s w/ native audio + JSON metrics!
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
import exp84_h3_hd768p_auto_limb_eradicator as e84  # noqa: E402

import comfy.model_management as mm  # noqa: E402
import comfy.nested_tensor  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_audio as n_aud  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH, HEIGHT, LENGTH, FPS = 1280, 704, 73, 24
PIKA_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"

SCENES: list[dict[str, Any]] = [
    {
        "key": "anime_valkyrie_spear_dive",
        "genre": "anime",
        "seed": 8701,
        "title": "Anime 1 · Cyber-Valkyrie Corkscrew Spear Dive",
        "prompt": (
            "High-budget Japanese 2D anime sakuga action sequence, crisp cel-shaded ink lineart, dramatic rainstorm "
            "at night around a gothic cathedral spire. An armored valkyrie warrior with braided white hair, sleek "
            "cobalt-and-silver full battle armor, flowing cape, and glowing holographic mechanical wings launches off "
            "a stone gargoyle into an explosive 360-degree mid-air corkscrew dive toward the camera, spinning and "
            "hurling a crackling electric-blue energy spear that shatters a giant stained-glass window into rainbow "
            "shards and lightning arcs. Dynamic tracking camera, thunder crack and shattering glass audio, crisp fluid animation."
        ),
    },
    {
        "key": "anime_kitsune_fire_fan_spin",
        "genre": "anime",
        "seed": 8702,
        "title": "Anime 2 · Kitsune Flame-Fan Tornado Spin",
        "prompt": (
            "High-budget theatrical Japanese 2D anime sakuga sequence at golden autumn sunset in a Kyoto mountain "
            "shrine courtyard. A silver-haired kitsune shrine guardian in ornate white-and-crimson layered kimono robes, "
            "full dark hakama trousers, fox ears, and three flowing silver-tipped fox tails leaps into the air and "
            "executes a blistering tornado spin, sweeping twin giant crimson iron war-fans that ignite concentric "
            "ribbons of golden fire and whirl hundreds of glowing autumn maple leaves around the stone courtyard. "
            "Sharp cel ink lines, warm sunset rim light, roaring wind and flame whoosh audio."
        ),
    },
    {
        "key": "anime_mecha_pilot_grapple",
        "genre": "anime",
        "seed": 8703,
        "title": "Anime 3 · 90s Cel-Anime Pilot Grapple Vault",
        "prompt": (
            "Classic 1990s high-budget hand-drawn Japanese cel anime movie action cut, sharp ink outlines and crisp "
            "cel shading. A determined young pilot wearing a crimson flight jacket, dark utility trousers, combat boots, "
            "and aviator goggles sprints full-speed across a collapsing steel suspension bridge at dusk, vaulting over "
            "an orange blast wave in a clean athletic somersault while firing twin steel grappling cables that whip "
            "skyward toward a towering white mecha silhouette in the smoky sky. Flying sparks, crisp dynamic motion, "
            "metallic cable snap and distant explosion audio."
        ),
    },
    {
        "key": "anime_brawler_alley_uppercut",
        "genre": "anime",
        "seed": 8704,
        "title": "Anime 4 · Neon Alley Tornado Kick & Dragon Uppercut",
        "prompt": (
            "High-budget modern Japanese 2D anime martial-arts sakuga cut in a rain-drenched neon Tokyo back alley "
            "at night, razor-sharp cel linework. A lean martial artist in a sleeveless charcoal gi jacket, full black "
            "training pants, and glowing golden fist wraps pivots cleanly through rain puddles, unleashing a blistering "
            "spinning aerial tornado kick followed immediately by a rising golden dragon uppercut that blasts a visible "
            "circular shockwave ring of glowing mist and flying raindrops across the brick alley walls. Crisp impactful "
            "animation, punch impact boom and rain hiss audio."
        ),
    },
    {
        "key": "live_sorcerer_dragon_portal",
        "genre": "live_fantasy",
        "seed": 8705,
        "title": "Live Fantasy 1 · Volcanic Sorcerer Vortex & Swooping Dragon",
        "prompt": (
            "Over-the-top Hollywood 35mm IMAX live-action high-fantasy epic film shot, rich cinematic lighting, crisp "
            "shutter detail. On a jagged volcanic basalt cliff above rivers of glowing magma under storm clouds, a "
            "battle-scarred sorcerer in intricately engraved obsidian-and-bronze plate armor and tattered crimson cloak "
            "spins dynamically and hurls a blinding twin-ring arcane fire-and-lightning vortex from his staff as a "
            "colossal winged obsidian dragon swoops low directly behind him, blasting torrents of glowing embers, sparks, "
            "and swirling volcanic ash across the camera lens. Sweeping anamorphic camera, thunderous dragon roar and "
            "crackling arcane fire audio."
        ),
    },
    {
        "key": "live_elf_blade_waterfall_leap",
        "genre": "live_fantasy",
        "seed": 8706,
        "title": "Live Fantasy 2 · Silver Elf Corkscrew Leap Over Glowing Waterfall",
        "prompt": (
            "Over-the-top Hollywood 35mm live-action high-fantasy blockbuster action shot, sharp cinematic shutter, "
            "lush enchanted canyon at twilight. An agile elven warrior in gleaming silver-and-emerald full filigree "
            "plate armor, dark leather leggings, and flowing emerald cloak springs off a mossy cliff boulder into an "
            "acrobatic mid-air corkscrew leap directly across a colossal bioluminescent turquoise waterfall, slashing "
            "twin blazing emerald rune swords in glowing spiral arcs that cleave exploding curtains of sunlit water "
            "spray and levitating crystal shards. Dynamic tracking shot, rushing waterfall roar and singing blade hum audio."
        ),
    },
]


def expand_24fps_hold2_to_158f(u8_73: np.ndarray) -> np.ndarray:
    """Live-Action FULL 24fps Stage-2 Prep: 73 unique frames x hold=2 = 146f -> pad 12f tail -> exact legal 158f!
    Cuts H3's 4f temporal VAE compression in HALF (only 2 real frames per 4f token) while preserving 100% smooth 24fps!"""
    frames = []
    for i in range(73):
        f = u8_73[min(len(u8_73) - 1, i)]
        frames.append(f)
        frames.append(f)
    while len(frames) < 158:
        frames.append(u8_73[min(len(u8_73) - 1, 72)])
    return np.stack(frames, axis=0)


def recover_158f_hold2_to_73f_24fps(u8_dec: np.ndarray) -> np.ndarray:
    """Recover 73 unique, full-24fps crisp frames from 158f hold=2 output (100% synced to Step-1 native 24fps audio!)."""
    n = len(u8_dec)
    return np.stack([u8_dec[min(n - 1, 2 * i)] for i in range(73)], axis=0)


def build_auto_burst_token_mask_158f(u8_158: np.ndarray, top_k_tokens: int = 8) -> torch.Tensor:
    """100% programmatic Binary 0/1 latent token mask [1, 1, 47, 44, 80] for ANY 158f dilated input (hold=4 OR hold=2!).
    Computes motion+jerk inside each of H3's 47 temporal VAE tokens (1,4,4,4,4 pattern), auto-skips crisp 1f
    singleton anchors (k % 5 == 0) as clean t=0.999 waypoints, and picks the top-K worst 4f-compressed tokens!"""
    fpt = (1, 4, 4, 4, 4)
    n_tok = 47
    tok_scores = np.zeros(n_tok, dtype=np.float32)
    f_cursor = 0
    for k in range(n_tok):
        span = fpt[k % 5]
        a = min(len(u8_158) - 1, f_cursor)
        b = min(len(u8_158), f_cursor + span)
        f_cursor += span
        if k % 5 == 0 or k < 2 or k >= n_tok - 4:
            tok_scores[k] = -1.0  # ALWAYS preserve crisp 1f singletons & boundary anchors!
            continue
        f_prev = u8_158[max(0, a - 1)].astype(np.float32)
        f_mid = u8_158[min(len(u8_158) - 1, (a + b) // 2)].astype(np.float32)
        f_next = u8_158[min(len(u8_158) - 1, b)].astype(np.float32)
        mot = 0.5 * (np.abs(f_mid - f_prev).mean() + np.abs(f_next - f_mid).mean())
        jerk = np.abs(f_mid - 0.5 * (f_prev + f_next)).mean()
        tok_scores[k] = float(mot + 1.5 * jerk)

    order = np.argsort(-tok_scores)
    chosen = [int(k) for k in order[:top_k_tokens] if tok_scores[k] > 0.0]
    mask = torch.zeros((1, 1, n_tok, HEIGHT // 16, WIDTH // 16), dtype=torch.float32)
    for k in chosen:
        mask[:, :, k] = 1.0
    return mask, sorted(chosen)


def auto_detect_burst_and_bbox(u8_73: np.ndarray) -> tuple[list[int], tuple[int, int, int, int], int]:
    """Automatically locate the hottest 6-cel (12-frame) action window & centered 448x448 crop box from Step-1 motion!"""
    diffs = np.abs(u8_73[1:].astype(np.float32) - u8_73[:-1].astype(np.float32)).mean(axis=-1)  # [72, H, W]
    frame_e = diffs.mean(axis=(1, 2))
    # Smooth over 10-frame window to find peak action center (avoiding first/last 6 frames)
    win = np.convolve(frame_e, np.ones(10) / 10.0, mode="same")
    win[:10] = -1.0
    win[-12:] = -1.0
    peak_f = int(np.argmax(win))
    peak_even = max(10, min(58, (peak_f // 2) * 2))
    burst = [peak_even - 4, peak_even - 2, peak_even, peak_even + 2, peak_even + 4, peak_even + 6]
    burst = [max(0, min(72, f)) for f in burst]

    # Spatial motion centroid across the burst window -> 448x448 crop
    heat = diffs[max(0, burst[0]) : min(72, burst[-1] + 1)].mean(axis=0)  # [H, W]
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    w = np.maximum(heat - np.percentile(heat, 75), 0.0)
    if float(w.sum()) < 1e-3:
        cx, cy = WIDTH // 2, HEIGHT // 2
    else:
        cx = int(round(float((xs * w).sum() / w.sum())))
        cy = int(round(float((ys * w).sum() / w.sum())))
    sz = 448
    x1 = max(0, min(WIDTH - sz, cx - sz // 2))
    y1 = max(0, min(HEIGHT - sz, cy - sz // 2))
    return burst, (x1, y1, x1 + sz, y1 + sz), peak_even


@torch.no_grad()
def run_stage2_158f(
    mp_k3,
    mp_stock,
    cond,
    vvae,
    motion_mod,
    u8_158_in: np.ndarray,
    seed: int,
    mode: str,  # "hold4" or "hold2"
    vid_bin_mask: torch.Tensor | None,
    sig_inpaint: torch.Tensor | None,
    sig_polish_p1: torch.Tensor,
    sig_polish_p2: torch.Tensor,
) -> tuple[np.ndarray, float]:
    """Unified Native Binary 0/1 Inpaint + 2-Step LCM K=3 Stage-2 + Float32 H3AntiBrickVAEDecode for hold=4 & hold=2!"""
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()
    n_v2v = motion_mod.H3V2VInit()
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]

    p1_t = torch.from_numpy(u8_158_in).to(torch.float32).div_(255.0)
    vlat = vae_enc.encode(vae=vvae, pixels=p1_t)[0]
    del p1_t
    v2v = n_v2v.build(samples=vlat)[0]
    del vlat

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if sig_inpaint is not None and vid_bin_mask is not None:
        aud_ones = torch.ones_like(v2v["samples"].tensors[1], dtype=torch.float32)
        v2v_masked = {
            "samples": v2v["samples"],
            "noise_mask": comfy.nested_tensor.NestedTensor((vid_bin_mask.cpu().float().contiguous(), aud_ones)),
        }
        g_in = n_cs.BasicGuider.execute(model=mp_k3, conditioning=cond).result[0]
        n_in = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        lat_mid, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=n_in, guider=g_in, sampler=samp_lcm, sigmas=sig_inpaint, latent_image=v2v_masked
        ).result
        del v2v_masked, v2v, aud_ones
        lat_for_1b = {"samples": lat_mid["samples"]}
        del lat_mid
        n_1b = n_cs.DisableNoise.execute().result[0]
    else:
        lat_for_1b = v2v
        n_1b = n_cs.RandomNoise.execute(noise_seed=seed).result[0]

    g1 = n_cs.BasicGuider.execute(model=mp_k3, conditioning=cond).result[0]
    lat_p1, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=n_1b, guider=g1, sampler=samp_lcm, sigmas=sig_polish_p1, latent_image=lat_for_1b
    ).result
    del lat_for_1b

    g2 = n_cs.BasicGuider.execute(model=mp_stock, conditioning=cond).result[0]
    n_dis2 = n_cs.DisableNoise.execute().result[0]
    lat_p2, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=n_dis2, guider=g2, sampler=samp_lcm, sigmas=sig_polish_p2, latent_image=lat_p1
    ).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del lat_p1

    mm.soft_empty_cache()
    imgs = vae_dec.decode(vae=vvae, samples=lat_p2)[0]
    del lat_p2
    n_dec = int(imgs.shape[0])
    if mode == "hold4":
        idx = []
        for i in range(36):
            c = min(n_dec - 1, i * 4 + 2)
            idx.extend([c, c])
        idx.append(min(n_dec - 1, 36 * 4 + 1))
    else:
        idx = [min(n_dec - 1, 2 * i) for i in range(LENGTH)]
    imgs_73 = imgs[torch.tensor(idx[:LENGTH], dtype=torch.long, device=imgs.device)].detach().float().to("cuda:0")
    del imgs
    imgs_ab = vit16_seam_lift_torch(imgs_73, patch=16, radius=6, tau=0.055, passes=2, seam_smooth=0.25)
    u8_73 = imgs_ab.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).cpu().numpy()
    del imgs_73, imgs_ab
    mm.soft_empty_cache()
    return u8_73, dt


def stage_encode(out_dir: Path) -> None:
    models_root = env_path("DETANGLE_MODELS_ROOT")
    cond_dir = out_dir / "hd_cond_cache"
    cond_dir.mkdir(parents=True, exist_ok=True)
    missing = [s for s in SCENES if not (cond_dir / f"{s['key']}.pt").is_file()]
    if not missing:
        print("All 6 Exp 87 prompt embeddings already cached!")
        return

    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print(f"Loading Qwen3-VL-32B NVFP4 AWQ on GPU 1 to encode {len(missing)} scenes...", flush=True)
    t0 = time.perf_counter()
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        for s in missing:
            c, _ = MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=None, prompt=s["prompt"], width=WIDTH, height=HEIGHT, length=LENGTH
            ).result
            torch.save(c, cond_dir / f"{s['key']}.pt")
            print(f"  [COND] Cached {s['key']}.pt ({s['genre']})", flush=True)
    print(f"Encoded {len(missing)} scenes in {time.perf_counter() - t0:.1f}s!", flush=True)


def stage_run(out_dir: Path) -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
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

    print(f"[SYS] Loading Pika HD int8 + Video/Audio VAEs on GPU 1 | Mem={e63.check_ram_gb():.1f}G", flush=True)
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))
    vae_dec = core_nodes.VAEDecode()

    base_model = comfy.sd.load_diffusion_model(unet_path)
    sd_pika = comfy.utils.load_torch_file(pika_full_path)
    m_pika_full, _ = comfy.sd.load_lora_for_models(base_model, None, sd_pika, 1.0, 0.0)
    del sd_pika, base_model
    gc.collect()

    mp_k3 = e77.attach_k3_clock_and_damped_rys(m_pika_full, t_scale=0.50, keep_fine_bands=3, handoff_sigma=0.332, rys_alpha=0.0)
    mp_pika_guided = H3MiniJerkGuide.execute(model=m_pika_full, guide_file=guide_v2_path, strength=0.85, bell_anneal=False, max_rel_norm=0.40).args[0]

    ms_pk = m_pika_full.get_model_object("model_sampling")
    sig_pika6 = render_mod.stage_sigmas(ms_pk, "manual", PIKA_SIGMAS, 6)
    samp_lcm = n_cs.KSamplerSelect.execute(sampler_name="lcm").result[0]
    dino = DinoScorer(device=torch.device("cuda:0"))

    metrics_path = out_dir / "exp87_metrics.json"
    all_results: dict[str, Any] = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {"exp": "exp87_h3_hd768p_anime_and_fantasy_sweetspot", "scenes": {}}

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

    for sc in SCENES:
        pk = sc["key"]
        genre = sc["genre"]
        seed = sc["seed"]
        mode = "hold4" if genre == "anime" else "hold2"
        mode_tag = "12fps hold=4" if mode == "hold4" else "24fps hold=2"

        print(f"\n================ EXP 87 [{genre.upper()}] {pk} (seed={seed}, {mode_tag}) | Mem={e63.check_ram_gb():.1f}G ================", flush=True)
        cond = torch.load(cond_dir / f"{pk}.pt", map_location="cpu", weights_only=False)

        # Arm 0: Baseline Step-1 Pika 6s Raw (+ AntiBrick copy ready for Stage-2 input!)
        u0_raw, u0_ab, aud0, dt_s1 = run_step1(m_pika_full, cond, seed)
        burst, bbox, peak_f = auto_detect_burst_and_bbox(u0_raw)
        print(f"  Auto-detected peak_f={peak_f}, burst={burst}, bbox={bbox}", flush=True)

        u8_158_s1 = e77.decimate_12fps_hold4_to_158f(u0_ab) if mode == "hold4" else expand_24fps_hold2_to_158f(u0_ab)
        bin_mask, chosen_toks = build_auto_burst_token_mask_158f(u8_158_s1, top_k_tokens=8)
        print(f"  Auto Binary 0/1 4f-Burst tokens selected ({len(chosen_toks)}): {chosen_toks}", flush=True)

        scene_arms: dict[str, Any] = {}
        crop_rows: list[tuple[str, list[Image.Image]]] = []

        def rec(ak: str, label: str, u8_arr: np.ndarray, aud_obj, wall_s: float, s2_s: float, same_s1: bool = True) -> None:
            mp4_p = vid_dir / f"hd768__{pk}__{ak}.mp4"
            e83.write_mp4_crf(u8_arr, aud_obj, mp4_p, fps=FPS, crf=12)
            all36_p = all36_dir / f"exp87_{pk}__{ak}__ALL36_cels.jpg"
            e80.save_all36_cels_sheet(u8_arr, all36_p, f"Exp 87 [{pk}] · {label} ({wall_s:.1f}s) — ALL 36 CELS")
            seams = e82.measure_raw_brick_seams(u8_arr)
            m = e63.score_clip(u8_arr, burst, bbox, dino)
            faith = e81.compute_step1_faithfulness(u8_arr, u0_raw, burst, bbox, dino) if same_s1 else {"p1_full_L1": -1.0, "p1_crop_L1": -1.0, "p1_crop_dino_keep": -1.0}
            m.update(faith)
            m.update({
                "label": label,
                "mode": mode,
                "mp4": f"exp87_h3_hd768p_anime_and_fantasy_sweetspot/videos/{mp4_p.name}",
                "all36_jpg": f"exp87_h3_hd768p_anime_and_fantasy_sweetspot/all36_sheets/{all36_p.name}",
                "mp4_sky_s16": seams["sky_s16"],
                "wall_s": round(wall_s, 2),
                "s2_s": round(s2_s, 2),
                "peak_frame": peak_f,
            })
            scene_arms[ak] = m
            crop_rows.append((f"{label}\n{wall_s:.1f}s | CropL={m['crop_lapRMS']:.1f} | tCos={m['tCos']:.3f} | Keep={m['p1_crop_dino_keep']:.3f}", [Image.fromarray(u8_arr[i]).crop(bbox) for i in burst]))
            print(f"  [{ak:24s}] {wall_s:5.1f}s (S2={s2_s:4.1f}s) | CropL={m['crop_lapRMS']:5.2f} FullL={m['full_lapRMS']:5.2f} tCos={m['tCos']:.4f} Keep={m['p1_crop_dino_keep']:.4f} s16={seams['sky_s16']:.3f}", flush=True)

        rec("arm0_s1_raw", "0. Step-1 Pika 6s Raw", u0_raw, aud0, dt_s1, 0.0, same_s1=True)

        # Arm 1: Exp 83 Hero (2-Step LCM K=3 @ 0.571 -> 0.333 -> 0.0 + AntiBrick, hold=4 for Anime / hold=2 24fps for Live!)
        u1, dt1 = run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_s1, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec("arm1_exp83_lcm", f"1. Exp83 2s LCM K=3 ({mode_tag}) + AB", u1, aud0, dt_s1 + dt1, dt1, same_s1=True)
        del u1

        # Arm 2: Exp 84 Arm 2 (Auto Binary 0/1 8-Worst-4f-Token Infill 0.923->0.571 -> Polish + AntiBrick!)
        u2, dt2 = run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_s1, seed + 200, mode=mode,
            vid_bin_mask=bin_mask, sig_inpaint=torch.tensor([0.923077, 0.80, 0.571429]),
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec("arm2_exp84_burst_fix", f"2. Exp84 Binary 8-Tok Infill ({mode_tag}) + AB", u2, aud0, dt_s1 + dt2, dt2, same_s1=True)
        del u2

        # Bonus on Live Fantasy Scene 1: directly test hold=4 12fps vs hold=2 24fps on the EXACT same Step-1!
        if pk == "live_sorcerer_dragon_portal":
            u158_h4 = e77.decimate_12fps_hold4_to_158f(u0_ab)
            u4_h4, dt4_h4 = run_stage2_158f(
                mp_k3, m_pika_full, cond, vvae, motion_mod, u158_h4, seed + 200, mode="hold4",
                vid_bin_mask=None, sig_inpaint=None,
                sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
            )
            rec("arm4_live_hold4_12fps", "4. Live Control: Anime 12fps hold=4 + AB", u4_h4, aud0, dt_s1 + dt4_h4, dt4_h4, same_s1=True)
            del u158_h4, u4_h4

        del u8_158_s1, u0_ab

        # Arm 3: Exp 84 Arm 5 (Step-1 Pika + 4.1MB MiniJerkGuide v2 -> 2-Step LCM K=3 + AntiBrick!)
        u3_raw, u3_ab, aud3, dt3_s1 = run_step1(mp_pika_guided, cond, seed)
        u8_158_s3 = e77.decimate_12fps_hold4_to_158f(u3_ab) if mode == "hold4" else expand_24fps_hold2_to_158f(u3_ab)
        u3, dt3_s2 = run_stage2_158f(
            mp_k3, m_pika_full, cond, vvae, motion_mod, u8_158_s3, seed + 200, mode=mode,
            vid_bin_mask=None, sig_inpaint=None,
            sig_polish_p1=torch.tensor([0.571429, 0.333333]), sig_polish_p2=torch.tensor([0.333333, 0.0]),
        )
        rec("arm3_exp84_minijerk", f"3. Exp84 Pika+MiniJerk v2 -> LCM ({mode_tag})", u3, aud3, dt3_s1 + dt3_s2, dt3_s2, same_s1=False)
        del u3_raw, u3_ab, aud3, u8_158_s3, u3, u0_raw, aud0

        crop_jpg = out_dir / f"exp87_{pk}_burst_crop1to1.jpg"
        e63.save_strip_sheet(crop_rows, [f"f{f:02d}" for f in burst], crop_jpg, title=f"Exp 87 [{genre.upper()}] {sc['title']} ({mode_tag}) · 1:1 448px Peak-Burst Microscope", tw=340, th=340)

        all_results["scenes"][pk] = {
            "title": sc["title"],
            "genre": genre,
            "mode": mode,
            "seed": seed,
            "peak_frame": peak_f,
            "burst_frames": burst,
            "bbox": list(bbox),
            "crop_jpg": f"exp87_h3_hd768p_anime_and_fantasy_sweetspot/{crop_jpg.name}",
            "arms": scene_arms,
        }
        all_results["elapsed_s"] = round(time.perf_counter() - t0_all, 1)
        metrics_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        gc.collect()
        mm.soft_empty_cache()

    print(f"\n=== EXP 87 ALL 6 SCENES COMPLETE in {time.perf_counter() - t0_all:.1f}s -> {out_dir} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 87: Native HD Anime + Live-Action Fantasy Sweet-Spot Suite")
    parser.add_argument("--stage", choices=["encode", "run"], required=True)
    args_cli = parser.parse_args()
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp87_h3_hd768p_anime_and_fantasy_sweetspot"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args_cli.stage == "encode":
        stage_encode(out_dir)
    else:
        stage_run(out_dir)


if __name__ == "__main__":
    main()
