#!/usr/bin/env python3
"""Exp 85B: Ideogram 4.6 Layered-Reference Frame Cleaner (`janky_t` LAST + Char Sheet + Clean BG Plate).

Tests Dylan's layered-reference stabilization theme on Rooftop Kunoichi HD (1280x704):
    image 1 = Character Sheet Reference (clean multi-view design sheet)
    image 2 = Clean Background Plate Reference (empty rainy neon rooftop, pixel-aligned)
    image 3 = Good Prior Frame (clean_{t-1})
    image 4 = Next Degraded Frame (janky_{t+1})  [trajectory lookahead]
    image 5 = Current Frame To Be Fixed (janky_t) [LAST / dominant Ideogram 4.6 MRoPE slot!]

Uses EXACT official ComfyUI Ideogram 4.6 Edit settings + native `instruction_caption` JSON `type`
tags discovered in Exp 85 (`character_reference:character_modify`, `background_reference`,
`object_reference:object_same`, `layout_reference`, `style_reference`, `color_palette`) with
ZERO per-frame VLM!

Stages (RAM-safe on Blackforge):
  --stage encode         : Load Qwen3-VL-8B BF16 once, encode asset + cleaner prompts, exit cleanly.
  --stage make_assets    : Generate `kunoichi_char_sheet.png` + `kunoichi_bg_plate.png` (for visual check!).
  --stage render_cleaner : Run 6-arm f32 matrix + 3-step closed-loop AR chains (12s Native & 4s Turbo R4).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from moss_turbo_pipe import env_path


WIDTH = 1280
HEIGHT = 704
SEED_MAIN = 4242


def minify_instruction(
    high_level: str,
    content_change: list[dict[str, str]],
    content_same: list[dict[str, str]],
    style_change: list[dict[str, str]],
    style_same: list[dict[str, str]],
) -> str:
    caption = {
        "instruction_caption": {
            "high_level_instruction": high_level,
            "content_change_instructions": content_change,
            "content_that_stay_the_same": content_same,
            "style_change_instructions": style_change,
            "style_that_stay_the_same": style_same,
        }
    }
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


# ==================== ASSET GENERATION PROMPTS (Prototype of Reference Maker Agent) ====================

# Input refs: [image 1 = arm2_f20 (sharp close-medium face/outfit), image 2 = raw_f00 (full-body standing)]
PROMPT_MAKE_CHAR_SHEET = minify_instruction(
    high_level=(
        "Create a clean 2D anime character reference turnaround sheet on a plain solid light-gray studio background "
        "showing the exact female kunoichi character from image 1 and image 2 in three full-body standing views "
        "(front view, side profile view, back view) plus one close-up face portrait on the right."
    ),
    content_change=[
        {
            "type": "layout_reference",
            "desc": (
                "Arrange four clean, non-overlapping orthographic studio views side by side on a flat neutral light-gray "
                "background: full-body front view, full-body side view, full-body back view showing the black katana "
                "scabbard, and a crisp upper-body portrait close-up."
            ),
        },
        {
            "type": "background_reference",
            "desc": "Replace the dark rainy rooftop background completely with a clean, flat, evenly lit light-gray character-sheet background with no neon lights or scenery.",
        },
    ],
    content_same=[
        {
            "type": "character_reference:character_same",
            "desc": (
                "Preserve the exact character identity and outfit from image 1 and image 2: short silver-white bob hair "
                "with blunt bangs, pale skin, red-amber eyes, dark navy short kimono top with white inner collar and wide "
                "sleeves, crimson red waist sash tied neatly, dark navy compression shorts, black thigh-high boots/socks "
                "with double black upper-thigh straps, fingerless hand wraps, and a single katana scabbard with gold cap."
            ),
        }
    ],
    style_change=[],
    style_same=[
        {
            "type": "style_reference",
            "desc": "Crisp, high-definition Japanese 2D anime cel-shaded production model sheet with clean sharp ink outlines and flat even lighting matching image 1.",
        }
    ],
)

# Input ref: [image 1 = raw_f00 (full rooftop framing)]
PROMPT_MAKE_BG_PLATE = minify_instruction(
    high_level=(
        "Remove the character completely from image 1 to produce a clean, empty rainy night Tokyo rooftop background plate "
        "with crisp anime background art, preserving every architectural element, railing, neon sign, skyscraper, and lighting."
    ),
    content_change=[
        {
            "type": "object_reference:object_remove",
            "desc": (
                "Completely erase the silver-haired character in the center of the rooftop and cleanly reconstruct the "
                "continuous metal safety railing, wet concrete rooftop floor with subtle neon reflections, and distant "
                "illuminated city skyline behind where she stood."
            ),
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": (
                "Keep the exact pixel-aligned camera angle, horizon line, dark rainy night sky, falling rain streaks, "
                "glowing pink-orange Japanese neon sign on the far left, twin red-lit dark skyscrapers, glowing cyan "
                "billboard on the right, gray metal AC units on the right foreground, and metal rooftop railing from image 1."
            ),
        },
        {
            "type": "layout_reference",
            "desc": "Keep the exact composition, perspective geometry, and placement of all buildings, railings, and signs from image 1.",
        },
    ],
    style_change=[],
    style_same=[
        {
            "type": "style_reference",
            "desc": "Match the crisp Japanese 2D anime background painting style and nocturnal neon color palette of image 1.",
        },
        {
            "type": "color_palette",
            "desc": "Keep the exact deep navy night sky, slate grays, warm pink-orange left neon glow, and cyan right billboard light from image 1.",
        },
    ],
)


# ==================== LAYERED-REFERENCE CLEANER PROMPTS (0 PER-FRAME VLM, NATIVE IG4.6 TYPE TAGS!) ====================

# Arm 1: 3-Ref janky_t-LAST Ablation: [image 1 = clean_{t-1}, image 2 = janky_{t+1}, image 3 = janky_t (TARGET!)]
PROMPT_3REF_JANKYLAST_GENERIC = minify_instruction(
    high_level=(
        "Restore and clean image 3 (the target degraded video frame) into a crisp, anatomically accurate video frame "
        "matching the sharp visual fidelity, character identity, and clean rendering of image 1 (the good prior frame), "
        "while preserving image 3's exact motion pose progressing smoothly between image 1 and image 2 (the next degraded frame)."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Repair the moving subject in image 3 into a clean, sharp, anatomically coherent figure matching the "
                "identity, proportions, and sharp detail of image 1. Eliminate all motion smear, temporal ghosting, "
                "detached or duplicated floating limbs, blurred extremities, and compression artifacts in image 3 so "
                "limb positions follow a physically continuous trajectory from image 1 through image 3 toward image 2."
            ),
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": "Keep the exact background scenery, architecture, lighting, and camera alignment of image 3 consistent with image 1.",
        },
        {
            "type": "layout_reference",
            "desc": "Preserve the exact framing, subject position, dynamic effects, and motion pose timing of image 3 (NOT copying image 1's earlier pose or image 2's later pose).",
        },
    ],
    style_change=[
        {
            "type": "style_reference",
            "desc": "Upgrade the blurry, smeared, temporally degraded quality of image 3 to the crisp, sharp, artifact-free visual fidelity of image 1.",
        }
    ],
    style_same=[
        {
            "type": "color_palette",
            "desc": "Match the exact color palette, exposure, contrast, and lighting tone of image 1.",
        }
    ],
)

# Arm 2/4/5 (HERO!): 5-Ref Layered Stack (janky_t LAST!):
#   image 1 = Character Sheet Reference
#   image 2 = Clean Background Plate Reference
#   image 3 = Good Prior Frame (clean_{t-1})
#   image 4 = Next Degraded Frame (janky_{t+1}) [trajectory lookahead]
#   image 5 = Current Degraded Frame To Be Fixed (janky_t) [LAST / target!]
PROMPT_5REF_LAYERED_GENERIC = minify_instruction(
    high_level=(
        "Clean and restore image 5 (the current degraded video frame) into a crisp, stable, anatomically accurate video "
        "frame using image 1 as the canonical character design sheet, image 2 as the clean static background plate, "
        "image 3 as the good prior frame, and image 4 as the next degraded frame showing the continuation of motion."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Redraw the degraded subject in image 5 with razor-sharp linework and strict anatomical accuracy matching "
                "the exact character design, face, hair, outfit, and proportions in image 1 (character sheet) and image 3 "
                "(good prior frame). Completely remove motion smear, temporal ghosting, detached or extra floating limbs, "
                "and warping from image 5 while keeping the exact body pose and motion timing of image 5 smoothly bridging "
                "from image 3 toward image 4."
            ),
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": (
                "Lock the static background environment, architecture, signs, lighting, and perspective strictly to the "
                "clean background plate in image 2 (consistent with image 3) with zero background jitter, drift, or compression artifacts."
            ),
        },
        {
            "type": "object_reference:object_same",
            "desc": "Preserve the dynamic motion effects, props, and energy trails at their exact positions in image 5, rendered cleanly.",
        },
        {
            "type": "layout_reference",
            "desc": (
                "Maintain the exact camera framing of image 2/image 5 and the exact current-frame action pose and position "
                "of image 5 (do NOT revert to the standing views in image 1, the empty plate in image 2, the prior pose in "
                "image 3, or the future pose in image 4)."
            ),
        },
    ],
    style_change=[
        {
            "type": "style_reference",
            "desc": "Upgrade the blurry, motion-smeared, low-quality frame in image 5 to the crisp, clean, high-definition rendering quality of image 1, image 2, and image 3.",
        }
    ],
    style_same=[
        {
            "type": "color_palette",
            "desc": "Match the exact nocturnal lighting, color palette, and tonal balance of image 2 and image 3.",
        }
    ],
)

# Arm 3: 5-Ref Layered Stack + 1-Line Clip Context (still 0 per-frame VLM!)
PROMPT_5REF_LAYERED_CLIP_KUNO = minify_instruction(
    high_level=(
        "Clean and restore image 5 (the current degraded anime video frame of the silver-haired kunoichi mid-air inverted "
        "rooftop flip with twin glowing magenta kunai slash arcs) using image 1 as the character sheet, image 2 as the "
        "clean rooftop background plate, image 3 as the good prior frame, and image 4 as the next degraded frame."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Redraw the upside-down kunoichi in image 5 with crisp 2D anime cel linework and exact anatomy matching "
                "image 1 (character sheet) and image 3 (good prior frame): exactly two legs in black thigh-high boots with "
                "thigh straps, two arms holding twin kunai, dark navy kimono with red sash, and silver bob hair. Completely "
                "erase the detached floating boot at the top edge, motion smear, and ghosted limbs from image 5 so her flip "
                "pose smoothly bridges image 3 toward image 4."
            ),
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": "Lock the rainy night Tokyo rooftop, metal railing, neon signs, skyscrapers, and AC units strictly to image 2 (clean background plate) with zero shimmer or shift.",
        },
        {
            "type": "object_reference:object_same",
            "desc": "Keep the glowing magenta and white curved kunai slash arcs at their exact positions in image 5, rendered cleanly.",
        },
        {
            "type": "layout_reference",
            "desc": "Keep the exact camera framing and exact inverted flip pose timing of image 5 (do NOT copy the turnaround layout of image 1, empty plate of image 2, or poses of image 3/4).",
        },
    ],
    style_change=[
        {
            "type": "style_reference",
            "desc": "Upgrade the blurry, smeared frame in image 5 to razor-sharp Japanese 2D anime cel animation matching image 1, image 2, and image 3.",
        }
    ],
    style_same=[
        {
            "type": "color_palette",
            "desc": "Match the exact rainy neon rooftop palette and contrast of image 2 and image 3.",
        }
    ],
)

# Arm 6: 4-Ref Layered Ablation WITHOUT janky_{t+1}: [image 1 = char_sheet, image 2 = bg_plate, image 3 = clean_{t-1}, image 4 = janky_t (LAST!)]
PROMPT_4REF_NO_NEXT_GENERIC = minify_instruction(
    high_level=(
        "Clean and restore image 4 (the current degraded video frame) into a crisp, stable, anatomically accurate video "
        "frame using image 1 as the canonical character design sheet, image 2 as the clean static background plate, and "
        "image 3 as the good prior frame."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Redraw the degraded subject in image 4 with razor-sharp linework and strict anatomical accuracy matching "
                "image 1 (character sheet) and image 3 (good prior frame). Remove all motion smear, temporal ghosting, "
                "detached or extra floating limbs, and compression artifacts while preserving image 4's exact action pose."
            ),
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": "Lock the static background environment, architecture, signs, lighting, and perspective strictly to image 2 (clean background plate) with zero jitter or drift.",
        },
        {
            "type": "object_reference:object_same",
            "desc": "Preserve the dynamic motion effects and props at their exact positions in image 4, rendered cleanly.",
        },
        {
            "type": "layout_reference",
            "desc": "Maintain the exact camera framing of image 2/image 4 and the exact current-frame action pose of image 4.",
        },
    ],
    style_change=[
        {
            "type": "style_reference",
            "desc": "Upgrade the blurry, motion-smeared frame in image 4 to the crisp, sharp visual fidelity of image 1, image 2, and image 3.",
        }
    ],
    style_same=[
        {
            "type": "color_palette",
            "desc": "Match the exact color palette and lighting tone of image 2 and image 3.",
        }
    ],
)


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def read_mp4_frames(mp4_path: Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = arr.size // (height * width * 3)
    return arr[: n * height * width * 3].reshape(n, height, width, 3).copy()


def u8_to_comfy_img(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(u8.astype(np.float32) / 255.0).unsqueeze(0)


def load_u8(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def lap_rms_u8(u8: np.ndarray) -> float:
    g = (0.299 * u8[..., 0] + 0.587 * u8[..., 1] + 0.114 * u8[..., 2]).astype(np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(np.sqrt(np.mean(lap * lap)))


def ensure_inputs(turbo_out: Path, out_root: Path) -> dict[str, Path]:
    in_dir = out_root / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    needed = {
        "raw_f00": ("raw", 0),
        "raw_f28": ("raw", 28),
        "raw_f30": ("raw", 30),
        "raw_f32": ("raw", 32),
        "raw_f34": ("raw", 34),
        "raw_f36": ("raw", 36),
        "arm2_f20": ("arm2", 20),
        "arm2_f30": ("arm2", 30),
        "arm2_f32": ("arm2", 32),
    }
    paths = {k: in_dir / f"kunoichi__{k}.png" for k in needed}
    if all(p.is_file() for p in paths.values()):
        return paths

    raw_mp4 = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator/videos/hd768__anime_kunoichi_rooftop_flip__ctrl_step1_raw.mp4"
    arm2_mp4 = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator/videos/hd768__anime_kunoichi_rooftop_flip__arm2_auto_4f_burst_infill_093.mp4"
    raw_frames = read_mp4_frames(raw_mp4)
    arm2_frames = read_mp4_frames(arm2_mp4)
    for k, (src, fi) in needed.items():
        arr = raw_frames[fi] if src == "raw" else arm2_frames[fi]
        Image.fromarray(arr).save(paths[k])
    print(f"Cached {len(paths)} Kunoichi HD input PNGs in {in_dir}")
    return paths


def make_labeled_tile(u8: np.ndarray, title: str, subtitle: str, border_rgb: tuple[int, int, int] = (70, 85, 110)) -> Image.Image:
    im = Image.fromarray(u8)
    w, h = im.size
    header_h = 54
    canvas = Image.new("RGB", (w + 4, h + header_h + 4), border_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([2, 2, w + 1, header_h + 1], fill=(16, 20, 28))
    canvas.paste(im, (2, header_h + 2))
    try:
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font_b = ImageFont.load_default()
        font_s = font_b
    draw.text((10, 6), title, fill=(248, 250, 252), font=font_b)
    draw.text((10, 30), subtitle, fill=(148, 163, 184), font=font_s)
    return canvas


def build_grid(tiles: list[Image.Image], ncols: int, out_path: Path, banner: str) -> None:
    tw, th = tiles[0].size
    nrows = (len(tiles) + ncols - 1) // ncols
    pad = 8
    banner_h = 44
    W = ncols * tw + (ncols + 1) * pad
    H = banner_h + nrows * th + (nrows + 1) * pad
    sheet = Image.new("RGB", (W, H), (10, 13, 19))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.text((14, 10), banner, fill=(250, 204, 21), font=font)
    for idx, t in enumerate(tiles):
        r, c = divmod(idx, ncols)
        sheet.paste(t, (pad + c * (tw + pad), banner_h + pad + r * (th + pad)))
    sheet.save(out_path, quality=94)


def stage_encode(comfy_root: Path, models_root: Path, out_root: Path) -> None:
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.sd

    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    t0 = time.time()
    print("Loading Qwen3-VL-8B BF16 (`CLIPType.IDEOGRAM4`) on GPU 1...")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    print(f"Loaded CLIP in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    prompts_map = {
        "make_char_sheet": PROMPT_MAKE_CHAR_SHEET,
        "make_bg_plate": PROMPT_MAKE_BG_PLATE,
        "clean_3ref_jankylast_generic": PROMPT_3REF_JANKYLAST_GENERIC,
        "clean_5ref_layered_generic": PROMPT_5REF_LAYERED_GENERIC,
        "clean_5ref_layered_clip": PROMPT_5REF_LAYERED_CLIP_KUNO,
        "clean_4ref_nonext_generic": PROMPT_4REF_NO_NEXT_GENERIC,
    }
    encoded: dict[str, Any] = {}
    with torch.inference_mode():
        for k, text in prompts_map.items():
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
            cpu_cond = []
            for t_emb, meta in cond:
                cpu_meta = {mk: (mv.detach().cpu() if torch.is_tensor(mv) else mv) for mk, mv in meta.items()}
                cpu_cond.append([t_emb.detach().cpu(), cpu_meta])
            encoded[k] = cpu_cond
            print(f"  Encoded {k:30s} | shape={tuple(cpu_cond[0][0].shape)}")

    cache_path = out_root / "conds_cache_85b.pt"
    torch.save({"conds": encoded, "prompts": prompts_map}, cache_path)
    print(f"Saved {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB).")


def load_ig46_runtime(comfy_root: Path, models_root: Path):
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import node_helpers
    from comfy_extras.nodes_custom_sampler import Guider_Basic
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    base_path = models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"
    vae_path = models_root / "vae" / "ig4" / "flux2-vae.safetensors"
    t0 = time.time()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))
    base_mp = comfy.sd.load_diffusion_model(str(base_path))
    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    sig_4 = ideogram4_sigmas(4, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    print(f"Loaded IG 4.6 BF16 + Flux2 VAE in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    @torch.inference_mode()
    def run_edit(mp, cond_entry, ref_lats: list[torch.Tensor], sigmas: torch.Tensor, seed: int) -> tuple[np.ndarray, float]:
        pos = node_helpers.conditioning_set_values(cond_entry, {"reference_latents": list(ref_lats)}, append=True)
        empty_lat = ref_lats[0] * 0.0
        noise = comfy.sample.prepare_noise(empty_lat, seed, None)
        guider = Guider_Basic(mp)
        guider.set_conds(pos)
        torch.cuda.synchronize()
        ts = time.time()
        out_lat = guider.sample(noise, empty_lat, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=True, seed=seed)
        torch.cuda.synchronize()
        dt = time.time() - ts
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        u8 = (dec * 255.0).round().clip(0, 255).astype(np.uint8)
        return u8, dt

    return base_mp, vae, sig_12, sig_4, run_edit


def stage_make_assets(comfy_root: Path, models_root: Path, out_root: Path, inputs: dict[str, Path]) -> None:
    cache = torch.load(out_root / "conds_cache_85b.pt", map_location="cpu", weights_only=False)
    conds = cache["conds"]
    base_mp, vae, sig_12, _sig_4, run_edit = load_ig46_runtime(comfy_root, models_root)

    assets_dir = out_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        lat_f20 = vae.encode(u8_to_comfy_img(load_u8(inputs["arm2_f20"])))
        lat_f00 = vae.encode(u8_to_comfy_img(load_u8(inputs["raw_f00"])))

        # 1. Character turnaround sheet from [arm2_f20 (sharp close-up), raw_f00 (full-body)]
        char_u8, dt_char = run_edit(base_mp, conds["make_char_sheet"], [lat_f20, lat_f00], sig_12, SEED_MAIN)
        char_path = assets_dir / "kunoichi_char_sheet.png"
        Image.fromarray(char_u8).save(char_path)
        print(f"Generated Character Sheet -> {char_path} ({dt_char:.2f}s, lapRMS={lap_rms_u8(char_u8):.2f})")

        # 2. Clean pixel-aligned rooftop background plate from [raw_f00]
        bg_u8, dt_bg = run_edit(base_mp, conds["make_bg_plate"], [lat_f00], sig_12, SEED_MAIN)
        bg_path = assets_dir / "kunoichi_bg_plate.png"
        Image.fromarray(bg_u8).save(bg_path)
        print(f"Generated Clean BG Plate  -> {bg_path} ({dt_bg:.2f}s, lapRMS={lap_rms_u8(bg_u8):.2f})")

    # Build a 2x2 visual inspection card (Sources vs Generated Assets)
    def half_u8(u8: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(u8).resize((640, 352), Image.LANCZOS), dtype=np.uint8)

    tiles = [
        make_labeled_tile(half_u8(load_u8(inputs["arm2_f20"])), "SOURCE 1: Kunoichi Close-Medium (arm2_f20)", "Sharp face, hair, kimono, kunai details", (56, 189, 248)),
        make_labeled_tile(half_u8(load_u8(inputs["raw_f00"])), "SOURCE 2: Kunoichi Full-Body & Rooftop (raw_f00)", "Full outfit + static rooftop framing", (56, 189, 248)),
        make_labeled_tile(half_u8(char_u8), "GENERATED ASSET 1: Character Sheet (image 1)", f"12s Native IG4.6 ({dt_char:.1f}s) | lapRMS={lap_rms_u8(char_u8):.2f}", (74, 222, 128)),
        make_labeled_tile(half_u8(bg_u8), "GENERATED ASSET 2: Clean BG Plate (image 2)", f"12s Native IG4.6 ({dt_bg:.1f}s) | lapRMS={lap_rms_u8(bg_u8):.2f}", (74, 222, 128)),
    ]
    build_grid(
        tiles, ncols=2,
        out_path=out_root / "exp85b_generated_assets_check.jpg",
        banner="Exp 85B Generated Layered-Reference Assets — Visual Verification Before Running 5-Ref Cleaner",
    )


def stage_render_cleaner(comfy_root: Path, models_root: Path, out_root: Path, inputs: dict[str, Path]) -> None:
    cache = torch.load(out_root / "conds_cache_85b.pt", map_location="cpu", weights_only=False)
    conds = cache["conds"]
    assets_dir = out_root / "assets"
    char_path = assets_dir / "kunoichi_char_sheet.png"
    bg_path = assets_dir / "kunoichi_bg_plate.png"
    assert char_path.is_file() and bg_path.is_file(), "Run --stage make_assets first!"

    base_mp, vae, sig_12, sig_4, run_edit = load_ig46_runtime(comfy_root, models_root)

    import comfy.sd
    import comfy.utils
    from metrics import DinoScorer

    turbo_r4_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors"
    turbo_801kb_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors"

    lat_cache: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def enc_u8(u8: np.ndarray) -> torch.Tensor:
        return vae.encode(u8_to_comfy_img(u8))

    def get_lat(name: str, path: Path) -> torch.Tensor:
        if name not in lat_cache:
            lat_cache[name] = enc_u8(load_u8(path))
        return lat_cache[name]

    lat_char = get_lat("char_sheet", char_path)
    lat_bg = get_lat("bg_plate", bg_path)
    lat_prev = get_lat("arm2_f30", inputs["arm2_f30"])
    lat_jt = get_lat("raw_f32", inputs["raw_f32"])
    lat_jnext = get_lat("raw_f34", inputs["raw_f34"])

    u8_f28_raw = load_u8(inputs["raw_f28"])
    u8_f30_clean = load_u8(inputs["arm2_f30"])
    u8_f30_raw = load_u8(inputs["raw_f30"])
    u8_f32_raw = load_u8(inputs["raw_f32"])
    u8_f32_arm2 = load_u8(inputs["arm2_f32"])
    u8_f34_raw = load_u8(inputs["raw_f34"])
    u8_bg_plate = load_u8(bg_path)

    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    print("\n================ PART A: KUNOICHI HD f32 LAYERED-REF MATRIX (`janky_t` LAST!) ================")
    part_a_imgs: dict[str, np.ndarray] = {}
    part_a_meta: dict[str, dict[str, Any]] = {}

    native_specs = [
        ("arm1_3ref_jankylast_12s", "1. 3-Ref j_t-LAST [c_t-1, j_t+1, j_t] | Generic | 12s", "clean_3ref_jankylast_generic", [lat_prev, lat_jnext, lat_jt]),
        ("arm2_5ref_layered_generic_12s", "2. 5-Ref LAYERED [char, bg, c_t-1, j_t+1, j_t] | Generic | 12s", "clean_5ref_layered_generic", [lat_char, lat_bg, lat_prev, lat_jnext, lat_jt]),
        ("arm3_5ref_layered_clip_12s", "3. 5-Ref LAYERED + 1-Line Clip Prompt | 12s", "clean_5ref_layered_clip", [lat_char, lat_bg, lat_prev, lat_jnext, lat_jt]),
        ("arm6_4ref_nonext_generic_12s", "6. 4-Ref No-Future [char, bg, c_t-1, j_t] | Generic | 12s", "clean_4ref_nonext_generic", [lat_char, lat_bg, lat_prev, lat_jt]),
    ]
    for aid, label, ckey, rlist in native_specs:
        u8, dt = run_edit(base_mp, conds[ckey], rlist, sig_12, SEED_MAIN)
        Image.fromarray(u8).save(tiles_dir / f"{aid}.png")
        part_a_imgs[aid] = u8
        part_a_meta[aid] = {"label": label, "dt_s": round(dt, 2), "steps": 12, "n_refs": len(rlist)}
        print(f"  {aid:34s} | {dt:5.2f}s | lapRMS={lap_rms_u8(u8):.2f}")

    # Part B1: 3-Step Closed-Loop Autoregressive Chain (12s Native, 5-Ref Layered Pure Generic JSON — 0 VLM, 0 Clip Prompt!)
    print("\n================ PART B1: 3-STEP CLOSED-LOOP AR CHAIN (12s Native, 5-Ref Layered Generic) ================")
    chain_12s: list[tuple[int, np.ndarray, float]] = [(28, u8_f28_raw, 0.0)]
    prev_lat = get_lat("raw_f28", inputs["raw_f28"])
    for fi, fi_next in ((30, 32), (32, 34), (34, 36)):
        u8_c, dt_c = run_edit(
            base_mp,
            conds["clean_5ref_layered_generic"],
            [lat_char, lat_bg, prev_lat, get_lat(f"raw_f{fi_next:02d}", inputs[f"raw_f{fi_next:02d}"]), get_lat(f"raw_f{fi:02d}", inputs[f"raw_f{fi:02d}"])],
            sig_12,
            SEED_MAIN,
        )
        Image.fromarray(u8_c).save(tiles_dir / f"chain12s_5ref_f{fi:02d}.png")
        chain_12s.append((fi, u8_c, dt_c))
        prev_lat = enc_u8(u8_c)
        print(f"  chain12s_5ref f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    # Part C: 4-Step ComfyUI-Keyed TurboTime R4 (100% keys loaded!) + 3-Step AR Chain + 801 KB Sub-1MB R1!
    print("\n================ PART C: 4-STEP TURBOTIME R4 (100% ComfyUI Keys!) + 801 KB R1 ================")
    lsd_r4 = comfy.utils.load_torch_file(str(turbo_r4_path), safe_load=True)
    mp_r4, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd_r4, 1.0, 0.0)
    del lsd_r4

    u8_r4, dt_r4 = run_edit(mp_r4, conds["clean_5ref_layered_generic"], [lat_char, lat_bg, lat_prev, lat_jnext, lat_jt], sig_4, SEED_MAIN)
    Image.fromarray(u8_r4).save(tiles_dir / "arm4_5ref_layered_generic_4s_r4.png")
    part_a_imgs["arm4_5ref_layered_generic_4s_r4"] = u8_r4
    part_a_meta["arm4_5ref_layered_generic_4s_r4"] = {"label": "4. 5-Ref LAYERED | Generic | 4s TurboTime R4", "dt_s": round(dt_r4, 2), "steps": 4, "n_refs": 5}
    print(f"  arm4_5ref_layered_generic_4s_r4    | {dt_r4:5.2f}s | lapRMS={lap_rms_u8(u8_r4):.2f}")

    chain_4s: list[tuple[int, np.ndarray, float]] = [(28, u8_f28_raw, 0.0)]
    prev_lat4 = get_lat("raw_f28", inputs["raw_f28"])
    for fi, fi_next in ((30, 32), (32, 34), (34, 36)):
        u8_c, dt_c = run_edit(
            mp_r4,
            conds["clean_5ref_layered_generic"],
            [lat_char, lat_bg, prev_lat4, get_lat(f"raw_f{fi_next:02d}", inputs[f"raw_f{fi_next:02d}"]), get_lat(f"raw_f{fi:02d}", inputs[f"raw_f{fi:02d}"])],
            sig_4,
            SEED_MAIN,
        )
        Image.fromarray(u8_c).save(tiles_dir / f"chain4s_5ref_f{fi:02d}.png")
        chain_4s.append((fi, u8_c, dt_c))
        prev_lat4 = enc_u8(u8_c)
        print(f"  chain4s_5ref  f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    del mp_r4
    torch.cuda.empty_cache()

    lsd_801 = comfy.utils.load_torch_file(str(turbo_801kb_path), safe_load=True)
    mp_801, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd_801, 1.0, 0.0)
    del lsd_801
    u8_801, dt_801 = run_edit(mp_801, conds["clean_5ref_layered_generic"], [lat_char, lat_bg, lat_prev, lat_jnext, lat_jt], sig_4, SEED_MAIN)
    Image.fromarray(u8_801).save(tiles_dir / "arm5_5ref_layered_generic_4s_801kb.png")
    part_a_imgs["arm5_5ref_layered_generic_4s_801kb"] = u8_801
    part_a_meta["arm5_5ref_layered_generic_4s_801kb"] = {"label": "5. 5-Ref LAYERED | Generic | 4s 801KB R1", "dt_s": round(dt_801, 2), "steps": 4, "n_refs": 5}
    print(f"  arm5_5ref_layered_generic_4s_801kb | {dt_801:5.2f}s | lapRMS={lap_rms_u8(u8_801):.2f}")

    del mp_801, base_mp, vae
    torch.cuda.empty_cache()
    trim_host_ram()

    # ================ PART D: SCORING & HIGH-RES CONTACT SHEETS ================
    print("\n================ PART D: QUANTITATIVE SCORING & CONTACT SHEETS ================")
    dino = DinoScorer(device="cuda:0")

    flip_box = (320, 0, 880, 560)
    boot_box = (480, 0, 680, 180)
    bg_mask = np.ones((HEIGHT, WIDTH), dtype=bool)
    bg_mask[0:620, 260:1020] = False

    def crop_box(u8: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = box
        return u8[y1:y2, x1:x2]

    e_jt = dino.embed([Image.fromarray(u8_f32_raw)])
    e_prev = dino.embed([Image.fromarray(u8_f30_clean)])
    e_arm2 = dino.embed([Image.fromarray(u8_f32_arm2)])

    for aid, u8 in part_a_imgs.items():
        em = dino.embed([Image.fromarray(u8)])
        part_a_meta[aid].update({
            "full_lapRMS": round(lap_rms_u8(u8), 2),
            "flip_lapRMS": round(lap_rms_u8(crop_box(u8, flip_box)), 2),
            "l1_vs_janky_t": round(float(np.abs(u8.astype(np.float32) - u8_f32_raw.astype(np.float32)).mean()), 2),
            "l1_vs_clean_prev": round(float(np.abs(u8.astype(np.float32) - u8_f30_clean.astype(np.float32)).mean()), 2),
            "l1_boot_zone": round(float(np.abs(crop_box(u8, boot_box).astype(np.float32) - crop_box(u8_f32_raw, boot_box).astype(np.float32)).mean()), 2),
            "l1_bg_vs_raw": round(float(np.abs(u8[bg_mask].astype(np.float32) - u8_f32_raw[bg_mask].astype(np.float32)).mean()), 2),
            "l1_bg_vs_plate": round(float(np.abs(u8[bg_mask].astype(np.float32) - u8_bg_plate[bg_mask].astype(np.float32)).mean()), 2),
            "dino_vs_janky_t": round(float((em * e_jt).sum().item()), 4),
            "dino_vs_clean_prev": round(float((em * e_prev).sum().item()), 4),
            "dino_vs_h3_arm2": round(float((em * e_arm2).sum().item()), 4),
        })

    # Measure temporal background jitter across AR chains (mean frame-to-frame outer BG L1 across f30->f32->f34!)
    def bg_jitter(frames_list: list[np.ndarray]) -> float:
        diffs = [float(np.abs(frames_list[i][bg_mask].astype(np.float32) - frames_list[i - 1][bg_mask].astype(np.float32)).mean()) for i in range(1, len(frames_list))]
        return round(float(np.mean(diffs)), 2)

    raw_ar_frames = [u8_f30_raw, u8_f32_raw, u8_f34_raw]
    c12_ar_frames = [x[1] for x in chain_12s[1:]]
    c4_ar_frames = [x[1] for x in chain_4s[1:]]
    jitter_stats = {
        "raw_stage1_bg_jitter": bg_jitter(raw_ar_frames),
        "chain12s_5ref_bg_jitter": bg_jitter(c12_ar_frames),
        "chain4s_5ref_bg_jitter": bg_jitter(c4_ar_frames),
        "chain12s_pose_dino": [round(float((dino.embed([Image.fromarray(c12_ar_frames[i])]) * dino.embed([Image.fromarray(raw_ar_frames[i])]) ).sum().item()), 4) for i in range(3)],
        "chain4s_pose_dino": [round(float((dino.embed([Image.fromarray(c4_ar_frames[i])]) * dino.embed([Image.fromarray(raw_ar_frames[i])]) ).sum().item()), 4) for i in range(3)],
    }

    # Sheet 1: 1:1 560x560 Flip-Zone Matrix (4 inputs/oracle + 6 arms = 10 tiles, pad to 5x2!)
    order_keys = [
        "arm1_3ref_jankylast_12s",
        "arm2_5ref_layered_generic_12s",
        "arm3_5ref_layered_clip_12s",
        "arm4_5ref_layered_generic_4s_r4",
        "arm5_5ref_layered_generic_4s_801kb",
        "arm6_4ref_nonext_generic_12s",
    ]
    s1_tiles = [
        make_labeled_tile(crop_box(u8_f30_clean, flip_box), "INPUT: clean_{t-1} (Arm2 f30)", f"Good prior frame | FlipL={lap_rms_u8(crop_box(u8_f30_clean, flip_box)):.2f}", (56, 189, 248)),
        make_labeled_tile(crop_box(u8_f32_raw, flip_box), "INPUT: janky_t (Raw f32 BOOT!)", f"Frame to fix (LAST slot!) | FlipL={lap_rms_u8(crop_box(u8_f32_raw, flip_box)):.2f}", (248, 113, 113)),
        make_labeled_tile(crop_box(u8_f34_raw, flip_box), "INPUT: janky_{t+1} (Raw f34)", f"Degraded next trajectory | FlipL={lap_rms_u8(crop_box(u8_f34_raw, flip_box)):.2f}", (251, 191, 36)),
        make_labeled_tile(crop_box(u8_f32_arm2, flip_box), "H3 ORACLE: Exp84 Arm2 f32", f"H3 Inpaint reference | FlipL={lap_rms_u8(crop_box(u8_f32_arm2, flip_box)):.2f}", (74, 222, 128)),
    ]
    for aid in order_keys:
        r = part_a_meta[aid]
        sub = f"{r['dt_s']}s | FlipL={r['flip_lapRMS']} | DINOj={r['dino_vs_janky_t']} | BG={r['l1_bg_vs_raw']} | Boot={r['l1_boot_zone']}"
        s1_tiles.append(make_labeled_tile(crop_box(part_a_imgs[aid], flip_box), r["label"], sub))

    # Arrange cleanly as 2 rows of 5 (or 5 cols x 2 rows)
    build_grid(
        s1_tiles, ncols=5,
        out_path=out_root / "exp85b_layered_f32_crop1to1_matrix.jpg",
        banner="Exp 85B Layered-Ref Ideogram 4.6 (`janky_t` LAST + Char Sheet + Clean BG Plate) — Kunoichi f32 1:1 Matrix",
    )

    # Sheet 2: Full-Frame 1280x704 (640x352 tiles, 3x3: Char Sheet, BG Plate, Raw f32, + 6 Arms!)
    def half_u8(u8: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(u8).resize((640, 352), Image.LANCZOS), dtype=np.uint8)

    s2_tiles = [
        make_labeled_tile(half_u8(load_u8(char_path)), "REF 1: Character Sheet", "Canonical identity & outfit", (56, 189, 248)),
        make_labeled_tile(half_u8(u8_bg_plate), "REF 2: Clean BG Plate", "Empty pixel-aligned rooftop", (56, 189, 248)),
        make_labeled_tile(half_u8(u8_f32_raw), "REF 5 (TARGET): Raw janky_t f32", "Floating top-edge boot + smear", (248, 113, 113)),
    ]
    for aid in order_keys:
        r = part_a_meta[aid]
        s2_tiles.append(make_labeled_tile(
            half_u8(part_a_imgs[aid]),
            r["label"],
            f"{r['dt_s']}s | DINOj={r['dino_vs_janky_t']} | BG_raw={r['l1_bg_vs_raw']} | BG_plate={r['l1_bg_vs_plate']}",
        ))
    build_grid(
        s2_tiles, ncols=3,
        out_path=out_root / "exp85b_layered_f32_fullframe_matrix.jpg",
        banner="Exp 85B Layered-Ref Full-Frame 1280x704 — Character Lock, Pose Fidelity & Static Background Stabilization",
    )

    # Sheet 3: 3-Step Closed-Loop AR Chain (1:1 Flip Crops, 4x3)
    ar_tiles = []
    for fi, u8 in ((28, u8_f28_raw), (30, u8_f30_raw), (32, u8_f32_raw), (34, u8_f34_raw)):
        ar_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"RAW Stage-1 f{fi:02d}", f"FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f} | BG_jit={jitter_stats['raw_stage1_bg_jitter']}", (248, 113, 113)))
    for idx, (fi, u8, dt_c) in enumerate(chain_12s):
        tag = "SEED f28" if fi == 28 else f"AR {dt_c:.1f}s | DINOj={jitter_stats['chain12s_pose_dino'][idx-1]}"
        ar_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"5-Ref 12s AR f{fi:02d}", f"{tag} | FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f} | BG_jit={jitter_stats['chain12s_5ref_bg_jitter']}", (74, 222, 128)))
    for idx, (fi, u8, dt_c) in enumerate(chain_4s):
        tag = "SEED f28" if fi == 28 else f"AR {dt_c:.1f}s | DINOj={jitter_stats['chain4s_pose_dino'][idx-1]}"
        ar_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"5-Ref 4s R4 AR f{fi:02d}", f"{tag} | FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f} | BG_jit={jitter_stats['chain4s_5ref_bg_jitter']}", (192, 132, 252)))

    build_grid(
        ar_tiles, ncols=4,
        out_path=out_root / "exp85b_layered_ar_chain_crop1to1.jpg",
        banner="Exp 85B 5-Ref Layered Closed-Loop AR Chain (f28->f30->f32->f34, Pure Generic JSON, 0 VLM, janky_t LAST!)",
    )

    # Sheet 4: Full-Frame AR Chain (4x3 half-res so we see background jitter across f28->f34!)
    ar_full_tiles = []
    for fi, u8 in ((28, u8_f28_raw), (30, u8_f30_raw), (32, u8_f32_raw), (34, u8_f34_raw)):
        ar_full_tiles.append(make_labeled_tile(half_u8(u8), f"RAW Stage-1 f{fi:02d}", f"BG_jit={jitter_stats['raw_stage1_bg_jitter']}", (248, 113, 113)))
    for idx, (fi, u8, dt_c) in enumerate(chain_12s):
        tag = "SEED f28" if fi == 28 else f"{dt_c:.1f}s | DINOj={jitter_stats['chain12s_pose_dino'][idx-1]}"
        ar_full_tiles.append(make_labeled_tile(half_u8(u8), f"5-Ref 12s AR f{fi:02d}", f"{tag} | BG_jit={jitter_stats['chain12s_5ref_bg_jitter']}", (74, 222, 128)))
    for idx, (fi, u8, dt_c) in enumerate(chain_4s):
        tag = "SEED f28" if fi == 28 else f"{dt_c:.1f}s | DINOj={jitter_stats['chain4s_pose_dino'][idx-1]}"
        ar_full_tiles.append(make_labeled_tile(half_u8(u8), f"5-Ref 4s R4 AR f{fi:02d}", f"{tag} | BG_jit={jitter_stats['chain4s_5ref_bg_jitter']}", (192, 132, 252)))

    build_grid(
        ar_full_tiles, ncols=4,
        out_path=out_root / "exp85b_layered_ar_chain_fullframe.jpg",
        banner="Exp 85B Full-Frame Closed-Loop AR Chain — Static Rooftop Background Lock Across f28 -> f30 -> f32 -> f34",
    )

    summary = {
        "exp": "exp85b_ig46_layered_ref_cleaner",
        "resolution": [WIDTH, HEIGHT],
        "seed": SEED_MAIN,
        "arms": part_a_meta,
        "ar_chain_jitter": jitter_stats,
    }
    (out_root / "exp85b_metrics.json").write_text(json.dumps(summary, indent=2))
    print("\n================ EXP 85B SUMMARY ================")
    for aid in order_keys:
        r = part_a_meta[aid]
        print(
            f"  {aid:34s} | {r['dt_s']:5.2f}s | FlipL={r['flip_lapRMS']:5.2f} | "
            f"DINOj={r['dino_vs_janky_t']:.4f} | L1j={r['l1_vs_janky_t']:5.2f} | "
            f"BG_raw={r['l1_bg_vs_raw']:5.2f} | BG_plate={r['l1_bg_vs_plate']:5.2f} | Boot={r['l1_boot_zone']:5.2f}"
        )
    print(f"  AR Chain Jitter & Pose DINO: {jitter_stats}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 85B: Layered-Ref Ideogram 4.6 Frame Cleaner")
    parser.add_argument("--stage", choices=["encode", "make_assets", "render_cleaner"], required=True)
    args_cli = parser.parse_args()

    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp85b_ig46_layered_ref_cleaner"
    out_root.mkdir(parents=True, exist_ok=True)

    inputs = ensure_inputs(turbo_out, out_root)
    if args_cli.stage == "encode":
        stage_encode(comfy_root, models_root, out_root)
    elif args_cli.stage == "make_assets":
        stage_make_assets(comfy_root, models_root, out_root, inputs)
    else:
        stage_render_cleaner(comfy_root, models_root, out_root, inputs)


if __name__ == "__main__":
    main()
