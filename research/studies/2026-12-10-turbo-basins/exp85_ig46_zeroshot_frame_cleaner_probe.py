#!/usr/bin/env python3
"""Exp 85: Ideogram 4.6 Dev Zero-Shot Temporal Frame-Cleaner Probe (Official ComfyUI Edit Settings).

Tests whether pretrained Ideogram 4.6 BF16 (`ideogram_4.6_bf16.safetensors`) — using ONLY generic
prompt wording (0 per-frame VLM!) vs 1 official `Ideogram46MagicPrompt` VLM control — can clean a
janky video frame given:
    (clean_{t-1}, janky_t, janky_{t+1}) [+ optional clean_0 anchor] -> clean_t

Exact official ComfyUI `image_ideogram_4_6_image_edit.json` workflow settings:
  - UNET: `ideogram_4.6_bf16.safetensors` (exact unquantized BF16)
  - CLIP: `qwen3vl_8b_bf16.safetensors` (`CLIPType.IDEOGRAM4`)
      * Magic Prompt control ONLY: `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`
        patched onto CLIP only (`strength_model=0, strength_clip=1`) to run `Ideogram46MagicPrompt`
      * DiT conditioning encode: UNPATCHED CLIP (`CLIPTextEncode`, NO Magic Prompt LoRA!)
  - VAE: `flux2-vae.safetensors`
  - Reference encoding: `ReferenceMultiLatent` (`keep resolution`, 1280x704 is exact 40x32 x 22x32!)
      * `empty_latent = ref_latents[0] * 0.0` (pure flow-matching from sigma=1.0 -> 0.0)
      * `Ideogram4.extra_conds` applies `latent_formats.Ideogram46` scale/shift automatically
  - Sampler: `euler` (`KSamplerSelect("euler")`)
  - Guider: `BasicGuider` (`Guider_Basic`, CFG=1.0, NO negative pass)
  - Scheduler: `Ideogram4Scheduler(steps=12, width=1280, height=704, mu=1.25, std=2.25, alpha=0.25)`
      * 4-step TurboTime arms: `steps=4, mu=1.25, std=2.25, alpha=0.25`
  - Decode: Raw `vae.decode` inspected directly (NO Snapback hiding artifacts), plus a separate
    `Ideogram46Snapback(change_threshold=15, blur=8, feather=60, shade_match=True)` diagnostic!

Split into `--stage encode` (Qwen3-VL-8B only) and `--stage render` (IG 4.6 BF16 + Flux2 VAE only)
so host CPU RAM stays strictly minimal on Blackforge (`args.gpu_only = True`).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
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

# Exact minified JSON helper matching ComfyUI `nodes_ideogram4.py:148`
def minify_instruction(high_level: str, content_change: list[dict[str, str]],
                       content_same: list[dict[str, str]],
                       style_change: list[dict[str, str]],
                       style_same: list[dict[str, str]]) -> str:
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


# Generic zero-VLM prompts (Order A: image 1 = janky_t, image 2 = clean_{t-1}, image 3 = janky_{t+1}, [image 4 = clean_0])
PROMPT_ORDER_A_3REF_JSON = minify_instruction(
    high_level=(
        "Restore and clean image 1 as a crisp, anatomically coherent video frame matching the sharp visual quality, "
        "character identity, linework, colors, and lighting of image 2, while preserving image 1's exact pose "
        "progression moving smoothly from image 2 toward image 3."
    ),
    content_change=[
        {
            "type": "artifact_removal",
            "desc": (
                "Remove all motion smear, temporal ghosting, detached or extra floating limbs, anatomical distortions, "
                "blurry edges, and video compression artifacts in image 1 so every limb, face, and prop is clean and "
                "physically coherent between image 2 and image 3."
            ),
        }
    ],
    content_same=[
        {
            "type": "layout_and_pose",
            "desc": (
                "Preserve the exact camera framing, background architecture, lighting layout, and overall subject pose "
                "position of image 1, keeping the exact character identity and outfit details from image 2."
            ),
        }
    ],
    style_change=[],
    style_same=[
        {
            "type": "rendering_style",
            "desc": "Match the crisp linework, clean shading, color palette, and rendering fidelity of image 2.",
        }
    ],
)

PROMPT_ORDER_A_4REF_JSON = minify_instruction(
    high_level=(
        "Restore and clean image 1 as a crisp, anatomically coherent video frame matching the sharp visual quality, "
        "character identity, linework, and palette of image 2 and image 4, while preserving image 1's exact pose "
        "progression moving smoothly from image 2 toward image 3."
    ),
    content_change=[
        {
            "type": "artifact_removal",
            "desc": (
                "Remove all motion smear, temporal ghosting, detached or extra floating limbs, anatomical distortions, "
                "blurry edges, and video compression artifacts in image 1 so every limb, face, and prop is clean and "
                "physically coherent between image 2 and image 3, anchored to the character design and palette in image 4."
            ),
        }
    ],
    content_same=[
        {
            "type": "layout_and_pose",
            "desc": (
                "Preserve the exact camera framing, background scenery, lighting layout, and subject motion pose of "
                "image 1, keeping exact character identity and outfit details consistent with image 2 and image 4."
            ),
        }
    ],
    style_change=[],
    style_same=[
        {
            "type": "rendering_style",
            "desc": "Match the crisp linework, clean shading, color palette, and rendering fidelity of image 2 and image 4.",
        }
    ],
)

# Order B: image 1 = clean_{t-1}, image 2 = janky_t (pose target), image 3 = janky_{t+1} (future lookahead)
PROMPT_ORDER_B_3REF_JSON = minify_instruction(
    high_level=(
        "Advance the scene in image 1 to the next video frame pose shown in image 2 on its motion trajectory toward "
        "image 3, keeping image 1's crisp visual quality, character identity, linework, and clean background while "
        "eliminating all motion smear, ghosting, and detached limb artifacts present in image 2."
    ),
    content_change=[
        {
            "type": "pose_advance",
            "desc": (
                "Move the character and dynamic effects from image 1's pose into the exact motion pose and position "
                "shown in image 2 (continuing cleanly toward image 3), redrawing every limb and face cleanly with "
                "strictly coherent anatomy and no extra or detached body parts."
            ),
        }
    ],
    content_same=[
        {
            "type": "identity_and_scene",
            "desc": (
                "Keep the exact character identity, face, hair, costume, background architecture, lighting, and sharp "
                "clean rendering quality of image 1."
            ),
        }
    ],
    style_change=[],
    style_same=[
        {
            "type": "rendering_style",
            "desc": "Match the crisp linework, shading, color palette, and visual fidelity of image 1.",
        }
    ],
)

# Generic JSON + 1-line clip prompt (still ZERO VLM — uses the video's existing prompt once per video!)
PROMPT_ORDER_A_3REF_CLIP_KUNOICHI_JSON = minify_instruction(
    high_level=(
        "Restore and clean image 1 as a crisp 2D anime cel video frame of a silver-haired kunoichi performing an "
        "inverted rooftop flip with twin glowing magenta kunai arcs, matching the sharp quality and identity of "
        "image 2 while following image 1's exact pose toward image 3."
    ),
    content_change=[
        {
            "type": "artifact_removal",
            "desc": (
                "Remove all motion smear, temporal ghosting, detached or extra floating boots or limbs, anatomical "
                "distortions, and video compression artifacts in image 1 so the kunoichi has exactly two legs and two "
                "arms coherently aligned between image 2 and image 3."
            ),
        }
    ],
    content_same=[
        {
            "type": "layout_and_pose",
            "desc": (
                "Preserve the exact camera framing, rainy neon-lit rooftop cityscape background, pink glowing slash "
                "trails, and inverted flip pose of image 1, keeping the exact silver bob hair and dark navy kimono "
                "outfit with red sash from image 2."
            ),
        }
    ],
    style_change=[],
    style_same=[
        {
            "type": "rendering_style",
            "desc": "Match the crisp Japanese 2D anime cel linework, shading, and color palette of image 2.",
        }
    ],
)

# Plain English generic prompt (NO JSON wrapper — tests whether native JSON schema matters zero-shot)
PROMPT_ORDER_A_3REF_PLAIN = (
    "Clean and restore image 1 as a crisp, sharp video frame matching the exact visual quality, character identity, "
    "linework, colors, and lighting of image 2 while keeping image 1's exact motion pose progressing toward image 3. "
    "Remove all motion blur, temporal ghosting, detached or duplicated limbs, anatomical errors, and compression "
    "artifacts from image 1 while preserving the exact framing and background."
)

# User prompt fed ONLY into the 1 Official MagicPrompt VLM control
MAGIC_PROMPT_USER_REQUEST = (
    "Restore and clean image 1 as a sharp, anatomically coherent video frame matching the visual quality, character "
    "identity, outfit, and crisp linework of image 2 while following image 1's motion pose toward image 3. Remove any "
    "motion smear, temporal ghosting, blurry limbs, or detached/duplicated body parts in image 1 while keeping the "
    "exact camera framing, background, and action pose."
)


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def read_mp4_frames(mp4_path: Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    """Decode MP4 to uint8 RGB array [T, H, W, 3] via ffmpeg."""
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
    """[H, W, 3] uint8 -> [1, H, W, 3] float32 in [0, 1]."""
    return torch.from_numpy(u8.astype(np.float32) / 255.0).unsqueeze(0)


def lap_rms_u8(u8: np.ndarray) -> float:
    """Grayscale Laplacian RMS sharpness metric."""
    g = (0.299 * u8[..., 0] + 0.587 * u8[..., 1] + 0.114 * u8[..., 2]).astype(np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(np.sqrt(np.mean(lap * lap)))


def prepare_input_frames(turbo_out: Path, frames_dir: Path) -> dict[str, dict[str, Path]]:
    """Extract and cache exact PNG source frames from Exp 83 / Exp 84 HD MP4s."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = frames_dir / "inputs_manifest.json"
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text())
        if all(Path(p).is_file() for d in raw.values() for p in d.values()):
            return {k: {fk: Path(fp) for fk, fp in v.items()} for k, v in raw.items()}

    kuno_raw_mp4 = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator/videos/hd768__anime_kunoichi_rooftop_flip__ctrl_step1_raw.mp4"
    kuno_arm2_mp4 = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator/videos/hd768__anime_kunoichi_rooftop_flip__arm2_auto_4f_burst_infill_093.mp4"
    kuno_exp83_mp4 = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator/videos/hd768__anime_kunoichi_rooftop_flip__ctrl_exp83_uniform_057.mp4"
    sw_raw_mp4 = turbo_out / "exp83_h3_hd768p_3scene_lcm31s_antibrick/videos/hd768__swordswoman_cartwheel__ctrl_step1_raw.mp4"
    sw_lcm_mp4 = turbo_out / "exp83_h3_hd768p_3scene_lcm31s_antibrick/videos/hd768__swordswoman_cartwheel__arm_lcm31s_antibrick.mp4"

    kuno_raw = read_mp4_frames(kuno_raw_mp4)
    kuno_arm2 = read_mp4_frames(kuno_arm2_mp4)
    kuno_e83 = read_mp4_frames(kuno_exp83_mp4)
    sw_raw = read_mp4_frames(sw_raw_mp4)
    sw_lcm = read_mp4_frames(sw_lcm_mp4)

    out: dict[str, dict[str, Path]] = {"kunoichi": {}, "swordswoman": {}}

    def save_f(scene: str, name: str, arr: np.ndarray) -> None:
        p = frames_dir / f"{scene}__{name}.png"
        Image.fromarray(arr).save(p)
        out[scene][name] = p

    # Kunoichi HD: f00 anchor, f28 clean start, f30 clean (Arm2) & raw, f32 raw (floating boot!) & Arm2 oracle & Exp83 ctrl, f34 raw & Arm2, f36 raw
    for fi in (0, 28, 30, 32, 34, 36):
        save_f("kunoichi", f"raw_f{fi:02d}", kuno_raw[fi])
    for fi in (0, 28, 30, 32, 34):
        save_f("kunoichi", f"arm2_f{fi:02d}", kuno_arm2[fi])
    save_f("kunoichi", "exp83_f32", kuno_e83[32])

    # Swordswoman HD: f00 anchor, f39 clean (LCM) & raw, f41 janky raw & LCM oracle, f43 raw
    for fi in (0, 39, 41, 43):
        save_f("swordswoman", f"raw_f{fi:02d}", sw_raw[fi])
    for fi in (39, 41):
        save_f("swordswoman", f"lcm_f{fi:02d}", sw_lcm[fi])

    manifest_path.write_text(json.dumps({k: {fk: str(fp) for fk, fp in v.items()} for k, v in out.items()}, indent=2))
    print(f"Extracted & cached source frames in {frames_dir}")
    return out


def load_u8(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def stage_encode(comfy_root: Path, models_root: Path, out_root: Path, inputs: dict[str, dict[str, Path]]) -> None:
    """Stage 1: Load Qwen3-VL-8B BF16 on GPU 1, generate 1 official MagicPrompt JSON control,
    encode all captions with UNPATCHED CLIP, save conds_cache.pt, and exit cleanly."""
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt

    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    mp_lora_path = str(models_root / "loras" / "ig4" / "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors")
    assert Path(te_path).is_file(), f"Missing TE: {te_path}"
    assert Path(mp_lora_path).is_file(), f"Missing MagicPrompt LoRA: {mp_lora_path}"

    t0 = time.time()
    print("Loading Qwen3-VL-8B BF16 (`CLIPType.IDEOGRAM4`) on GPU 1 (gpu_only=True)...")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    print(f"Loaded CLIP in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # 1. Run 1 Official MagicPrompt VLM control on Kunoichi Order A [janky_f32, clean_f30, janky_f34]
    print("Running 1 Official Ideogram46MagicPrompt VLM control on Kunoichi [janky_f32, clean_f30, janky_f34]...")
    mp_lora_sd = comfy.utils.load_torch_file(mp_lora_path, safe_load=True)
    _, mp_clip = comfy.sd.load_lora_for_models(None, clip, mp_lora_sd, 0.0, 1.0)
    del mp_lora_sd

    im_janky_t = u8_to_comfy_img(load_u8(inputs["kunoichi"]["raw_f32"]))
    im_clean_prev = u8_to_comfy_img(load_u8(inputs["kunoichi"]["arm2_f30"]))
    im_janky_next = u8_to_comfy_img(load_u8(inputs["kunoichi"]["raw_f34"]))

    t_mp = time.time()
    with torch.inference_mode():
        mp_out = Ideogram46MagicPrompt.execute(
            clip=mp_clip,
            prompt=MAGIC_PROMPT_USER_REQUEST,
            seed=42,
            width=WIDTH,
            height=HEIGHT,
            max_length=2048,
            temperature=0.7,
            top_k=20,
            top_p=0.8,
            images={"image1": im_janky_t, "image2": im_clean_prev, "image3": im_janky_next},
        )
    magic_json = mp_out.result[0]
    dt_mp = time.time() - t_mp
    print(f"Official MagicPrompt VLM finished in {dt_mp:.2f}s!\n  JSON={magic_json}")
    (out_root / "magic_prompt_vlm_control.json").write_text(
        json.dumps({"dt_s": round(dt_mp, 3), "raw_minified": magic_json, "parsed": json.loads(magic_json)}, indent=2)
    )
    del mp_clip
    torch.cuda.empty_cache()

    # 2. Encode ALL prompt strings using the UNPATCHED CLIP (exact official ComfyUI workflow Node 2 -> Node 9!)
    prompts_map = {
        "orderA_generic_3ref": PROMPT_ORDER_A_3REF_JSON,
        "orderA_generic_4ref": PROMPT_ORDER_A_4REF_JSON,
        "orderB_generic_3ref": PROMPT_ORDER_B_3REF_JSON,
        "orderA_generic_clip_kuno": PROMPT_ORDER_A_3REF_CLIP_KUNOICHI_JSON,
        "orderA_plaintext_3ref": PROMPT_ORDER_A_3REF_PLAIN,
        "orderA_magicprompt_vlm": magic_json,
    }
    encoded: dict[str, Any] = {}
    with torch.inference_mode():
        for key, text in prompts_map.items():
            toks = clip.tokenize(text)
            cond = clip.encode_from_tokens_scheduled(toks)
            # Move tensors to CPU fp16/bf16 for compact cache
            cpu_cond = []
            for t_emb, meta in cond:
                cpu_meta = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in meta.items()}
                cpu_cond.append([t_emb.detach().cpu(), cpu_meta])
            encoded[key] = cpu_cond
            print(f"  Encoded {key:28s} | shape={tuple(cpu_cond[0][0].shape)} | chars={len(text)}")

    cache_path = out_root / "conds_cache.pt"
    torch.save({"conds": encoded, "prompts": prompts_map, "magic_prompt_dt_s": dt_mp}, cache_path)
    print(f"Saved {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB). Stage encode complete!")


def make_labeled_tile(u8: np.ndarray, title: str, subtitle: str, border_rgb: tuple[int, int, int] = (70, 85, 110)) -> Image.Image:
    im = Image.fromarray(u8)
    w, h = im.size
    header_h = 54
    canvas = Image.new("RGB", (w + 4, h + header_h + 4), border_rgb)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([2, 2, w + 1, header_h + 1], fill=(16, 20, 28))
    canvas.paste(im, (2, header_h + 2))
    try:
        font_b = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_s = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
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


def stage_render(comfy_root: Path, models_root: Path, out_root: Path, inputs: dict[str, dict[str, Path]]) -> None:
    """Stage 2: Load Ideogram 4.6 BF16 + Flux2 VAE only, run exact ComfyUI Edit workflow arms,
    3-step closed-loop autoregressive chain, Snapback check, and Swordswoman 2nd scene."""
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
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas, snapback
    from metrics import DinoScorer

    cache = torch.load(out_root / "conds_cache.pt", map_location="cpu", weights_only=False)
    conds_base: dict[str, Any] = cache["conds"]

    base_path = models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"
    vae_path = models_root / "vae" / "ig4" / "flux2-vae.safetensors"
    turbo_full_path = models_root / "loras" / "ig4" / "ideogram_4_6_turbotime_transfer.safetensors"
    turbo_801kb_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors"

    t0 = time.time()
    print("Loading Ideogram 4.6 BF16 + Flux2 VAE on GPU 1 (gpu_only=True)...")
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))
    base_mp = comfy.sd.load_diffusion_model(str(base_path))
    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    sig_4 = ideogram4_sigmas(4, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    print(f"Loaded IG 4.6 BF16 + Flux2 VAE in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Pre-encode static source frames into Flux2 VAE latents
    lat_cache: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def encode_u8_lat(u8: np.ndarray) -> torch.Tensor:
        return vae.encode(u8_to_comfy_img(u8))

    def get_src_lat(scene: str, name: str) -> torch.Tensor:
        k = f"{scene}__{name}"
        if k not in lat_cache:
            lat_cache[k] = encode_u8_lat(load_u8(inputs[scene][name]))
        return lat_cache[k]

    @torch.inference_mode()
    def run_ig46_edit(mp, cond_key: str, ref_lats: list[torch.Tensor], sigmas: torch.Tensor, seed: int) -> tuple[np.ndarray, float]:
        """Exact ComfyUI `ReferenceMultiLatent` + `BasicGuider` + `SamplerCustomAdvanced` + `VAEDecode`."""
        pos = node_helpers.conditioning_set_values(conds_base[cond_key], {"reference_latents": list(ref_lats)}, append=True)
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

    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # Kunoichi HD source latents & arrays
    k_clean0 = get_src_lat("kunoichi", "raw_f00")
    k_clean_prev = get_src_lat("kunoichi", "arm2_f30")
    k_janky_t = get_src_lat("kunoichi", "raw_f32")
    k_janky_next = get_src_lat("kunoichi", "raw_f34")

    k_u8_f00 = load_u8(inputs["kunoichi"]["raw_f00"])
    k_u8_f28 = load_u8(inputs["kunoichi"]["raw_f28"])
    k_u8_f30_clean = load_u8(inputs["kunoichi"]["arm2_f30"])
    k_u8_f30_raw = load_u8(inputs["kunoichi"]["raw_f30"])
    k_u8_f32_raw = load_u8(inputs["kunoichi"]["raw_f32"])
    k_u8_f32_arm2 = load_u8(inputs["kunoichi"]["arm2_f32"])
    k_u8_f34_raw = load_u8(inputs["kunoichi"]["raw_f34"])
    k_u8_f36_raw = load_u8(inputs["kunoichi"]["raw_f36"])

    # Warmup 1 step-free or short pass
    print("\n================ PART A: KUNOICHI HD f32 FLOATING-BOOT ZERO-SHOT MATRIX (1280x704) ================")
    part_a_results: dict[str, dict[str, Any]] = {}
    part_a_imgs: dict[str, np.ndarray] = {}

    native_arms = [
        ("arm1_orderA_generic_3ref_12s", "1. Order A [j_t, c_t-1, j_t+1] | Generic JSON (0 VLM) | 12s", "orderA_generic_3ref", [k_janky_t, k_clean_prev, k_janky_next]),
        ("arm2_orderA_generic_4ref_12s", "2. Order A + Anchor [j_t, c_t-1, j_t+1, c_0] | Generic JSON | 12s", "orderA_generic_4ref", [k_janky_t, k_clean_prev, k_janky_next, k_clean0]),
        ("arm3_orderB_cleanfirst_12s", "3. Order B [c_t-1, j_t, j_t+1] | Generic JSON (0 VLM) | 12s", "orderB_generic_3ref", [k_clean_prev, k_janky_t, k_janky_next]),
        ("arm4_orderA_generic_clip_12s", "4. Order A | Generic JSON + 1-Line Clip Prompt (0 VLM) | 12s", "orderA_generic_clip_kuno", [k_janky_t, k_clean_prev, k_janky_next]),
        ("arm5_orderA_plaintext_12s", "5. Order A | Plain English Generic (NO JSON, 0 VLM) | 12s", "orderA_plaintext_3ref", [k_janky_t, k_clean_prev, k_janky_next]),
        ("arm6_orderA_magicprompt_vlm_12s", "6. Order A | Official MagicPrompt VLM JSON (Control) | 12s", "orderA_magicprompt_vlm", [k_janky_t, k_clean_prev, k_janky_next]),
    ]

    for arm_id, label, ckey, rlist in native_arms:
        u8, dt = run_ig46_edit(base_mp, ckey, rlist, sig_12, SEED_MAIN)
        Image.fromarray(u8).save(tiles_dir / f"{arm_id}.png")
        part_a_imgs[arm_id] = u8
        part_a_results[arm_id] = {"label": label, "dt_s": round(dt, 2), "steps": 12}
        print(f"  {arm_id:34s} | {dt:5.2f}s | lapRMS={lap_rms_u8(u8):.2f}")

    # Snapback diagnostic on Arm 1 (diff against edit source = raw_f32!)
    sb_img = snapback(
        torch.from_numpy(part_a_imgs["arm1_orderA_generic_3ref_12s"].astype(np.float32) / 255.0),
        torch.from_numpy(k_u8_f32_raw.astype(np.float32) / 255.0),
        mask=None,
        change_threshold=15.0,
        blur=8.0,
        feather=60.0,
        shade_match=True,
    )
    sb_u8 = (sb_img.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(sb_u8).save(tiles_dir / "arm1_plus_snapback.png")
    part_a_imgs["arm1_plus_snapback"] = sb_u8
    part_a_results["arm1_plus_snapback"] = {"label": "1S. Arm 1 + Official Ideogram46Snapback(15/8/60)", "dt_s": part_a_results["arm1_orderA_generic_3ref_12s"]["dt_s"], "steps": 12}

    # Part B (Native 12s): 3-step closed-loop autoregressive rollout f28 -> f30 -> f32 -> f34 (Order A + c_0 anchor!)
    print("\n================ PART B1: 3-STEP CLOSED-LOOP AUTOREGRESSIVE CHAIN (12s Native, Order A 4-ref) ================")
    chain_12s: list[tuple[int, np.ndarray, float]] = [(28, k_u8_f28, 0.0)]
    prev_lat = get_src_lat("kunoichi", "raw_f28")
    for fi, fi_next in ((30, 32), (32, 34), (34, 36)):
        u8_c, dt_c = run_ig46_edit(
            base_mp,
            "orderA_generic_4ref",
            [get_src_lat("kunoichi", f"raw_f{fi:02d}"), prev_lat, get_src_lat("kunoichi", f"raw_f{fi_next:02d}"), k_clean0],
            sig_12,
            SEED_MAIN,  # fixed seed across frames = temporally correlated initial noise!
        )
        Image.fromarray(u8_c).save(tiles_dir / f"chain12s_f{fi:02d}.png")
        chain_12s.append((fi, u8_c, dt_c))
        prev_lat = encode_u8_lat(u8_c)
        print(f"  chain12s f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    # Part C (Native 12s): Swordswoman Cartwheel HD f41 (2nd completely different anime scene!)
    print("\n================ PART C1: SWORDSWOMAN HD f41 ZERO-SHOT (12s Native, Order A Generic JSON) ================")
    sw_c0 = get_src_lat("swordswoman", "raw_f00")
    sw_c_prev = get_src_lat("swordswoman", "lcm_f39")
    sw_j_t = get_src_lat("swordswoman", "raw_f41")
    sw_j_next = get_src_lat("swordswoman", "raw_f43")
    sw_12s_3ref, dt_sw12 = run_ig46_edit(base_mp, "orderA_generic_3ref", [sw_j_t, sw_c_prev, sw_j_next], sig_12, SEED_MAIN)
    Image.fromarray(sw_12s_3ref).save(tiles_dir / "sw_orderA_generic_3ref_12s.png")
    print(f"  sw_orderA_generic_3ref_12s | {dt_sw12:5.2f}s | lapRMS={lap_rms_u8(sw_12s_3ref):.2f}")
    sw_12s_4ref, dt_sw12_4 = run_ig46_edit(base_mp, "orderA_generic_4ref", [sw_j_t, sw_c_prev, sw_j_next, sw_c0], sig_12, SEED_MAIN)
    Image.fromarray(sw_12s_4ref).save(tiles_dir / "sw_orderA_generic_4ref_12s.png")
    print(f"  sw_orderA_generic_4ref_12s | {dt_sw12_4:5.2f}s | lapRMS={lap_rms_u8(sw_12s_4ref):.2f}")

    # TurboTime 4-step arms! Load LoRA cleanly via clone (lightweight, gpu_only=True)
    print("\n================ PART D: 4-STEP TURBOTIME EDIT ARMS (Full 885MB Transfer & 801KB Sub-1MB R1) ================")
    lsd_full = comfy.utils.load_torch_file(str(turbo_full_path), safe_load=True)
    mp_turbo4, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd_full, 1.0, 0.0)
    del lsd_full

    u8_t4, dt_t4 = run_ig46_edit(mp_turbo4, "orderA_generic_3ref", [k_janky_t, k_clean_prev, k_janky_next], sig_4, SEED_MAIN)
    Image.fromarray(u8_t4).save(tiles_dir / "arm7_orderA_generic_4s_turbo.png")
    part_a_imgs["arm7_orderA_generic_4s_turbo"] = u8_t4
    part_a_results["arm7_orderA_generic_4s_turbo"] = {"label": "7. Order A | Generic JSON (0 VLM) | 4s TurboTime Transfer", "dt_s": round(dt_t4, 2), "steps": 4}
    print(f"  arm7_orderA_generic_4s_turbo | {dt_t4:5.2f}s | lapRMS={lap_rms_u8(u8_t4):.2f}")

    # 3-step autoregressive chain at 4s TurboTime!
    chain_4s: list[tuple[int, np.ndarray, float]] = [(28, k_u8_f28, 0.0)]
    prev_lat4 = get_src_lat("kunoichi", "raw_f28")
    for fi, fi_next in ((30, 32), (32, 34), (34, 36)):
        u8_c, dt_c = run_ig46_edit(
            mp_turbo4,
            "orderA_generic_4ref",
            [get_src_lat("kunoichi", f"raw_f{fi:02d}"), prev_lat4, get_src_lat("kunoichi", f"raw_f{fi_next:02d}"), k_clean0],
            sig_4,
            SEED_MAIN,
        )
        Image.fromarray(u8_c).save(tiles_dir / f"chain4s_f{fi:02d}.png")
        chain_4s.append((fi, u8_c, dt_c))
        prev_lat4 = encode_u8_lat(u8_c)
        print(f"  chain4s  f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    sw_4s_3ref, dt_sw4 = run_ig46_edit(mp_turbo4, "orderA_generic_3ref", [sw_j_t, sw_c_prev, sw_j_next], sig_4, SEED_MAIN)
    Image.fromarray(sw_4s_3ref).save(tiles_dir / "sw_orderA_generic_3ref_4s_turbo.png")
    print(f"  sw_orderA_generic_3ref_4s_turbo | {dt_sw4:5.2f}s | lapRMS={lap_rms_u8(sw_4s_3ref):.2f}")
    del mp_turbo4
    torch.cuda.empty_cache()

    # Sub-1MB 801 KB R1 Turbo LoRA curiosity arm!
    lsd_801 = comfy.utils.load_torch_file(str(turbo_801kb_path), safe_load=True)
    mp_801, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd_801, 1.0, 0.0)
    del lsd_801
    u8_801, dt_801 = run_ig46_edit(mp_801, "orderA_generic_3ref", [k_janky_t, k_clean_prev, k_janky_next], sig_4, SEED_MAIN)
    Image.fromarray(u8_801).save(tiles_dir / "arm8_orderA_generic_4s_801kb.png")
    part_a_imgs["arm8_orderA_generic_4s_801kb"] = u8_801
    part_a_results["arm8_orderA_generic_4s_801kb"] = {"label": "8. Order A | Generic JSON (0 VLM) | 4s 801KB Sub-1MB R1", "dt_s": round(dt_801, 2), "steps": 4}
    print(f"  arm8_orderA_generic_4s_801kb | {dt_801:5.2f}s | lapRMS={lap_rms_u8(u8_801):.2f}")
    del mp_801, base_mp, vae
    torch.cuda.empty_cache()
    trim_host_ram()

    # ================ PART E: QUANTITATIVE SCORING & HIGH-RES CONTACT SHEETS ================
    print("\n================ PART E: DINOv2 & SHARPNESS SCORING + CONTACT SHEETS ================")
    dino = DinoScorer(device="cuda:0")

    def crop_box(u8: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = box
        return u8[y1:y2, x1:x2]

    flip_box = (320, 0, 880, 560)   # exact 560x560 Kunoichi flip + floating-boot region from Exp 84!
    boot_box = (480, 0, 680, 180)   # exact top-edge floating-boot zone in f32!
    sw_box = (374, 69, 758, 453)    # exact 384x384 Swordswoman crop from Exp 83!

    e_k_f32_raw = dino.embed([Image.fromarray(k_u8_f32_raw)])
    e_k_f30_clean = dino.embed([Image.fromarray(k_u8_f30_clean)])
    e_k_f00 = dino.embed([Image.fromarray(k_u8_f00)])
    e_k_f32_arm2 = dino.embed([Image.fromarray(k_u8_f32_arm2)])

    for arm_id, u8 in part_a_imgs.items():
        em = dino.embed([Image.fromarray(u8)])
        l1_janky = float(np.abs(u8.astype(np.float32) - k_u8_f32_raw.astype(np.float32)).mean())
        l1_prev = float(np.abs(u8.astype(np.float32) - k_u8_f30_clean.astype(np.float32)).mean())
        l1_boot = float(np.abs(crop_box(u8, boot_box).astype(np.float32) - crop_box(k_u8_f32_raw, boot_box).astype(np.float32)).mean())
        bg_mask = np.ones((HEIGHT, WIDTH), dtype=bool)
        bg_mask[0:620, 260:1020] = False
        l1_bg = float(np.abs(u8[bg_mask].astype(np.float32) - k_u8_f32_raw[bg_mask].astype(np.float32)).mean())
        part_a_results[arm_id].update({
            "full_lapRMS": round(lap_rms_u8(u8), 2),
            "flip_lapRMS": round(lap_rms_u8(crop_box(u8, flip_box)), 2),
            "l1_vs_janky_t": round(l1_janky, 2),
            "l1_vs_clean_prev": round(l1_prev, 2),
            "l1_boot_zone": round(l1_boot, 2),
            "l1_bg_outer": round(l1_bg, 2),
            "dino_vs_janky_t": round(float((em * e_k_f32_raw).sum().item()), 4),
            "dino_vs_clean_prev": round(float((em * e_k_f30_clean).sum().item()), 4),
            "dino_vs_clean_0": round(float((em * e_k_f00).sum().item()), 4),
            "dino_vs_h3_arm2_oracle": round(float((em * e_k_f32_arm2).sum().item()), 4),
        })

    # Reference baselines for sheet
    k_refs_metrics = {
        "input_clean_prev_f30": {"lap": round(lap_rms_u8(crop_box(k_u8_f30_clean, flip_box)), 2)},
        "input_janky_f32_raw": {"lap": round(lap_rms_u8(crop_box(k_u8_f32_raw, flip_box)), 2)},
        "input_janky_f34_raw": {"lap": round(lap_rms_u8(crop_box(k_u8_f34_raw, flip_box)), 2)},
        "oracle_h3_arm2_f32": {"lap": round(lap_rms_u8(crop_box(k_u8_f32_arm2, flip_box)), 2)},
    }

    # Sheet 1: 1:1 560x560 Flip-Zone Microscope (Inputs + H3 Arm2 Oracle + ALL 8 IG4.6 Arms + Snapback = 12 tiles, 4x3!)
    sheet1_tiles = [
        make_labeled_tile(crop_box(k_u8_f30_clean, flip_box), "INPUT: clean_{t-1} (Arm2 f30)", f"Crisp prev frame | FlipL={k_refs_metrics['input_clean_prev_f30']['lap']}", (56, 189, 248)),
        make_labeled_tile(crop_box(k_u8_f32_raw, flip_box), "INPUT: janky_t (Raw f32 BOOT!)", f"Detached top-edge boot | FlipL={k_refs_metrics['input_janky_f32_raw']['lap']}", (248, 113, 113)),
        make_labeled_tile(crop_box(k_u8_f34_raw, flip_box), "INPUT: janky_{t+1} (Raw f34)", f"Next frame (2 clean legs) | FlipL={k_refs_metrics['input_janky_f34_raw']['lap']}", (251, 191, 36)),
        make_labeled_tile(crop_box(k_u8_f32_arm2, flip_box), "H3 ORACLE: Exp84 Arm2 f32", f"H3 Inpaint reference | FlipL={k_refs_metrics['oracle_h3_arm2_f32']['lap']}", (74, 222, 128)),
    ]
    arm_order = [
        "arm1_orderA_generic_3ref_12s",
        "arm2_orderA_generic_4ref_12s",
        "arm3_orderB_cleanfirst_12s",
        "arm4_orderA_generic_clip_12s",
        "arm5_orderA_plaintext_12s",
        "arm6_orderA_magicprompt_vlm_12s",
        "arm7_orderA_generic_4s_turbo",
        "arm8_orderA_generic_4s_801kb",
    ]
    for aid in arm_order:
        r = part_a_results[aid]
        short_t = r["label"].split("|")[0].strip() + " | " + r["label"].split("|")[-1].strip()
        sub = f"{r['dt_s']}s | FlipL={r['flip_lapRMS']} | L1j={r['l1_vs_janky_t']} | BootL1={r['l1_boot_zone']} | BG={r['l1_bg_outer']}"
        sheet1_tiles.append(make_labeled_tile(crop_box(part_a_imgs[aid], flip_box), short_t, sub))

    build_grid(
        sheet1_tiles, ncols=4,
        out_path=out_root / "exp85_kunoichi_f32_crop1to1_matrix.jpg",
        banner="Exp 85 Zero-Shot Ideogram 4.6 Frame Cleaner (Official ComfyUI Edit Settings) — Kunoichi HD f32 1:1 Flip-Zone Matrix",
    )

    # Sheet 2: Full-Frame 1280x704 (resized 640x352 per tile) comparison of key arms + Snapback (3x3)
    def half_u8(u8: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(u8).resize((640, 352), Image.LANCZOS), dtype=np.uint8)

    sheet2_tiles = [
        make_labeled_tile(half_u8(k_u8_f32_raw), "RAW INPUT janky_t (f32)", "Floating top-center boot + smear", (248, 113, 113)),
        make_labeled_tile(half_u8(part_a_imgs["arm1_orderA_generic_3ref_12s"]), "1. Order A 3-Ref Generic JSON (12s)", f"{part_a_results['arm1_orderA_generic_3ref_12s']['dt_s']}s | BG_L1={part_a_results['arm1_orderA_generic_3ref_12s']['l1_bg_outer']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm1_plus_snapback"]), "1S. Arm 1 + Official Snapback(15/8/60)", f"BG_L1={part_a_results['arm1_plus_snapback']['l1_bg_outer']} | BootL1={part_a_results['arm1_plus_snapback']['l1_boot_zone']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm2_orderA_generic_4ref_12s"]), "2. Order A 4-Ref (+c_0 Anchor, 12s)", f"{part_a_results['arm2_orderA_generic_4ref_12s']['dt_s']}s | BG_L1={part_a_results['arm2_orderA_generic_4ref_12s']['l1_bg_outer']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm3_orderB_cleanfirst_12s"]), "3. Order B [clean_prev first] (12s)", f"{part_a_results['arm3_orderB_cleanfirst_12s']['dt_s']}s | BG_L1={part_a_results['arm3_orderB_cleanfirst_12s']['l1_bg_outer']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm4_orderA_generic_clip_12s"]), "4. Order A + 1-Line Clip Prompt (12s)", f"{part_a_results['arm4_orderA_generic_clip_12s']['dt_s']}s | BG_L1={part_a_results['arm4_orderA_generic_clip_12s']['l1_bg_outer']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm6_orderA_magicprompt_vlm_12s"]), "6. Official MagicPrompt VLM JSON (12s)", f"{part_a_results['arm6_orderA_magicprompt_vlm_12s']['dt_s']}s | BG_L1={part_a_results['arm6_orderA_magicprompt_vlm_12s']['l1_bg_outer']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm7_orderA_generic_4s_turbo"]), "7. Order A Generic + 4s TurboTime", f"{part_a_results['arm7_orderA_generic_4s_turbo']['dt_s']}s | BG_L1={part_a_results['arm7_orderA_generic_4s_turbo']['l1_bg_outer']}"),
        make_labeled_tile(half_u8(part_a_imgs["arm8_orderA_generic_4s_801kb"]), "8. Order A Generic + 4s 801KB R1", f"{part_a_results['arm8_orderA_generic_4s_801kb']['dt_s']}s | BG_L1={part_a_results['arm8_orderA_generic_4s_801kb']['l1_bg_outer']}"),
    ]
    build_grid(
        sheet2_tiles, ncols=3,
        out_path=out_root / "exp85_kunoichi_f32_fullframe_matrix.jpg",
        banner="Exp 85 Zero-Shot Ideogram 4.6 Frame Cleaner — Full-Frame 1280x704 Composition & Background Stability",
    )

    # Sheet 3: 3-Step Closed-Loop Autoregressive Chain (Raw vs 12s Native vs 4s TurboTime, f28/f30/f32/f34, 4x3)
    chain_tiles = []
    raw_chain = [(28, k_u8_f28), (30, k_u8_f30_raw), (32, k_u8_f32_raw), (34, k_u8_f34_raw)]
    for fi, u8 in raw_chain:
        chain_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"RAW Stage-1 f{fi:02d}", f"FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f}", (248, 113, 113)))
    for fi, u8, dt_c in chain_12s:
        tag = "SEED c_0/f28" if fi == 28 else f"AR Step ({dt_c:.1f}s)"
        chain_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"IG4.6 12s AR f{fi:02d}", f"{tag} | FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f}", (56, 189, 248)))
    for fi, u8, dt_c in chain_4s:
        tag = "SEED c_0/f28" if fi == 28 else f"AR Step ({dt_c:.1f}s)"
        chain_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"IG4.6 4s Turbo AR f{fi:02d}", f"{tag} | FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f}", (192, 132, 252)))

    build_grid(
        chain_tiles, ncols=4,
        out_path=out_root / "exp85_kunoichi_autoregressive_chain_crop1to1.jpg",
        banner="Exp 85 Closed-Loop Autoregressive Drift Test (f28 -> f30 -> f32 -> f34, Zero-Shot Order A 4-Ref Generic JSON)",
    )

    # Sheet 4: Swordswoman Cartwheel HD f41 (2nd Scene, 1:1 384px crops, 3x2)
    sw_u8_f39 = load_u8(inputs["swordswoman"]["lcm_f39"])
    sw_u8_f41_raw = load_u8(inputs["swordswoman"]["raw_f41"])
    sw_u8_f43_raw = load_u8(inputs["swordswoman"]["raw_f43"])
    sw_u8_f41_lcm = load_u8(inputs["swordswoman"]["lcm_f41"])
    sw_tiles = [
        make_labeled_tile(crop_box(sw_u8_f39, sw_box), "INPUT: clean_{t-1} (f39)", f"CropL={lap_rms_u8(crop_box(sw_u8_f39, sw_box)):.2f}", (56, 189, 248)),
        make_labeled_tile(crop_box(sw_u8_f41_raw, sw_box), "INPUT: janky_t (Raw f41)", f"Smeared hair/arm | CropL={lap_rms_u8(crop_box(sw_u8_f41_raw, sw_box)):.2f}", (248, 113, 113)),
        make_labeled_tile(crop_box(sw_u8_f43_raw, sw_box), "INPUT: janky_{t+1} (Raw f43)", f"CropL={lap_rms_u8(crop_box(sw_u8_f43_raw, sw_box)):.2f}", (251, 191, 36)),
        make_labeled_tile(crop_box(sw_12s_3ref, sw_box), "IG4.6 12s Generic 3-Ref", f"{dt_sw12:.2f}s | CropL={lap_rms_u8(crop_box(sw_12s_3ref, sw_box)):.2f}", (74, 222, 128)),
        make_labeled_tile(crop_box(sw_12s_4ref, sw_box), "IG4.6 12s Generic 4-Ref (+c0)", f"{dt_sw12_4:.2f}s | CropL={lap_rms_u8(crop_box(sw_12s_4ref, sw_box)):.2f}", (74, 222, 128)),
        make_labeled_tile(crop_box(sw_4s_3ref, sw_box), "IG4.6 4s TurboTime 3-Ref", f"{dt_sw4:.2f}s | CropL={lap_rms_u8(crop_box(sw_4s_3ref, sw_box)):.2f}", (192, 132, 252)),
    ]
    build_grid(
        sw_tiles, ncols=3,
        out_path=out_root / "exp85_swordswoman_f41_crop1to1.jpg",
        banner="Exp 85 Zero-Shot Ideogram 4.6 Frame Cleaner — 2nd Scene: Swordswoman Cartwheel HD f41 (0 VLM Generic JSON)",
    )

    # Save metrics JSON
    summary = {
        "exp": "exp85_ig46_zeroshot_frame_cleaner_probe",
        "resolution": [WIDTH, HEIGHT],
        "seed": SEED_MAIN,
        "scheduler": {"node": "Ideogram4Scheduler", "mu": 1.25, "std": 2.25, "alpha": 0.25, "sampler": "euler", "guider": "BasicGuider(cfg=1.0)"},
        "magic_prompt_vlm_dt_s": round(float(cache["magic_prompt_dt_s"]), 3),
        "kunoichi_refs": k_refs_metrics,
        "kunoichi_f32_arms": part_a_results,
        "swordswoman_f41": {
            "raw_crop_lap": round(lap_rms_u8(crop_box(sw_u8_f41_raw, sw_box)), 2),
            "h3_lcm_oracle_crop_lap": round(lap_rms_u8(crop_box(sw_u8_f41_lcm, sw_box)), 2),
            "ig46_12s_3ref": {"dt_s": round(dt_sw12, 2), "crop_lap": round(lap_rms_u8(crop_box(sw_12s_3ref, sw_box)), 2)},
            "ig46_12s_4ref": {"dt_s": round(dt_sw12_4, 2), "crop_lap": round(lap_rms_u8(crop_box(sw_12s_4ref, sw_box)), 2)},
            "ig46_4s_turbo_3ref": {"dt_s": round(dt_sw4, 2), "crop_lap": round(lap_rms_u8(crop_box(sw_4s_3ref, sw_box)), 2)},
        },
    }
    (out_root / "exp85_metrics.json").write_text(json.dumps(summary, indent=2))
    print("\n================ EXP 85 SUMMARY ================")
    for aid, r in part_a_results.items():
        print(
            f"  {aid:34s} | {r['dt_s']:5.2f}s | FlipL={r['flip_lapRMS']:5.2f} | "
            f"L1j={r['l1_vs_janky_t']:5.2f} | L1prev={r['l1_vs_clean_prev']:5.2f} | "
            f"BootL1={r['l1_boot_zone']:5.2f} | BG={r['l1_bg_outer']:5.2f} | "
            f"DINO_j={r['dino_vs_janky_t']:.4f} | DINO_prev={r['dino_vs_clean_prev']:.4f}"
        )
    print(f"\nSaved all sheets & metrics to {out_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 85: Ideogram 4.6 Zero-Shot Frame Cleaner Probe")
    parser.add_argument("--stage", choices=["encode", "render"], required=True)
    args_cli = parser.parse_args()

    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp85_ig46_zeroshot_cleaner"
    out_root.mkdir(parents=True, exist_ok=True)

    inputs = prepare_input_frames(turbo_out, out_root / "inputs")
    if args_cli.stage == "encode":
        stage_encode(comfy_root, models_root, out_root, inputs)
    else:
        stage_render(comfy_root, models_root, out_root, inputs)


if __name__ == "__main__":
    main()
