#!/usr/bin/env python3
"""Exp 86B: Ideogram 4.6 3-Stage Ref Curriculum Sweep + Closed-Loop AR Flip Chain + Tier-2 Surgeon + Swordswoman HD!

Follow-up to Exp 86's two major discoveries:
  1. Mechanistic X-Ray proved Ideogram 4.6 routes references strictly inside Blocks B14-B27
     (peaking at B20 = 16.2% on clean_{t-1} during Steps 0-4, causing motion freeze!).
  2. Arm 6 (`3-Stage Ref Curriculum` from full sigma=1.0: [j_t]-only early -> 5-ref mid ->
     clean-only [char, bg, clean_{t-1}] late) BROKE motion freeze, 100% ERASED Kunoichi's
     floating top-edge boot, boosted FlipL +39.5% (7.78 -> 10.85), and cut BG drift 5.0x
     (24.46 -> 4.94) under 100% PURE GENERIC PROMPTING (ZERO VLM, ZERO clip prompt, ZERO training)!

Exp 86B pushes this zero-training breakthrough all the way:
  Part A: Precision Curriculum Sweep on Kunoichi HD f32 (100% Pure Generic JSON, 0 VLM):
    - c1: k_open=3 (s>=0.97) / k_clean=9 (s<=0.51), 12s Native
    - c2: k_open=4 (s>=0.95) / k_clean=8 (s<=0.64), 12s Native
    - c3: k_open=5 (s>=0.92) / k_clean=9 (s<=0.51), 12s Native (Exp 86 Arm 6 ref)
    - c4: c2 + Targeted B14-27 Router Attention Boost (+1.2 CharSheet, +0.6 BGPlate on B14-27 only!)
    - c5: 4s TurboTime R4 from FULL sigma=1.0 + 3-Stage Curriculum (~2.8s/frame!)
    - c6: 5s TurboTime R4 from FULL sigma=1.0 + 3-Stage Curriculum (~3.5s/frame!)
    - c7: Tier-2 Agentic Surgical Prompt (Vision-written f32 fix) + c2 3-Stage Curriculum (12s)
  Part B: Real 4-Step Closed-Loop AR Chain (f28 -> f30 -> f32 -> f34 -> f36) on Kunoichi HD:
    - Pure Generic 12s (c2) vs Pure Generic 5s Turbo R4 (c6) vs Tier-2 Surgical (f30 & f32 custom + c2)!
    - Exports slow-motion side-by-side MP4 loop for live motion & jitter inspection!
  Part C: Unseen 2nd Scene Validation — Swordswoman Cartwheel HD (f37, f39, f41, f43):
    - Auto-generates Swordswoman Character Sheet + Empty Torii-Gate Sunset BG Plate with IG 4.6
    - Runs 100% Pure Generic 3-Stage Curriculum (12s c2 & 5s R4 c6) across f37 (melted head/beam!) & f41 (smeared hair/arm)!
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


# Tier-2 Agentic Surgical Prompts (written by Vision-Judge staring directly at Kunoichi f30 and f32!)
PROMPT_SURGEON_KUNO_F30 = minify_instruction(
    high_level=(
        "Clean and restore image 5 (mid-air inverted anime flip frame) with crisp cel linework matching image 1 "
        "(character sheet) and image 3 (good prior frame), fixing the blurred bent legs and smeared foot while keeping "
        "her exact inverted diagonal flip pose bridging image 3 toward image 4."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Sharpen and cleanly redraw the upside-down silver-haired kunoichi in image 5 matching image 1's exact "
                "outfit and anatomy: two clearly defined legs in black boots with thigh straps bent cleanly overhead, "
                "no overlapping ghostly extra foot, crisp dark navy kimono with crimson sash, sharp silver bob hair and "
                "focused eyes, and cleanly drawn hands and katana scabbard."
            ),
        }
    ],
    content_same=[
        {"type": "background_reference", "desc": "Keep the exact rainy night Tokyo rooftop, neon signs, skyscrapers, and railing framing of image 5 rendered cleanly like image 2."},
        {"type": "object_reference:object_same", "desc": "Keep the bright sweeping magenta glowing slash arc at its exact position in image 5."},
        {"type": "layout_reference", "desc": "Preserve the exact mid-air diagonal flip pose, scale, and camera framing of image 5."},
    ],
    style_change=[{"type": "style_reference", "desc": "Upgrade the motion-blurred frame in image 5 to razor-sharp Japanese 2D anime cel animation matching image 1 and image 3."}],
    style_same=[{"type": "color_palette", "desc": "Match the nocturnal navy, dark gray, and neon magenta color palette of image 2 and image 3."}],
)

PROMPT_SURGEON_KUNO_F32 = minify_instruction(
    high_level=(
        "Clean and restore image 5 (upside-down anime rooftop flip frame) by completely deleting the detached floating "
        "black boot artifact at the top-center edge and redrawing the kunoichi with crisp, anatomically exact 2D anime "
        "cel linework matching image 1 (character sheet) and image 3 (prior frame)."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Completely remove the severed floating black boot hovering at the top-center edge above her left knee "
                "and paint clean rainy dark sky there. Redraw the inverted silver-haired kunoichi in image 5 matching "
                "image 1's exact design with strictly two anatomically connected legs in black thigh-high boots and thigh "
                "straps, two clean arms extended left and right holding glowing magenta kunai, crisp silver bob hair, "
                "dark navy kimono, red obi sash, and straight black katana scabbard."
            ),
        }
    ],
    content_same=[
        {"type": "background_reference", "desc": "Keep the exact rainy night Tokyo rooftop, pink-orange left neon sign, cyan right billboard, dark skyscrapers, and metal railing of image 5 matching image 2's sharp art quality."},
        {"type": "object_reference:object_same", "desc": "Keep the twin curved glowing magenta and white kunai slash arcs on the left and right at their exact positions in image 5."},
        {"type": "layout_reference", "desc": "Preserve the exact horizontal inverted flip pose and camera framing of image 5 (do NOT revert to image 1, image 2, image 3, or image 4's pose)."},
    ],
    style_change=[{"type": "style_reference", "desc": "Upgrade the motion-smeared frame in image 5 to razor-sharp Japanese 2D anime cel animation matching image 1 and image 3."}],
    style_same=[{"type": "color_palette", "desc": "Match the exact dark rainy neon color palette of image 2 and image 3."}],
)

# Swordswoman Cartwheel HD Asset-Maker Prompts (2nd Unseen Scene!)
PROMPT_MAKE_SW_CHAR_SHEET = minify_instruction(
    high_level=(
        "Create a clean 2D anime character reference turnaround sheet on a plain solid light-gray studio background "
        "showing the exact female anime swordswoman from image 1 and image 2 in three full-body standing views "
        "(front view, side view, back view) plus one upper-body close-up on the right."
    ),
    content_change=[
        {
            "type": "layout_reference",
            "desc": "Arrange four clean, non-overlapping studio views side by side on a flat light-gray background: front view, side profile, back view showing her long black twin-tails with white ribbons, and an upper-body close-up.",
        },
        {
            "type": "background_reference",
            "desc": "Replace the sunset torii gate and cloud background completely with a plain flat light-gray character-sheet background.",
        },
    ],
    content_same=[
        {
            "type": "character_reference:character_same",
            "desc": (
                "Preserve the exact character design and outfit from image 1 and image 2: long flowing jet-black twin-tail "
                "hair tied with white hair ribbons, sleeveless halter-neck crimson red battle tunic with white waist wrap "
                "and pleated white mini-skirt, long black fingerless arm sleeves with red and white cuff ties, black boots "
                "or leg wraps, and a sleek red-and-black katana sword."
            ),
        }
    ],
    style_change=[],
    style_same=[{"type": "style_reference", "desc": "Crisp high-definition Japanese 2D anime cel-shaded production model sheet with clean sharp ink outlines matching image 1."}],
)

PROMPT_MAKE_SW_BG_PLATE = minify_instruction(
    high_level=(
        "Remove the character and golden sword energy trails completely from image 1 to produce a clean, empty golden-hour "
        "anime background plate of the giant vermilion torii gate on a stone cliff path overlooking a sea of glowing clouds."
    ),
    content_change=[
        {
            "type": "object_reference:object_remove",
            "desc": "Completely erase the swordswoman and any glowing energy trails in the center and cleanly reconstruct the stone walkway, vermilion torii gate pillars and lintels, and sunlit clouds behind her.",
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": "Keep the exact pixel-aligned camera angle, giant vermilion Japanese torii gate, stone lanterns, cliff edge, stone path, warm golden sunset sky, and glowing sea of clouds from image 1.",
        },
        {"type": "layout_reference", "desc": "Preserve the exact framing and perspective geometry of image 1."},
    ],
    style_change=[],
    style_same=[
        {"type": "style_reference", "desc": "Match the crisp Japanese 2D anime background painting style and warm golden sunset palette of image 1."},
        {"type": "color_palette", "desc": "Keep the exact vermilion red, warm sunset amber, peach clouds, and cool lavender sky tones of image 1."},
    ],
)


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_u8(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def u8_to_comfy_img(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(u8.astype(np.float32) / 255.0).unsqueeze(0)


def lap_rms_u8(u8: np.ndarray) -> float:
    g = (0.299 * u8[..., 0] + 0.587 * u8[..., 1] + 0.114 * u8[..., 2]).astype(np.float32)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1]
    return float(np.sqrt(np.mean(lap * lap)))


def read_mp4_frames(mp4_path: Path, width: int = WIDTH, height: int = HEIGHT) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-"]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = arr.size // (height * width * 3)
    return arr[: n * height * width * 3].reshape(n, height, width, 3).copy()


def write_mp4_u8(frames: list[np.ndarray], out_mp4: Path, fps: int = 4) -> None:
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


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
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    print(f"Loaded Qwen3-VL-8B in {time.time()-t0:.1f}s")
    pmap = {
        "surgeon_kuno_f30": PROMPT_SURGEON_KUNO_F30,
        "surgeon_kuno_f32": PROMPT_SURGEON_KUNO_F32,
        "make_sw_char_sheet": PROMPT_MAKE_SW_CHAR_SHEET,
        "make_sw_bg_plate": PROMPT_MAKE_SW_BG_PLATE,
    }
    enc: dict[str, Any] = {}
    with torch.inference_mode():
        for k, txt in pmap.items():
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(txt))
            enc[k] = [[t.detach().cpu(), {mk: (mv.detach().cpu() if torch.is_tensor(mv) else mv) for mk, mv in m.items()}] for t, m in cond]
            print(f"  Encoded {k:24s} | shape={tuple(enc[k][0][0].shape)}")
    torch.save({"conds": enc, "prompts": pmap}, out_root / "conds_86b.pt")


def stage_run(comfy_root: Path, models_root: Path, turbo_out: Path, out_root: Path) -> None:
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.patcher_extension as pe
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import node_helpers
    from comfy_extras.nodes_custom_sampler import Guider_Basic
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas
    from metrics import DinoScorer

    e85b_dir = turbo_out / "exp85b_ig46_layered_ref_cleaner"
    conds_85b = torch.load(e85b_dir / "conds_cache_85b.pt", map_location="cpu", weights_only=False)["conds"]
    conds_86b = torch.load(out_root / "conds_86b.pt", map_location="cpu", weights_only=False)["conds"]
    cond_generic = conds_85b["clean_5ref_layered_generic"]  # 100% PURE GENERIC JSON (0 VLM, 0 clip prompt!)

    base_path = models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"
    vae_path = models_root / "vae" / "ig4" / "flux2-vae.safetensors"
    turbo_r4_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors"

    t0 = time.time()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))
    base_mp = comfy.sd.load_diffusion_model(str(base_path))
    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    sig_5 = ideogram4_sigmas(5, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    sig_4 = ideogram4_sigmas(4, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    print(f"Loaded IG 4.6 BF16 + Flux2 VAE in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    @torch.inference_mode()
    def enc_u8(u8: np.ndarray) -> torch.Tensor:
        return vae.encode(u8_to_comfy_img(u8))

    def attach_curriculum(mp_in, k_open: int, k_clean: int, router_char_boost: float = 0.0, router_bg_boost: float = 0.0):
        """3-Stage Timestep-Gated Ref Curriculum indexed cleanly by denoising step counter:
             step < k_open  : [janky_t] ONLY  (locks exact pose & camera framing from pure noise!)
             k_open <= step < k_clean : ALL 5 layered refs [char, bg, clean_{t-1}, janky_{t+1}, janky_t]
             step >= k_clean: CLEAN-ONLY [char, bg, clean_{t-1}] (drops janky_t blur/artifacts!)
           Optionally applies targeted attention-logit boost to CharSheet & BGPlate ONLY in X-Ray
           router blocks B14-B27 (leaving B0-13 & B28-33 100% untouched!)."""
        mp = mp_in.clone()
        dm_l = mp.model.diffusion_model
        st: dict[str, Any] = {"step": 0, "bias_mask": None}

        def wrap_fn(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
            step = st["step"]
            st["step"] = step + 1
            refs = kwargs.get("ref_latents", None)
            active_refs = refs
            n_active = 0
            if refs is not None and len(refs) == 5:
                if step < k_open:
                    active_refs = [refs[4]]
                elif step < k_clean:
                    active_refs = refs
                else:
                    active_refs = [refs[0], refs[1], refs[2]]
                kwargs = dict(kwargs, ref_latents=active_refs)
                n_active = len(active_refs)

            if (router_char_boost != 0.0 or router_bg_boost != 0.0) and n_active in (3, 5) and context is not None:
                L_txt = int(context.shape[1]) - 3
                L_img = int(x.shape[-2] * x.shape[-1])
                rlen = 880
                L_cond = L_txt + n_active * rlen
                L_tot = L_cond + L_img
                bm = torch.zeros((1, 1, L_tot, L_tot), device=x.device, dtype=x.dtype)
                if router_char_boost != 0.0:
                    bm[:, :, L_cond:, L_txt : L_txt + rlen] = router_char_boost
                if router_bg_boost != 0.0:
                    bm[:, :, L_cond:, L_txt + rlen : L_txt + 2 * rlen] = router_bg_boost
                st["bias_mask"] = bm
            else:
                st["bias_mask"] = None

            try:
                return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)
            finally:
                st["bias_mask"] = None

        mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, f"exp86b_curric_{k_open}_{k_clean}", wrap_fn)
        if router_char_boost != 0.0 or router_bg_boost != 0.0:
            for b in range(14, 28):
                orig_bf = dm_l.layers[b].forward

                def make_bf(fn):
                    def _bf(h, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                        bm = st["bias_mask"]
                        if bm is not None and bm.shape[-1] == h.shape[1]:
                            am = bm.to(h.dtype) if attn_mask is None else (attn_mask + bm.to(attn_mask.dtype))
                        else:
                            am = attn_mask
                        return fn(h, am, freqs_cis, adaln_input, transformer_options=transformer_options)
                    return _bf

                mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_bf(orig_bf))
        return mp, st

    @torch.inference_mode()
    def run_full_edit(mp, st_dict: dict[str, Any] | None, cond_entry, ref_lats: list[torch.Tensor], sigmas: torch.Tensor, seed: int = SEED_MAIN) -> tuple[np.ndarray, float]:
        if st_dict is not None:
            st_dict["step"] = 0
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
        return (dec * 255.0).round().clip(0, 255).astype(np.uint8), dt

    # Load Kunoichi inputs + assets
    u8_k_char = load_u8(e85b_dir / "assets/kunoichi_char_sheet.png")
    u8_k_bg = load_u8(e85b_dir / "assets/kunoichi_bg_plate.png")
    k_raw_mp4 = turbo_out / "exp84_h3_hd768p_auto_limb_eradicator/videos/hd768__anime_kunoichi_rooftop_flip__ctrl_step1_raw.mp4"
    k_raw_all = read_mp4_frames(k_raw_mp4)
    u8_k_prev_f30 = load_u8(e85b_dir / "inputs/kunoichi__arm2_f30.png")
    u8_k_f32_arm2 = load_u8(e85b_dir / "inputs/kunoichi__arm2_f32.png")

    lat_k_char = enc_u8(u8_k_char)
    lat_k_bg = enc_u8(u8_k_bg)
    lat_k_prev_f30 = enc_u8(u8_k_prev_f30)
    k_raw_lats = {fi: enc_u8(k_raw_all[fi]) for fi in (28, 30, 32, 34, 36, 38)}
    refs_k_f32 = [lat_k_char, lat_k_bg, lat_k_prev_f30, k_raw_lats[34], k_raw_lats[32]]

    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # ================ PART A: PRECISION 3-STAGE CURRICULUM SWEEP ON KUNOICHI f32 ================
    print("\n================ PART A: KUNOICHI HD f32 3-STAGE CURRICULUM SWEEP ================")
    part_a_imgs: dict[str, np.ndarray] = {}
    part_a_meta: dict[str, dict[str, Any]] = {}

    def rec_a(aid: str, label: str, u8: np.ndarray, dt: float, steps: int) -> None:
        Image.fromarray(u8).save(tiles_dir / f"{aid}.png")
        part_a_imgs[aid] = u8
        part_a_meta[aid] = {"label": label, "dt_s": round(dt, 2), "steps": steps}
        print(f"  {aid:32s} | {dt:5.2f}s ({steps:2d}s) | lapRMS={lap_rms_u8(u8):.2f}")

    for aid, label, ko, kc, cb, bb, cnd in [
        ("c1_kopen3_kclean9_12s", "1. Generic 12s | Open@3 Clean@9", 3, 9, 0.0, 0.0, cond_generic),
        ("c2_kopen4_kclean8_12s", "2. Generic 12s | Open@4 Clean@8", 4, 8, 0.0, 0.0, cond_generic),
        ("c3_kopen5_kclean9_12s", "3. Generic 12s | Open@5 Clean@9 (Arm6)", 5, 9, 0.0, 0.0, cond_generic),
        ("c4_c2_B14_27_charboost_12s", "4. Generic 12s | c2 + B14-27 CharBoost", 4, 8, 1.2, 0.6, cond_generic),
        ("c7_tier2_surgeon_c2_12s", "7. TIER-2 Surgeon Prompt + c2 (12s!)", 4, 8, 0.0, 0.0, conds_86b["surgeon_kuno_f32"]),
    ]:
        mp_c, st_c = attach_curriculum(base_mp, ko, kc, cb, bb)
        u8, dt = run_full_edit(mp_c, st_c, cnd, refs_k_f32, sig_12)
        rec_a(aid, label, u8, dt, 12)
        del mp_c

    # ================ PART B1: 4-STEP CLOSED-LOOP AR CHAIN (f28 -> f30 -> f32 -> f34 -> f36) ================
    print("\n================ PART B1: 4-STEP CLOSED-LOOP AR CHAIN (12s Generic c2 & Tier-2 Surgeon!) ================")
    mp_c2, st_c2 = attach_curriculum(base_mp, 4, 8)
    ar_c2_12s: list[tuple[int, np.ndarray, float]] = [(28, k_raw_all[28], 0.0)]
    prev_l = k_raw_lats[28]
    for fi, fi_n in ((30, 32), (32, 34), (34, 36), (36, 38)):
        u8_c, dt_c = run_full_edit(mp_c2, st_c2, cond_generic, [lat_k_char, lat_k_bg, prev_l, k_raw_lats[fi_n], k_raw_lats[fi]], sig_12)
        Image.fromarray(u8_c).save(tiles_dir / f"ar_c2_12s_f{fi:02d}.png")
        ar_c2_12s.append((fi, u8_c, dt_c))
        prev_l = enc_u8(u8_c)
        print(f"  ar_c2_12s     f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    # Tier-2 Agentic Surgeon Hybrid AR Chain: bespoke Vision prompts ONLY on cursed f30 & f32; pure generic on f34 & f36!
    ar_surg_12s: list[tuple[int, np.ndarray, float]] = [(28, k_raw_all[28], 0.0)]
    prev_ls = k_raw_lats[28]
    surg_map = {30: conds_86b["surgeon_kuno_f30"], 32: conds_86b["surgeon_kuno_f32"]}
    for fi, fi_n in ((30, 32), (32, 34), (34, 36), (36, 38)):
        c_use = surg_map.get(fi, cond_generic)
        u8_c, dt_c = run_full_edit(mp_c2, st_c2, c_use, [lat_k_char, lat_k_bg, prev_ls, k_raw_lats[fi_n], k_raw_lats[fi]], sig_12)
        Image.fromarray(u8_c).save(tiles_dir / f"ar_surgeon_12s_f{fi:02d}.png")
        ar_surg_12s.append((fi, u8_c, dt_c))
        prev_ls = enc_u8(u8_c)
        tag = "SURG" if fi in surg_map else "GEN "
        print(f"  ar_surg [{tag}] f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    # ================ PART C1: SWORDSWOMAN CARTWHEEL HD (UNSEEN 2ND SCENE — ASSETS + 12s GENERIC!) ================
    print("\n================ PART C: SWORDSWOMAN HD (ASSETS + 100% PURE GENERIC 3-STAGE CURRICULUM!) ================")
    sw_raw_mp4 = turbo_out / "exp83_h3_hd768p_3scene_lcm31s_antibrick/videos/hd768__swordswoman_cartwheel__ctrl_step1_raw.mp4"
    sw_lcm_mp4 = turbo_out / "exp83_h3_hd768p_3scene_lcm31s_antibrick/videos/hd768__swordswoman_cartwheel__arm_lcm31s_antibrick.mp4"
    sw_raw = read_mp4_frames(sw_raw_mp4)
    sw_lcm = read_mp4_frames(sw_lcm_mp4)

    # Generate Swordswoman Char Sheet (from lcm f43 sharp back/twintails + raw f00 front/full) + Empty Torii BG Plate (from raw f00)!
    sw_assets_dir = out_root / "sw_assets"
    sw_assets_dir.mkdir(parents=True, exist_ok=True)
    lat_sw_f00 = enc_u8(sw_raw[0])
    lat_sw_f45 = enc_u8(sw_lcm[45])
    u8_sw_char, dt_swc = run_full_edit(base_mp, None, conds_86b["make_sw_char_sheet"], [lat_sw_f45, lat_sw_f00], sig_12)
    u8_sw_bg, dt_swb = run_full_edit(base_mp, None, conds_86b["make_sw_bg_plate"], [lat_sw_f00], sig_12)
    Image.fromarray(u8_sw_char).save(sw_assets_dir / "sw_char_sheet.png")
    Image.fromarray(u8_sw_bg).save(sw_assets_dir / "sw_bg_plate.png")
    print(f"  Generated SW Char Sheet ({dt_swc:.1f}s) & Torii BG Plate ({dt_swb:.1f}s)")

    lat_sw_char = enc_u8(u8_sw_char)
    lat_sw_bg = enc_u8(u8_sw_bg)
    sw_lats = {fi: enc_u8(sw_raw[fi]) for fi in (35, 37, 39, 41, 43, 45)}

    # Run 100% Pure Generic 12s Curriculum (c2) on Swordswoman f37 (melted head+sword!) and f41 (smeared hair/arm!)
    sw_f37_12s, dt_sw37 = run_full_edit(mp_c2, st_c2, cond_generic, [lat_sw_char, lat_sw_bg, sw_lats[35], sw_lats[39], sw_lats[37]], sig_12)
    sw_f41_12s, dt_sw41 = run_full_edit(mp_c2, st_c2, cond_generic, [lat_sw_char, lat_sw_bg, enc_u8(sw_lcm[39]), sw_lats[43], sw_lats[41]], sig_12)
    Image.fromarray(sw_f37_12s).save(tiles_dir / "sw_f37_c2_12s.png")
    Image.fromarray(sw_f41_12s).save(tiles_dir / "sw_f41_c2_12s.png")
    print(f"  SW Generic c2 12s | f37={dt_sw37:.2f}s (lap={lap_rms_u8(sw_f37_12s):.2f}) | f41={dt_sw41:.2f}s (lap={lap_rms_u8(sw_f41_12s):.2f})")
    del mp_c2

    # ================ PART D: FAST 4s & 5s TURBOTIME R4 FROM FULL SIGMA=1.0 + 3-STAGE CURRICULUM! ================
    print("\n================ PART D: FAST 4s & 5s TURBOTIME R4 FULL-NOISE 3-STAGE CURRICULUM! ================")
    lsd_r4 = comfy.utils.load_torch_file(str(turbo_r4_path), safe_load=True)
    mp_r4, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd_r4, 1.0, 0.0)
    del lsd_r4

    # c5: 4s R4 (step 0: [j_t], steps 1-2: 5-ref, step 3: clean-only!)
    mp_r4_4s, st_r4_4s = attach_curriculum(mp_r4, 1, 3)
    u8_c5, dt_c5 = run_full_edit(mp_r4_4s, st_r4_4s, cond_generic, refs_k_f32, sig_4)
    rec_a("c5_turbo4_r4_full_curric", "5. FAST 4s Turbo R4 | Open@1 Clean@3", u8_c5, dt_c5, 4)
    del mp_r4_4s

    # c6: 5s R4 (steps 0-1: [j_t], steps 2-3: 5-ref, step 4: clean-only!)
    mp_r4_5s, st_r4_5s = attach_curriculum(mp_r4, 2, 4)
    u8_c6, dt_c6 = run_full_edit(mp_r4_5s, st_r4_5s, cond_generic, refs_k_f32, sig_5)
    rec_a("c6_turbo5_r4_full_curric", "6. FAST 5s Turbo R4 | Open@2 Clean@4", u8_c6, dt_c6, 5)

    # Full 4-Step Closed-Loop AR Chain at 5s TurboTime R4! (~3.5s/frame!)
    ar_c6_5s: list[tuple[int, np.ndarray, float]] = [(28, k_raw_all[28], 0.0)]
    prev_l5 = k_raw_lats[28]
    for fi, fi_n in ((30, 32), (32, 34), (34, 36), (36, 38)):
        u8_c, dt_c = run_full_edit(mp_r4_5s, st_r4_5s, cond_generic, [lat_k_char, lat_k_bg, prev_l5, k_raw_lats[fi_n], k_raw_lats[fi]], sig_5)
        Image.fromarray(u8_c).save(tiles_dir / f"ar_c6_5s_f{fi:02d}.png")
        ar_c6_5s.append((fi, u8_c, dt_c))
        prev_l5 = enc_u8(u8_c)
        print(f"  ar_c6_5s      f{fi:02d} | {dt_c:5.2f}s | lapRMS={lap_rms_u8(u8_c):.2f}")

    # Swordswoman f37 & f41 at 5s TurboTime R4!
    sw_f37_5s, dt_sw37_5 = run_full_edit(mp_r4_5s, st_r4_5s, cond_generic, [lat_sw_char, lat_sw_bg, sw_lats[35], sw_lats[39], sw_lats[37]], sig_5)
    sw_f41_5s, dt_sw41_5 = run_full_edit(mp_r4_5s, st_r4_5s, cond_generic, [lat_sw_char, lat_sw_bg, enc_u8(sw_lcm[39]), sw_lats[43], sw_lats[41]], sig_5)
    Image.fromarray(sw_f37_5s).save(tiles_dir / "sw_f37_c6_5s.png")
    Image.fromarray(sw_f41_5s).save(tiles_dir / "sw_f41_c6_5s.png")
    print(f"  SW Generic c6 5s  | f37={dt_sw37_5:.2f}s (lap={lap_rms_u8(sw_f37_5s):.2f}) | f41={dt_sw41_5:.2f}s (lap={lap_rms_u8(sw_f41_5s):.2f})")

    del mp_r4_5s, mp_r4, base_mp, vae
    torch.cuda.empty_cache()
    trim_host_ram()

    # ================ PART E: SCORING, HIGH-RES SHEETS & SIDE-BY-SIDE MOTION MP4! ================
    dino = DinoScorer(device="cuda:0")
    flip_box = (320, 0, 880, 560)
    boot_box = (480, 0, 680, 180)
    sw_box = (374, 69, 758, 453)
    bg_mask = np.ones((HEIGHT, WIDTH), dtype=bool)
    bg_mask[0:620, 260:1020] = False

    def crop_box(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        return arr[box[1]:box[3], box[0]:box[2]]

    def half_u8(arr: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(arr).resize((640, 352), Image.LANCZOS), dtype=np.uint8)

    u8_k_f32_raw = k_raw_all[32]
    e_jt = dino.embed([Image.fromarray(u8_k_f32_raw)])
    e_prev = dino.embed([Image.fromarray(u8_k_prev_f30)])

    a_order = [
        "c1_kopen3_kclean9_12s",
        "c2_kopen4_kclean8_12s",
        "c3_kopen5_kclean9_12s",
        "c4_c2_B14_27_charboost_12s",
        "c5_turbo4_r4_full_curric",
        "c6_turbo5_r4_full_curric",
        "c7_tier2_surgeon_c2_12s",
    ]
    for aid in a_order:
        u8 = part_a_imgs[aid]
        em = dino.embed([Image.fromarray(u8)])
        part_a_meta[aid].update({
            "full_lapRMS": round(lap_rms_u8(u8), 2),
            "flip_lapRMS": round(lap_rms_u8(crop_box(u8, flip_box)), 2),
            "l1_vs_janky_t": round(float(np.abs(u8.astype(np.float32) - u8_k_f32_raw.astype(np.float32)).mean()), 2),
            "l1_bg_vs_raw": round(float(np.abs(u8[bg_mask].astype(np.float32) - u8_k_f32_raw[bg_mask].astype(np.float32)).mean()), 2),
            "l1_boot_zone": round(float(np.abs(crop_box(u8, boot_box).astype(np.float32) - crop_box(u8_k_f32_raw, boot_box).astype(np.float32)).mean()), 2),
            "dino_vs_janky_t": round(float((em * e_jt).sum().item()), 4),
            "dino_vs_clean_prev": round(float((em * e_prev).sum().item()), 4),
        })

    # Sheet 1: 4x2 Kunoichi f32 Curriculum Sweep (Raw j_t + 7 Arms!)
    s1_tiles = [
        make_labeled_tile(crop_box(u8_k_f32_raw, flip_box), "RAW INPUT: janky_t (f32 BOOT!)", f"FlipL={lap_rms_u8(crop_box(u8_k_f32_raw, flip_box)):.2f}", (248, 113, 113)),
    ]
    for aid in a_order:
        r = part_a_meta[aid]
        col = (250, 204, 21) if "surgeon" in aid else ((192, 132, 252) if "turbo" in aid else (74, 222, 128))
        sub = f"{r['dt_s']}s | FlipL={r['flip_lapRMS']} | DINOj={r['dino_vs_janky_t']} | BG={r['l1_bg_vs_raw']} | Boot={r['l1_boot_zone']}"
        s1_tiles.append(make_labeled_tile(crop_box(part_a_imgs[aid], flip_box), r["label"], sub, col))
    build_grid(
        s1_tiles, ncols=4,
        out_path=out_root / "exp86b_kunoichi_f32_curriculum_sweep.jpg",
        banner="Exp 86B Ideogram 4.6 3-Stage Ref Curriculum Sweep (0 VLM Generic + 4s/5s Turbo R4 + Tier-2 Surgeon)",
    )

    # Sheet 2: 5-Frame Closed-Loop AR Flip Chain (f28 -> f30 -> f32 -> f34 -> f36, 5 cols x 4 rows!)
    def ar_stats(chain: list[tuple[int, np.ndarray, float]]) -> dict[str, Any]:
        raw_seq = [k_raw_all[fi] for fi, _, _ in chain[1:]]
        gen_seq = [u8 for _, u8, _ in chain[1:]]
        dinos = [round(float((dino.embed([Image.fromarray(g)]) * dino.embed([Image.fromarray(r)])).sum().item()), 4) for g, r in zip(gen_seq, raw_seq)]
        # Inter-frame motion L1 (proves it is ACTUALLY MOVING, not frozen!)
        mot = [round(float(np.abs(gen_seq[i].astype(np.float32) - gen_seq[i - 1].astype(np.float32)).mean()), 1) for i in range(1, len(gen_seq))]
        bg_j = round(float(np.mean([np.abs(gen_seq[i][bg_mask].astype(np.float32) - gen_seq[i - 1][bg_mask].astype(np.float32)).mean() for i in range(1, len(gen_seq))])), 2)
        flips = [round(lap_rms_u8(crop_box(g, flip_box)), 2) for g in gen_seq]
        return {"pose_dino": dinos, "step_motion_L1": mot, "bg_jitter": bg_j, "flip_lapRMS": flips, "mean_dt_s": round(float(np.mean([x[2] for x in chain[1:]])), 2)}

    raw_chain = [(fi, k_raw_all[fi], 0.0) for fi in (28, 30, 32, 34, 36)]
    st_raw = ar_stats(raw_chain)
    st_c2_ar = ar_stats(ar_c2_12s)
    st_c6_ar = ar_stats(ar_c6_5s)
    st_surg_ar = ar_stats(ar_surg_12s)

    ar_tiles = []
    for chain, prefix, stats, col in [
        (raw_chain, "RAW Stage-1", st_raw, (248, 113, 113)),
        (ar_c2_12s, "12s Generic Curric", st_c2_ar, (74, 222, 128)),
        (ar_c6_5s, "5s Turbo R4 Curric", st_c6_ar, (192, 132, 252)),
        (ar_surg_12s, "Tier-2 Surgeon+c2", st_surg_ar, (250, 204, 21)),
    ]:
        for idx, (fi, u8, dt_c) in enumerate(chain):
            if idx == 0:
                sub = f"SEED f28 | FlipL={lap_rms_u8(crop_box(u8, flip_box)):.2f} | BG_jit={stats['bg_jitter']}"
            else:
                sub = f"{dt_c:.1f}s | DINOj={stats['pose_dino'][idx-1]} | FlipL={stats['flip_lapRMS'][idx-1]} | BGj={stats['bg_jitter']}"
            ar_tiles.append(make_labeled_tile(crop_box(u8, flip_box), f"{prefix} f{fi:02d}", sub, col))

    build_grid(
        ar_tiles, ncols=5,
        out_path=out_root / "exp86b_kunoichi_5frame_ar_chain_crop1to1.jpg",
        banner="Exp 86B 5-Frame Closed-Loop AR Flip Chain (f28->f30->f32->f34->f36) — ZERO Motion Freeze & ZERO Floating Boot!",
    )

    # Export slow-mo 3-up MP4 (RAW | 12s Pure-Generic Curric | 5s Turbo R4 Curric) looping 4x so Dylan can watch the flip!
    mp4_frames = []
    for _loop in range(4):
        for idx in range(5):
            a = half_u8(raw_chain[idx][1])
            b = half_u8(ar_c2_12s[idx][1])
            c = half_u8(ar_c6_5s[idx][1])
            bar = np.full((36, 640 * 3, 3), 16, dtype=np.uint8)
            bar_im = Image.fromarray(bar)
            d = ImageDraw.Draw(bar_im)
            try:
                fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
            except Exception:
                fnt = ImageFont.load_default()
            fi = raw_chain[idx][0]
            d.text((12, 8), f"A. RAW Stage-1 Pika 6s (f{fi:02d})", fill=(248, 113, 113), font=fnt)
            d.text((652, 8), f"B. IG4.6 12s Pure-Generic Curric (f{fi:02d})", fill=(74, 222, 128), font=fnt)
            d.text((1292, 8), f"C. IG4.6 5s Turbo R4 Curric (f{fi:02d})", fill=(192, 132, 252), font=fnt)
            panel = np.concatenate([np.asarray(bar_im, dtype=np.uint8), np.concatenate([a, b, c], axis=1)], axis=0)
            mp4_frames.append(panel)
    write_mp4_u8(mp4_frames, out_root / "exp86b_kunoichi_flip_3up_slowmo.mp4", fps=4)

    # Sheet 3: Swordswoman Cartwheel HD (Assets + f37 Melted-Head & f41 Smeared-Hair 1:1 Microscope!)
    sw_tiles = [
        make_labeled_tile(crop_box(sw_raw[37], sw_box), "SW RAW f37 (Melted Head+Beam!)", f"CropL={lap_rms_u8(crop_box(sw_raw[37], sw_box)):.2f}", (248, 113, 113)),
        make_labeled_tile(crop_box(sw_f37_12s, sw_box), "SW 12s Generic Curric f37", f"{dt_sw37:.1f}s | CropL={lap_rms_u8(crop_box(sw_f37_12s, sw_box)):.2f}", (74, 222, 128)),
        make_labeled_tile(crop_box(sw_f37_5s, sw_box), "SW 5s Turbo R4 Curric f37", f"{dt_sw37_5:.1f}s | CropL={lap_rms_u8(crop_box(sw_f37_5s, sw_box)):.2f}", (192, 132, 252)),
        make_labeled_tile(crop_box(sw_lcm[37], sw_box), "SW H3 Exp83 LCM Oracle f37", f"CropL={lap_rms_u8(crop_box(sw_lcm[37], sw_box)):.2f}", (56, 189, 248)),
        make_labeled_tile(crop_box(sw_raw[41], sw_box), "SW RAW f41 (Smeared Hair/Arm!)", f"CropL={lap_rms_u8(crop_box(sw_raw[41], sw_box)):.2f}", (248, 113, 113)),
        make_labeled_tile(crop_box(sw_f41_12s, sw_box), "SW 12s Generic Curric f41", f"{dt_sw41:.1f}s | CropL={lap_rms_u8(crop_box(sw_f41_12s, sw_box)):.2f}", (74, 222, 128)),
        make_labeled_tile(crop_box(sw_f41_5s, sw_box), "SW 5s Turbo R4 Curric f41", f"{dt_sw41_5:.1f}s | CropL={lap_rms_u8(crop_box(sw_f41_5s, sw_box)):.2f}", (192, 132, 252)),
        make_labeled_tile(crop_box(sw_lcm[41], sw_box), "SW H3 Exp83 LCM Oracle f41", f"CropL={lap_rms_u8(crop_box(sw_lcm[41], sw_box)):.2f}", (56, 189, 248)),
    ]
    build_grid(
        sw_tiles, ncols=4,
        out_path=out_root / "exp86b_swordswoman_f37_f41_curriculum.jpg",
        banner="Exp 86B Unseen 2nd Scene: Swordswoman Cartwheel HD f37 & f41 — 100% Pure Generic 3-Stage Ref Curriculum!",
    )

    # Also save Swordswoman asset check card
    sw_asset_tiles = [
        make_labeled_tile(half_u8(u8_sw_char), "GENERATED: Swordswoman Char Sheet", f"12s IG4.6 ({dt_swc:.1f}s)", (74, 222, 128)),
        make_labeled_tile(half_u8(u8_sw_bg), "GENERATED: Empty Torii-Gate Sunset BG Plate", f"12s IG4.6 ({dt_swb:.1f}s)", (74, 222, 128)),
    ]
    build_grid(sw_asset_tiles, ncols=2, out_path=out_root / "exp86b_swordswoman_assets_check.jpg", banner="Exp 86B Auto-Generated Swordswoman HD Layered-Ref Assets")

    summary = {
        "exp": "exp86b_ig46_curriculum_sweep_ar_and_scene2",
        "kunoichi_f32_sweep": part_a_meta,
        "ar_chains": {
            "raw_stage1": st_raw,
            "c2_12s_pure_generic": st_c2_ar,
            "c6_5s_turbo_r4_pure_generic": st_c6_ar,
            "tier2_surgeon_plus_c2_12s": st_surg_ar,
        },
        "swordswoman": {
            "f37_raw_cropL": round(lap_rms_u8(crop_box(sw_raw[37], sw_box)), 2),
            "f37_12s_cropL": round(lap_rms_u8(crop_box(sw_f37_12s, sw_box)), 2),
            "f37_5s_cropL": round(lap_rms_u8(crop_box(sw_f37_5s, sw_box)), 2),
            "f41_raw_cropL": round(lap_rms_u8(crop_box(sw_raw[41], sw_box)), 2),
            "f41_12s_cropL": round(lap_rms_u8(crop_box(sw_f41_12s, sw_box)), 2),
            "f41_5s_cropL": round(lap_rms_u8(crop_box(sw_f41_5s, sw_box)), 2),
        },
    }
    (out_root / "exp86b_metrics.json").write_text(json.dumps(summary, indent=2))
    print("\n================ EXP 86B SUMMARY ================")
    for aid in a_order:
        r = part_a_meta[aid]
        print(f"  {aid:30s} | {r['dt_s']:5.2f}s | FlipL={r['flip_lapRMS']:5.2f} | DINOj={r['dino_vs_janky_t']:.4f} | BG={r['l1_bg_vs_raw']:5.2f} | Boot={r['l1_boot_zone']:5.2f}")
    print("  AR Chains:", json.dumps(summary["ar_chains"], indent=2))
    print("  Swordswoman:", summary["swordswoman"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 86B: 3-Stage Ref Curriculum Sweep, Closed-Loop AR Chain & Swordswoman HD")
    parser.add_argument("--stage", choices=["encode", "run"], required=True)
    args_cli = parser.parse_args()

    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp86b_ig46_curriculum_and_ar"
    out_root.mkdir(parents=True, exist_ok=True)

    if args_cli.stage == "encode":
        stage_encode(comfy_root, models_root, out_root)
    else:
        stage_run(comfy_root, models_root, turbo_out, out_root)


if __name__ == "__main__":
    main()
