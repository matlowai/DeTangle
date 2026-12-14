#!/usr/bin/env python3
"""Exp 86: Ideogram 4.6 Zero-Training Mechanistic X-Ray & Clever Inference Surgery!

Investigates WHY base Ideogram 4.6 froze onto `clean_{t-1}` / `bg_plate` under pure generic
prompting in Exp 85 / 85B, and tests 11 zero-training inference interventions — ALL under
100% PURE GENERIC PROMPTING (ZERO per-frame VLM, ZERO clip-specific prompt!):

Part 1 (`--stage encode` + `--stage xray_and_arms`):
  0. X-Ray: 34-block x 12-step per-reference attention-mass atlas on Exp 85B baseline Arm 2
     (`[char, bg, clean_{t-1}, janky_{t+1}, janky_t]`), exposing WHICH blocks & steps let
     `clean_{t-1}` hijack `janky_t`!
  1. `arm1_orderA_5ref_full_12s`      : Native `image 1 = janky_t` ordering `[j_t, char, bg, c_t-1, j_t+1]` (12s full noise)
  2. `arm2_janky_start_s0926`         : High-sigma `janky_t` latent start `sigma=0.9261` (s12[4:], 8 steps) + 5-ref
  3. `arm3_janky_start_s0884`         : High-sigma `janky_t` latent start `sigma=0.8841` (s12[5:], 7 steps) + 5-ref
  4. `arm4_janky_start_s0826`         : High-sigma `janky_t` latent start `sigma=0.8262` (s12[6:], 6 steps) + 5-ref
  5. `arm5_janky_blur_start_s0884`    : Low-pass blurred `janky_t` latent start (r=6px, `sigma=0.8841`, 7 steps) + 5-ref
  6. `arm6_ref_curriculum_full_12s`   : Timestep-Gated Layered-Ref Curriculum from full `sigma=1.0` (12s):
                                        `sigma>0.90`: `[j_t]` only -> `0.90..0.40`: 5-ref -> `<0.40`: `[char, bg, c_t-1]` clean-only!
  7. `arm7_attn_logit_steer_12s`      : Smooth Per-Ref Attention-Logit Bias in `Ideogram4Attention` (12s, all 5 slots preserved!)
  8. `arm8_combo_s0884_plus_curric`   : `janky_t` start `sigma=0.8841` + Low-sigma clean-only Ref Curriculum (7 steps!)
  9. `arm9_combo_blur0926_attnsteer`  : Blurred `janky_t` start `sigma=0.9261` + Smooth Per-Ref Attention Steering (8 steps!)
 10. `arm10_motionmask_s0956_curric`  : 100% Automatic Programmatic Motion-Mask Inpaint (`sigma=0.9559`, 9 steps!) + Ref Curriculum
                                        (locks static background pixels while re-rolling the moving flip + halo with all 5 refs!)
 11. `arm11_turbo4_r4_s0956_curric`   : 4s ComfyUI-Keyed TurboTime R4 from `s4[1:]` (`sigma=0.9559`, 3 steps ~2.7s/frame!) + Ref Curriculum!

Part 2 (`--stage ar_chain_and_scene2` — run AFTER eyeballing Part 1!):
  - Runs the best clever zero-training method(s) across a full 5-frame closed-loop AR chain
    `f28 -> f30 -> f32 -> f34 -> f36` (12s Native & 4s TurboTime R4) + Swordswoman HD `f39 -> f41 -> f43`!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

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


# Native Ideogram 4.6 Order A (`image 1 = janky_t`, `image 2 = char_sheet`, `image 3 = bg_plate`, `image 4 = clean_{t-1}`, `image 5 = janky_{t+1}`)
# 100% PURE GENERIC — ZERO VLM, ZERO CLIP-SPECIFIC DESCRIPTION!
PROMPT_ORDER_A_5REF_GENERIC = minify_instruction(
    high_level=(
        "Restore and clean image 1 (the current degraded video frame) into a crisp, anatomically accurate video frame "
        "matching the canonical character design in image 2 (character sheet), the clean background environment in "
        "image 3 (background plate), and the visual fidelity of image 4 (good prior frame), while keeping image 1's "
        "exact pose progression moving smoothly between image 4 and image 5 (next degraded frame)."
    ),
    content_change=[
        {
            "type": "character_reference:character_modify",
            "desc": (
                "Redraw the degraded moving subject in image 1 with razor-sharp clean linework and strict anatomical "
                "accuracy matching image 2 (character sheet) and image 4 (good prior frame). Completely eliminate all "
                "motion smear, temporal ghosting, detached or extra floating limbs, blurry extremities, and compression "
                "artifacts in image 1 while preserving the exact current-frame body pose of image 1 smoothly bridging "
                "image 4 toward image 5."
            ),
        }
    ],
    content_same=[
        {
            "type": "background_reference",
            "desc": "Keep the exact camera framing and background scenery of image 1 rendered cleanly to match the environment details and crisp art quality of image 3 and image 4.",
        },
        {
            "type": "object_reference:object_same",
            "desc": "Preserve the dynamic motion effects, props, and energy trails at their exact positions in image 1, rendered cleanly.",
        },
        {
            "type": "layout_reference",
            "desc": "Maintain the exact camera framing, subject position, and motion timing of image 1 (do NOT revert to image 2's turnaround sheet, image 3's empty plate, image 4's earlier pose, or image 5's later pose).",
        },
    ],
    style_change=[
        {
            "type": "style_reference",
            "desc": "Upgrade the blurry, motion-smeared quality of image 1 to the crisp, sharp, artifact-free visual fidelity of image 2, image 3, and image 4.",
        }
    ],
    style_same=[
        {
            "type": "color_palette",
            "desc": "Match the exact color palette, exposure, and lighting tone of image 3 and image 4.",
        }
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


def compute_auto_motion_mask(u8_prev: np.ndarray, u8_curr: np.ndarray, u8_next: np.ndarray,
                             dilate_px: int = 44, feather_px: int = 24, thresh: float = 18.0) -> np.ndarray:
    """100% automatic programmatic foreground motion + temporal-anomaly mask in [0, 1] at [H, W].
    Captures both moving limbs AND single-frame detached artifacts (e.g. f32 floating boot)
    while locking static background pixels to 0.0!"""
    d_prev = np.abs(u8_curr.astype(np.float32) - u8_prev.astype(np.float32)).mean(axis=-1)
    d_next = np.abs(u8_next.astype(np.float32) - u8_curr.astype(np.float32)).mean(axis=-1)
    # Temporal jerk / single-frame anomaly: pixels where curr differs strongly from BOTH prev and next!
    mid = 0.5 * (u8_prev.astype(np.float32) + u8_next.astype(np.float32))
    d_anom = np.abs(u8_curr.astype(np.float32) - mid).mean(axis=-1)
    score = np.maximum(np.maximum(d_prev, d_next), 1.35 * d_anom)
    score = scipy.ndimage.gaussian_filter(score, sigma=4.0)
    core = score >= thresh
    # Morphological close + dilate so full torso + limbs + floating boot halo are covered cleanly
    struct = scipy.ndimage.generate_binary_structure(2, 2)
    core = scipy.ndimage.binary_closing(core, structure=struct, iterations=3)
    if dilate_px > 0:
        dist = scipy.ndimage.distance_transform_edt(~core)
        dilated = dist <= dilate_px
    else:
        dilated = core
    if feather_px > 0:
        dist_out = scipy.ndimage.distance_transform_edt(~dilated)
        mask = np.clip(1.0 - dist_out / float(feather_px), 0.0, 1.0).astype(np.float32)
        mask = mask * mask * (3.0 - 2.0 * mask)
    else:
        mask = dilated.astype(np.float32)
    return mask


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
    with torch.inference_mode():
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT_ORDER_A_5REF_GENERIC))
        cpu_cond = [[t.detach().cpu(), {mk: (mv.detach().cpu() if torch.is_tensor(mv) else mv) for mk, mv in meta.items()}] for t, meta in cond]
    out_p = out_root / "cond_orderA_5ref_generic.pt"
    torch.save({"orderA_5ref_generic": cpu_cond, "prompt": PROMPT_ORDER_A_5REF_GENERIC}, out_p)
    print(f"Saved {out_p} | shape={tuple(cpu_cond[0][0].shape)}")


def plot_attention_xray(attn_tensor: np.ndarray, sigmas: list[float], slot_names: list[str], out_path: Path) -> None:
    """Plot 3-panel 34-block x 12-step Multi-Ref Attention-Mass X-Ray!
    attn_tensor: [steps, blocks, 7] -> [text, ref0, ref1, ref2, ref3, ref4, self_img]."""
    n_steps, n_blocks, _ = attn_tensor.shape
    fig, axes = plt.subplots(2, 3, figsize=(20, 10.5), dpi=150)
    fig.patch.set_facecolor("#0f131b")

    # Top row: heatmaps (block vs step) for the 3 key refs: char_sheet, clean_{t-1}, janky_t
    hm_specs = [
        (1, f"Slot 1: {slot_names[0]} (Char Sheet)"),
        (3, f"Slot 3: {slot_names[2]} (clean_{{t-1}} — Freeze Culprit?)"),
        (5, f"Slot 5: {slot_names[4]} (janky_t — Target Pose!)"),
    ]
    for ax, (idx, title) in zip(axes[0], hm_specs):
        ax.set_facecolor("#151b26")
        data = attn_tensor[:, :, idx].T * 100.0  # [blocks, steps] in %
        im = ax.imshow(data, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=max(25.0, float(data.max())))
        ax.set_title(f"{title}\n(peak={data.max():.1f}%, mean={data.mean():.1f}%)", color="#f8fafc", fontsize=11, fontweight="bold")
        ax.set_xlabel("Denoising Step (sigma)", color="#cbd5e1", fontsize=9.5)
        ax.set_ylabel("Transformer Block (0..33)", color="#cbd5e1", fontsize=9.5)
        ax.set_xticks(range(n_steps))
        ax.set_xticklabels([f"s{i}\n{sigmas[i]:.2f}" for i in range(n_steps)], fontsize=7.5, color="#cbd5e1")
        ax.tick_params(axis="y", colors="#cbd5e1", labelsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(colors="#cbd5e1", labelsize=8)
        cb.set_label("% attn from target", color="#cbd5e1", fontsize=8)

    colors = ["#94a3b8", "#38bdf8", "#4ade80", "#f43f5e", "#fbbf24", "#c084fc", "#64748b"]
    labels = ["Text"] + [f"Ref{i+1}: {n}" for i, n in enumerate(slot_names)] + ["Self Img"]

    # Bottom-left: Mean attention mass vs Step (averaged across all 34 blocks)
    ax = axes[1, 0]
    ax.set_facecolor("#151b26")
    for k in range(1, 6):
        ax.plot(range(n_steps), attn_tensor[:, :, k].mean(axis=1) * 100.0, marker="o", lw=2.2, color=colors[k], label=labels[k])
    ax.set_title("Per-Reference Attention Share vs Denoising Step\n(Mean across all 34 blocks)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xticks(range(n_steps))
    ax.set_xticklabels([f"{sigmas[i]:.2f}" for i in range(n_steps)], fontsize=8, color="#cbd5e1")
    ax.set_xlabel("Sigma (Step 0 -> 11)", color="#cbd5e1")
    ax.set_ylabel("% of Target Token Attention", color="#cbd5e1")
    ax.grid(True, color="#334155", alpha=0.4)
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f131b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    # Bottom-mid: Mean attention mass vs Block Depth (averaged across all 12 steps)
    ax = axes[1, 1]
    ax.set_facecolor("#151b26")
    for k in range(1, 6):
        ax.plot(range(n_blocks), attn_tensor[:, :, k].mean(axis=0) * 100.0, lw=2.0, color=colors[k], label=labels[k])
    ax.set_title("Per-Reference Attention Share vs Transformer Depth\n(Mean across all 12 steps — Which Blocks Read Which Ref!)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xlabel("Transformer Block (0..33)", color="#cbd5e1")
    ax.set_ylabel("% of Target Token Attention", color="#cbd5e1")
    ax.grid(True, color="#334155", alpha=0.4)
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f131b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    # Bottom-right: Early-Step Layout Window (Steps 0..4, sigma > 0.90) vs Late-Step Detail Window (Steps 8..11, sigma < 0.65)
    ax = axes[1, 2]
    ax.set_facecolor("#151b26")
    x = np.arange(5)
    w = 0.36
    early = [attn_tensor[:5, :, k].mean() * 100.0 for k in range(1, 6)]
    late = [attn_tensor[8:, :, k].mean() * 100.0 for k in range(1, 6)]
    ax.bar(x - w / 2, early, w, color="#f43f5e", alpha=0.88, label="Early Steps 0-4 (sigma >= 0.92, Layout)")
    ax.bar(x + w / 2, late, w, color="#38bdf8", alpha=0.88, label="Late Steps 8-11 (sigma <= 0.64, Detail)")
    for xi, (ev, lv) in enumerate(zip(early, late)):
        ax.text(xi - w / 2, ev + 0.4, f"{ev:.1f}%", ha="center", color="#fda4af", fontsize=8.5, fontweight="bold")
        ax.text(xi + w / 2, lv + 0.4, f"{lv:.1f}%", ha="center", color="#7dd3fc", fontsize=8.5, fontweight="bold")
    ax.set_title("Early Layout vs Late Detail Ref Balance\n(Why Base IG4.6 Copies clean_{t-1} on Steps 0-4!)", color="#f8fafc", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(slot_names, color="#e2e8f0", fontsize=9)
    ax.set_ylabel("% of Target Token Attention", color="#cbd5e1")
    ax.grid(True, axis="y", color="#334155", alpha=0.4)
    ax.tick_params(colors="#cbd5e1")
    ax.legend(facecolor="#0f131b", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)

    for row in axes:
        for a in row:
            for sp in a.spines.values():
                sp.set_color("#334155")

    fig.suptitle(
        "Exp 86 Mechanistic X-Ray — Ideogram 4.6 Multi-Reference Attention Distribution (34 Blocks x 12 Steps x 5 Refs)",
        color="#facc15", fontsize=14, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def stage_xray_and_arms(comfy_root: Path, models_root: Path, turbo_out: Path, out_root: Path) -> None:
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.model_management as mm
    import comfy.patcher_extension as pe
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import node_helpers
    from comfy.ldm.ideogram4.model import _apply_rope_split_half1
    from comfy_extras.nodes_custom_sampler import Guider_Basic
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas
    from metrics import DinoScorer

    e85b_dir = turbo_out / "exp85b_ig46_layered_ref_cleaner"
    conds_85b = torch.load(e85b_dir / "conds_cache_85b.pt", map_location="cpu", weights_only=False)["conds"]
    cond_orderA = torch.load(out_root / "cond_orderA_5ref_generic.pt", map_location="cpu", weights_only=False)["orderA_5ref_generic"]

    cond_5ref_generic = conds_85b["clean_5ref_layered_generic"]  # [char, bg, c_t-1, j_t+1, j_t]

    base_path = models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"
    vae_path = models_root / "vae" / "ig4" / "flux2-vae.safetensors"
    turbo_r4_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors"

    t0 = time.time()
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))
    base_mp = comfy.sd.load_diffusion_model(str(base_path))
    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    sig_4 = ideogram4_sigmas(4, WIDTH, HEIGHT, mu=1.25, std=2.25, alpha=0.25)
    print(f"Loaded IG 4.6 BF16 + Flux2 VAE in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Inputs from Exp 85B
    u8_char = load_u8(e85b_dir / "assets/kunoichi_char_sheet.png")
    u8_bg = load_u8(e85b_dir / "assets/kunoichi_bg_plate.png")
    u8_prev = load_u8(e85b_dir / "inputs/kunoichi__arm2_f30.png")
    u8_jt = load_u8(e85b_dir / "inputs/kunoichi__raw_f32.png")
    u8_jnext = load_u8(e85b_dir / "inputs/kunoichi__raw_f34.png")
    u8_arm2_oracle = load_u8(e85b_dir / "inputs/kunoichi__arm2_f32.png")

    # Blurred janky_t for low-pass latent start (wipes high-freq smear & floating boot details before denoising!)
    u8_jt_blur = np.asarray(Image.fromarray(u8_jt).filter(ImageFilter.GaussianBlur(radius=6.0)), dtype=np.uint8)

    with torch.inference_mode():
        lat_char = vae.encode(u8_to_comfy_img(u8_char))
        lat_bg = vae.encode(u8_to_comfy_img(u8_bg))
        lat_prev = vae.encode(u8_to_comfy_img(u8_prev))
        lat_jt = vae.encode(u8_to_comfy_img(u8_jt))
        lat_jt_blur = vae.encode(u8_to_comfy_img(u8_jt_blur))
        lat_jnext = vae.encode(u8_to_comfy_img(u8_jnext))

    refs_5_jtlast = [lat_char, lat_bg, lat_prev, lat_jnext, lat_jt]
    refs_5_orderA = [lat_jt, lat_char, lat_bg, lat_prev, lat_jnext]
    empty_lat = lat_jt * 0.0

    # Auto programmatic motion mask for Arm 10 (at latent 44x80 resolution)
    mot_mask_px = compute_auto_motion_mask(u8_prev, u8_jt, u8_jnext, dilate_px=44, feather_px=24, thresh=18.0)
    mot_mask_lat = F.interpolate(
        torch.from_numpy(mot_mask_px)[None, None], size=(HEIGHT // 16, WIDTH // 16), mode="bilinear", align_corners=False
    )
    # Save visual diagnostic of the auto motion mask
    mask_vis = (u8_jt.astype(np.float32) * (0.30 + 0.70 * mot_mask_px[..., None])).clip(0, 255).astype(np.uint8)
    Image.fromarray(mask_vis).save(out_root / "exp86_auto_motion_mask_f32.jpg", quality=92)
    print(f"Auto motion mask active fraction = {float((mot_mask_px > 0.5).mean())*100:.1f}% of frame")

    @torch.inference_mode()
    def run_edit(
        mp,
        cond_entry,
        ref_lats: list[torch.Tensor],
        sigmas: torch.Tensor,
        init_lat: torch.Tensor | None = None,
        denoise_mask: torch.Tensor | None = None,
        seed: int = SEED_MAIN,
    ) -> tuple[np.ndarray, float]:
        pos = node_helpers.conditioning_set_values(cond_entry, {"reference_latents": list(ref_lats)}, append=True)
        lat_in = empty_lat if init_lat is None else init_lat
        noise = comfy.sample.prepare_noise(lat_in, seed, None)
        guider = Guider_Basic(mp)
        guider.set_conds(pos)
        torch.cuda.synchronize()
        ts = time.time()
        out_lat = guider.sample(noise, lat_in, sampler, sigmas, denoise_mask=denoise_mask, callback=None, disable_pbar=True, seed=seed)
        torch.cuda.synchronize()
        dt = time.time() - ts
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        u8 = (dec * 255.0).round().clip(0, 255).astype(np.uint8)
        return u8, dt

    # ================ 0. MECHANISTIC MULTI-REF ATTENTION X-RAY (34 BLOCKS x 12 STEPS) ================
    print("\n================ 0. MULTI-REF ATTENTION X-RAY (34 BLOCKS x 12 STEPS x 5 REFS) ================")
    mp_xray = base_mp.clone()
    dm = mp_xray.model.diffusion_model
    xray_records: list[np.ndarray] = []
    xray_sigmas: list[float] = []
    xray_state: dict[str, Any] = {"step_mat": None, "L_text": 0, "n_refs": 5, "ref_len": 880}

    def xray_unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        xray_sigmas.append(sig)
        xray_state["step_mat"] = np.zeros((34, 7), dtype=np.float32)
        xray_state["L_text"] = int(context.shape[1]) - 3 if context is not None else 0
        out = executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)
        xray_records.append(xray_state["step_mat"].copy())
        return out

    mp_xray.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "exp86_xray_wrap", xray_unet_wrap)

    for b in range(34):
        attn_mod = dm.layers[b].attention
        orig_attn_fwd = attn_mod.forward

        def make_attn_probe(blk_idx: int, mod, orig_fn):
            def _probe(x, attn_mask, freqs_cis, transformer_options={}):
                with torch.no_grad():
                    B, L, _ = x.shape
                    L_txt = xray_state["L_text"]
                    rlen = xray_state["ref_len"]
                    L_cond = L_txt + 5 * rlen
                    qkv = mod.qkv(x).view(B, L, 3, mod.num_heads, mod.head_dim)
                    q, k, _ = qkv.unbind(dim=2)
                    # Differentiable pure-PyTorch RoPE (exact match to comfy/ldm/ideogram4/model.py:68)
                    q_r = _apply_rope_split_half1(mod.norm_q(q), freqs_cis).transpose(1, 2)  # (1, H, L, D)
                    k_r = _apply_rope_split_half1(mod.norm_k(k), freqs_cis).transpose(1, 2)
                    # Subsample target image queries by stride 8 -> 440 queries x 8150 keys (super fast!)
                    q_img = q_r[:, :, L_cond::8, :].float()
                    logits = torch.matmul(q_img, k_r.float().transpose(-1, -2)) * (1.0 / math.sqrt(mod.head_dim))
                    probs = torch.softmax(logits, dim=-1).mean(dim=(0, 1, 2))  # (L,)
                    spans = [
                        (0, L_txt),
                        (L_txt, L_txt + rlen),
                        (L_txt + rlen, L_txt + 2 * rlen),
                        (L_txt + 2 * rlen, L_txt + 3 * rlen),
                        (L_txt + 3 * rlen, L_txt + 4 * rlen),
                        (L_txt + 4 * rlen, L_cond),
                        (L_cond, L),
                    ]
                    for si, (a, c) in enumerate(spans):
                        xray_state["step_mat"][blk_idx, si] = float(probs[a:c].sum().item())
                    del qkv, q_r, k_r, q_img, logits, probs
                return orig_fn(x, attn_mask, freqs_cis, transformer_options=transformer_options)
            return _probe

        mp_xray.add_object_patch(f"diffusion_model.layers.{b}.attention.forward", make_attn_probe(b, attn_mod, orig_attn_fwd))

    u8_xray, dt_xray = run_edit(mp_xray, cond_5ref_generic, refs_5_jtlast, sig_12)
    attn_arr = np.stack(xray_records, axis=0)  # [12, 34, 7]
    np.save(out_root / "exp86_attention_xray_12x34x7.npy", attn_arr)
    slot_names = ["CharSheet", "BGPlate", "clean_t-1", "janky_t+1", "janky_t"]
    plot_attention_xray(attn_arr, xray_sigmas, slot_names, out_root / "exp86_attention_xray_heatmap.jpg")
    print(f"X-Ray done in {dt_xray:.2f}s! Mean % target attention across 34 blocks:")
    print("  Early Steps 0-4 (sigma>=0.92):", {n: round(float(attn_arr[:5, :, i+1].mean()*100), 2) for i, n in enumerate(slot_names)})
    print("  Mid   Steps 5-7 (0.88..0.75):", {n: round(float(attn_arr[5:8, :, i+1].mean()*100), 2) for i, n in enumerate(slot_names)})
    print("  Late  Steps 8-11 (<=0.64)   :", {n: round(float(attn_arr[8:, :, i+1].mean()*100), 2) for i, n in enumerate(slot_names)})
    del mp_xray
    torch.cuda.empty_cache()

    # ================ HELPER WRAPPERS FOR TIMESTEP-GATED REF CURRICULUM & ATTENTION LOGIT STEERING ================

    def attach_ref_curriculum(mp_in, mode: str):
        """Dynamically select which refs Ideogram 4.6 sees on each denoising step by sigma!"""
        mp = mp_in.clone()

        def wrap_fn(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
            sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
            refs = kwargs.get("ref_latents", None)
            if refs is not None and len(refs) == 5:
                # refs = [0:char, 1:bg, 2:clean_prev, 3:janky_next, 4:janky_t]
                if mode == "full_3stage":
                    if sig > 0.90:
                        kwargs = dict(kwargs, ref_latents=[refs[4]])                        # High-sigma: ONLY janky_t (lock pose/cam!)
                    elif sig > 0.40:
                        kwargs = dict(kwargs, ref_latents=refs)                             # Mid-sigma: ALL 5 layered refs!
                    else:
                        kwargs = dict(kwargs, ref_latents=[refs[0], refs[1], refs[2]])      # Low-sigma: CLEAN ONLY (drop janky_t!)
                elif mode == "drop_janky_late":
                    if sig <= 0.50:
                        kwargs = dict(kwargs, ref_latents=[refs[0], refs[1], refs[2]])      # Late-sigma: drop janky_t & janky_{t+1}!
                elif mode == "turbo_3step":
                    if sig <= 0.55:
                        kwargs = dict(kwargs, ref_latents=[refs[0], refs[1], refs[2]])      # Final step: clean refs ONLY!
            return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

        mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, f"exp86_curric_{mode}", wrap_fn)
        return mp

    def attach_attn_logit_steering(mp_in, schedule_mode: str):
        """Smooth per-reference additive attention-logit bias inside Ideogram4TransformerBlock (all 5 slots stay intact!)."""
        mp = mp_in.clone()
        dm_l = mp.model.diffusion_model
        st: dict[str, Any] = {"bias_mask": None}

        def build_bias_for_sigma(sig: float, L_txt: int, rlen: int, L_img: int, device, dtype):
            # Slot order: [0:char, 1:bg, 2:clean_prev, 3:janky_next, 4:janky_t]
            if schedule_mode == "full12_steer":
                if sig > 0.88:
                    gains = [-1.8, -1.8, -3.5, -1.5, +2.0]   # Early layout: crush clean_{t-1} freeze, boost janky_t!
                elif sig > 0.40:
                    gains = [+0.8, +0.4, +0.2, +0.3, -0.3]   # Mid repair: char + trajectory clean anatomy!
                else:
                    gains = [+1.0, +0.6, +0.5, -2.0, -3.5]   # Late detail: suppress janky_t blur, crisp clean ink!
            else:  # "blur0926_steer" — pose is already seeded in x_{0.926}, gently suppress janky_t blur & boost char/clean!
                if sig > 0.72:
                    gains = [+0.6, +0.3, -0.6, +0.3, +0.4]
                elif sig > 0.40:
                    gains = [+0.9, +0.4, +0.2, +0.3, -0.8]
                else:
                    gains = [+1.1, +0.6, +0.6, -2.0, -3.5]

            L_tot = L_txt + 5 * rlen + L_img
            L_cond = L_txt + 5 * rlen
            bm = torch.zeros((1, 1, L_tot, L_tot), device=device, dtype=dtype)
            for k, g in enumerate(gains):
                if abs(g) > 1e-6:
                    bm[:, :, L_cond:, L_txt + k * rlen : L_txt + (k + 1) * rlen] = g
            return bm

        def wrap_fn(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
            sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
            L_txt = int(context.shape[1]) - 3 if context is not None else 0
            L_img = int(x.shape[-2] * x.shape[-1])
            st["bias_mask"] = build_bias_for_sigma(sig, L_txt, 880, L_img, x.device, x.dtype)
            try:
                return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)
            finally:
                st["bias_mask"] = None

        mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, f"exp86_steer_{schedule_mode}", wrap_fn)
        for b in range(34):
            orig_bf = dm_l.layers[b].forward

            def make_bf(fn):
                def _bf(h, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                    bm = st["bias_mask"]
                    if bm is not None:
                        am = bm.to(h.dtype) if attn_mask is None else (attn_mask + bm.to(attn_mask.dtype))
                    else:
                        am = attn_mask
                    return fn(h, am, freqs_cis, adaln_input, transformer_options=transformer_options)
                return _bf

            mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_bf(orig_bf))
        return mp

    # ================ RUN ALL 11 CLEVER ZERO-TRAINING ARMS (100% PURE GENERIC PROMPT, 0 VLM, 0 CLIP PROMPT!) ================
    print("\n================ PART 1: 11 CLEVER ZERO-TRAINING INTERVENTIONS (KUNOICHI HD f32, 0 VLM!) ================")
    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    imgs: dict[str, np.ndarray] = {}
    meta: dict[str, dict[str, Any]] = {}

    def record(aid: str, label: str, u8: np.ndarray, dt: float, steps: int) -> None:
        Image.fromarray(u8).save(tiles_dir / f"{aid}.png")
        imgs[aid] = u8
        meta[aid] = {"label": label, "dt_s": round(dt, 2), "steps": steps}
        print(f"  {aid:32s} | {dt:5.2f}s ({steps:2d}s) | lapRMS={lap_rms_u8(u8):.2f}")

    # Arm 1: Order A (image 1 = janky_t) full 12s
    u8, dt = run_edit(base_mp, cond_orderA, refs_5_orderA, sig_12)
    record("arm1_orderA_5ref_full_12s", "1. Order A [j_t FIRST] | 12s Full", u8, dt, 12)

    # Arms 2-4: High-sigma janky_t latent start sweep (s=0.9261, 0.8841, 0.8262)
    u8, dt = run_edit(base_mp, cond_5ref_generic, refs_5_jtlast, sig_12[4:], init_lat=lat_jt)
    record("arm2_janky_start_s0926", "2. j_t Start σ=0.926 (8s) + 5-Ref", u8, dt, 8)

    u8, dt = run_edit(base_mp, cond_5ref_generic, refs_5_jtlast, sig_12[5:], init_lat=lat_jt)
    record("arm3_janky_start_s0884", "3. j_t Start σ=0.884 (7s) + 5-Ref", u8, dt, 7)

    u8, dt = run_edit(base_mp, cond_5ref_generic, refs_5_jtlast, sig_12[6:], init_lat=lat_jt)
    record("arm4_janky_start_s0826", "4. j_t Start σ=0.826 (6s) + 5-Ref", u8, dt, 6)

    # Arm 5: Low-pass blurred janky_t latent start (sigma=0.8841, 7s)
    u8, dt = run_edit(base_mp, cond_5ref_generic, refs_5_jtlast, sig_12[5:], init_lat=lat_jt_blur)
    record("arm5_janky_blur_start_s0884", "5. Blur(6px) j_t σ=0.884 (7s) + 5-Ref", u8, dt, 7)

    # Arm 6: Timestep-Gated Layered-Ref Curriculum from full sigma=1.0 (12s)
    mp_c6 = attach_ref_curriculum(base_mp, "full_3stage")
    u8, dt = run_edit(mp_c6, cond_5ref_generic, refs_5_jtlast, sig_12)
    record("arm6_ref_curriculum_full_12s", "6. 3-Stage Ref Curriculum (12s Full)", u8, dt, 12)
    del mp_c6

    # Arm 7: Smooth Per-Ref Attention-Logit Steering from full sigma=1.0 (12s)
    mp_s7 = attach_attn_logit_steering(base_mp, "full12_steer")
    u8, dt = run_edit(mp_s7, cond_5ref_generic, refs_5_jtlast, sig_12)
    record("arm7_attn_logit_steer_12s", "7. Attention-Logit Steering (12s Full)", u8, dt, 12)
    del mp_s7

    # Arm 8: COMBO #1: j_t start sigma=0.8841 (7s) + drop janky_t late (clean-only <=0.50)
    mp_c8 = attach_ref_curriculum(base_mp, "drop_janky_late")
    u8, dt = run_edit(mp_c8, cond_5ref_generic, refs_5_jtlast, sig_12[5:], init_lat=lat_jt)
    record("arm8_combo_s0884_plus_curric", "8. COMBO: σ=0.884 + Clean-Late Curric (7s)", u8, dt, 7)

    # Arm 9: COMBO #2: Blurred j_t start sigma=0.9261 (8s) + Smooth Attention-Logit Steering
    mp_s9 = attach_attn_logit_steering(base_mp, "blur0926_steer")
    u8, dt = run_edit(mp_s9, cond_5ref_generic, refs_5_jtlast, sig_12[4:], init_lat=lat_jt_blur)
    record("arm9_combo_blur0926_attnsteer", "9. COMBO: Blur σ=0.926 + Attn Steer (8s)", u8, dt, 8)
    del mp_s9

    # Arm 10: COMBO #3: Auto Programmatic Motion-Mask Inpaint (sigma=0.9559, 9s) + Clean-Late Ref Curriculum!
    u8, dt = run_edit(mp_c8, cond_5ref_generic, refs_5_jtlast, sig_12[3:], init_lat=lat_jt, denoise_mask=mot_mask_lat)
    record("arm10_motionmask_s0956_curric", "10. Auto Motion-Mask σ=0.956 + Curric (9s)", u8, dt, 9)
    del mp_c8

    # Arm 11: FAST 3-Step TurboTime R4 from s4[1:] (sigma=0.9559) + Clean-Late Ref Curriculum (~2.7s/frame!)
    lsd_r4 = comfy.utils.load_torch_file(str(turbo_r4_path), safe_load=True)
    mp_r4, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd_r4, 1.0, 0.0)
    del lsd_r4
    mp_r4_curric = attach_ref_curriculum(mp_r4, "turbo_3step")
    u8, dt = run_edit(mp_r4_curric, cond_5ref_generic, refs_5_jtlast, sig_4[1:], init_lat=lat_jt)
    record("arm11_turbo4_r4_s0956_curric", "11. FAST 3s Turbo R4 σ=0.956 + Curric!", u8, dt, 3)

    del mp_r4_curric, mp_r4, base_mp, vae
    torch.cuda.empty_cache()
    trim_host_ram()

    # ================ SCORING & HIGH-RES CONTACT SHEETS ================
    dino = DinoScorer(device="cuda:0")
    flip_box = (320, 0, 880, 560)
    boot_box = (480, 0, 680, 180)
    bg_mask = np.ones((HEIGHT, WIDTH), dtype=bool)
    bg_mask[0:620, 260:1020] = False

    def crop_box(arr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
        return arr[box[1]:box[3], box[0]:box[2]]

    e_jt = dino.embed([Image.fromarray(u8_jt)])
    e_prev = dino.embed([Image.fromarray(u8_prev)])
    e_arm2 = dino.embed([Image.fromarray(u8_arm2_oracle)])

    arm_keys = [
        "arm1_orderA_5ref_full_12s",
        "arm2_janky_start_s0926",
        "arm3_janky_start_s0884",
        "arm4_janky_start_s0826",
        "arm5_janky_blur_start_s0884",
        "arm6_ref_curriculum_full_12s",
        "arm7_attn_logit_steer_12s",
        "arm8_combo_s0884_plus_curric",
        "arm9_combo_blur0926_attnsteer",
        "arm10_motionmask_s0956_curric",
        "arm11_turbo4_r4_s0956_curric",
    ]
    for aid in arm_keys:
        u8 = imgs[aid]
        em = dino.embed([Image.fromarray(u8)])
        meta[aid].update({
            "full_lapRMS": round(lap_rms_u8(u8), 2),
            "flip_lapRMS": round(lap_rms_u8(crop_box(u8, flip_box)), 2),
            "l1_vs_janky_t": round(float(np.abs(u8.astype(np.float32) - u8_jt.astype(np.float32)).mean()), 2),
            "l1_vs_clean_prev": round(float(np.abs(u8.astype(np.float32) - u8_prev.astype(np.float32)).mean()), 2),
            "l1_bg_vs_raw": round(float(np.abs(u8[bg_mask].astype(np.float32) - u8_jt[bg_mask].astype(np.float32)).mean()), 2),
            "l1_boot_zone": round(float(np.abs(crop_box(u8, boot_box).astype(np.float32) - crop_box(u8_jt, boot_box).astype(np.float32)).mean()), 2),
            "dino_vs_janky_t": round(float((em * e_jt).sum().item()), 4),
            "dino_vs_clean_prev": round(float((em * e_prev).sum().item()), 4),
            "dino_vs_h3_arm2": round(float((em * e_arm2).sum().item()), 4),
        })

    # Sheet 1: 1:1 560x560 Flip-Zone Matrix (Input j_t + H3 Oracle + Arm 1..11 -> 13 tiles? Use 3 ref tiles + 11 arms = 14 -> 4x4 with clean_prev & auto mask = 16 tiles? Even cleaner: 4x3 = 12 tiles: Raw j_t + 11 Arms!)
    # Better: 4 cols x 3 rows = 12 tiles (Raw janky_t BOOT! + ALL 11 Arms!), plus Oracle/Prev already seen!
    s1_tiles = [
        make_labeled_tile(crop_box(u8_jt, flip_box), "RAW INPUT: janky_t (f32 BOOT!)", f"Target pose w/ detached boot | FlipL={lap_rms_u8(crop_box(u8_jt, flip_box)):.2f}", (248, 113, 113)),
    ]
    for aid in arm_keys:
        r = meta[aid]
        sub = f"{r['dt_s']}s | FlipL={r['flip_lapRMS']} | DINOj={r['dino_vs_janky_t']} | BG={r['l1_bg_vs_raw']} | Boot={r['l1_boot_zone']}"
        s1_tiles.append(make_labeled_tile(crop_box(imgs[aid], flip_box), r["label"], sub))
    build_grid(
        s1_tiles, ncols=4,
        out_path=out_root / "exp86_clever_f32_crop1to1_matrix.jpg",
        banner="Exp 86 Clever Zero-Training Ideogram 4.6 Surgery (100% PURE GENERIC PROMPT, 0 VLM!) — Kunoichi f32 1:1 Flip Matrix",
    )

    # Sheet 2: Full-Frame 1280x704 (640x352 tiles, 4x3 = Raw j_t + ALL 11 Arms!)
    def half_u8(arr: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(arr).resize((640, 352), Image.LANCZOS), dtype=np.uint8)

    s2_tiles = [
        make_labeled_tile(half_u8(u8_jt), "RAW INPUT: janky_t (f32)", "Detached top boot + smear", (248, 113, 113)),
    ]
    for aid in arm_keys:
        r = meta[aid]
        s2_tiles.append(make_labeled_tile(
            half_u8(imgs[aid]), r["label"],
            f"{r['dt_s']}s | DINOj={r['dino_vs_janky_t']} | DINOprev={r['dino_vs_clean_prev']} | BG={r['l1_bg_vs_raw']}",
        ))
    build_grid(
        s2_tiles, ncols=4,
        out_path=out_root / "exp86_clever_f32_fullframe_matrix.jpg",
        banner="Exp 86 Clever Zero-Training Ideogram 4.6 Surgery — Full-Frame 1280x704 Pose Lock & Background Stability",
    )

    summary = {
        "exp": "exp86_ig46_clever_inference_surgery_part1",
        "xray_early_pct": {n: round(float(attn_arr[:5, :, i+1].mean()*100), 2) for i, n in enumerate(slot_names)},
        "xray_mid_pct": {n: round(float(attn_arr[5:8, :, i+1].mean()*100), 2) for i, n in enumerate(slot_names)},
        "xray_late_pct": {n: round(float(attn_arr[8:, :, i+1].mean()*100), 2) for i, n in enumerate(slot_names)},
        "arms": meta,
    }
    (out_root / "exp86_part1_metrics.json").write_text(json.dumps(summary, indent=2))
    print("\n================ EXP 86 PART 1 SUMMARY ================")
    for aid in arm_keys:
        r = meta[aid]
        print(
            f"  {aid:32s} | {r['dt_s']:5.2f}s | FlipL={r['flip_lapRMS']:5.2f} | "
            f"DINOj={r['dino_vs_janky_t']:.4f} | DINOprev={r['dino_vs_clean_prev']:.4f} | "
            f"BG={r['l1_bg_vs_raw']:5.2f} | Boot={r['l1_boot_zone']:5.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 86: Ideogram 4.6 Mechanistic X-Ray & Clever Inference Surgery")
    parser.add_argument("--stage", choices=["encode", "xray_and_arms"], required=True)
    args_cli = parser.parse_args()

    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp86_ig46_clever_surgery"
    out_root.mkdir(parents=True, exist_ok=True)

    if args_cli.stage == "encode":
        stage_encode(comfy_root, models_root, out_root)
    else:
        stage_xray_and_arms(comfy_root, models_root, turbo_out, out_root)


if __name__ == "__main__":
    main()
