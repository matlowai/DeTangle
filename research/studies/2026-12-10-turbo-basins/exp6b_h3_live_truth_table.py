#!/usr/bin/env python3
"""Q2 / Exp 6B: Cross-Architecture Live Video Truth Table on MiniMax-H3 (50-block AV DiT).

Tests our shipped `MAIDialTurboUnclamp` V3 ComfyUI node live through ComfyUI's real
`ModelPatcher` + `comfy.sample.sample` on `minimax_h3_fl2va_pruned_int8_convrot.safetensors`
+ `minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors` (4 steps, euler/simple,
shift_video=12.0, shift_audio=3.0, CFG=1.0, 832x480, 39 frames).

Tests 7 causal arms across 2 rich prompts x 4 seeds:
  1. h3_full_M100        : Full 1.87 GB LoRA (200 layers), mean_clamp=1.0
  2. h3_r1_B28_M100      : On-the-fly pruned Rank-1 B28-49 (3.91 MB BF16 eq, 477x smaller), M=1.0
  3. h3_r1_B28_M050      : Pruned R1 B28-49, mean_clamp=0.50
  4. h3_r1_B28_M025      : Pruned R1 B28-49, mean_clamp=0.25
  5. h3_r1_B28_M000      : Pruned R1 B28-49, mean_clamp=0.00 (S=1, M=0, D=1)
  6. h3_r1_B28_onlyM     : Pruned R1 B28-49, S=0, M=1, D=0 (causal sufficiency test)
  7. h3_r1_B28_M000_allp : Pruned R1 B28-49, mean_clamp=0.00, clamp_mode=all_projs
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image, ImageDraw

from metrics import (
    DinoScorer,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


PROMPTS = {
    "knight_vid": (
        "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn "
        "as shafts of golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly."
    ),
    "clockmaker_vid": (
        "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit "
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers while antique pocket "
        "watches and ticking wall clocks surround her, warm dust motes drifting in afternoon sunbeams, shallow depth of field."
    ),
}
SEEDS = [6001, 6002, 6003, 6004]
WIDTH = 832
HEIGHT = 480
LENGTH = 39  # 17*2 + 5 -> latent_t = 12 (~1.6s at 24fps)
STEPS = 4


def load_mainodes_dials(comfy_root: Path):
    import server
    server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    pkg_dir = comfy_root / "custom_nodes" / "ComfyUI-MAINodes" / "dials"
    spec = importlib.util.spec_from_file_location(
        "mai_dials", str(pkg_dir / "__init__.py"), submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["mai_dials"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("mai_dials.nodes")


def save_widescreen_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 332, th: int = 192):
    pad = 8
    lw = 230
    top = 42
    W = lw + len(col_labels) * (tw + pad) + pad
    H = top + len(rows) * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 18, 20))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 8), title, fill=(240, 240, 245))
    for ci, lbl in enumerate(col_labels):
        dr.text((lw + ci * (tw + pad) + 4, top - 16), lbl, fill=(190, 195, 205))
    for ri, (rl, ims) in enumerate(zip(row_labels, rows)):
        y = top + ri * (th + pad)
        dr.text((8, y + th // 2 - 8), rl, fill=(235, 235, 240))
        for ci, im in enumerate(ims):
            canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp6b_h3_truth_table"
    out_root.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Exp 6B MiniMax-H3 on {dev} ({WIDTH}x{HEIGHT}, {LENGTH} frames, {STEPS} steps)")

    # 1. Encode prompts with Qwen3-VL-32B NVFP4 AWQ, then unload CLIP completely
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print(f"Loading H3 CLIP ({os.path.basename(te_path)})...")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pname, text in PROMPTS.items():
            cond, _ = MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=None, prompt=text, width=WIDTH, height=HEIGHT, length=LENGTH
            ).result
            conds[pname] = cond
        neg_cond, _ = MiniMaxH3ImageToVideo.execute(
            clip=clip, vae=None, prompt="", width=WIDTH, height=HEIGHT, length=LENGTH
        ).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    print("Prompts encoded & CLIP unloaded cleanly.")

    # 2. Load MiniMax-H3 FL2VA DiT + Video VAE
    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    print(f"Loading H3 DiT ({os.path.basename(unet_path)}) + Video VAE...")
    base_raw = comfy.sd.load_diffusion_model(unet_path)
    base_model = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    lora_rel = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"

    # Build all 7 arms via shipped MAIDialTurboUnclamp V3 node
    arm_specs = [
        ("h3_full_M100", dict(lora_name=lora_rel, strength=1.0, mean_clamp=1.0, max_rank=0, min_block=0)),
        ("h3_r1_B28_M100", dict(lora_name=lora_rel, strength=1.0, mean_clamp=1.0, max_rank=1, min_block=28)),
        ("h3_r1_B28_M050", dict(lora_name=lora_rel, strength=1.0, mean_clamp=0.50, max_rank=1, min_block=28)),
        ("h3_r1_B28_M025", dict(lora_name=lora_rel, strength=1.0, mean_clamp=0.25, max_rank=1, min_block=28)),
        ("h3_r1_B28_M000", dict(lora_name=lora_rel, strength=1.0, mean_clamp=0.0, max_rank=1, min_block=28)),
        ("h3_r1_B28_onlyM", dict(lora_name=lora_rel, strength=1.0, mean_clamp=1.0, s_shift=0.0, s_dev=0.0, max_rank=1, min_block=28)),
        ("h3_r1_B28_M000_allp", dict(lora_name=lora_rel, strength=1.0, mean_clamp=0.0, clamp_mode="all_projs", max_rank=1, min_block=28)),
    ]

    arms = []
    for name, kw in arm_specs:
        out = nodes.TurboUnclamp.execute(model=base_model, **kw)
        mp = out.result[0]
        txt = out.ui.as_dict()["text"][0] if hasattr(out.ui, "as_dict") else str(out.ui)
        line1 = txt.splitlines()[1].strip() if len(txt.splitlines()) > 1 else txt.strip()
        print(f"Configured {name}: {line1}")
        arms.append((name, mp))

    @torch.inference_mode()
    def sample_clip(mp, pname: str, seed: int):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        latent_samples = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(latent_samples, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp,
            noise,
            STEPS,
            1.0,
            "euler",
            "simple",
            conds[pname],
            neg_cond,
            latent_samples,
            denoise=1.0,
            disable_noise=False,
            start_step=None,
            last_step=None,
            force_full_denoise=True,
            noise_mask=None,
            callback=None,
            disable_pbar=True,
            seed=seed,
        )
        dt = time.time() - t0
        # Unbind NestedTensor -> (video_lat [1, 24, T, H/16, W/16], audio_lat)
        vid_lat = out_lat.unbind()[0]
        frames_t = vae.decode(vid_lat)  # [1, T, H, W, 3] or [T, H, W, 3]
        if frames_t.ndim == 5:
            frames_t = frames_t[0]
        arr = (frames_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        n_f = arr.shape[0]
        idxs = [0, n_f // 2, n_f - 1]
        key_pils = [Image.fromarray(arr[i]) for i in idxs]
        # Motion energy: mean absolute pixel diff between adjacent decoded frames (0..255)
        motion = float(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)).mean())
        return key_pils, dt, motion

    # Warmup 1 clip so timings exclude initial kernel warmup
    print("\nWarming up H3 DiT + Video VAE...")
    _ = sample_clip(arms[1][1], "knight_vid", 9999)
    print(f"Peak VRAM after warmup: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    mid_frames: dict[str, dict[str, list[Image.Image]]] = {a: {} for a, _ in arms}
    strip_frames: dict[str, dict[str, list[Image.Image]]] = {a: {} for a, _ in arms}
    times: dict[str, list[float]] = {a: [] for a, _ in arms}
    motions: dict[str, list[float]] = {a: [] for a, _ in arms}

    for pname in PROMPTS:
        print(f"\n=== Prompt: {pname} ===")
        for arm_name, mp in arms:
            mids = []
            for si, sd in enumerate(SEEDS):
                keys, dt, mot = sample_clip(mp, pname, sd)
                mids.append(keys[1])  # middle frame
                if si == 0:
                    strip_frames[arm_name][pname] = keys  # [f0, f_mid, f_end] for s6001
                times[arm_name].append(dt)
                motions[arm_name].append(mot)
            mid_frames[arm_name][pname] = mids
            print(
                f"  [{arm_name:20s}] {pname:14s}: {np.mean(times[arm_name][-len(SEEDS):]):5.2f} s/clip | "
                f"motion_L1={np.mean(motions[arm_name][-len(SEEDS):]):5.2f}"
            )

    print(f"\nPeak VRAM after all clips: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    # Save contact sheets
    arm_names = [a for a, _ in arms]
    for pname in PROMPTS:
        save_widescreen_grid(
            [mid_frames[a][pname] for a in arm_names],
            arm_names,
            [f"s{s}" for s in SEEDS],
            out_root / f"exp6b_h3_{pname}_seeds.jpg",
            f"Exp 6B MiniMax-H3 4-Step Live Truth Table ({pname}, mid-frame f19, {WIDTH}x{HEIGHT}x{LENGTH})",
        )
        save_widescreen_grid(
            [strip_frames[a][pname] for a in arm_names],
            arm_names,
            ["frame 0 (start)", "frame 19 (mid)", "frame 38 (end)"],
            out_root / f"exp6b_h3_{pname}_temporal_s6001.jpg",
            f"Exp 6B MiniMax-H3 Temporal Filmstrip ({pname}, s6001, 4 NFEs)",
        )

    # Free H3 DiT + VAE before DINOv2 scoring
    del base_raw, base_model, vae, arms
    mm.unload_all_models()
    mm.soft_empty_cache()

    print("\nComputing DINOv2, PatchLayout, LumStruct, Sharpness & Temporal Metrics...")
    scorer = DinoScorer(device=str(dev))
    summary = {"config": {"width": WIDTH, "height": HEIGHT, "length": LENGTH, "steps": STEPS}, "arms": {}}
    # Also compute matched-seed drift between h3_full_M100 and h3_r1_B28_M100
    full_cls = {p: scorer.embed(mid_frames["h3_full_M100"][p]) for p in PROMPTS}

    for arm_name in arm_names:
        per_p = {}
        vs_full_list = []
        for pname in PROMPTS:
            ims = mid_frames[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            dino_d, vendi = pairwise_dino_diversity(cls_e)
            pat_d = pairwise_patch_layout_div(pat_e)
            lum_d, _ = structural_and_color_div(ims)
            laps = [sharpness_metrics(im)["laplacian_rms"] for im in ims]
            # Temporal coherence on s6001 (cosine sim between f0 and f38)
            st_cls = scorer.embed(strip_frames[arm_name][pname])
            temp_sim = float(torch.dot(st_cls[0], st_cls[2]).item())
            vs_f = float((1.0 - (cls_e * full_cls[pname]).sum(dim=-1).clamp(-1, 1)).mean().item()) * 100.0
            vs_full_list.append(vs_f)
            per_p[pname] = {
                "dino_div": round(dino_d, 2),
                "vendi": round(vendi, 2),
                "patch_div": round(pat_d, 2),
                "lum_div": round(lum_d, 2),
                "lap_rms": round(float(np.mean(laps)), 2),
                "temp_cos_f0_f38": round(temp_sim, 3),
                "vs_full": round(vs_f, 2),
            }
        rec = {
            "s_per_clip": round(float(np.mean(times[arm_name])), 2),
            "motion_l1": round(float(np.mean(motions[arm_name])), 2),
            "dino_div": round(float(np.mean([v["dino_div"] for v in per_p.values()])), 2),
            "patch_div": round(float(np.mean([v["patch_div"] for v in per_p.values()])), 2),
            "lum_div": round(float(np.mean([v["lum_div"] for v in per_p.values()])), 2),
            "lap_rms": round(float(np.mean([v["lap_rms"] for v in per_p.values()])), 2),
            "temp_cos_f0_f38": round(float(np.mean([v["temp_cos_f0_f38"] for v in per_p.values()])), 3),
            "vs_full": round(float(np.mean(vs_full_list)), 2),
            "per_prompt": per_p,
        }
        summary["arms"][arm_name] = rec
        print(
            f"  {arm_name:20s} ({rec['s_per_clip']:5.2f}s) | DINO={rec['dino_div']:5.2f} PatD={rec['patch_div']:5.2f} "
            f"LumD={rec['lum_div']:5.2f} lap={rec['lap_rms']:5.2f} mot={rec['motion_l1']:4.2f} "
            f"tCos={rec['temp_cos_f0_f38']:.3f} vsFull={rec['vs_full']:5.2f} "
            f"| knight={per_p['knight_vid']['dino_div']:4.1f} clock={per_p['clockmaker_vid']['dino_div']:4.1f}"
        )

    with open(out_root / "exp6b_h3_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEXP 6B COMPLETE! Saved outputs to {out_root}")


if __name__ == "__main__":
    main()
