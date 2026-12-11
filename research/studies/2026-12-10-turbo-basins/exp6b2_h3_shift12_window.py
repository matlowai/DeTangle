#!/usr/bin/env python3
"""Exp 6B-2: Testing the shift_video=12.0 high-sigma horizon & S-vs-M dichotomy on MiniMax-H3.

At shift_video=12.0, 4-step simple sigmas are [1.0, 0.973, 0.923, 0.800, 0.0]:
Step 1 only traverses delta_sigma = 0.027! And unlike MOSS-Image's shared AdaLN shift,
MiniMax-H3 has per-block AdaLN shifts with analytical Step-1 kick = 33.17 at B44.

Tests 8 falsifiable arms on knight_vid (4 seeds, 832x480x39, 4 NFEs):
  1. base_M100        : r1 B28-49 unmodified
  2. M0_g2            : mean_clamp=0, gate_steps=2 (sigmas 1.0, 0.973)
  3. M0_g3            : mean_clamp=0, gate_steps=3 (sigmas 1.0, 0.973, 0.923)
  4. S0_M1_g2         : s_shift=0, mean_clamp=1, gate_steps=2 (tests per-block S dominance!)
  5. S0_M0_g2         : s_shift=0, mean_clamp=0, gate_steps=2 (D-only across high-sigma window)
  6. scale05_g2       : step1_scale=0.5, gate_steps=2
  7. scale00_g1       : step1_scale=0.0, gate_steps=1 (pure base on Step 1)
  8. scale00_g2       : step1_scale=0.0, gate_steps=2 (pure base on Steps 1-2)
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


PROMPT = (
    "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn "
    "as shafts of golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly."
)
SEEDS = [6001, 6002, 6003, 6004]
WIDTH, HEIGHT, LENGTH, STEPS = 832, 480, 39, 4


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


def save_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 332, th: int = 192):
    pad, lw, top = 8, 210, 42
    canvas = Image.new("RGB", (lw + len(col_labels) * (tw + pad) + pad, top + len(rows) * (th + pad) + pad), (18, 18, 20))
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

    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        pos_cond, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=PROMPT, width=WIDTH, height=HEIGHT, length=LENGTH).result
        neg_cond, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=WIDTH, height=HEIGHT, length=LENGTH).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_path)
    base_model = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    # Print exact sigmas used by ComfyUI for 4-step simple at shift_video=12.0
    ms = base_model.get_model_object("model_sampling")
    import comfy.samplers
    exact_sigmas = comfy.samplers.calculate_sigmas(ms, "simple", STEPS).tolist()
    print("Exact H3 4-step simple sigmas (shift_video=12.0):", [round(x, 4) for x in exact_sigmas])

    lora_rel = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    common = dict(lora_name=lora_rel, strength=1.0, max_rank=1, min_block=28)
    arm_specs = [
        ("base_M100", dict(**common, mean_clamp=1.0, gate_steps=1)),
        ("M0_g2", dict(**common, mean_clamp=0.0, gate_steps=2)),
        ("M0_g3", dict(**common, mean_clamp=0.0, gate_steps=3)),
        ("S0_M1_g2", dict(**common, mean_clamp=1.0, s_shift=0.0, gate_steps=2)),
        ("S0_M0_g2", dict(**common, mean_clamp=0.0, s_shift=0.0, gate_steps=2)),
        ("scale05_g2", dict(**common, mean_clamp=1.0, step1_scale=0.5, gate_steps=2)),
        ("scale00_g1", dict(**common, mean_clamp=1.0, step1_scale=0.0, gate_steps=1)),
        ("scale00_g2", dict(**common, mean_clamp=1.0, step1_scale=0.0, gate_steps=2)),
    ]
    arms = [(nm, nodes.TurboUnclamp.execute(model=base_model, **kw).result[0]) for nm, kw in arm_specs]

    @torch.inference_mode()
    def sample_clip(mp, seed: int):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        latent_samples = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(latent_samples, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, STEPS, 1.0, "euler", "simple", pos_cond, neg_cond, latent_samples,
            denoise=1.0, disable_noise=False, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0]
        frames_t = vae.decode(vid_lat)
        if frames_t.ndim == 5:
            frames_t = frames_t[0]
        arr = (frames_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        n_f = arr.shape[0]
        keys = [Image.fromarray(arr[0]), Image.fromarray(arr[n_f // 2]), Image.fromarray(arr[-1])]
        mot = float(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)).mean())
        return keys, dt, mot

    _ = sample_clip(arms[0][1], 9999)  # warmup

    mids_by_arm = {}
    strips_by_arm = {}
    times_by_arm = {}
    mots_by_arm = {}
    for nm, mp in arms:
        mids, ts, ms_l = [], [], []
        for si, sd in enumerate(SEEDS):
            keys, dt, mot = sample_clip(mp, sd)
            mids.append(keys[1])
            if si == 0:
                strips_by_arm[nm] = keys
            ts.append(dt)
            ms_l.append(mot)
        mids_by_arm[nm] = mids
        times_by_arm[nm] = ts
        mots_by_arm[nm] = ms_l
        print(f"  [{nm:12s}] {np.mean(ts):.2f}s/clip | mot={np.mean(ms_l):.2f}")

    arm_names = [a for a, _ in arms]
    save_grid(
        [mids_by_arm[a] for a in arm_names], arm_names, [f"s{s}" for s in SEEDS],
        out_root / "exp6b2_h3_shift12_knight_seeds.jpg",
        "Exp 6B-2 MiniMax-H3 shift_video=12.0 Horizon & S-vs-M Ablation (knight_vid, f19, 4 NFEs)",
    )
    save_grid(
        [strips_by_arm[a] for a in arm_names], arm_names, ["f0 (start)", "f19 (mid)", "f38 (end)"],
        out_root / "exp6b2_h3_shift12_knight_temporal.jpg",
        "Exp 6B-2 MiniMax-H3 shift_video=12.0 Temporal Filmstrip (knight_vid, s6001, 4 NFEs)",
    )

    del base_raw, base_model, vae, arms
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    summary = {"sigmas": exact_sigmas, "arms": {}}
    for nm in arm_names:
        ims = mids_by_arm[nm]
        cls_e, pat_e = scorer.embed_cls_and_patches(ims)
        dino_d, vendi = pairwise_dino_diversity(cls_e)
        pat_d = pairwise_patch_layout_div(pat_e)
        lum_d, _ = structural_and_color_div(ims)
        lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
        st_cls = scorer.embed(strips_by_arm[nm])
        tcos = float(torch.dot(st_cls[0], st_cls[2]).item())
        summary["arms"][nm] = {
            "s_per_clip": round(float(np.mean(times_by_arm[nm])), 2),
            "dino_div": round(dino_d, 2),
            "patch_div": round(pat_d, 2),
            "lum_div": round(lum_d, 2),
            "lap_rms": round(lap, 2),
            "motion_l1": round(float(np.mean(mots_by_arm[nm])), 2),
            "temp_cos": round(tcos, 3),
        }
        r = summary["arms"][nm]
        print(
            f"  {nm:12s} ({r['s_per_clip']:4.2f}s) | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} "
            f"LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f} mot={r['motion_l1']:5.2f} tCos={r['temp_cos']:.3f}"
        )

    with open(out_root / "exp6b2_h3_shift12_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("EXP 6B-2 COMPLETE!")


if __name__ == "__main__":
    main()
