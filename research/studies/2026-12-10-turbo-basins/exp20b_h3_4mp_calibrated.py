#!/usr/bin/env python3
"""Calibrated Native 4MP (2048x2048) MiniMax-H3-Image 4x4 2D Depth Grid (s_early=1.25, s_late=2.25).

Follow-up to Exp 20B where s_early=3.0 over-drove Early c0 (---) on the narrower 4MP PDD manifold.
Verifies clean 32/32 photographic 4MP frames across both Sunset Beach Woman & 65-word Clockmaker.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image

from exp20_h3_2d_depth_video_and_4mp import COL_LABELS, EARLY_CORNERS, IMG_PROMPTS, LATE_CORNERS, ROW_LABELS, score_2d_grid
from metrics import DinoScorer, make_contact_sheet
from moss_turbo_pipe import env_path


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


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp20_h3_2d_depth_video_4mp"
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

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()

    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        img_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in IMG_PROMPTS.items()}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

    basin_early = "dials/basins/h3_early_spatial_counterfactual.basin.safetensors"
    basin_late = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    @torch.inference_mode()
    def sample_h3_4mp(mp, cond, seed: int = 5001):
        lat = torch.zeros((1, 24, 1, 2048 // 16, 2048 // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 6, 1.0, "euler", "simple", cond, img_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        dec = ivae.decode(out_lat)
        arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    img_grids = {}
    img_times = []
    for pname, cond in img_conds.items():
        grid = []
        for ri, ec in enumerate(EARLY_CORNERS):
            m_early = nodes.BasinDialRack.execute(
                model=base_img, basin_file=basin_early, strength=1.25, space="both", gate_steps=2,
                permute_corner=ec, permute_scale=1.0
            ).result[0]
            row_ims = []
            for ci, lc in enumerate(LATE_CORNERS):
                m_dual = nodes.BasinDialRack.execute(
                    model=m_early, basin_file=basin_late, strength=2.25, space="both", gate_steps=2,
                    permute_corner=lc, permute_scale=1.0
                ).result[0]
                im, dt = sample_h3_4mp(m_dual, cond, seed=5001)
                row_ims.append(im)
                img_times.append(dt)
            grid.append(row_ims)
            print(f"  [Calibrated 4MP H3-Img 2D {pname}] row {ri} done | {np.mean(img_times[-4:]):.2f} s/img")
        img_grids[pname] = grid
        make_contact_sheet(
            grid, ROW_LABELS, COL_LABELS,
            out_root / f"exp20b_h3img_4mp_2d_grid_calibrated_{pname}.jpg",
            tile_size=360,
            title=f"Exp 20B Calibrated Native 4MP H3-Image 4x4 2D Grid (s_early=1.25, s_late=2.25, {pname}, s5001)",
        )

    del base_img, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    scorer = DinoScorer(device=str(dev))
    cal_m = {p: score_2d_grid(img_grids[p], scorer) for p in IMG_PROMPTS}
    print("Calibrated 4MP 2D Grids:", cal_m)
    m_path = out_root / "exp20_metrics.json"
    d = json.loads(m_path.read_text()) if m_path.is_file() else {}
    d["part_b_h3img_4mp_2d_calibrated"] = cal_m
    m_path.write_text(json.dumps(d, indent=2))


if __name__ == "__main__":
    main()
