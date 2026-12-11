#!/usr/bin/env python3
"""Q19 / Exp 20: MiniMax-H3 Depth-Factorized 4x4 2D Orthogonal Control
(Early-Mid Spatial Basin x Late B36+40+44 Basin) on BOTH 39-Frame Video AND Native 4MP (2048x2048) H3-Image!

Chains two shipped `MAIDialBasinRack` nodes live through ComfyUI:
  1. Early-Mid Spatial Basin (`h3_early_spatial_counterfactual.basin.safetensors`, compiled in Exp 19) -> Rows (4 corners: c0, c2, c6, c7)
  2. Late Lighting/Style Basin (`h3_b36_40_44_cross_turbo_pca.basin.safetensors`, compiled in Exp 6C)   -> Cols (4 corners: c0, c1, c3, c7)

Part A: 39-frame 832x480 MiniMax-H3 FL2VA Video (stacked on 3.91 MB Rank-1 B28-49, M=0, g=2, 4 NFEs)
Part B: Native 2048x2048 (4 MP) MiniMax-H3-Image (6s PDD, zero-shot cross-modality 2D video->4MP image transfer!)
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
from PIL import Image, ImageDraw

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


VID_PROMPTS = {
    "clockmaker_vid": (
        "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit "
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers while antique pocket "
        "watches and ticking wall clocks surround her, warm dust motes drifting in afternoon sunbeams, shallow depth of field."
    ),
    "knight_vid": (
        "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn "
        "as shafts of golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly."
    ),
}
IMG_PROMPTS = {
    "beach": (
        "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, "
        "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic "
        "sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn "
        "with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange "
        "horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, "
        "shallow depth of field."
    ),
    "clockmaker": (
        "An elderly female clockmaker wearing brass-rimmed magnifying loupes, leaning over a cluttered oak workbench "
        "with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along "
        "the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow "
        "depth of field, 35mm film photograph."
    ),
}
EARLY_CORNERS = [0, 2, 6, 7]
LATE_CORNERS = [0, 1, 3, 7]
ROW_LABELS = ["Early c0 (---)", "Early c2 (-+-)", "Early c6 (-++)", "Early c7 (+++)"]
COL_LABELS = ["Late c0 (---)", "Late c1 (+--)", "Late c3 (++-)", "Late c7 (+++)"]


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


def save_widescreen_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 320, th: int = 186):
    pad = 8
    lw = 235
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
    canvas.save(out_path, quality=90)


def score_2d_grid(grid: list[list[Image.Image]], scorer: DinoScorer) -> dict:
    """Compute overall 16-cell diversity + Early-Row vs Late-Col orthogonal variance metrics."""
    flat = [im.resize((512, 512), Image.Resampling.LANCZOS) for row in grid for im in row]
    emb, patches = scorer.embed_cls_and_patches(flat)
    lum_all, _ = structural_and_color_div(flat)
    lap_all = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in flat]))

    # Row diversity (varying Early across fixed Late col, averaged over 4 cols)
    row_dino, row_pat, row_lum = [], [], []
    for ci in range(4):
        col_ims = [grid[ri][ci].resize((512, 512), Image.Resampling.LANCZOS) for ri in range(4)]
        e, p = scorer.embed_cls_and_patches(col_ims)
        row_dino.append(pairwise_dino_diversity(e)[0])
        row_pat.append(pairwise_patch_layout_div(p))
        row_lum.append(structural_and_color_div(col_ims)[0])

    # Col diversity (varying Late across fixed Early row, averaged over 4 rows)
    col_dino, col_pat, col_lum = [], [], []
    for ri in range(4):
        r_ims = [grid[ri][ci].resize((512, 512), Image.Resampling.LANCZOS) for ci in range(4)]
        e, p = scorer.embed_cls_and_patches(r_ims)
        col_dino.append(pairwise_dino_diversity(e)[0])
        col_pat.append(pairwise_patch_layout_div(p))
        col_lum.append(structural_and_color_div(r_ims)[0])

    return {
        "grid16_dino": round(pairwise_dino_diversity(emb)[0], 2),
        "grid16_pat": round(pairwise_patch_layout_div(patches), 2),
        "grid16_lum": round(lum_all, 2),
        "lap_rms": round(lap_all, 2),
        "early_row_dino": round(float(np.mean(row_dino)), 2),
        "early_row_pat": round(float(np.mean(row_pat)), 2),
        "early_row_lum": round(float(np.mean(row_lum)), 2),
        "late_col_dino": round(float(np.mean(col_dino)), 2),
        "late_col_pat": round(float(np.mean(col_pat)), 2),
        "late_col_lum": round(float(np.mean(col_lum)), 2),
    }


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
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()

    basin_early = "dials/basins/h3_early_spatial_counterfactual.basin.safetensors"
    basin_late = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    lora_4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"

    # 1. Encode prompts with 32B TE once and unload immediately
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        vid_conds = {}
        for k, v in VID_PROMPTS.items():
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=v, width=832, height=480, length=39).result
            vid_conds[k] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
        img_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in IMG_PROMPTS.items()}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # PART A: 39-Frame 832x480 H3 Video 4x4 2D Orthogonal Depth Grid
    # =========================================================================
    print("\n================ PART A: H3 VIDEO 4x4 2D DEPTH GRID (832x480, 39f) ================")
    unet_vid = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_vid = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vid)
    base_vid = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    m_r1 = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28
    ).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    @torch.inference_mode()
    def sample_h3_vid(mp, cond, seed: int = 6001):
        lat_dict, _ = _empty_av_latent(832, 480, 39)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, vid_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else (out_lat[0] if isinstance(out_lat, (list, tuple)) else out_lat)
        dec = vvae.decode(vid_lat)
        frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
        pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
        diffs = [float(np.abs(frames[i + 1] - frames[i]).mean() * 255.0) for i in range(len(frames) - 1)]
        return pils[len(pils) // 2], [pils[0], pils[len(pils) // 2], pils[-1]], float(np.mean(diffs)), dt

    vid_grids = {}
    vid_mots = {}
    vid_times = []
    for pname, cond in vid_conds.items():
        grid = []
        mots = []
        strips = {}
        for ri, ec in enumerate(EARLY_CORNERS):
            m_early = nodes.BasinDialRack.execute(
                model=m_r1, basin_file=basin_early, strength=2.5, space="both", gate_steps=2,
                permute_corner=ec, permute_scale=1.0
            ).result[0]
            row_ims = []
            for ci, lc in enumerate(LATE_CORNERS):
                m_dual = nodes.BasinDialRack.execute(
                    model=m_early, basin_file=basin_late, strength=2.5, space="both", gate_steps=2,
                    permute_corner=lc, permute_scale=1.0
                ).result[0]
                mid, strip3, mot, dt = sample_h3_vid(m_dual, cond, seed=6001)
                row_ims.append(mid)
                mots.append(mot)
                vid_times.append(dt)
                if (ri, ci) in ((0, 0), (0, 3), (3, 0), (3, 3)):
                    strips[(ri, ci)] = strip3
            grid.append(row_ims)
            print(f"  [H3 Video 2D {pname}] row {ri} ({ROW_LABELS[ri]}) done | mean mot={np.mean(mots[-4:]):.2f}")
        vid_grids[pname] = grid
        vid_mots[pname] = round(float(np.mean(mots)), 2)

        save_widescreen_grid(
            grid, ROW_LABELS, COL_LABELS,
            out_root / f"exp20a_h3_vid_2d_grid_{pname}.jpg",
            title=f"Exp 20A MiniMax-H3 39f Video 4x4 2D Orthogonal Depth Grid ({pname}, s6001, 3.91 MB R1)",
        )
        save_widescreen_grid(
            [strips[(0, 0)], strips[(0, 3)], strips[(3, 0)], strips[(3, 3)]],
            ["Early c0 × Late c0", "Early c0 × Late c7", "Early c7 × Late c0", "Early c7 × Late c7"],
            ["frame 0", "frame 19", "frame 38"],
            out_root / f"exp20a_h3_vid_2d_temporal_{pname}.jpg",
            title=f"Exp 20A H3 Video 2D Corners Temporal Flow ({pname}, 39f, s6001)",
        )

    del base_raw, base_vid, m_r1, vvae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # PART B: Native 4MP (2048x2048) MiniMax-H3-Image 4x4 2D Zero-Shot Transfer Grid
    # =========================================================================
    print("\n================ PART B: NATIVE 4MP H3-IMAGE 4x4 2D ZERO-SHOT GRID ================")
    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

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
                model=base_img, basin_file=basin_early, strength=3.0, space="both", gate_steps=2,
                permute_corner=ec, permute_scale=1.0
            ).result[0]
            row_ims = []
            for ci, lc in enumerate(LATE_CORNERS):
                m_dual = nodes.BasinDialRack.execute(
                    model=m_early, basin_file=basin_late, strength=3.0, space="both", gate_steps=2,
                    permute_corner=lc, permute_scale=1.0
                ).result[0]
                im, dt = sample_h3_4mp(m_dual, cond, seed=5001)
                row_ims.append(im)
                img_times.append(dt)
            grid.append(row_ims)
            print(f"  [4MP H3-Image 2D {pname}] row {ri} ({ROW_LABELS[ri]}) done | {np.mean(img_times[-4:]):.2f} s/img")
        img_grids[pname] = grid

        make_contact_sheet(
            grid, ROW_LABELS, COL_LABELS,
            out_root / f"exp20b_h3img_4mp_2d_grid_{pname}.jpg",
            tile_size=360,
            title=f"Exp 20B Native 4MP (2048px) H3-Image Zero-Shot Video->Image 4x4 2D Grid ({pname}, s5001)",
        )

    del base_img, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score all 4 grids with DINOv2
    scorer = DinoScorer(device=str(dev))
    res = {"part_a_h3_vid_2d": {}, "part_b_h3img_4mp_2d": {}, "vid_s_per_clip": round(float(np.mean(vid_times)), 2), "img4mp_s_per_img": round(float(np.mean(img_times)), 2)}
    for pname, grid in vid_grids.items():
        st = score_2d_grid(grid, scorer)
        st["motion_l1"] = vid_mots[pname]
        res["part_a_h3_vid_2d"][pname] = st
        print(f"  [H3 Video 2D {pname:14s}] 16-cell DINO={st['grid16_dino']} PatD={st['grid16_pat']} LumD={st['grid16_lum']} mot={st['motion_l1']} | EarlyRow PatD={st['early_row_pat']} vs LateCol PatD={st['late_col_pat']}")
    for pname, grid in img_grids.items():
        st = score_2d_grid(grid, scorer)
        res["part_b_h3img_4mp_2d"][pname] = st
        print(f"  [4MP H3-Img 2D {pname:12s}] 16-cell DINO={st['grid16_dino']} PatD={st['grid16_pat']} LumD={st['grid16_lum']} | EarlyRow PatD={st['early_row_pat']} vs LateCol PatD={st['late_col_pat']}")

    (out_root / "exp20_metrics.json").write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_root / 'exp20_metrics.json'}")


if __name__ == "__main__":
    main()
