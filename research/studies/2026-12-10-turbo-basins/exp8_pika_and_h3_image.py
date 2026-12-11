#!/usr/bin/env python3
"""Q5 / Exp 8: Pika H3 Flex (6-step) Compression/Unclamp + MiniMax-H3-Image Zero-Shot Video->Image Basin Transfer.

Part A (Pika H3 Flex 6-step flagship ComfyUI-Dials LoRA on MiniMax-H3 FL2VA, 832x480, 39 frames):
  Tests whether Pika H3 Flex (1,956 MB, measured late PR = 3.35) survives on-the-fly QR-SVD pruning
  to Rank-1 B28-49 (3.9 MB, 497x smaller) and Rank-4 B20-49 (21 MB, 93x smaller), speeds up live
  video, responds to mean_clamp=0 (gate_steps=2), and accepts zero-shot transfer of our Exp 6C
  Cross-Turbo PCA video basin (`h3_b36_40_44_cross_turbo_pca.basin.safetensors`).

Part B (MiniMax-H3-Image native 6-step PDD image DiT, 1024x1024):
  Tests zero-shot cross-modality transfer of our video-compiled `h3_b36_40_44_cross_turbo_pca.basin.safetensors`
  onto a completely separate native PDD-distilled 6-step image model (`MiniMaxH3ImageModel`) via shipped
  `MAIDialBasinRack` (Auto-Spread + fixed-seed 2^3=8 corners on Sunset Beach Woman & 65-word Clockmaker).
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
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


VID_PROMPTS = {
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
VID_SEEDS = [6001, 6002, 6003, 6004]
IMG_SEEDS = [5001, 5002, 5003, 5004]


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


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp8_pika_and_h3_image"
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
    from comfy_extras.nodes_minimax_h3 import (
        MiniMaxH3ImageConditioning,
        MiniMaxH3ImageToVideo,
        MiniMaxH3SigmaShift,
        _empty_av_latent,
    )

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Exp 8 (Pika H3 Flex + MiniMax-H3-Image) on {dev}")

    # 1. Encode ALL prompts once with Qwen3-VL-32B NVFP4 AWQ, then unload CLIP completely
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        vid_conds = {}
        for k, txt in VID_PROMPTS.items():
            vid_conds[k] = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=txt, width=832, height=480, length=39).result[0]
        vid_neg = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result[0]

        img_conds = {}
        for k, txt in IMG_PROMPTS.items():
            img_conds[k] = MiniMaxH3ImageConditioning.execute(clip=clip, prompt=txt, width=1024, height=1024).result[0]
        img_neg = MiniMaxH3ImageConditioning.execute(clip=clip, prompt="", width=1024, height=1024).result[0]
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    print("Encoded all video + image prompts and unloaded CLIP.")

    basin_h3 = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    summary = {"part_a_pika": {}, "part_b_h3_image": {}, "part_b_corners": {}}

    # =========================================================================
    # PART A: Pika H3 Flex (1,956 MB, 6-step) Live Video Pruning & Basin Transfer
    # =========================================================================
    print("\n================ PART A: PIKA H3 FLEX (6 STEPS, 832x480, 39f) ================")
    unet_vid = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_vid = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vid)
    base_vid = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    pika_rel = "pika_h3_flex_fl2va_comfy_bf16.safetensors"
    m_pika_full = nodes.TurboUnclamp.execute(model=base_vid, lora_name=pika_rel, strength=1.0, mean_clamp=1.0, max_rank=0, min_block=0).result[0]
    m_pika_r1 = nodes.TurboUnclamp.execute(model=base_vid, lora_name=pika_rel, strength=1.0, mean_clamp=1.0, max_rank=1, min_block=28).result[0]
    m_pika_r4 = nodes.TurboUnclamp.execute(model=base_vid, lora_name=pika_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=20).result[0]
    m_pika_r4_M0 = nodes.TurboUnclamp.execute(model=base_vid, lora_name=pika_rel, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=20).result[0]
    m_pika_r4_M25 = nodes.TurboUnclamp.execute(model=base_vid, lora_name=pika_rel, strength=1.0, mean_clamp=0.25, gate_steps=2, max_rank=4, min_block=20).result[0]

    @torch.inference_mode()
    def sample_vid(mp, cond, seed: int, steps: int = 6):
        lat_dict, _ = _empty_av_latent(832, 480, 39)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, vid_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0]
        frames_t = vvae.decode(vid_lat)
        if frames_t.ndim == 5:
            frames_t = frames_t[0]
        arr = (frames_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        n_f = arr.shape[0]
        mot = float(np.abs(arr[1:].astype(np.float32) - arr[:-1].astype(np.float32)).mean())
        return [Image.fromarray(arr[0]), Image.fromarray(arr[n_f // 2]), Image.fromarray(arr[-1])], dt, mot

    # Warmup
    _ = sample_vid(m_pika_r4, vid_conds["knight_vid"], 9999, 6)

    pika_arms = [
        ("pika_full_1956MB", "Pika Full (1,956 MB, 6s)", lambda s: m_pika_full),
        ("pika_r1_B28_4MB", "Pika R1 B28-49 (3.9 MB, 497x)", lambda s: m_pika_r1),
        ("pika_r4_B20_21MB", "Pika R4 B20-49 (21 MB, 93x)", lambda s: m_pika_r4),
        ("pika_r4_M000_g2", "Pika R4 B20-49 + M=0 (g=2)", lambda s: m_pika_r4_M0),
        ("pika_r4_autospread", "Pika R4 + H3 Basin Auto-Spread",
         lambda s: nodes.BasinDialRack.execute(
             model=m_pika_r4_M25, basin_file=basin_h3, strength=2.5, space="both", gate_steps=2,
             auto_spread_radius=1.0, auto_spread_seed=s
         ).result[0]),
    ]
    pika_mids = {a[0]: {} for a in pika_arms}
    pika_strips = {a[0]: {} for a in pika_arms}
    pika_times = {a[0]: [] for a in pika_arms}
    pika_mots = {a[0]: [] for a in pika_arms}

    for pname, cond in vid_conds.items():
        for akey, albl, mk in pika_arms:
            mids = []
            for si, sd in enumerate(VID_SEEDS):
                keys, dt, mot = sample_vid(mk(sd), cond, sd, 6)
                mids.append(keys[1])
                if si == 0:
                    pika_strips[akey][pname] = keys
                pika_times[akey].append(dt)
                pika_mots[akey].append(mot)
            pika_mids[akey][pname] = mids
            print(f"  [{akey:20s}] {pname:14s} | {np.mean(pika_times[akey][-len(VID_SEEDS):]):5.2f} s/clip | mot={np.mean(pika_mots[akey][-len(VID_SEEDS):]):5.2f}")

        save_widescreen_grid(
            [pika_mids[a[0]][pname] for a in pika_arms],
            [a[1] for a in pika_arms],
            [f"s{s}" for s in VID_SEEDS],
            out_root / f"exp8a_pika_{pname}_seeds.jpg",
            title=f"Exp 8A Pika H3 Flex (1,956 MB -> 4-21 MB, 6s, 39f) on {pname}",
        )
        save_widescreen_grid(
            [pika_strips[a[0]][pname] for a in pika_arms],
            [a[1] for a in pika_arms],
            ["frame 0", "frame 19", "frame 38"],
            out_root / f"exp8a_pika_{pname}_temporal_s6001.jpg",
            title=f"Exp 8A Pika H3 Flex Temporal Flow s6001 ({pname}, 39f)",
        )

    # Free H3 Video models completely before loading MiniMax-H3-Image
    del base_raw, base_vid, vvae, m_pika_full, m_pika_r1, m_pika_r4, m_pika_r4_M0, m_pika_r4_M25
    mm.unload_all_models()
    mm.soft_empty_cache()

    # =========================================================================
    # PART B: MiniMax-H3-Image (Native 6-Step PDD, 1024x1024) Zero-Shot Video->Image Basin Transfer
    # =========================================================================
    print("\n================ PART B: MINIMAX-H3-IMAGE (6-STEP PDD, 1024x1024) ================")
    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

    @torch.inference_mode()
    def sample_h3_img(mp, cond, seed: int, steps: int = 6):
        lat = torch.zeros((1, 24, 1, 1024 // 16, 1024 // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, img_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        dec = ivae.decode(out_lat)
        arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_h3_img(base_img, img_conds["beach"], 9999, 6)

    img_arms = [
        ("h3img_pdd6_base", "MiniMax-H3-Image Native PDD (6s)", lambda s: base_img),
        ("h3img_pdd6_basin_s25", "H3-Image + Video Basin Auto-Spread (s=2.5, g=2)",
         lambda s: nodes.BasinDialRack.execute(
             model=base_img, basin_file=basin_h3, strength=2.5, space="both", gate_steps=2,
             auto_spread_radius=1.0, auto_spread_seed=s
         ).result[0]),
        ("h3img_pdd6_basin_s40", "H3-Image + Video Basin Auto-Spread (s=4.0, g=2)",
         lambda s: nodes.BasinDialRack.execute(
             model=base_img, basin_file=basin_h3, strength=4.0, space="both", gate_steps=2,
             auto_spread_radius=1.0, auto_spread_seed=s
         ).result[0]),
    ]
    img_res = {a[0]: {} for a in img_arms}
    img_times = {a[0]: [] for a in img_arms}
    for pname, cond in img_conds.items():
        for akey, albl, mk in img_arms:
            ims = []
            for sd in IMG_SEEDS:
                im, dt = sample_h3_img(mk(sd), cond, sd, 6)
                ims.append(im)
                img_times[akey].append(dt)
            img_res[akey][pname] = ims
            print(f"  [{akey:22s}] {pname:12s} | {np.mean(img_times[akey][-len(IMG_SEEDS):]):5.2f} s/img")

        make_contact_sheet(
            [img_res[a[0]][pname] for a in img_arms],
            [a[1] for a in img_arms],
            [f"s{s}" for s in IMG_SEEDS],
            out_root / f"exp8b_h3img_{pname}_seeds.jpg",
            tile_size=320,
            title=f"Exp 8B MiniMax-H3-Image (Native 6s PDD) Zero-Shot Video->Image Basin Transfer ({pname})",
        )

    # Fixed-seed s5001 2^3=8 corners on BOTH beach & clockmaker using video-compiled H3 basin!
    corner_labels = [f"c{c} ({''.join('+' if ((c >> b) & 1) else '-' for b in range(3))})" for c in range(8)]
    img_corners = {}
    for pname, cond in img_conds.items():
        c_ims = []
        for c in range(8):
            mp = nodes.BasinDialRack.execute(
                model=base_img, basin_file=basin_h3, strength=3.5, space="both", gate_steps=2,
                permute_corner=c, permute_scale=1.0
            ).result[0]
            im, _ = sample_h3_img(mp, cond, 5001, 6)
            c_ims.append(im)
        img_corners[pname] = c_ims
        print(f"  [H3-Image 8-corners] {pname} done")

    make_contact_sheet(
        [img_corners["beach"], img_corners["clockmaker"]],
        ["Sunset Beach (s5001, Video->Image Basin)", "65-word Clockmaker (s5001, Video->Image Basin)"],
        corner_labels,
        out_root / "exp8b_h3img_8corners_video_to_image.jpg",
        tile_size=300,
        title="Exp 8B MiniMax-H3-Image Zero-Shot Video->Image Basin 2^3=8 Fixed-Seed Corners (6s PDD, 1024x1024)",
    )

    # Free H3-Image before DINOv2 scoring
    del base_img, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()

    print("\nComputing Metrics...")
    scorer = DinoScorer(device=str(dev))

    # Score Part A (Pika)
    ref_pika = {p: scorer.embed(pika_mids["pika_full_1956MB"][p]) for p in VID_PROMPTS}
    for akey, albl, _ in pika_arms:
        per_p = {}
        for p in VID_PROMPTS:
            ims = pika_mids[akey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, vendi = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            tcos = float((scorer.embed([pika_strips[akey][p][0]]) * scorer.embed([pika_strips[akey][p][2]])).sum().item())
            vs_full = float((1.0 - (cls_e * ref_pika[p]).sum(dim=-1)).mean().item() * 100.0)
            per_p[p] = {
                "dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2),
                "lap_rms": round(lap, 2), "tcos_f0_f38": round(tcos, 3), "vs_full": round(vs_full, 2),
            }
        summary["part_a_pika"][akey] = {
            "s_per_clip": round(float(np.mean(pika_times[akey])), 2),
            "motion_l1": round(float(np.mean(pika_mots[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in VID_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in VID_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in VID_PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in VID_PROMPTS])), 2),
            "vs_full": round(float(np.mean([per_p[p]["vs_full"] for p in VID_PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = summary["part_a_pika"][akey]
        print(f"  [PIKA {akey:18s}] {r['s_per_clip']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f} mot={r['motion_l1']:5.2f} vsFull={r['vs_full']:5.2f}")

    # Score Part B (H3-Image)
    for akey, albl, _ in img_arms:
        per_p = {}
        for p in IMG_PROMPTS:
            ims = img_res[akey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        summary["part_b_h3_image"][akey] = {
            "s_per_img": round(float(np.mean(img_times[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in IMG_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in IMG_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in IMG_PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in IMG_PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = summary["part_b_h3_image"][akey]
        print(f"  [H3IMG {akey:20s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    for p in IMG_PROMPTS:
        ims = img_corners[p]
        cls_e, pat_e = scorer.embed_cls_and_patches(ims)
        d_div, _ = pairwise_dino_diversity(cls_e)
        p_div = pairwise_patch_layout_div(pat_e)
        l_div, _ = structural_and_color_div(ims)
        lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
        summary["part_b_corners"][p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        print(f"  [H3IMG 8-CORNERS {p:10s}] DINO={d_div:5.2f} PatD={p_div:5.2f} LumD={l_div:5.2f} lap={lap:5.2f}")

    with open(out_root / "exp8_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEXP 8 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
