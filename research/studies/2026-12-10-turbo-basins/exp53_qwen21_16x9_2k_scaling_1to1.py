#!/usr/bin/env python3
"""Phase 10 / Exp 53: 7th LIVE DiT Family (`Qwen-Image 2.1`) Resolution-Agnostic `16:9` (1344x768)
& `2K` (1536x1536, 2.36 MP) Spatial Basins & 0-Hook DeTangle LoRA Scaling + True 1:1 512px Crop Audit!

Completes our cross-architecture `16:9` / `2K` + true `1:1` pixel-crop cleanliness table across ALL FOUR
high-resolution image DiT families (`MiniMax-H3-Image`, `Ideogram 4.6`, `Z-Image 6.15B`, and `Qwen-Image 2.1`)!
Uses the real shipped `MAIDialBasinRack` (1024px-compiled `qwen21_early_spatial` & `qwen21_late_spatial`)
and `Exp 49`'s brand-new Zero-Hook DeTangle Kohya LoRAs (`qwen21_detangle_basin_{1,2,3}_r2_fp32.safetensors`).
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import safetensors.torch as st
import torch
from PIL import Image

import exp33_h3_temporal_derope as e33
from exp47_qwen21_live_atlas_and_basins import PROMPTS as Q21_PROMPTS
from metrics import (
    DinoScorer,
    laplacian_sharpness,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_lum_structure_div,
    pairwise_patch_layout_div,
)
from moss_turbo_pipe import env_path


STEPS = 20


def center_crop_512(im: Image.Image) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    s = min(512, w, h)
    return im.crop((cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2))


def main():
    t0 = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp53_qwen21_16x9_2k_scaling"
    img_dir = out_root / "images"
    for d in (out_root, img_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_qwen as n_qwen
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    _, _, dials_nodes = e33.load_mainodes_modules(comfy_root)
    device = torch.device("cuda:0")
    prompt_map = dict(Q21_PROMPTS)

    # 1. Encode beach & clockmaker with Qwen3VL-8B
    te_path = str(models_root / "text_encoders/qwen-image-2.1/qwen3vl_8b_int8_convrot.safetensors")
    print("=== Exp 53: Encoding beach & clockmaker with Qwen3VL-8B ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        conds = {}
        for pk in ("beach", "clockmaker"):
            pos_c, neg_c, _ = n_qwen.TextEncodeQwenImage21.execute(
                clip=clip, prompt=prompt_map[pk], negative_prompt="", vae=None, resolution=1024, images={}
            ).result
            conds[pk] = (pos_c, neg_c)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load Qwen-Image 2.1 Transformer + VAE
    print("=== Loading Qwen-Image 2.1 Transformer + VAE ===")
    unet_path = str(models_root / "diffusion_models/qwen-image-2.1/qwen_image_2.1_int8_convrot.safetensors")
    vae_path = str(models_root / "vae/qwen-image-2.1/qwen_image_2.1_vae_bf16.safetensors")
    m_base = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    @torch.inference_mode()
    def sample_q21_res(mp, pos_c, neg_c, seed: int, W: int, H: int, steps: int = STEPS):
        lat = torch.zeros([1, 64, H // 16, W // 16], dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        ts = time.time()
        out = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", pos_c, neg_c, lat,
            denoise=1.0, start_step=0, last_step=None, force_full_denoise=True,
            disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - ts
        dec = vae.decode(out)
        arr = (dec[0].detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr), dt

    # Build shipped 1024px-compiled 2D Spatial Basin arms (c0 --- vs c7 +++)
    def _build_2d_corner(ci: int):
        mp = dials_nodes.BasinDialRack.execute(
            model=m_base, basin_file="dials/basins/qwen21_early_spatial.basin.safetensors",
            strength=1.1, space="spatial", gate_steps=1, permute_corner=ci, permute_scale=1.0,
        ).result[0]
        mp = dials_nodes.BasinDialRack.execute(
            model=mp, basin_file="dials/basins/qwen21_late_spatial.basin.safetensors",
            strength=1.2, space="spatial", gate_steps=1, permute_corner=ci, permute_scale=1.0,
        ).result[0]
        return mp

    m_2d_c0 = _build_2d_corner(0)
    m_2d_c7 = _build_2d_corner(7)

    # Also test Exp 49's 6th-family Zero-Hook DeTangle Kohya LoRAs if present!
    lora_dir = models_root / "loras/qwen-image-2.1/basin_loras"
    det_files = [lora_dir / f"qwen21_detangle_basin_{k}_r2_fp32.safetensors" for k in (1, 2, 3)]
    has_det = all(p.is_file() for p in det_files)
    m_det_c0 = m_det_c7 = None
    if has_det:
        det_sds = [st.load_file(str(p)) for p in det_files]
        m_det_c0 = m_base.clone()
        m_det_c7 = m_base.clone()
        for ki in range(3):
            m_det_c0, _ = comfy.sd.load_lora_for_models(m_det_c0, None, det_sds[ki], -1.6, 0.0)
            m_det_c7, _ = comfy.sd.load_lora_for_models(m_det_c7, None, det_sds[ki], +1.6, 0.0)
        print("Loaded Exp 49 Zero-Hook Qwen-Image 2.1 DeTangle LoRAs for 16:9 / 2K test!")

    arms = [
        ("base", "Base 20s", m_base),
        ("spatial2d_c0", "1024px 2D Spatial c0 (---)", m_2d_c0),
        ("spatial2d_c7", "1024px 2D Spatial c7 (+++)", m_2d_c7),
    ]
    if has_det:
        arms.extend([
            ("det0h_c0", "0-Hook DeTangle c0 (---)", m_det_c0),
            ("det0h_c7", "0-Hook DeTangle c7 (+++)", m_det_c7),
        ])

    resolutions = [
        ("16x9", 1344, 768),
        ("2k", 1536, 1536),
    ]
    summary = {"resolutions": {}}
    stored = {}
    for rkey, W, H in resolutions:
        print(f"\n=== Exp 53 Rendering {rkey} ({W}x{H}) ===")
        stored[rkey] = {pk: {} for pk in ("beach", "clockmaker")}
        times_by_arm = {ak: [] for ak, _, _ in arms}
        for ak, albl, mp in arms:
            for pk in ("beach", "clockmaker"):
                pos_c, neg_c = conds[pk]
                im, dt = sample_q21_res(mp, pos_c, neg_c, 5001, W=W, H=H, steps=STEPS)
                times_by_arm[ak].append(dt)
                im.save(img_dir / f"{rkey}_{pk}_{ak}.jpg", quality=93)
                stored[rkey][pk][ak] = im
                print(f"  [{rkey} {pk} {ak}] {dt:.2f}s | full_lap={laplacian_sharpness(im):.2f} | 1:1_lap={laplacian_sharpness(center_crop_512(im)):.2f}")
            mm.soft_empty_cache()
        summary["resolutions"][rkey] = {
            "width": W, "height": H,
            "s_per_img": {ak: round(float(np.mean(v)), 2) for ak, v in times_by_arm.items()},
        }

    del m_base, m_2d_c0, m_2d_c7, m_det_c0, m_det_c7, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score DINOv2, PatD, LumD, and 1:1 crop sharpness + stitch full & 1:1 sheets!
    dino = DinoScorer(device=device)
    for rkey, W, H in resolutions:
        r_metrics = {}
        for pair_name, a0, a1 in [("spatial2d", "spatial2d_c0", "spatial2d_c7")] + ([("det0h", "det0h_c0", "det0h_c7")] if has_det else []):
            ds, ps, ls = [], [], []
            for pk in ("beach", "clockmaker"):
                ims = [stored[rkey][pk][a0], stored[rkey][pk][a1]]
                ds.append(pairwise_dino_diversity(dino.embed_batch(ims)))
                ps.append(pairwise_patch_layout_div(ims))
                ls.append(pairwise_lum_structure_div(ims))
            r_metrics[pair_name] = {
                "dino_div": round(float(np.mean(ds)), 2),
                "pat_div": round(float(np.mean(ps)), 2),
                "lum_div": round(float(np.mean(ls)), 2),
            }
        crop_laps = {}
        for ak, _, _ in arms:
            crop_laps[ak] = round(float(np.mean([laplacian_sharpness(center_crop_512(stored[rkey][pk][ak])) for pk in ("beach", "clockmaker")])), 2)
        summary["resolutions"][rkey]["metrics"] = r_metrics
        summary["resolutions"][rkey]["crop_1to1_lap"] = crop_laps

        full_rows, crop_rows, rlbls = [], [], []
        for pk in ("beach", "clockmaker"):
            full_rows.append([stored[rkey][pk][ak] for ak, _, _ in arms])
            crop_rows.append([center_crop_512(stored[rkey][pk][ak]) for ak, _, _ in arms])
            rlbls.append(pk)
        clbls = [albl for _, albl, _ in arms]
        cw, ch = (384, 220) if rkey == "16x9" else (320, 320)
        make_contact_sheet(
            full_rows, rlbls, clbls,
            title=f"Exp 53: Qwen-Image 2.1 Zero-Shot {rkey.upper()} ({W}x{H}) Scaling — 1024px 2D Spatial Basins & 0-Hook LoRAs",
            cell_w=cw, cell_h=ch,
        ).save(out_root / f"exp53_qwen21_{rkey}_{W}x{H}_full.jpg", quality=92)
        make_contact_sheet(
            crop_rows, rlbls, clbls,
            title=f"Exp 53: Qwen-Image 2.1 True 1:1 512px Pixel Center-Crops at {rkey.upper()} ({W}x{H})",
            cell_w=320, cell_h=320,
        ).save(out_root / f"exp53_qwen21_{rkey}_1to1_crops.jpg", quality=93)

    summary["total_time_s"] = round(time.time() - t0, 1)
    (out_root / "exp53_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Exp 53 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
