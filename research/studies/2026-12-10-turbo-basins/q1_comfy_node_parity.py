#!/usr/bin/env python3
"""Q1: Live GPU End-to-End ComfyUI Node Parity Verification (MOSS-Image-SFT-DeBand).

Exercises the actual shipped `MAIDialTurboUnclamp` and `MAIDialBasinRack` V3 ComfyUI
nodes (imported directly from `ComfyUI-MAINodes/dials/`) through real ComfyUI
`ModelPatcher` + `comfy.sample.sample(..., "euler", "simple", ...)`.

Checks:
  A. TurboUnclamp node suite (4 seeds x 3 prompts: knight, 65-word clockmaker, cafe_sign):
     1. `node_r1_M100`: exported 4.47 MB B21-41 R1, mean_clamp=1.0 (unmodified 4-step baseline)
     2. `node_r1_M025`: exported 4.47 MB B21-41 R1, mean_clamp=0.25 (recommended sweet spot)
     3. `node_r1_M000`: exported 4.47 MB B21-41 R1, mean_clamp=0.0  (full Step-1 unclamp)
     4. `node_otf_r1_M025`: full 1.13 GB akhaliq 4-step with on-the-fly max_rank=1, min_block=21,
        mean_clamp=0.25 (verifies pixel parity vs pre-pruned 4.47 MB file!)
     5. `node_graft_5s`: 4-step R1 (mean_clamp=0.25) Steps 1-2 -> 8-step R4 Steps 3-5 (5 NFEs)
  B. BasinDialRack chained after TurboUnclamp:
     1. Counterfactual `moss_b26_30_34_counterfactual.basin.safetensors` 2^3 corner sweep (0..7)
     2. Cross-Turbo PCA `moss_b34_cross_turbo_pca.basin.safetensors` 2^3 corner sweep (0..7)
     3. Resolution-agnostic `832x1216` portrait Auto-Spread (4 seeds)
"""
from __future__ import annotations

import glob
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
from PIL import Image

from metrics import (
    DinoScorer,
    banding_local_score,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


PROMPTS = {
    "knight": "A lone weathered knight in dented plate armor standing in a misty pine forest at dawn, cinematic 35mm film grain, moody shafts of sunlight.",
    "clockmaker": (
        "An elderly female clockmaker with silver spectacles and ink-stained fingers leaning over a cluttered mahogany "
        "workbench in a narrow sunlit Swiss workshop, holding a tiny brass escapement wheel with steel tweezers, "
        "surrounded by disassembled antique pocket watches, magnifying loupes, glass bell jars, coiled mainsprings, "
        "a ticking pendulum wall clock reading 4:15, dust motes in a warm slanted afternoon sunbeam, 50mm lens, shallow depth of field."
    ),
    "cafe_sign": "A cozy rainy European corner cafe at twilight with warm interior glow, a wooden chalkboard A-frame sign on the wet cobblestones reading 'OPEN 24H / FLAT WHITE $4.50', reflections on puddles, candid street photography.",
}
SEEDS = [4001, 4002, 4003, 4004]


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
    out_root = env_path("DETANGLE_TURBO_OUT") / "q1_comfy_node_parity"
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
    print("Loaded V3 nodes:", sorted(k for k in nodes.NODE_CLASS_MAPPINGS if "Turbo" in k or "Basin" in k))

    dev = mm.get_torch_device()
    print(f"Using device: {dev}")

    # 1. Encode all prompts with Qwen3 text encoder, then unload TE cleanly
    print("Encoding prompts with Qwen3...")
    te_path = str(models_root / "text_encoders" / "moss_image" / "qwen3.5_9b_int8_convrot.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        conds = {}
        for pname, text in PROMPTS.items():
            tokens = clip.tokenize(text)
            c_out = clip.encode_from_tokens_scheduled(tokens)
            conds[pname] = c_out
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 2. Load MOSS-Image-SFT-DeBand + VAE
    print("Loading MOSS-Image-SFT-DeBand + VAE...")
    unet_path = str(models_root / "diffusion_models" / "moss_image" / "moss_image_sft_deband_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_model = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    # Resolve LoRA & Basin paths inside loras/
    lora_min_r1 = "moss_image/minimal_r1/moss_sft_4step_akhaliq_r1_B21_41_fp32.safetensors"
    lora_full_4s = "moss_image/community_turbo/akhaliq_4step/moss_image_sft_4step_v2.0.safetensors"
    # Find 8-step rank-4 graft LoRA
    r4_hits = sorted(glob.glob(str(models_root / "loras" / "moss_image" / "community_turbo" / "potatoforge_mini" / "rank4" / "*8step*.safetensors")))
    r4_fp32 = [p for p in r4_hits if "bf16" not in os.path.basename(p).lower()]
    graft_abs = r4_fp32[0] if r4_fp32 else r4_hits[0]
    graft_rel = os.path.relpath(graft_abs, str(models_root / "loras")).replace("\\", "/")
    basin_cf = "dials/basins/moss_b26_30_34_counterfactual.basin.safetensors"
    basin_ct = "dials/basins/moss_b34_cross_turbo_pca.basin.safetensors"
    print("Graft LoRA:", graft_rel)

    @torch.inference_mode()
    def sample_one(model_patcher, pname: str, seed: int, steps: int = 4, width: int = 1024, height: int = 1024):
        latent_image = torch.zeros((1, 128, height // 16, width // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent_image, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            model_patcher,
            noise,
            steps,
            1.0,
            "euler",
            "simple",
            conds[pname],
            neg_cond,
            latent_image,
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
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        pil = Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8))
        return pil, dt

    # --- SUITE A: MAIDialTurboUnclamp arms ---
    print("\n=== SUITE A: MAIDialTurboUnclamp Live ComfyUI Parity ===")
    m_M100 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=1.0).result[0]
    m_M025 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.25).result[0]
    m_M000 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.0).result[0]
    m_otf = nodes.TurboUnclamp.execute(
        model=base_model, lora_name=lora_full_4s, strength=1.0, mean_clamp=0.25, max_rank=1, min_block=21
    ).result[0]
    m_graft = nodes.TurboUnclamp.execute(
        model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.25,
        graft_lora_name=graft_rel, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=0
    ).result[0]

    suite_a_arms = [
        ("node_r1_M100", m_M100, 4),
        ("node_r1_M025", m_M025, 4),
        ("node_r1_M000", m_M000, 4),
        ("node_otf_r1_M025", m_otf, 4),
        ("node_graft_5s", m_graft, 5),
    ]

    imgs_a: dict[str, dict[str, list[Image.Image]]] = {a: {} for a, _, _ in suite_a_arms}
    times_a: dict[str, list[float]] = {a: [] for a, _, _ in suite_a_arms}

    # Warm up 1 call so timings exclude first-call compile/load
    _ = sample_one(m_M100, "knight", 9999, steps=4)

    for pname in PROMPTS:
        for arm_name, mp, n_steps in suite_a_arms:
            ims = []
            for s in SEEDS:
                im, dt = sample_one(mp, pname, s, steps=n_steps)
                ims.append(im)
                times_a[arm_name].append(dt)
            imgs_a[arm_name][pname] = ims
            print(f"  [{arm_name:16s}] {pname:10s}: {np.mean(times_a[arm_name][-len(SEEDS):]):.2f} s/img")

    # Pixel parity check: pre-pruned 4.47 MB vs on-the-fly QR-SVD from 1.13 GB
    otf_diffs = []
    for pname in PROMPTS:
        for im_pre, im_otf in zip(imgs_a["node_r1_M025"][pname], imgs_a["node_otf_r1_M025"][pname]):
            a1 = np.asarray(im_pre, dtype=np.float32)
            a2 = np.asarray(im_otf, dtype=np.float32)
            otf_diffs.append(float(np.abs(a1 - a2).mean()))
    print(f"Parity (pre-pruned 4.47MB vs on-the-fly 1.13GB QR-SVD): mean pixel L1 = {np.mean(otf_diffs):.4f} / 255 (max = {np.max(otf_diffs):.4f})")
    print(f"GPU peak allocated after Suite A: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, current: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Save Suite A contact sheets per prompt
    for pname in PROMPTS:
        rows = [imgs_a[a][pname] for a, _, _ in suite_a_arms]
        row_labels = [f"{a} ({n}s)" for a, _, n in suite_a_arms]
        col_labels = [f"s{s}" for s in SEEDS]
        make_contact_sheet(rows, row_labels, col_labels, out_root / f"q1_unclamp_{pname}.jpg", tile_size=384, title=f"Q1 ComfyUI MAIDialTurboUnclamp — {pname}")

    # --- SUITE B: MAIDialBasinRack chained after MAIDialTurboUnclamp (mean_clamp=0.25, calibrated strength=2.5) ---
    print("\n=== SUITE B: MAIDialBasinRack Chained After MAIDialTurboUnclamp (mean_clamp=0.25) ===")
    # 1. Counterfactual B26+30+34 8-corner fixed-seed grid (knight & cafe_sign)
    cf_rows = []
    cf_labels = []
    for pname in ("knight", "cafe_sign"):
        row_ims = []
        for c in range(8):
            m_b = nodes.BasinDialRack.execute(
                model=m_M025, basin_file=basin_cf, strength=2.5, permute_corner=c, permute_scale=1.0
            ).result[0]
            im, _ = sample_one(m_b, pname, 4001, steps=4)
            row_ims.append(im)
        cf_rows.append(row_ims)
        cf_labels.append(f"CF B26+30+34: {pname}")
    corner_labels = [f"c{c} ({''.join('+' if (c>>b)&1 else '-' for b in range(3))})" for c in range(8)]
    make_contact_sheet(cf_rows, cf_labels, corner_labels, out_root / "q1_basin_counterfactual_8corners.jpg", tile_size=320, title="Q1 ComfyUI MAIDialBasinRack — Counterfactual B26+30+34 8-Corners (M025, str=2.5, s4001, 4 NFEs)")

    # 2. Cross-Turbo PCA B34 8-corner fixed-seed grid (knight & clockmaker)
    ct_rows = []
    ct_labels = []
    for pname in ("knight", "clockmaker"):
        row_ims = []
        for c in range(8):
            m_b = nodes.BasinDialRack.execute(
                model=m_M025, basin_file=basin_ct, strength=2.5, permute_corner=c, permute_scale=1.0
            ).result[0]
            im, _ = sample_one(m_b, pname, 4001, steps=4)
            row_ims.append(im)
        ct_rows.append(row_ims)
        ct_labels.append(f"CrossTurbo B34: {pname}")
    make_contact_sheet(ct_rows, ct_labels, corner_labels, out_root / "q1_basin_cross_turbo_8corners.jpg", tile_size=320, title="Q1 ComfyUI MAIDialBasinRack — Cross-Turbo PCA B34 8-Corners (M025, str=2.5, s4001, 4 NFEs)")

    # 3. Resolution-agnostic 832x1216 portrait Auto-Spread (base M100 vs M025 + Auto-Spread)
    port_labels = ["M100 base (832x1216)", "M025 + Basin Auto-Spread"]
    row_base_p, row_as_p = [], []
    for s in SEEDS:
        im0, _ = sample_one(m_M100, "knight", s, steps=4, width=832, height=1216)
        m_as = nodes.BasinDialRack.execute(
            model=m_M025, basin_file=basin_cf, strength=2.0, auto_spread_radius=1.0, auto_spread_seed=s
        ).result[0]
        im1, _ = sample_one(m_as, "knight", s, steps=4, width=832, height=1216)
        row_base_p.append(im0)
        row_as_p.append(im1)
    port_rows = [row_base_p, row_as_p]
    # Aspect-preserving 832x1216 portrait contact sheet
    tw, th, pad, lw, top = 260, 380, 10, 220, 44
    p_canvas = Image.new("RGB", (lw + len(SEEDS) * (tw + pad) + pad, top + 2 * (th + pad) + pad), (18, 18, 20))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(p_canvas)
    dr.text((pad, 10), "Q1 Resolution-Agnostic 832x1216 Portrait — M100 Base vs M025 + Basin Auto-Spread (4 NFEs)", fill=(240, 240, 245))
    for ci, s in enumerate(SEEDS):
        dr.text((lw + ci * (tw + pad) + 4, top - 16), f"s{s}", fill=(190, 195, 205))
    for ri, (lbl, ims) in enumerate(zip(port_labels, port_rows)):
        y = top + ri * (th + pad)
        dr.text((8, y + th // 2 - 8), lbl, fill=(235, 235, 240))
        for ci, im in enumerate(ims):
            p_canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
    p_canvas.save(out_root / "q1_portrait_832x1216_autospread.jpg", quality=92)

    # --- Compute DINOv2 + Sharpness + DeBand Metrics ---
    print("\nComputing DINOv2, PatchLayout, LumStruct, Sharpness & DeBand metrics...")
    del base_model, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    summary = {"suite_a": {}, "suite_b": {}, "otf_parity_mean_l1_255": float(np.mean(otf_diffs)), "otf_parity_max_l1_255": float(np.max(otf_diffs))}

    for arm_name, _, n_steps in suite_a_arms:
        per_p = {}
        for pname in PROMPTS:
            ims = imgs_a[arm_name][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            dino_d, vendi = pairwise_dino_diversity(cls_e)
            pat_d = pairwise_patch_layout_div(pat_e)
            lum_d, col_d = structural_and_color_div(ims)
            laps = [sharpness_metrics(im)["laplacian_rms"] for im in ims]
            bands = [banding_local_score(im) for im in ims]
            per_p[pname] = {
                "dino_div": round(dino_d, 2),
                "vendi": round(vendi, 2),
                "patch_div": round(pat_d, 2),
                "lum_div": round(lum_d, 2),
                "lap_rms": round(float(np.mean(laps)), 2),
                "band": round(float(np.mean(bands)), 3),
            }
        mean_rec = {
            "steps": n_steps,
            "s_per_img": round(float(np.mean(times_a[arm_name])), 2),
            "dino_div": round(float(np.mean([v["dino_div"] for v in per_p.values()])), 2),
            "patch_div": round(float(np.mean([v["patch_div"] for v in per_p.values()])), 2),
            "lum_div": round(float(np.mean([v["lum_div"] for v in per_p.values()])), 2),
            "lap_rms": round(float(np.mean([v["lap_rms"] for v in per_p.values()])), 2),
            "band": round(float(np.mean([v["band"] for v in per_p.values()])), 3),
            "per_prompt": per_p,
        }
        summary["suite_a"][arm_name] = mean_rec
        print(
            f"  {arm_name:16s} ({n_steps}s, {mean_rec['s_per_img']:4.2f}s) | DINO={mean_rec['dino_div']:5.2f} "
            f"PatD={mean_rec['patch_div']:5.2f} LumD={mean_rec['lum_div']:5.2f} lap={mean_rec['lap_rms']:5.2f} band={mean_rec['band']:.3f} "
            f"| knight={per_p['knight']['dino_div']:4.1f} clock={per_p['clockmaker']['dino_div']:4.1f} cafe={per_p['cafe_sign']['dino_div']:4.1f}"
        )

    for tag, rows_list, names_list in [
        ("counterfactual_8c", cf_rows, ["knight", "cafe_sign"]),
        ("cross_turbo_8c", ct_rows, ["knight", "clockmaker"]),
        ("portrait_832x1216", port_rows, ["base_M100", "M025_autospread"]),
    ]:
        summary["suite_b"][tag] = {}
        for nm, ims in zip(names_list, rows_list):
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            dino_d, vendi = pairwise_dino_diversity(cls_e)
            pat_d = pairwise_patch_layout_div(pat_e)
            lum_d, _ = structural_and_color_div(ims)
            laps = [sharpness_metrics(im)["laplacian_rms"] for im in ims]
            summary["suite_b"][tag][nm] = {
                "dino_div": round(dino_d, 2),
                "patch_div": round(pat_d, 2),
                "lum_div": round(lum_d, 2),
                "lap_rms": round(float(np.mean(laps)), 2),
            }
            print(f"  [Suite B {tag:17s} {nm:15s}] DINO={dino_d:5.2f} PatD={pat_d:5.2f} LumD={lum_d:5.2f} lap={np.mean(laps):5.2f}")

    with open(out_root / "q1_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nQ1 COMPLETE! Saved outputs to {out_root}")


if __name__ == "__main__":
    main()
