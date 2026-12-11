#!/usr/bin/env python3
"""Exp 28D: 9.44 MP (3072x3072) Stipple Root-Cause Ablation + 463 KB Zero-Hook LoRA Gain & Steady-State Timing.

Tests 4 exact hypotheses on locked seed `s5001` (`beach` & `clockmaker`, `3072x3072` 9.44 MP):
  1. `res_both_s10`    : Native-4MP Basin `space="both"` at `s = 1.0` (does lowering amplitude kill `c0` stippling?)
  2. `res_sp_only_s16` : Native-4MP Basin `space="spatial"` ONLY at `s = 1.6` (is `basis_ch` the stipple culprit?)
  3. `res_vid_s16`     : Zero-Shot Cross-Turbo Video Basin (`h3_b36_40_44_cross_turbo_pca`) `space="both"` at `s = 1.6`
  4. `lora_463kb_s25`  : Exported 463.2 KB Zero-Hook DeTangle LoRAs at `strength = +-2.5` (0 retraining, 0 hooks!)
     Also measures 2nd consecutive render with SAME patched model to separate first-patch `int8_convrot` overhead
     from steady-state sampling speed!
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

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


EVAL_PROMPTS = [
    (
        "beach",
        "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, "
        "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic "
        "sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn "
        "with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange "
        "horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, "
        "shallow depth of field.",
    ),
    (
        "clockmaker",
        "An elderly female clockmaker with silver hair and wire-rimmed spectacles sitting at a cluttered wooden workbench "
        "littered with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks "
        "along the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow "
        "depth of field, 35mm film photograph.",
    ),
]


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


def center_crop_1to1(im: Image.Image, size: int = 512) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    half = size // 2
    return im.crop((max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)))


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp28_h3img_4mp_detangle"
    tiles_dir = out_root / "tiles"
    out_root.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    nodes = load_mainodes_dials(comfy_root)

    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        eval_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in EVAL_PROMPTS}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

    native_basin_rel = "dials/basins/h3img_4mp_native_b36_40_44.basin.safetensors"
    vid_basin_rel = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    lora_dir = models_root / "loras" / "minimax_h3" / "basin_loras"
    detangle_sds = [
        comfy.utils.load_torch_file(str(lora_dir / f"h3img_4mp_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]

    @torch.inference_mode()
    def sample_9mp(mp, cond, seed: int = 5001):
        lat = torch.zeros((1, 24, 1, 3072 // 16, 3072 // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 6, 1.0, "euler", "simple", cond, img_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = ivae.decode(out_lat)
        arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_9mp(base_img, eval_conds["beach"], 9999)

    arms = [
        ("res_both_s10", "Native Both (s=1.0)"),
        ("res_sp_only_s16", "Native SPATIAL-ONLY (s=1.6)"),
        ("res_vid_s16", "Zero-Shot Video Basin (s=1.6)"),
        ("lora_463kb_s25", "463 KB 0-Hook LoRAs (s=+-2.5)"),
    ]

    def build_mp(aid: str, corner: int):
        if aid == "res_both_s10":
            return nodes.BasinDialRack.execute(
                model=base_img, basin_file=native_basin_rel, strength=1.0, space="both",
                gate_steps=2, permute_corner=corner, permute_scale=1.0,
            ).result[0]
        if aid == "res_sp_only_s16":
            return nodes.BasinDialRack.execute(
                model=base_img, basin_file=native_basin_rel, strength=1.6, space="spatial",
                gate_steps=2, permute_corner=corner, permute_scale=1.0,
            ).result[0]
        if aid == "res_vid_s16":
            return nodes.BasinDialRack.execute(
                model=base_img, basin_file=vid_basin_rel, strength=1.6, space="both",
                gate_steps=2, permute_corner=corner, permute_scale=1.0,
            ).result[0]
        sgn = 2.5 if corner == 7 else -2.5
        mp_r = base_img
        for sd_k in detangle_sds:
            mp_r, _ = comfy.sd.load_lora_for_models(mp_r, None, sd_k, sgn, 0.0)
        return mp_r

    # Run per arm (reuse mp across beach -> clockmaker so clockmaker measures steady-state timing!)
    res_ims = {a[0]: {"beach": {}, "clockmaker": {}} for a in arms}
    res_crops = {a[0]: {"beach": {}, "clockmaker": {}} for a in arms}
    res_dts = {a[0]: {} for a in arms}
    res_laps = {a[0]: {} for a in arms}

    for aid, albl in arms:
        for ctag, cidx in [("c0", 0), ("c7", 7)]:
            mp_r = build_mp(aid, cidx)
            for pname, _ in EVAL_PROMPTS:
                im, dt = sample_9mp(mp_r, eval_conds[pname], 5001)
                crop = center_crop_1to1(im, 512)
                lap = round(sharpness_metrics(crop)["lap_rms"], 2)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"9mp_d_{aid}_{ctag}_{pname}.jpg", quality=92)
                crop.save(tiles_dir / f"9mp_d_crop1to1_{aid}_{ctag}_{pname}.jpg", quality=92)
                res_ims[aid][pname][ctag] = im
                res_crops[aid][pname][ctag] = crop
                res_dts[aid][f"{ctag}_{pname}"] = round(dt, 2)
                res_laps[aid][f"{ctag}_{pname}"] = lap
                print(f"  [9.44 MP {aid:16s} {ctag} {pname:10s}] {dt:5.2f}s | 1:1 crop lap={lap:6.2f}")

    # Build clean contact sheets: 4 rows (arms) x 4 cols (Beach c0, Beach c7, Clockmaker c0, Clockmaker c7)
    col_lbls = ["Beach c0 (---)", "Beach c7 (+++)", "Clockmaker c0 (---)", "Clockmaker c7 (+++)"]
    make_contact_sheet(
        [[res_ims[a[0]]["beach"]["c0"], res_ims[a[0]]["beach"]["c7"], res_ims[a[0]]["clockmaker"]["c0"], res_ims[a[0]]["clockmaker"]["c7"]] for a in arms],
        [a[1] for a in arms],
        col_lbls,
        out_root / "exp28d_9mp_rootcause_and_lora_s25_full.jpg",
        tile_size=320,
        title="Exp 28D 9.44 MP (3072x3072) Stipple Root-Cause & 463 KB 0-Hook LoRA s=+-2.5 Full Frames (s5001)",
    )
    make_contact_sheet(
        [[res_crops[a[0]]["beach"]["c0"], res_crops[a[0]]["beach"]["c7"], res_crops[a[0]]["clockmaker"]["c0"], res_crops[a[0]]["clockmaker"]["c7"]] for a in arms],
        [a[1] for a in arms],
        col_lbls,
        out_root / "exp28d_9mp_rootcause_and_lora_s25_1to1_crops.jpg",
        tile_size=320,
        title="Exp 28D True 1:1 512px Pixel Center-Crops at 9.44 MP (Spatial-Only vs Both vs Video Basin vs 463 KB LoRAs s=+-2.5)",
    )

    del base_img, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    scorer = DinoScorer(device="cuda:0")
    summary = {}
    for aid, albl in arms:
        per_p = {}
        for pname, _ in EVAL_PROMPTS:
            pair_1k = [res_ims[aid][pname]["c0"].resize((1024, 1024), Image.LANCZOS), res_ims[aid][pname]["c7"].resize((1024, 1024), Image.LANCZOS)]
            emb, patches = scorer.embed_cls_and_patches(pair_1k)
            lum, _ = structural_and_color_div(pair_1k)
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum, 2),
                "c0_lap": res_laps[aid][f"c0_{pname}"],
                "c7_lap": res_laps[aid][f"c7_{pname}"],
            }
        summary[aid] = {
            "label": albl,
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
            "timings_s": res_dts[aid],
            "c0_mean_lap": round(float(np.mean([per_p[p]["c0_lap"] for p in per_p])), 2),
            "c7_mean_lap": round(float(np.mean([per_p[p]["c7_lap"] for p in per_p])), 2),
            "per_prompt": per_p,
        }
        s = summary[aid]
        print(
            f"  [9.44 MP 28D {aid:16s}] DINO={s['dino_div']:5.2f} | PatD={s['patch_div']:5.2f} | LumD={s['lum_div']:5.2f} | "
            f"c0_lap={s['c0_mean_lap']:6.2f} | c7_lap={s['c7_mean_lap']:5.2f} | times={s['timings_s']}"
        )

    # Merge Part D cleanly into exp28_metrics.json
    m_path = out_root / "exp28_metrics.json"
    data = json.loads(m_path.read_text()) if m_path.exists() else {}
    data["part_d_9mp_rootcause_and_lora_s25"] = summary
    m_path.write_text(json.dumps(data, indent=2))
    print(f"\nUpdated {m_path}")


if __name__ == "__main__":
    main()
