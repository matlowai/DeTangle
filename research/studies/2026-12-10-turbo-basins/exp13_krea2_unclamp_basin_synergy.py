#!/usr/bin/env python3
"""Q11 / Exp 13: Krea 2 (13B) Chained MAIDialTurboUnclamp (M=0.25) -> MAIDialBasinRack Synergy.

Tests the exact causal hypothesis surfaced in Exp 12:
Does clamping scalar spatial mean M=1.0 suppress external residual-stream basin steering, so that
chaining `MAIDialTurboUnclamp(mean_clamp=0.25)` -> `MAIDialBasinRack` on the extracted `31.0 MB` R4
(and `9.1 MB` R1) Krea 2 Micro-Turbo LoRAs unlocks full fixed-seed 2^3=8 local-minima navigation
and cross-seed diversity while preserving photographic sharpness?

Evaluates live through shipped ComfyUI V3 nodes (`MAIDialTurboUnclamp` + `MAIDialBasinRack`) on
exact BF16 `krea-2-raw.safetensors` (1024x1024, 4 NFEs euler/simple, CFG 1.0):
  - Suite A: 4-seed (s5001-s5004) cross-seed synergy across 5 controlled arms
  - Suite B: Fixed-seed (s5001) 2^3=8 corners comparing R4 M=1.0 vs R4 M=0.25 vs 9.1 MB R1
"""
from __future__ import annotations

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


PROMPTS = {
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
SEEDS = [5001, 5002, 5003, 5004]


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
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp13_krea2_unclamp_basin_synergy"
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
    print(f"Exp 13 Krea 2 Chained Unclamp -> BasinRack Synergy on {dev}")

    # Encode prompts with Qwen3-VL-4B (CLIPType.KREA2), then unload CLIP
    te_path = str(models_root / "text_encoders" / "krea2" / "qwen3vl_4b_fp8_scaled.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    krea_dir = models_root / "diffusion_models" / "krea2"
    base_model = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")))

    r1_rel = "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors"
    r4_rel = "krea2/minimal_r1/krea2_turbo_s71_r4_bf16.safetensors"
    basin_rel = "dials/basins/krea2_b17_20_23_counterfactual.basin.safetensors"

    # Pre-build Unclamp stage models (shared across BasinRack chaining)
    mp_r4_m100 = nodes.TurboUnclamp.execute(model=base_model, lora_name=r4_rel, strength=1.0, mean_clamp=1.0).result[0]
    mp_r4_m025 = nodes.TurboUnclamp.execute(model=base_model, lora_name=r4_rel, strength=1.0, mean_clamp=0.25).result[0]
    mp_r1_m100 = nodes.TurboUnclamp.execute(model=base_model, lora_name=r1_rel, strength=1.0, mean_clamp=1.0).result[0]

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_one(mp_r4_m100, conds["beach"], 9999)

    # Suite A: 4-seed Cross-Seed Synergy
    suite_a_specs = [
        ("r4_M100", "31 MB R4 (M=1.0 baseline)", lambda s: mp_r4_m100),
        ("r4_M100_basin", "31 MB R4 (M=1.0) + Basin Auto-Spread (s=2.5)",
         lambda s: nodes.BasinDialRack.execute(model=mp_r4_m100, basin_file=basin_rel, strength=2.5, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
        ("r4_M025", "31 MB R4 (M=0.25 unclamped)", lambda s: mp_r4_m025),
        ("r4_M025_basin", "31 MB R4 (M=0.25) -> Basin Auto-Spread (s=2.5)",
         lambda s: nodes.BasinDialRack.execute(model=mp_r4_m025, basin_file=basin_rel, strength=2.5, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
        ("r1_M100_basin", "9.1 MB R1 (M=1.0) -> Basin Auto-Spread (s=2.5)",
         lambda s: nodes.BasinDialRack.execute(model=mp_r1_m100, basin_file=basin_rel, strength=2.5, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
    ]

    res_a = {k: {} for k, _, _ in suite_a_specs}
    tim_a = {k: [] for k, _, _ in suite_a_specs}
    for pname, cond in conds.items():
        for akey, albl, mk in suite_a_specs:
            ims = []
            for sd in SEEDS:
                im, dt = sample_one(mk(sd), cond, sd)
                ims.append(im)
                tim_a[akey].append(dt)
            res_a[akey][pname] = ims
            print(f"  [Suite A {akey:16s}] {pname:11s}: {np.mean(tim_a[akey][-4:]):.2f} s/img")

        make_contact_sheet(
            [res_a[k][pname] for k, _, _ in suite_a_specs],
            [lbl for _, lbl, _ in suite_a_specs],
            [f"s{s}" for s in SEEDS],
            out_root / f"exp13_krea2_synergy_seeds_{pname}.jpg",
            tile_size=320,
            title=f"Exp 13 Krea 2 Chained MAIDialTurboUnclamp -> MAIDialBasinRack ({pname}, 4 NFEs)",
        )

    # Suite B: Fixed-Seed s5001 2^3=8 Corner Ablation (M=1.0 vs M=0.25 vs 9.1 MB R1)
    corner_labels = [f"c{c} ({''.join('+' if ((c >> b) & 1) else '-' for b in range(3))})" for c in range(8)]
    suite_b_specs = [
        ("r4_M100_8c", "31 MB R4 (M=1.0) + B17/20/23 8-Corners", mp_r4_m100),
        ("r4_M025_8c", "31 MB R4 (M=0.25) -> B17/20/23 8-Corners", mp_r4_m025),
        ("r1_M100_8c", "9.1 MB R1 (M=1.0) -> B17/20/23 8-Corners", mp_r1_m100),
    ]
    res_b = {k: {} for k, _, _ in suite_b_specs}
    tim_b = {k: [] for k, _, _ in suite_b_specs}
    for pname, cond in conds.items():
        for bkey, blbl, mp_base in suite_b_specs:
            c_ims = []
            for c in range(8):
                mp = nodes.BasinDialRack.execute(
                    model=mp_base, basin_file=basin_rel, strength=2.5, space="both", permute_corner=c, permute_scale=1.0
                ).result[0]
                im, dt = sample_one(mp, cond, 5001)
                c_ims.append(im)
                tim_b[bkey].append(dt)
            res_b[bkey][pname] = c_ims
            print(f"  [Suite B {bkey:16s}] {pname:11s}: {np.mean(tim_b[bkey][-8:]):.2f} s/img")

        make_contact_sheet(
            [res_b[k][pname] for k, _, _ in suite_b_specs],
            [lbl for _, lbl, _ in suite_b_specs],
            corner_labels,
            out_root / f"exp13_krea2_synergy_8corners_{pname}.jpg",
            tile_size=280,
            title=f"Exp 13 Fixed-Seed s5001 2^3=8 Corners: M=1.0 vs M=0.25 vs 9.1 MB R1 ({pname}, 4 NFEs)",
        )

    del base_model, mp_r4_m100, mp_r4_m025, mp_r1_m100, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    metrics_a, metrics_b = {}, {}
    for akey, _, _ in suite_a_specs:
        per_p = {}
        for p in PROMPTS:
            ims = res_a[akey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        metrics_a[akey] = {
            "s_per_img": round(float(np.mean(tim_a[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = metrics_a[akey]
        print(f"  [METRICS A {akey:16s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    for bkey, _, _ in suite_b_specs:
        per_p = {}
        for p in PROMPTS:
            ims = res_b[bkey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        metrics_b[bkey] = {
            "s_per_img": round(float(np.mean(tim_b[bkey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = metrics_b[bkey]
        print(f"  [METRICS B {bkey:16s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    with open(out_root / "exp13_metrics.json", "w") as f:
        json.dump({"suite_a": metrics_a, "suite_b_8corners": metrics_b}, f, indent=2)
    print(f"\nEXP 13 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
