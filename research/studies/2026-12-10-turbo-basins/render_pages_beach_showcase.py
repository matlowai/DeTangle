#!/usr/bin/env python3
"""Render the obligatory detailed sunset-beach woman showcase for the GitHub Pages site.

Uses a richly detailed scenic prompt (designed to anchor vanilla Turbo hard into a single
canonical local minimum) across 4 seeds + fixed-seed 2^3=8 corner sweeps on MOSS-Image-SFT-DeBand
via the shipped ComfyUI `MAIDialTurboUnclamp`, `MAIDialBasinRack`, and `265 KB` DeTangle
compiled self-gating Kohya Basin LoRAs.

Outputs:
  - Contact sheets for side-by-side eyeball inspection
  - Individual 512x512 web-ready JPEGs for interactive GitHub Pages tabs/lightboxes
  - Full metrics JSON (s/img, file size, NFEs, DINOv2 diversity, PatchLayoutDiv, LumStructDiv,
    lapRMS sharpness, DeBand stripe score, and matched-seed drift vs 25-step teacher)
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
from safetensors import safe_open

from metrics import (
    DinoScorer,
    banding_local_score,
    make_contact_sheet,
    mean_cosine_drift,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


BEACH_PROMPT = (
    "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, "
    "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
    "at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic "
    "sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn "
    "with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange "
    "horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, "
    "shallow depth of field."
)
NEG_PROMPT = "worst quality, bad anatomy, watermark, jpeg artifact"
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
    return importlib.import_module("mai_dials.nodes"), importlib.import_module("mai_dials.turbo_unclamp")


def load_kohya_basin_lora(path: Path) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    out = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for b in (26, 30, 34):
            pfx = f"diffusion_model.layers.{b}.proj.ffn_down"
            if f"{pfx}.lora_down.weight" in keys:
                A = f.get_tensor(f"{pfx}.lora_down.weight").float()
                B = f.get_tensor(f"{pfx}.lora_up.weight").float()
                alpha = float(f.get_tensor(f"{pfx}.alpha").item()) if f"{pfx}.alpha" in keys else float(A.shape[0])
                out[b] = (B * (alpha / A.shape[0]), A)
    return out


def attach_compiled_basins(model_patcher, basin_loras, signs, scale=1.0):
    """Apply compiled 265 KB DeTangle Kohya Basin LoRAs across ALL 4 steps (0 activation hooks, self-gating)."""
    from comfy.patcher_extension import WrappersMP

    combined: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for ld, sgn in zip(basin_loras, signs):
        if sgn == 0.0:
            continue
        for b, (B, A) in ld.items():
            combined.setdefault(b, []).append((B * float(sgn * scale), A))

    class _Fwd:
        def __init__(self):
            self._dev = {}

        def to(self, d):
            if isinstance(d, torch.device) and d.type == "cpu":
                self._dev.clear()
            return self

        def _on(self, dev):
            k = str(dev)
            if k not in self._dev:
                self._dev[k] = {b: [(B.to(dev), A.to(dev)) for B, A in ps] for b, ps in combined.items()}
            return self._dev[k]

        def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
            dm = executor.class_obj
            by_b = self._on(x.device)
            handles, restore = [], []
            try:
                for b, ps in by_b.items():
                    mod = dm.layers[b].proj["ffn_down"]
                    had = hasattr(mod, "comfy_force_forward")
                    prev = getattr(mod, "comfy_force_forward", None)
                    mod.comfy_force_forward = True
                    restore.append((mod, had, prev))

                    def _mk(pairs):
                        def _hk(_m, inp, out):
                            xf = inp[0].float()
                            acc = None
                            for Bt, At in pairs:
                                d = (xf @ At.T) @ Bt.T
                                acc = d if acc is None else (acc + d)
                            return out + acc.to(dtype=out.dtype)
                        return _hk

                    handles.append(mod.register_forward_hook(_mk(ps)))
                return executor(x, timestep, context, transformer_options, **kwargs)
            finally:
                for h in handles:
                    h.remove()
                for mod, had, prev in restore:
                    if had:
                        mod.comfy_force_forward = prev
                    elif hasattr(mod, "comfy_force_forward"):
                        delattr(mod, "comfy_force_forward")

    m = model_patcher.clone()
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_pages_basin_lora", _Fwd())
    return m


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "pages_beach_showcase"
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

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes, _ = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Rendering Sunset Beach Woman Showcase on {dev}")

    # 1. Encode prompts with Qwen3, unload CLIP
    te_path = str(models_root / "text_encoders" / "moss_image" / "qwen3.5_9b_int8_convrot.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        pos_cond = clip.encode_from_tokens_scheduled(clip.tokenize(BEACH_PROMPT))
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(NEG_PROMPT))
        empty_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 2. Load MOSS-Image-SFT-DeBand + VAE
    unet_path = str(models_root / "diffusion_models" / "moss_image" / "moss_image_sft_deband_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_model = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    lora_full = "moss_image/community_turbo/akhaliq_4step/moss_image_sft_4step_v2.0.safetensors"
    lora_min_r1 = "moss_image/minimal_r1/moss_sft_4step_akhaliq_r1_B21_41_fp32.safetensors"
    lora_min_bf16 = "moss_image/minimal_r1/moss_sft_4step_akhaliq_r1_B25_41_bf16.safetensors"
    r4_hits = sorted(glob.glob(str(models_root / "loras" / "moss_image" / "community_turbo" / "potatoforge_mini" / "rank4" / "*8step*.safetensors")))
    r4_fp32 = [p for p in r4_hits if "bf16" not in os.path.basename(p).lower()]
    graft_rel = os.path.relpath(r4_fp32[0] if r4_fp32 else r4_hits[0], str(models_root / "loras")).replace("\\", "/")
    basin_cf = "dials/basins/moss_b26_30_34_counterfactual.basin.safetensors"
    basin_ct = "dials/basins/moss_b34_cross_turbo_pca.basin.safetensors"
    detangle_loras = [
        load_kohya_basin_lora(models_root / "loras" / "moss_image" / "basin_loras" / f"moss_detangle_basin_{k}_r2_fp32.safetensors")
        for k in (1, 2, 3)
    ]

    @torch.inference_mode()
    def sample_one(mp, seed: int, steps: int, cfg: float):
        latent_image = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent_image, seed, None)
        neg = neg_cond if cfg > 1.0 else empty_neg
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, cfg, "euler", "simple", pos_cond, neg, latent_image,
            denoise=1.0, disable_noise=False, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Configure all 8 main comparison arms
    m_full = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_full, strength=1.0, mean_clamp=1.0).result[0]
    m_r1_M100 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=1.0).result[0]
    m_r1_bf16_M025 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_bf16, strength=1.0, mean_clamp=0.25).result[0]
    m_r1_M025 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.25).result[0]
    m_r1_M000 = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.0).result[0]
    m_graft_5s = nodes.TurboUnclamp.execute(
        model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.25,
        graft_lora_name=graft_rel, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=0
    ).result[0]

    # Warmup
    _ = sample_one(m_r1_M100, 9999, 4, 1.0)

    arm_defs = [
        ("teacher_25s", "25-step Base Teacher (CFG 3.0)", lambda s: base_model, 25, 3.0, "0 MB (base)"),
        ("full_1134MB_M100", "1,134 MB Full Turbo (4s, M=1.0)", lambda s: m_full, 4, 1.0, "1,134 MB"),
        ("micro_4MB_M100", "4.47 MB Micro R1 B21-41 (4s, M=1.0)", lambda s: m_r1_M100, 4, 1.0, "4.47 MB"),
        ("micro_1.8MB_M025", "1.83 MB BF16 R1 B25-41 + M=0.25 (4s)", lambda s: m_r1_bf16_M025, 4, 1.0, "1.83 MB"),
        ("micro_4MB_M025", "4.47 MB Micro R1 + M=0.25 (4s)", lambda s: m_r1_M025, 4, 1.0, "4.47 MB"),
        ("micro_4MB_M000", "4.47 MB Micro R1 + M=0.00 (4s)", lambda s: m_r1_M000, 4, 1.0, "4.47 MB"),
        ("micro_4MB_M025_autospread", "4.47 MB R1 M=0.25 + Basin Auto-Spread (4s)",
         lambda s: nodes.BasinDialRack.execute(model=m_r1_M025, basin_file=basin_cf, strength=2.0, auto_spread_radius=1.0, auto_spread_seed=s).result[0],
         4, 1.0, "4.47 MB + basin"),
        ("graft_5s_M025", "4.47 MB R1 M=0.25 -> 8s R4 Graft (5s)", lambda s: m_graft_5s, 5, 1.0, "4.47 MB + R4"),
    ]

    rendered = {}
    timings = {}
    for key, label, mk, n_steps, cfg_val, sz_tag in arm_defs:
        ims, ts = [], []
        for s in SEEDS:
            im, dt = sample_one(mk(s), s, n_steps, cfg_val)
            ims.append(im)
            ts.append(dt)
            im.resize((512, 512), Image.Resampling.LANCZOS).save(tiles_dir / f"beach_{key}_s{s}.jpg", quality=88)
        rendered[key] = ims
        timings[key] = float(np.mean(ts))
        print(f"  [{key:26s}] {n_steps:2d}s cfg={cfg_val:3.1f} | {timings[key]:5.2f} s/img")

    # Contact sheet of all 8 arms x 4 seeds
    make_contact_sheet(
        [rendered[k] for k, *_ in arm_defs],
        [lbl for _, lbl, *_ in arm_defs],
        [f"s{s}" for s in SEEDS],
        out_root / "beach_seeds_compare.jpg",
        tile_size=320,
        title="Sunset Beach Woman — Micro-Tiny Turbo LoRA Diversity & Quality Showdown (1024x1024)",
    )

    # Fixed-seed s5001 2^3=8 Corner Grids (4 NFEs!)
    print("\n=== Rendering Fixed-Seed (s5001) 2^3=8 Corner Grids on Sunset Beach Woman ===")
    corners = [tuple(1.0 if ((c >> bit) & 1) else -1.0 for bit in range(3)) for c in range(8)]
    corner_labels = [f"c{c} ({''.join('+' if s > 0 else '-' for s in corners[c])})" for c in range(8)]

    corner_methods = [
        ("cross_turbo_b34", "Cross-Turbo PCA B34 Basin (1.15 MB, 4s)",
         lambda c: nodes.BasinDialRack.execute(model=m_r1_M025, basin_file=basin_ct, strength=2.5, permute_corner=c, permute_scale=1.0).result[0]),
        ("detangle_265kb_0hooks", "DeTangle Compiled Kohya LoRAs (265 KB x3, 0 hooks, 4s)",
         lambda c: attach_compiled_basins(m_r1_M025, detangle_loras, corners[c], scale=1.0)),
    ]
    corner_rendered = {}
    for ckey, clbl, mk in corner_methods:
        ims = []
        for c in range(8):
            im, _ = sample_one(mk(c), 5001, 4, 1.0)
            ims.append(im)
            im.resize((512, 512), Image.Resampling.LANCZOS).save(tiles_dir / f"beach_corner_{ckey}_c{c}.jpg", quality=88)
        corner_rendered[ckey] = ims
        print(f"  [8-corner {ckey}] done")

    make_contact_sheet(
        [corner_rendered[k] for k, *_ in corner_methods],
        [lbl for _, lbl, _ in corner_methods],
        corner_labels,
        out_root / "beach_8corners_compare.jpg",
        tile_size=300,
        title="Sunset Beach Woman — Fixed-Seed s5001 2^3=8 Local-Minima Permutations (4 NFEs)",
    )

    # Free MOSS + VAE before DINOv2 scoring
    del base_model, vae, m_full, m_r1_M100, m_r1_bf16_M025, m_r1_M025, m_r1_M000, m_graft_5s
    mm.unload_all_models()
    mm.soft_empty_cache()

    print("\nComputing Metrics...")
    scorer = DinoScorer(device=str(dev))
    teacher_cls = scorer.embed(rendered["teacher_25s"])
    summary = {"prompt": BEACH_PROMPT, "seeds": SEEDS, "arms": {}, "corners": {}}

    for key, label, _, n_steps, cfg_val, sz_tag in arm_defs:
        ims = rendered[key]
        cls_e, pat_e = scorer.embed_cls_and_patches(ims)
        dino_d, vendi = pairwise_dino_diversity(cls_e)
        pat_d = pairwise_patch_layout_div(pat_e)
        lum_d, col_d = structural_and_color_div(ims)
        lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
        band = float(np.mean([banding_local_score(im) for im in ims]))
        vs_tea = mean_cosine_drift(cls_e, teacher_cls)
        nfes = n_steps * (2 if cfg_val > 1.0 else 1)
        summary["arms"][key] = {
            "label": label,
            "size": sz_tag,
            "steps": n_steps,
            "cfg": cfg_val,
            "nfes": nfes,
            "s_per_img": round(timings[key], 2),
            "dino_div": round(dino_d, 2),
            "vendi": round(vendi, 2),
            "patch_div": round(pat_d, 2),
            "lum_div": round(lum_d, 2),
            "lap_rms": round(lap, 2),
            "band": round(band, 3),
            "drift_vs_teacher": round(vs_tea, 2),
        }
        r = summary["arms"][key]
        print(
            f"  {key:26s} | {r['nfes']:2d} NFE ({r['s_per_img']:5.2f}s) | DINO={r['dino_div']:5.2f} "
            f"PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f} band={r['band']:.3f} vsTea={r['drift_vs_teacher']:5.2f}"
        )

    for ckey, clbl, _ in corner_methods:
        ims = corner_rendered[ckey]
        cls_e, pat_e = scorer.embed_cls_and_patches(ims)
        dino_d, vendi = pairwise_dino_diversity(cls_e)
        pat_d = pairwise_patch_layout_div(pat_e)
        lum_d, _ = structural_and_color_div(ims)
        lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
        band = float(np.mean([banding_local_score(im) for im in ims]))
        summary["corners"][ckey] = {
            "label": clbl,
            "dino_div": round(dino_d, 2),
            "vendi": round(vendi, 2),
            "patch_div": round(pat_d, 2),
            "lum_div": round(lum_d, 2),
            "lap_rms": round(lap, 2),
            "band": round(band, 3),
        }
        r = summary["corners"][ckey]
        print(f"  [8-corner {ckey:21s}] DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f} band={r['band']:.3f}")

    with open(out_root / "beach_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nBEACH SHOWCASE COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
