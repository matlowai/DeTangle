#!/usr/bin/env python3
"""Exp 31 (Q30): Ideogram 4.6 Creator Triple-Stack (`5s Native Graft` + Style LoRA/LoKr + 2D Basin / 397 KB Zero-Hook LoRAs)
+ Native `16:9` (`1344x768`) & `2K` (`1536x1536`, 2.36 MP) Resolution-Agnostic Basin Scaling!

Part A — Creator Triple-Stack Coexistence (`1024x1024`, `beach` & `clockmaker`):
  A1. 4-Seed Auto-Spread Style Fidelity Check across BOTH Style adapters (`ID_Vintage_Beauties_v1` Rank-32 LoRA
      AND `Realism_Engine_Ideogram_V5` LoKr @ 0.85):
      Verifies stacking `MAIDialBasinRack` (2D Early `B4+5+8` + Late `B24+27+30`, `space="spatial"`) on top of
      `5s Native Graft + Style` boosts composition/pose diversity WITHOUT diluting Style Oracle adherence (`vsStyleOracle`)!
  A2. Locked-Seed `s5001` `2^3 = 8` Corners Triple-Stack with `ID_Vintage_Beauties_v1` @ 0.85:
      Compares:
        - `vb_triple_397kb_0hooks`: 5 adapters stacked cleanly (`R4 Turbo S1` + `Vintage R32` + `3x 397 KB DeTangle LoRAs`, 0 basin hooks!)
        - `vb_triple_early_basin` : `5s Native Graft + Vintage R32 + Early B4/5/8 Spatial Basin (s=1.2)`

Part B — Resolution-Agnostic Multi-Aspect (`1344x768` 16:9) & `2K` (`1536x1536`, 2.36 MP) Proof (`s5001`):
  Verifies our `1024px`-compiled `4x4` bilinear `ig46_early_spatial_counterfactual` basin (`space="spatial"`, `s=1.2`)
  AND our `397 KB` zero-hook DeTangle Kohya LoRAs (`s=+-1.5`) scale zero-retraining to widescreen `16:9` and `2K`
  with full-frame sheets AND true `1:1` 512px pixel center-crops!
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


STYLE_STRENGTH = 0.85
SEEDS = [5001, 5002, 5003, 5004]

BASE_PROMPTS = [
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


def save_aspect_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 336, th: int = 192):
    pad, lw, top = 8, 250, 44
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
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp31_ig46_triple_stack_2k"
    tiles_dir = out_root / "tiles"
    out_root.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_ideogram4 as n_ig4
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    nodes = load_mainodes_dials(comfy_root)

    # 1. Encode prompts with Qwen3-VL-8B and unload immediately
    with torch.no_grad():
        clip = comfy.sd.load_clip(
            ckpt_paths=[str(models_root / "text_encoders/ig4/qwen3vl_8b_bf16.safetensors")],
            embedding_directory=None,
            clip_type=comfy.sd.CLIPType.IDEOGRAM4,
        )
        conds_base = {p: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for p, t in BASE_PROMPTS}
        conds_vb = {p: clip.encode_from_tokens_scheduled(clip.tokenize(f"vintage portrait photography, {t}")) for p, t in BASE_PROMPTS}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/ig4/ideogram_4.6_bf16.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/flux2-vae.safetensors")))
    sampler = comfy.samplers.sampler_object("euler")

    r4_v1_rel = "ig4/minimal_r1/ideogram_4_turbotime_r4_all_bf16.safetensors"
    vb_rel = "ig4/ID_Vintage_Beauties_v1.safetensors"
    re_rel = "ig4/Realism_Engine_Ideogram_V5.safetensors"
    early_basin_rel = "dials/basins/ig46_early_spatial_counterfactual.basin.safetensors"
    late_basin_rel = "dials/basins/ig46_late_style_counterfactual.basin.safetensors"

    det_dir = models_root / "loras/ig4/basin_loras"
    det_sds = [
        comfy.utils.load_torch_file(str(det_dir / f"ig46_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]

    def get_sigs(steps: int, w: int, h: int) -> torch.Tensor:
        return n_ig4.Ideogram4Scheduler.execute(steps=steps, width=w, height=h, mu=1.25, std=2.25, alpha=0.25).result[0]

    sig_12_1k = get_sigs(12, 1024, 1024)
    sig_5_1k = get_sigs(5, 1024, 1024)
    sig_5_16x9 = get_sigs(5, 1344, 768)
    sig_5_2k = get_sigs(5, 1536, 1536)

    @torch.no_grad()
    def sample_ig(mp, cond, seed: int, sigs: torch.Tensor, w: int = 1024, h: int = 1024):
        lat = torch.zeros((1, 128, h // 16, w // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sigs, cond, neg_cond, lat, disable_pbar=True, seed=seed)
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    def make_graft_5s(mp_in):
        return nodes.TurboUnclamp.execute(
            model=mp_in, lora_name=r4_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
            proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
            s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="(native_base)", graft_strength=1.0,
            graft_start_step=2, graft_max_rank=4, graft_min_block=0,
        ).result[0]

    # Warmup
    _ = sample_ig(make_graft_5s(base_mp), conds_base["beach"], 9999, sig_5_1k)

    # =========================================================================
    # PART A1: Dual-Style Auto-Spread Triple-Stack (`Vintage Beauties R32` & `Realism V5 LoKr`)
    # =========================================================================
    print("\n================ PART A1: DUAL-STYLE TRIPLE-STACK AUTO-SPREAD (VINTAGE R32 + REALISM V5 LOKR) ================")
    vb_sd = comfy.utils.load_torch_file(str(models_root / "loras" / vb_rel), safe_load=True)
    mp_vb_base, _ = comfy.sd.load_lora_for_models(base_mp, None, vb_sd, STYLE_STRENGTH, 0.0)
    del vb_sd
    mp_vb_graft = make_graft_5s(mp_vb_base)

    re_sd = comfy.utils.load_torch_file(str(models_root / "loras" / re_rel), safe_load=True)
    mp_re_base, _ = comfy.sd.load_lora_for_models(base_mp, None, re_sd, STYLE_STRENGTH, 0.0)
    del re_sd
    mp_re_graft = make_graft_5s(mp_re_base)

    def run_style_suite(tag_prefix: str, mp_oracle, mp_graft, conds_map, style_label: str):
        arms = [
            (f"{tag_prefix}_12s_oracle", f"12s Native + {style_label} (Oracle)", 12),
            (f"{tag_prefix}_graft_5s", f"5s Native Graft + {style_label} (No Basin)", 5),
            (f"{tag_prefix}_triple_2d_basin", f"5s Graft + {style_label} + 2D Spatial Basins!", 5),
        ]
        ims = {a[0]: {} for a in arms}
        dts = {a[0]: [] for a in arms}
        for aid, albl, stp in arms:
            sigs = sig_12_1k if stp == 12 else sig_5_1k
            for pname, _ in BASE_PROMPTS:
                plist = []
                for sd in SEEDS:
                    if aid.endswith("_oracle"):
                        mp_r = mp_oracle
                    elif aid.endswith("_graft_5s"):
                        mp_r = mp_graft
                    else:
                        mp_e = nodes.BasinDialRack.execute(
                            model=mp_graft, basin_file=early_basin_rel, strength=1.2, space="spatial", gate_steps=1,
                            auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                        ).result[0]
                        mp_r = nodes.BasinDialRack.execute(
                            model=mp_e, basin_file=late_basin_rel, strength=1.2, space="spatial", gate_steps=1,
                            auto_spread_radius=1.0, auto_spread_seed=sd + 100, auto_spread_dims=6,
                        ).result[0]
                    im, dt = sample_ig(mp_r, conds_map[pname], sd, sigs)
                    im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"a1_{aid}_{pname}_s{sd}.jpg", quality=92)
                    plist.append(im); dts[aid].append(dt)
                ims[aid][pname] = plist
            print(f"  [Triple-Stack {aid:24s}] 8 renders | {np.mean(dts[aid]):5.2f} s/img")

        for pname, _ in BASE_PROMPTS:
            make_contact_sheet(
                [ims[a[0]][pname] for a in arms],
                [a[1] for a in arms],
                [f"s{sd}" for sd in SEEDS],
                out_root / f"exp31a1_{tag_prefix}_triple_seeds_{pname}.jpg",
                tile_size=330,
                title=f"Exp 31A1 Ideogram 4.6 Triple-Stack: 5s Native Graft + {style_label} + 2D Spatial Basins ({pname})",
            )
        return ims, dts

    vb_ims, vb_dts = run_style_suite("vb", mp_vb_base, mp_vb_graft, conds_vb, "Vintage Beauties R32")
    re_ims, re_dts = run_style_suite("re", mp_re_base, mp_re_graft, conds_base, "Realism V5 LoKr")

    # =========================================================================
    # PART A2: Locked-Seed `s5001` 8-Corners Triple-Stack (5 LoRAs Stacked: R4 + Vintage + 3x 397 KB 0-Hook!)
    # =========================================================================
    print("\n================ PART A2: LOCKED-SEED s5001 8-CORNERS TRIPLE-STACK (VINTAGE + 397 KB 0-HOOK vs EARLY BASIN) ================")
    c_lbls = [f"c{c} ({''.join('+' if ((c >> i) & 1) else '-' for i in range(3))})" for c in range(8)]
    c8_arms = [
        ("vb_triple_397kb_0hooks", "5s Graft + Vintage R32 + 397 KB x 3 (0 Basin Hooks!)"),
        ("vb_triple_early_basin", "5s Graft + Vintage R32 + Early B4/5/8 Spatial (s=1.2)"),
    ]
    c8_ims = {a[0]: {} for a in c8_arms}
    c8_dts = {a[0]: [] for a in c8_arms}

    for aid, albl in c8_arms:
        for pname, _ in BASE_PROMPTS:
            plist = []
            for c in range(8):
                signs = [1.0 if ((c >> i) & 1) else -1.0 for i in range(3)]
                if aid == "vb_triple_397kb_0hooks":
                    mp_c = mp_vb_base
                    for sd_k, sgn in zip(det_sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn * 1.25), 0.0)
                    mp_c = make_graft_5s(mp_c)
                else:
                    mp_c = nodes.BasinDialRack.execute(
                        model=mp_vb_graft, basin_file=early_basin_rel, strength=1.2, space="spatial", gate_steps=1,
                        permute_corner=c, permute_scale=1.0,
                    ).result[0]
                im, dt = sample_ig(mp_c, conds_vb[pname], 5001, sig_5_1k)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"a2_{aid}_{pname}_c{c}.jpg", quality=92)
                plist.append(im); c8_dts[aid].append(dt)
            c8_ims[aid][pname] = plist
        print(f"  [Triple 8c    {aid:24s}] 16 renders | {np.mean(c8_dts[aid]):5.2f} s/img")

    for pname, _ in BASE_PROMPTS:
        make_contact_sheet(
            [c8_ims[a[0]][pname] for a in c8_arms],
            [a[1] for a in c8_arms],
            c_lbls,
            out_root / f"exp31a2_vb_triple_8corners_{pname}.jpg",
            tile_size=280,
            title=f"Exp 31A2 Ideogram 4.6 Triple-Stack 8-Corners: Vintage R32 + 397 KB 0-Hook LoRAs vs Early Basin ({pname}, s5001)",
        )

    # =========================================================================
    # PART B: Resolution-Agnostic Multi-Aspect (`1344x768` 16:9) & `2K` (`1536x1536`, 2.36 MP)!
    # =========================================================================
    print("\n================ PART B: IG 4.6 MULTI-ASPECT 16:9 (1344x768) & 2K (1536x1536) SCALING ================")
    mp_clean_graft = make_graft_5s(base_mp)
    b_cols = [
        ("base", "5s Native Graft Base"),
        ("early_c0", "Early Spatial c0 (---, s=1.2)"),
        ("early_c7", "Early Spatial c7 (+++, s=1.2)"),
        ("lora_c0", "397 KB 0-Hook c0 (---, s=-1.5)"),
        ("lora_c7", "397 KB 0-Hook c7 (+++, s=+1.5)"),
    ]

    def build_b_mp(ctag: str):
        if ctag == "base":
            return mp_clean_graft
        if ctag == "early_c0":
            return nodes.BasinDialRack.execute(
                model=mp_clean_graft, basin_file=early_basin_rel, strength=1.2, space="spatial", gate_steps=1,
                permute_corner=0, permute_scale=1.0,
            ).result[0]
        if ctag == "early_c7":
            return nodes.BasinDialRack.execute(
                model=mp_clean_graft, basin_file=early_basin_rel, strength=1.2, space="spatial", gate_steps=1,
                permute_corner=7, permute_scale=1.0,
            ).result[0]
        sgn = -1.5 if ctag == "lora_c0" else +1.5
        mp_l = base_mp
        for sd_k in det_sds:
            mp_l, _ = comfy.sd.load_lora_for_models(mp_l, None, sd_k, sgn, 0.0)
        return make_graft_5s(mp_l)

    res_results = {}
    for rtag, W, H, sigs, tw, th in [
        ("16x9_1344x768", 1344, 768, sig_5_16x9, 336, 192),
        ("2k_1536x1536", 1536, 1536, sig_5_2k, 310, 310),
    ]:
        r_ims, r_crops, r_dts = {}, {}, {c[0]: [] for c in b_cols}
        for ctag, clbl in b_cols:
            mp_r = build_b_mp(ctag)
            for pname, _ in BASE_PROMPTS:
                im, dt = sample_ig(mp_r, conds_base[pname], 5001, sigs, W, H)
                crop = center_crop_1to1(im, 512)
                im.resize((512, int(round(512 * H / W))), Image.LANCZOS).save(tiles_dir / f"b_{rtag}_{ctag}_{pname}.jpg", quality=92)
                crop.save(tiles_dir / f"b_{rtag}_crop1to1_{ctag}_{pname}.jpg", quality=92)
                r_ims.setdefault(pname, []).append(im)
                r_crops.setdefault(pname, []).append(crop)
                r_dts[ctag].append(dt)
                print(f"  [IG4.6 {rtag:14s} {ctag:9s} {pname:10s}] {dt:5.2f}s | 1:1 crop lap={sharpness_metrics(crop)['lap_rms']:.2f}")

        save_aspect_grid(
            [r_ims["beach"], r_ims["clockmaker"]],
            ["Sunset Beach Woman", "65-Word Clockmaker"],
            [c[1] for c in b_cols],
            out_root / f"exp31b_ig46_{rtag}_full.jpg",
            f"Exp 31B Ideogram 4.6 Resolution-Agnostic Basins & 397 KB 0-Hook LoRAs at {W}x{H} ({W*H/1e6:.2f} MP, s5001)",
            tw=tw, th=th,
        )
        make_contact_sheet(
            [r_crops["beach"], r_crops["clockmaker"]],
            [f"Beach 1:1 512px ({rtag})", f"Clockmaker 1:1 512px ({rtag})"],
            [c[1] for c in b_cols],
            out_root / f"exp31b_ig46_{rtag}_1to1_crops.jpg",
            tile_size=310,
            title=f"Exp 31B True 1:1 512px Pixel Crops at {W}x{H} ({W*H/1e6:.2f} MP, s5001)",
        )
        res_results[rtag] = {"W": W, "H": H, "ims": r_ims, "crops": r_crops, "dts": r_dts}

    del base_mp, mp_vb_base, mp_vb_graft, mp_re_base, mp_re_graft, mp_clean_graft, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING (DINOv2 Diversity + Style Oracle Distance + Layout + Sharpness)
    # =========================================================================
    scorer = DinoScorer(device="cuda:0")

    def score_style_suite(tag_prefix: str, ims_map, dts_map):
        oracle_k = f"{tag_prefix}_12s_oracle"
        o_embs = {p: scorer.embed_cls_and_patches(ims_map[oracle_k][p])[0] for p, _ in BASE_PROMPTS}
        out = {}
        for aid in ims_map:
            per_p = {}
            for pname, _ in BASE_PROMPTS:
                ms = ims_map[aid][pname]
                emb, patches = scorer.embed_cls_and_patches(ms)
                lum, _ = structural_and_color_div(ms)
                lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ms]))
                vs_o = float((1.0 - (emb * o_embs[pname]).sum(dim=-1)).mean().item() * 100.0)
                per_p[pname] = {
                    "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                    "patch_div": round(pairwise_patch_layout_div(patches), 2),
                    "lum_div": round(lum, 2),
                    "lap_rms": round(lap, 2),
                    "vs_style_oracle": round(vs_o, 2),
                }
            rec = {
                "s_per_img": round(float(np.mean(dts_map[aid])), 2),
                "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
                "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
                "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
                "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in per_p])), 2),
                "vs_style_oracle": round(float(np.mean([per_p[p]["vs_style_oracle"] for p in per_p])), 2),
                "per_prompt": per_p,
            }
            out[aid] = rec
            print(
                f"  [A1 Score {aid:24s}] {rec['s_per_img']:5.2f}s | DINO={rec['dino_div']:5.2f} | "
                f"PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | vsOracle={rec['vs_style_oracle']:5.2f} | lap={rec['lap_rms']:5.2f}"
            )
        return out

    a1_vb_sc = score_style_suite("vb", vb_ims, vb_dts)
    a1_re_sc = score_style_suite("re", re_ims, re_dts)

    a2_sc = {}
    for aid, _ in c8_arms:
        per_p = {}
        for pname, _ in BASE_PROMPTS:
            ms = c8_ims[aid][pname]
            emb, patches = scorer.embed_cls_and_patches(ms)
            lum, _ = structural_and_color_div(ms)
            lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ms]))
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum, 2),
                "lap_rms": round(lap, 2),
            }
        rec = {
            "s_per_img": round(float(np.mean(c8_dts[aid])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in per_p])), 2),
            "per_prompt": per_p,
        }
        a2_sc[aid] = rec
        print(f"  [A2 8c    {aid:24s}] {rec['s_per_img']:5.2f}s | DINO={rec['dino_div']:5.2f} | PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | lap={rec['lap_rms']:5.2f}")

    b_sc = {}
    for rtag, info in res_results.items():
        pair_sc = {}
        for pname_pair, i0, i1 in [("early_basin_c0_vs_c7", 1, 2), ("detangle_397kb_c0_vs_c7", 3, 4)]:
            per_p = {}
            for pname, _ in BASE_PROMPTS:
                pair = [info["ims"][pname][i0], info["ims"][pname][i1]]
                emb, patches = scorer.embed_cls_and_patches(pair)
                lum, _ = structural_and_color_div(pair)
                per_p[pname] = {
                    "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                    "patch_div": round(pairwise_patch_layout_div(patches), 2),
                    "lum_div": round(lum, 2),
                }
            pair_sc[pname_pair] = {
                "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
                "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
                "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
                "per_prompt": per_p,
            }
        b_sc[rtag] = {
            "width": info["W"], "height": info["H"], "megapixels": round(info["W"] * info["H"] / 1e6, 2),
            "s_per_img_by_col": {k: round(float(np.mean(v)), 2) for k, v in info["dts"].items()},
            "crop512_lap_by_col": {
                ctag: round(float(np.mean([sharpness_metrics(info["crops"][p][ci])["lap_rms"] for p, _ in BASE_PROMPTS])), 2)
                for ci, (ctag, _) in enumerate(b_cols)
            },
            "pair_contrast": pair_sc,
        }
        print(
            f"  [Part B {rtag:14s}] early c0↔c7 DINO={pair_sc['early_basin_c0_vs_c7']['dino_div']:5.2f} PatD={pair_sc['early_basin_c0_vs_c7']['patch_div']:5.2f} | "
            f"397KB c0↔c7 DINO={pair_sc['detangle_397kb_c0_vs_c7']['dino_div']:5.2f} PatD={pair_sc['detangle_397kb_c0_vs_c7']['patch_div']:5.2f} | "
            f"1:1 laps={b_sc[rtag]['crop512_lap_by_col']}"
        )

    out_json = {
        "part_a1_vintage_triple": a1_vb_sc,
        "part_a1_realism_triple": a1_re_sc,
        "part_a2_vb_triple_8corners": a2_sc,
        "part_b_multi_aspect_2k": b_sc,
    }
    (out_root / "exp31_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp31_metrics.json'}")


if __name__ == "__main__":
    main()
