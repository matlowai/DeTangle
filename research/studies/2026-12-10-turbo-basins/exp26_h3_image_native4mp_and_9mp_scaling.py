#!/usr/bin/env python3
"""Exp 26 (Q25): MiniMax-H3-Image Native 4MP Basin Compilation vs Zero-Shot Video Basin
+ Ultra-High-Res Resolution-Agnostic Scaling (4 MP 2048px -> 16:9 2560x1440 -> 9.4 MP 3072px!).

Part A — Compile Native 4MP H3-Image Basin (`h3img_4mp_native_b36_40_44.basin.safetensors`):
  Captures native 2048x2048 Step-1 activations across 4 diverse prompts x 4 seeds at blocks [36, 40, 44],
  extracts top-6 4x4 spatial + channel eigenvectors, computes subspace overlap (principal cosines) against
  our Zero-Shot Video Basin (`h3_b36_40_44_cross_turbo_pca`), and exports canonical `dials_basin_v1` file.

Part B — Head-to-Head Native 4MP (`2048x2048`) Benchmark (`beach` & `clockmaker`):
  Compares `4MP Base` vs `+ Zero-Shot Video Basin (s=2.5)` vs `+ Native 4MP Image Basin (s=2.5)` on both
  4-seed Auto-Spread (`s5001-s5004`) and locked-seed `s5001` `2^3 = 8` corner permutation!

Part C — Ultra-High-Res Resolution-Agnostic Proof (`2560x1440` 16:9 & `3072x3072` 9.4 MP!):
  Runs shipped `MAIDialBasinRack` bilinear 4x4 spatial + channel steering at `2560x1440` (16:9) and
  `3072x3072` (9.4 MP!) on locked seed `s5001` (`base`, `c0`, `c3`, `c7`), saving full-frame sheets,
  true `1:1` 512px center crops, and individual tiles under `$DETANGLE_TURBO_OUT/exp26_h3img_4mp_9mp/`.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image, ImageDraw
from safetensors import safe_open
from safetensors.torch import save_file

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


CALIB_PROMPTS = [
    "A candid 35mm photograph of a pretty young woman walking barefoot along a wide Pacific beach at golden sunset, wooden fishing pier, dramatic sea stacks, rolling turquoise surf, natural film grain.",
    "An elderly female clockmaker with silver spectacles at a mahogany workbench covered in tiny gold gears, warm brass banker's lamp, hanging antique cuckoo clocks, sleeping tabby cat, 35mm film.",
    "A sunlit Parisian corner cafe window at golden hour with an ornate dark green chalkboard sign reading 'OPEN 24H', warm croissants on brass trays inside, wet cobblestone reflections outside.",
    "A master glassblower shaping glowing molten orange glass on a blowpipe inside a dim brick workshop, bright sparks illuminating his face, documentary medium-format photography.",
]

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

TARGET_BLOCKS = [36, 40, 44]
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


def make_h3_block_capture(mp, sink: dict, blocks: list[int]):
    from comfy.patcher_extension import WrappersMP

    class _CapPatch:
        def __init__(self, b, hp, wp, lt, prev=None):
            self.b, self.hp, self.wp, self.lt, self.prev = b, hp, wp, lt, prev

        def __call__(self, args_d, extra):
            out = self.prev(args_d, extra) if self.prev is not None else extra["original_block"](args_d)
            if self.b not in sink:
                h = out["img"]
                layout = args_d.get("layout")
                seg = None
                if layout is not None:
                    seg = next((s for s in layout.segments if s[2] == "video"), None)
                    if seg is None:
                        seg = next((s for s in layout.segments if s[2] == "image"), None)
                if seg is not None:
                    va, vb, _ = seg
                    vid = h[va:vb].float()
                    D = vid.shape[-1]
                    if vid.shape[0] == self.lt * self.hp * self.wp:
                        tmean = vid.view(self.lt, self.hp, self.wp, D).mean(dim=0)
                        sp4 = F.adaptive_avg_pool2d(tmean.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]
                        sp4 = sp4.flatten(1).transpose(0, 1).contiguous().cpu()  # [16, D]
                        ch = tmean.mean(dim=(0, 1)).contiguous().cpu()  # [D]
                        sink[self.b] = (sp4, ch)
            return out

    class _CapFwd:
        def to(self, d):
            return self

        def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
            vid_x = x[0] if isinstance(x, (list, tuple)) else x
            lt = int(vid_x.shape[2])
            hp = (int(vid_x.shape[3]) + 1) // 2
            wp = (int(vid_x.shape[4]) + 1) // 2
            opts = transformer_options.copy()
            rep = opts["patches_replace"] = dict(opts.get("patches_replace", {}))
            dit = rep["dit"] = dict(rep.get("dit", {}))
            for b in blocks:
                dit[("double_block", b)] = _CapPatch(b, hp, wp, lt, dit.get(("double_block", b)))
            return executor(x, timestep, context, opts, **kwargs)

    m = mp.clone()
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "exp26_4mp_cap", _CapFwd())
    return m


def center_crop_1to1(im: Image.Image, size: int = 512) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    half = size // 2
    return im.crop((max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)))


def save_aspect_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 360, th: int = 202):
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
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp26_h3img_4mp_9mp"
    out_root.mkdir(parents=True, exist_ok=True)
    tiles_dir = out_root / "tiles"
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

    # 1. Encode prompts with 32B Qwen3-VL TE and unload immediately
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        calib_conds = [clip.encode_from_tokens_scheduled(clip.tokenize(p)) for p in CALIB_PROMPTS]
        eval_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in EVAL_PROMPTS}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Load MiniMax-H3-Image + Image VAE
    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

    @torch.inference_mode()
    def sample_h3_res(mp, cond, seed: int, w: int, h: int, steps: int = 6):
        lat = torch.zeros((1, 24, 1, h // 16, w // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, img_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = ivae.decode(out_lat)
        arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # =========================================================================
    # PART A: Compile Native 4MP H3-Image Basin (`h3img_4mp_native_b36_40_44`)
    # =========================================================================
    print("\n================ PART A: COMPILE NATIVE 4MP H3-IMAGE BASIN (B36+40+44) ================")
    t_cap = time.time()
    cap_sp = {b: [] for b in TARGET_BLOCKS}
    cap_ch = {b: [] for b in TARGET_BLOCKS}
    with torch.inference_mode():
        for pi, cond in enumerate(calib_conds):
            p_sp = {b: [] for b in TARGET_BLOCKS}
            p_ch = {b: [] for b in TARGET_BLOCKS}
            for sd in (7101, 7102, 7103, 7104):
                sink = {}
                mp_c = make_h3_block_capture(base_img, sink, TARGET_BLOCKS)
                lat = torch.zeros((1, 24, 1, 2048 // 16, 2048 // 16), dtype=torch.float32)
                noise = comfy.sample.prepare_noise(lat, sd, None)
                # 1-step forward at sigma=1.0 via 1-step sample
                _ = comfy.sample.sample(
                    mp_c, noise, 1, 1.0, "euler", "simple", cond, img_neg, lat,
                    denoise=1.0, force_full_denoise=False, disable_pbar=True, seed=sd,
                )
                for b in TARGET_BLOCKS:
                    p_sp[b].append(sink[b][0])
                    p_ch[b].append(sink[b][1])
            # Center within each prompt so cross-seed variance isolates layout/style diversity (not prompt semantics!)
            for b in TARGET_BLOCKS:
                xs = torch.stack(p_sp[b], dim=0)  # [4, 16, D]
                xc = torch.stack(p_ch[b], dim=0)  # [4, D]
                cap_sp[b].append(xs - xs.mean(dim=0, keepdim=True))
                cap_ch[b].append(xc - xc.mean(dim=0, keepdim=True))

    basin_tensors = {"blocks": torch.tensor(TARGET_BLOCKS, dtype=torch.int64)}
    vid_basin_path = models_root / "loras" / "dials" / "basins" / "h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    subspace_overlap = {}
    with safe_open(str(vid_basin_path), framework="pt", device="cpu") as fvid:
        for b in TARGET_BLOCKS:
            X_sp = torch.cat(cap_sp[b], dim=0).reshape(-1, 16 * 5376).float()  # [16, 16*5376]
            X_ch = torch.cat(cap_ch[b], dim=0).float()                         # [16, 5376]
            _, S_sp, Vh_sp = torch.linalg.svd(X_sp, full_matrices=False)
            _, S_ch, Vh_ch = torch.linalg.svd(X_ch, full_matrices=False)
            K = 6
            bsp = Vh_sp[:K].reshape(K, 16, 5376).contiguous()
            ssp = (S_sp[:K] / math.sqrt(max(X_sp.shape[0] - 1, 1))).contiguous()
            bch = Vh_ch[:K].contiguous()
            sch = (S_ch[:K] / math.sqrt(max(X_ch.shape[0] - 1, 1))).contiguous()
            basin_tensors[f"basis_sp4_b{b}"] = bsp
            basin_tensors[f"stds_sp4_b{b}"] = ssp
            basin_tensors[f"basis_ch_b{b}"] = bch
            basin_tensors[f"stds_ch_b{b}"] = sch

            # Compute principal-angle cosines between Native-4MP Image Basin & Zero-Shot Video Basin!
            v_ch = fvid.get_tensor(f"basis_ch_b{b}").float()[:K]
            v_sp = fvid.get_tensor(f"basis_sp4_b{b}").float()[:K].reshape(K, -1)
            v_sp = v_sp / (v_sp.norm(dim=1, keepdim=True) + 1e-12)
            n_sp = bsp.reshape(K, -1)
            n_sp = n_sp / (n_sp.norm(dim=1, keepdim=True) + 1e-12)
            s_ch_ang = torch.linalg.svdvals(bch @ v_ch.T)
            s_sp_ang = torch.linalg.svdvals(n_sp @ v_sp.T)
            subspace_overlap[f"B{b}"] = {
                "ch_top1_cos": round(float(s_ch_ang[0].item()), 3),
                "ch_mean_cos": round(float(s_ch_ang.mean().item()), 3),
                "sp_top1_cos": round(float(s_sp_ang[0].item()), 3),
                "sp_mean_cos": round(float(s_sp_ang.mean().item()), 3),
            }
            print(f"  [Subspace Overlap B{b}] Native-4MP vs Video Basin: ch_top1={s_ch_ang[0]:.3f} (mean {s_ch_ang.mean():.3f}) | sp_top1={s_sp_ang[0]:.3f} (mean {s_sp_ang.mean():.3f})")

    native_basin_rel = "dials/basins/h3img_4mp_native_b36_40_44.basin.safetensors"
    native_basin_path = models_root / "loras" / native_basin_rel
    save_file(
        basin_tensors,
        str(native_basin_path),
        metadata={
            "format": "dials_basin_v1",
            "model_family": "MiniMax H3",
            "blocks": json.dumps(TARGET_BLOCKS),
            "collapsed_block": "44",
            "method": "native_4mp_pdd_within_prompt_pca",
            "axis_labels": json.dumps([f"H3-4MP PC{i+1}" for i in range(6)]),
        },
    )
    print(f"Compiled {native_basin_path.name} ({native_basin_path.stat().st_size/1e6:.2f} MB) in {time.time()-t_cap:.1f}s!")

    # =========================================================================
    # PART B: Head-to-Head Native 4MP (2048x2048) — Zero-Shot Video vs Native-4MP Basin!
    # =========================================================================
    print("\n================ PART B: HEAD-TO-HEAD NATIVE 4MP (VIDEO vs NATIVE-4MP BASIN) ================")
    vid_basin_rel = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    # Warmup
    _ = sample_h3_res(base_img, eval_conds["beach"], 9999, 2048, 2048)

    # 1. Seed Auto-Spread comparison (3 arms x 4 seeds x 2 prompts = 24 native 4MP renders)
    b_arms = [
        ("h3img_4mp_base", "Native 4MP Base (6s)"),
        ("h3img_4mp_video_basin", "4MP + Zero-Shot Video Basin (s=2.5)"),
        ("h3img_4mp_native_basin", "4MP + Native-4MP Image Basin (s=2.5)"),
    ]
    seed_ims = {a[0]: {} for a in b_arms}
    seed_dts = {a[0]: [] for a in b_arms}
    for aid, albl in b_arms:
        for pname, _ in EVAL_PROMPTS:
            plist = []
            for sd in SEEDS:
                if aid == "h3img_4mp_base":
                    mp_r = base_img
                elif aid == "h3img_4mp_video_basin":
                    mp_r = nodes.BasinDialRack.execute(
                        model=base_img, basin_file=vid_basin_rel, strength=2.5, space="both", gate_steps=2,
                        auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                    ).result[0]
                else:
                    mp_r = nodes.BasinDialRack.execute(
                        model=base_img, basin_file=native_basin_rel, strength=2.5, space="both", gate_steps=2,
                        auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                    ).result[0]
                im, dt = sample_h3_res(mp_r, eval_conds[pname], sd, 2048, 2048)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"4mp_seed_{aid}_{pname}_s{sd}.jpg", quality=92)
                plist.append(im); seed_dts[aid].append(dt)
            seed_ims[aid][pname] = plist
        print(f"  [4MP Seeds {aid:24s}] 8 imgs | {np.mean(seed_dts[aid]):.2f} s/img")

    for pname, _ in EVAL_PROMPTS:
        make_contact_sheet(
            [seed_ims[a[0]][pname] for a in b_arms],
            [a[1] for a in b_arms],
            [f"s{sd}" for sd in SEEDS],
            out_root / f"exp26b_4mp_video_vs_native_seeds_{pname}.jpg",
            tile_size=340,
            title=f"Exp 26B Native 4MP (2048px) Auto-Spread: Zero-Shot Video Basin vs Native-4MP Image Basin ({pname})",
        )

    # 2. Locked-Seed 2^3=8 Corners Head-to-Head (s5001): Video Basin vs Native-4MP Basin!
    c_lbls = [f"c{c} ({''.join('+' if ((c >> i) & 1) else '-' for i in range(3))})" for c in range(8)]
    c8_ims = {"video_basin_8c": {}, "native_basin_8c": {}}
    for pname, _ in EVAL_PROMPTS:
        for aid, rel in (("video_basin_8c", vid_basin_rel), ("native_basin_8c", native_basin_rel)):
            plist = []
            for c in range(8):
                mp_c = nodes.BasinDialRack.execute(
                    model=base_img, basin_file=rel, strength=2.5, space="both", gate_steps=2,
                    permute_corner=c, permute_scale=1.0,
                ).result[0]
                im, _ = sample_h3_res(mp_c, eval_conds[pname], 5001, 2048, 2048)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"4mp_c8_{aid}_{pname}_c{c}.jpg", quality=92)
                plist.append(im)
            c8_ims[aid][pname] = plist
        print(f"  [4MP 8-Corners {pname}] Video vs Native-4MP done")
        make_contact_sheet(
            [c8_ims["video_basin_8c"][pname], c8_ims["native_basin_8c"][pname]],
            ["Zero-Shot Video Basin (s=2.5)", "Native-4MP Image Basin (s=2.5)"],
            c_lbls,
            out_root / f"exp26b_4mp_8corners_video_vs_native_{pname}.jpg",
            tile_size=280,
            title=f"Exp 26B Native 4MP Locked-Seed 8-Corners: Video Basin vs Native-4MP Image Basin ({pname}, s5001)",
        )

    # =========================================================================
    # PART C: Ultra-High-Res Resolution-Agnostic Scaling (16:9 2560x1440 & 9.4 MP 3072x3072!)
    # =========================================================================
    print("\n================ PART C: ULTRA-HIGH-RES SCALING (2560x1440 16:9 & 3072x3072 9.4 MP!) ================")
    res_specs = [
        ("16x9_2560x1440", 2560, 1440, 360, 202),
        ("9mp_3072x3072", 3072, 3072, 340, 340),
    ]
    res_metrics = {}
    corner_choices = [("base", -1, "Base (No Basin)"), ("c0", 0, "Native Basin c0 (---)"), ("c3", 3, "Native Basin c3 (++-)"), ("c7", 7, "Native Basin c7 (+++)")]

    for rtag, W, H, tw, th in res_specs:
        r_dts = []
        r_ims = {}
        r_crops = {}
        for pname, _ in EVAL_PROMPTS:
            ims_p, crops_p = [], []
            for ctag, cidx, clbl in corner_choices:
                if cidx < 0:
                    mp_r = base_img
                else:
                    mp_r = nodes.BasinDialRack.execute(
                        model=base_img, basin_file=native_basin_rel, strength=2.5, space="both", gate_steps=2,
                        permute_corner=cidx, permute_scale=1.0,
                    ).result[0]
                im, dt = sample_h3_res(mp_r, eval_conds[pname], 5001, W, H)
                r_dts.append(dt)
                crop = center_crop_1to1(im, 512)
                im.resize((512, int(round(512 * H / W))), Image.LANCZOS).save(tiles_dir / f"{rtag}_{ctag}_{pname}.jpg", quality=92)
                crop.save(tiles_dir / f"{rtag}_crop1to1_{ctag}_{pname}.jpg", quality=92)
                ims_p.append(im)
                crops_p.append(crop)
            r_ims[pname] = ims_p
            r_crops[pname] = crops_p
            print(f"  [{rtag:15s} {pname:10s}] 4 renders done | mean {np.mean(r_dts[-4:]):.2f} s/img ({W*H/1e6:.2f} MP)")

        save_aspect_grid(
            [r_ims["beach"], r_ims["clockmaker"]],
            ["Sunset Beach Woman", "65-Word Clockmaker"],
            [x[2] for x in corner_choices],
            out_root / f"exp26c_{rtag}_full.jpg",
            f"Exp 26C Resolution-Agnostic Native 4MP Basin at {W}x{H} ({W*H/1e6:.2f} MP, s5001)",
            tw=tw, th=th,
        )
        make_contact_sheet(
            [r_crops["beach"], r_crops["clockmaker"]],
            ["Beach 1:1 512px Crop", "Clockmaker 1:1 512px Crop"],
            [x[2] for x in corner_choices],
            out_root / f"exp26c_{rtag}_1to1_crops.jpg",
            tile_size=340,
            title=f"Exp 26C True 1:1 512px Pixel Center-Crops at {W}x{H} ({W*H/1e6:.2f} MP, s5001)",
        )
        res_metrics[rtag] = {
            "width": W, "height": H, "megapixels": round(W * H / 1e6, 2),
            "mean_s_per_img": round(float(np.mean(r_dts)), 2),
            "ims": r_ims,
        }

    del base_img, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score Part B & Part C with DINOv2 + Sharpness
    scorer = DinoScorer(device="cuda:0")

    def score_dict(d_ims, dts_map=None):
        out = {}
        for aid, pmap in d_ims.items():
            per_p = {}
            for pname, ims in pmap.items():
                ims_1k = [im.resize((1024, int(round(1024 * im.height / im.width))), Image.LANCZOS) for im in ims]
                emb, patches = scorer.embed_cls_and_patches(ims_1k)
                lum, _ = structural_and_color_div(ims_1k)
                lap_1k = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims_1k]))
                per_p[pname] = {
                    "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                    "patch_div": round(pairwise_patch_layout_div(patches), 2),
                    "lum_div": round(lum, 2),
                    "lap_1k": round(lap_1k, 2),
                }
            rec = {
                "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
                "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
                "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
                "lap_1k": round(float(np.mean([per_p[p]["lap_1k"] for p in per_p])), 2),
                "per_prompt": per_p,
            }
            if dts_map is not None:
                rec["s_per_img"] = round(float(np.mean(dts_map[aid])), 2)
            out[aid] = rec
            print(f"  [Score {aid:24s}] DINO={rec['dino_div']:5.2f} | PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | lap1k={rec['lap_1k']:5.2f}")
        return out

    part_b_seeds = score_dict(seed_ims, seed_dts)
    part_b_8c = score_dict(c8_ims)
    part_c_summary = {}
    for rtag, info in res_metrics.items():
        per_p = {}
        for pname, ims in info["ims"].items():
            # Score across the 3 steered corners (c0, c3, c7)
            steered = [im.resize((1024, int(round(1024 * im.height / im.width))), Image.LANCZOS) for im in ims[1:]]
            emb, patches = scorer.embed_cls_and_patches(steered)
            lum, _ = structural_and_color_div(steered)
            lap_full = float(np.mean([sharpness_metrics(center_crop_1to1(im, 512))["lap_rms"] for im in ims]))
            per_p[pname] = {
                "steered_dino": round(pairwise_dino_diversity(emb)[0], 2),
                "steered_pat": round(pairwise_patch_layout_div(patches), 2),
                "steered_lum": round(lum, 2),
                "crop512_lap": round(lap_full, 2),
            }
        part_c_summary[rtag] = {
            "width": info["width"], "height": info["height"], "megapixels": info["megapixels"],
            "s_per_img": info["mean_s_per_img"],
            "steered_dino": round(float(np.mean([per_p[p]["steered_dino"] for p in per_p])), 2),
            "steered_pat": round(float(np.mean([per_p[p]["steered_pat"] for p in per_p])), 2),
            "crop512_lap": round(float(np.mean([per_p[p]["crop512_lap"] for p in per_p])), 2),
            "per_prompt": per_p,
        }
        print(f"  [Part C {rtag:15s}] {info['mean_s_per_img']:5.2f}s/img | steered DINO={part_c_summary[rtag]['steered_dino']:5.2f} | PatD={part_c_summary[rtag]['steered_pat']:5.2f} | 1:1 crop lap={part_c_summary[rtag]['crop512_lap']:5.2f}")

    out_json = {
        "part_a_subspace_overlap": subspace_overlap,
        "part_a_native_basin_mb": round(native_basin_path.stat().st_size / 1e6, 2),
        "part_b_4mp_seeds": part_b_seeds,
        "part_b_4mp_8corners": part_b_8c,
        "part_c_ultrahighres": part_c_summary,
    }
    (out_root / "exp26_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp26_metrics.json'}")


if __name__ == "__main__":
    main()
