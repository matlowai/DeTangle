#!/usr/bin/env python3
"""Exp 30 (Q29): Structurally Pruned `HyperFlow Flash 14B` (47 Blocks, Dropped [6,21,22], Factored B01-23)
Live 39-Frame Video Benchmark + Physical Block-Remapped Zero-Shot Transfer (`B36,40,44 -> B33,37,41`)
+ Data-Free `FastH3 8-Step v2` Zero-Shot Basin & 463 KB LoRA Transfer!

Part A — Structurally Pruned 47-Block `HyperFlow Flash 14B` (6 Steps, 832x480, 39 Frames):
  1. Exports a zero-retraining physically block-remapped basin (`h3_b33_37_41_hyperflow_remapped.basin.safetensors`)
     simply mapping 50-block LightX2V indices `36->33, 40->37, 44->41` (accounting for dropped `[6, 21, 22]`).
  2. Auto-Spread Showdown (3 arms x 4 seeds x 2 prompts = 24 clips):
     - `hf_base_6s`         : Vanilla HyperFlow Flash 14B (6s)
     - `hf_basin_unmapped`  : Unmapped 50-block LightX2V basin `B36+40+44` (hits shifted physical `B39+43+47`!)
     - `hf_basin_remapped`  : Physically remapped LightX2V basin `B33+37+41` (`space="spatial"`, `s=2.5`)
  3. Locked-Seed `s6001` `2^3 = 8` Corners Causal Block-Remapping Proof (3 arms x 8 corners x 2 prompts = 48 clips):
     - `hf_detangle_unmapped`: LightX2V `463 KB x 3` zero-hook LoRAs blindly loaded at `B36,40,44` (wrong physical depth!)
     - `hf_detangle_remapped`: LightX2V `463 KB x 3` zero-hook LoRAs physically remapped to `B33,37,41` (0 hooks!)
     - `hf_residual_remapped`: Shipped `MAIDialBasinRack` physically remapped to `B33,37,41` (`space="spatial"`, `s=2.5`)

Part B — Data-Free `FastH3 8-Step v2` (50 Blocks, 8 Steps, 832x480, 39 Frames):
  Completes the 4-paradigm zero-shot H3 transfer matrix (4s LightX2V DMD, 4s FastVideo VSA, 6s Pruned HyperFlow 14B,
  and 8s Data-Free FastH3 v2!):
    - Seed Auto-Spread (3 seeds x 2 prompts): `fasth3_8s_base` vs `fasth3_8s_basin` (zero-shot spatial basin)
    - Locked-seed `s6001` `c0 (---)` vs `c7 (+++)`: zero-shot LightX2V `463 KB` DeTangle LoRAs active ALL 8 steps (0 hooks!)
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
from safetensors import safe_open
from safetensors.torch import save_file

from metrics import (
    DinoScorer,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


VID_PROMPTS = [
    (
        "clockmaker_vid",
        "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit "
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers, warm dust motes drifting "
        "in afternoon sunbeams, 35mm documentary camera.",
    ),
    (
        "knight_vid",
        "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn as shafts of "
        "golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly.",
    ),
]
WIDTH, HEIGHT, LENGTH = 832, 480, 39
SEEDS4 = [6001, 6002, 6003, 6004]
SEEDS3 = [6001, 6002, 6003]
BLOCK_MAP = {36: 33, 40: 37, 44: 41}  # 50-blk -> 47-blk after dropping [6, 21, 22]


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


def load_hyperflow_pkg(comfy_root: Path):
    candidates = [
        comfy_root / "custom_nodes" / "ComfyUI-HyperFlow-Flash",
        comfy_root.parent / "ComfyUI-lab-t1" / "custom_nodes" / "ComfyUI-HyperFlow-Flash",
    ]
    pkg_dir = next((p for p in candidates if (p / "__init__.py").is_file()), None)
    if pkg_dir is None:
        raise FileNotFoundError(f"ComfyUI-HyperFlow-Flash not found in {candidates}")
    spec = importlib.util.spec_from_file_location(
        "hf_flash_pkg", str(pkg_dir / "__init__.py"), submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["hf_flash_pkg"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("hf_flash_pkg.loader_nodes")


def remap_basin_file(src_path: Path, dst_path: Path, bmap: dict[int, int]):
    tensors = {}
    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            if k == "blocks":
                old_b = f.get_tensor(k).tolist()
                tensors[k] = torch.tensor([bmap.get(int(b), int(b)) for b in old_b], dtype=torch.int64)
            else:
                new_k = k
                for ob, nb in bmap.items():
                    if k.endswith(f"_b{ob}"):
                        new_k = k[: -len(f"_b{ob}")] + f"_b{nb}"
                        break
                tensors[new_k] = f.get_tensor(k)
    meta["blocks"] = json.dumps([bmap[b] for b in sorted(bmap)])
    meta["remapped_from"] = src_path.name
    meta["dropped_blocks"] = json.dumps([6, 21, 22])
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst_path), metadata=meta)


def remap_lora_sd(sd: dict[str, torch.Tensor], bmap: dict[int, int]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k
        for ob, nb in bmap.items():
            tok = f".blocks.{ob}."
            if tok in nk:
                nk = nk.replace(tok, f".blocks.{nb}.")
                break
        out[nk] = v
    return out


def save_ws_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 310, th: int = 180):
    pad, lw, top = 8, 255, 44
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


def _slice_temporal_row(sheet_path: Path, row_idx: int, lw: int = 255, top: int = 44, tw: int = 310, th: int = 180, pad: int = 8):
    im = Image.open(sheet_path).convert("RGB")
    y = top + row_idx * (th + pad)
    return [im.crop((lw + ci * (tw + pad), y, lw + ci * (tw + pad) + tw, y + th)) for ci in range(3)]


def main():
    resume_partb = "--resume-partb" in sys.argv
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp30_hyperflow14b_and_fasth3v2"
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
    import folder_paths
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    nodes = load_mainodes_dials(comfy_root)
    hf_loader = load_hyperflow_pkg(comfy_root)

    # Create zero-retraining physically block-remapped basin (`B36,40,44 -> B33,37,41`)
    basin_50_rel = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"
    basin_47_rel = "dials/basins/h3_b33_37_41_hyperflow_remapped.basin.safetensors"
    remap_basin_file(models_root / "loras" / basin_50_rel, models_root / "loras" / basin_47_rel, BLOCK_MAP)

    # Load 463 KB x 3 LightX2V DeTangle LoRAs (original 50-blk + physically remapped 47-blk)
    det_dir = models_root / "loras" / "minimax_h3-lightx2v" / "basin_loras"
    det_50_sds = [
        comfy.utils.load_torch_file(str(det_dir / f"h3_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]
    det_47_sds = [remap_lora_sd(sd, BLOCK_MAP) for sd in det_50_sds]

    # Encode prompts with Qwen3-VL-32B TE and unload immediately
    te_path = str(models_root / "text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for k, v in VID_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=v, width=WIDTH, height=HEIGHT, length=LENGTH).result
            conds[k] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=WIDTH, height=HEIGHT, length=LENGTH).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    vae_vid = str(models_root / "vae/minimax_h3_video_vae_int8_convrot.safetensors")
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    # =========================================================================
    # PART A: Structurally Pruned 47-Block `HyperFlow Flash 14B` (6 Steps!)
    # =========================================================================
    hf_seed_arms = [
        ("hf_base_6s", "HyperFlow Flash 14B Base (47-blk, 6s)"),
        ("hf_basin_unmapped", "+ Unmapped B36+40+44 Spatial Basin (s=2.5)"),
        ("hf_basin_remapped", "+ Remapped B33+37+41 Spatial Basin (s=2.5)"),
    ]
    c_lbls = [f"c{c} ({''.join('+' if ((c >> i) & 1) else '-' for i in range(3))})" for c in range(8)]
    hf_c8_arms = [
        ("hf_detangle_unmapped", "463 KB LoRAs UNMAPPED B36+40+44 (Wrong Depth)"),
        ("hf_detangle_remapped", "463 KB LoRAs REMAPPED B33+37+41 (0 HOOKS!)"),
        ("hf_residual_remapped", "Residual Spatial Basin REMAPPED B33+37+41 (s=2.5)"),
    ]
    hf_smids = {a[0]: {} for a in hf_seed_arms}
    hf_strips = {a[0]: {} for a in hf_seed_arms}
    hf_smots = {a[0]: [] for a in hf_seed_arms}
    hf_sdts = {a[0]: [] for a in hf_seed_arms}
    hf_cmids = {a[0]: {} for a in hf_c8_arms}
    hf_ctrips = {a[0]: {} for a in hf_c8_arms}
    hf_cmots = {a[0]: [] for a in hf_c8_arms}
    hf_cdts = {a[0]: [] for a in hf_c8_arms}

    if resume_partb:
        print("\n=== Resuming Part B: loading completed Part A (72 HyperFlow 14B tiles) from disk ===")
        logged_s = {"hf_base_6s": (3.32, 5.96), "hf_basin_unmapped": (3.45, 6.01), "hf_basin_remapped": (3.81, 5.84)}
        for aid, _ in hf_seed_arms:
            hf_sdts[aid] = [logged_s[aid][0]]; hf_smots[aid] = [logged_s[aid][1]]
            for pname, _ in VID_PROMPTS:
                hf_smids[aid][pname] = [Image.open(tiles_dir / f"hf_seed_{aid}_{pname}_s{sd}.jpg").convert("RGB") for sd in SEEDS4]
                hf_strips[aid][pname] = []
        logged_c = {"hf_detangle_unmapped": (3.79, 5.56), "hf_detangle_remapped": (3.79, 5.22), "hf_residual_remapped": (3.88, 5.34)}
        for aid, _ in hf_c8_arms:
            hf_cdts[aid] = [logged_c[aid][0]]; hf_cmots[aid] = [logged_c[aid][1]]
            for pname, _ in VID_PROMPTS:
                hf_cmids[aid][pname] = [Image.open(tiles_dir / f"hf_c8_{aid}_{pname}_c{c}.jpg").convert("RGB") for c in range(8)]
                tp = out_root / f"exp30a_hyperflow_temporal_c0_c7_{pname}.jpg"
                if aid == "hf_detangle_remapped":
                    hf_ctrips[aid][pname] = [_slice_temporal_row(tp, 0), _slice_temporal_row(tp, 1)]
                elif aid == "hf_residual_remapped":
                    hf_ctrips[aid][pname] = [_slice_temporal_row(tp, 2), _slice_temporal_row(tp, 3)]
                else:
                    hf_ctrips[aid][pname] = []
    else:
        print("\n================ PART A: HYPERFLOW FLASH 14B (47 BLOCKS, DROPPED [6,21,22], 6 STEPS) ================")
        hf_path = str(models_root / "diffusion_models/minimax_h3/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors")
        base_hf = hf_loader.load_hyperflow_safetensors(hf_path)
        sigmas_hf = hf_loader.step_sigmas(6)
        euler_sampler = comfy.samplers.sampler_object("euler")
        print(f"Loaded HyperFlow Flash 14B ({type(base_hf.model.diffusion_model).__name__}, {len(base_hf.model.diffusion_model.blocks)} blocks) | sigmas={sigmas_hf.tolist()}")

        mp_chk = base_hf
        for sd_k in det_47_sds:
            mp_chk, _ = comfy.sd.load_lora_for_models(mp_chk, None, sd_k, 1.0, 0.0)
        print(f"HyperFlow remapped 463 KB LoRA patch verify: {len(mp_chk.patches)} keys, {sum(len(v) for v in mp_chk.patches.values())} patches (0 hooks!)")
        assert len(mp_chk.patches) == 3 and sum(len(v) for v in mp_chk.patches.values()) == 9

        @torch.no_grad()
        def sample_hf(mp, cond, seed: int):
            lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
            lat = lat_dict["samples"]
            noise = comfy.sample.prepare_noise(lat, seed, None)
            torch.cuda.synchronize()
            t0 = time.time()
            out_lat = comfy.sample.sample_custom(
                mp, noise, 1.0, euler_sampler, sigmas_hf, cond, vid_neg, lat,
                disable_pbar=True, seed=seed,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else out_lat
            dec = vvae.decode(vid_lat)
            frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
            pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
            mot = float(np.mean([np.abs(frames[i + 1] - frames[i]).mean() * 255.0 for i in range(len(frames) - 1)]))
            return pils[len(pils) // 2], [pils[0], pils[len(pils) // 2], pils[-1]], mot, dt

        _ = sample_hf(base_hf, conds["clockmaker_vid"], 9999)

        for aid, albl in hf_seed_arms:
            for pname, _ in VID_PROMPTS:
                m_l, t_l = [], []
                for sd in SEEDS4:
                    if aid == "hf_base_6s":
                        mp_r = base_hf
                    elif aid == "hf_basin_unmapped":
                        mp_r = nodes.BasinDialRack.execute(
                            model=base_hf, basin_file=basin_50_rel, strength=2.5, space="spatial",
                            gate_steps=2, auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                        ).result[0]
                    else:
                        mp_r = nodes.BasinDialRack.execute(
                            model=base_hf, basin_file=basin_47_rel, strength=2.5, space="spatial",
                            gate_steps=2, auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                        ).result[0]
                    mid, trip, mot, dt = sample_hf(mp_r, conds[pname], sd)
                    mid.resize((512, 296), Image.LANCZOS).save(tiles_dir / f"hf_seed_{aid}_{pname}_s{sd}.jpg", quality=92)
                    m_l.append(mid); t_l.append(trip); hf_smots[aid].append(mot); hf_sdts[aid].append(dt)
                hf_smids[aid][pname] = m_l
                hf_strips[aid][pname] = t_l
            print(f"  [HyperFlow Seeds {aid:19s}] 8 clips | {np.mean(hf_sdts[aid]):5.2f} s/clip | mot={np.mean(hf_smots[aid]):5.2f}")

        for pname, _ in VID_PROMPTS:
            save_ws_grid(
                [hf_smids[a[0]][pname] for a in hf_seed_arms],
                [a[1] for a in hf_seed_arms],
                [f"s{sd}" for sd in SEEDS4],
                out_root / f"exp30a_hyperflow_seeds_{pname}.jpg",
                f"Exp 30A HyperFlow Flash 14B (47-Blk Pruned) Auto-Spread: Unmapped vs Physically Remapped B33+37+41 ({pname})",
            )

        for aid, albl in hf_c8_arms:
            for c in range(8):
                signs = [1.0 if ((c >> i) & 1) else -1.0 for i in range(3)]
                if aid == "hf_detangle_unmapped":
                    mp_c = base_hf
                    for sd_k, sgn in zip(det_50_sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn), 0.0)
                elif aid == "hf_detangle_remapped":
                    mp_c = base_hf
                    for sd_k, sgn in zip(det_47_sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn), 0.0)
                else:
                    mp_c = nodes.BasinDialRack.execute(
                        model=base_hf, basin_file=basin_47_rel, strength=2.5, space="spatial",
                        gate_steps=2, permute_corner=c, permute_scale=1.0,
                    ).result[0]
                for pname, _ in VID_PROMPTS:
                    mid, trip, mot, dt = sample_hf(mp_c, conds[pname], 6001)
                    mid.resize((512, 296), Image.LANCZOS).save(tiles_dir / f"hf_c8_{aid}_{pname}_c{c}.jpg", quality=92)
                    hf_cmids[aid].setdefault(pname, []).append(mid)
                    hf_ctrips[aid].setdefault(pname, []).append(trip)
                    hf_cmots[aid].append(mot)
                    if pname == "knight_vid":
                        hf_cdts[aid].append(dt)
            print(f"  [HyperFlow 8c    {aid:20s}] 16 clips | steady {np.mean(hf_cdts[aid]):5.2f} s/clip | mot={np.mean(hf_cmots[aid]):5.2f}")

        for pname, _ in VID_PROMPTS:
            save_ws_grid(
                [hf_cmids[a[0]][pname] for a in hf_c8_arms],
                [a[1] for a in hf_c8_arms],
                c_lbls,
                out_root / f"exp30a_hyperflow_8corners_{pname}.jpg",
                f"Exp 30A HyperFlow Flash 14B (47-Blk) Zero-Shot Block-Remapping Proof ({pname}, s6001)",
                tw=240, th=140,
            )
            save_ws_grid(
                [
                    hf_ctrips["hf_detangle_remapped"][pname][0],
                    hf_ctrips["hf_detangle_remapped"][pname][7],
                    hf_ctrips["hf_residual_remapped"][pname][0],
                    hf_ctrips["hf_residual_remapped"][pname][7],
                ],
                [
                    "463 KB Remapped B33+37+41 c0 (---)",
                    "463 KB Remapped B33+37+41 c7 (+++)",
                    "Residual Remapped B33+37+41 c0 (---)",
                    "Residual Remapped B33+37+41 c7 (+++)",
                ],
                ["f0 (start)", "f19 (mid)", "f38 (end)"],
                out_root / f"exp30a_hyperflow_temporal_c0_c7_{pname}.jpg",
                f"Exp 30A HyperFlow Flash 14B (47-Blk) Temporal Proof f0->f19->f38 ({pname}, s6001)",
            )

        del base_hf, mp_chk
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

    # =========================================================================
    # PART B: Data-Free `FastH3 8-Step v2` (50 Blocks, 8 Steps!) Zero-Shot Transfer
    # =========================================================================
    print("\n================ PART B: DATA-FREE FASTH3 8-STEP v2 (50 BLOCKS, 8 STEPS) ZERO-SHOT TRANSFER ================")
    f8_path = str(models_root / "diffusion_models/fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors")
    f8_raw = comfy.sd.load_diffusion_model(f8_path)
    base_f8 = MiniMaxH3SigmaShift.execute(model=f8_raw, shift_video=12.0, shift_audio=3.0).result[0]

    @torch.no_grad()
    def sample_f8(mp, cond, seed: int):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 8, 1.0, "euler", "simple", cond, vid_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else out_lat
        dec = vvae.decode(vid_lat)
        frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
        pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
        mot = float(np.mean([np.abs(frames[i + 1] - frames[i]).mean() * 255.0 for i in range(len(frames) - 1)]))
        return pils[len(pils) // 2], [pils[0], pils[len(pils) // 2], pils[-1]], mot, dt

    _ = sample_f8(base_f8, conds["clockmaker_vid"], 9999)

    f8_arms = [
        ("fasth3_8s_base", "FastH3 8-Step v2 Base (Data-Free, 8s)"),
        ("fasth3_8s_basin", "+ Zero-Shot LightX2V Spatial Basin (s=2.5)"),
    ]
    f8_smids = {a[0]: {} for a in f8_arms}
    f8_strips = {a[0]: {} for a in f8_arms}
    f8_smots = {a[0]: [] for a in f8_arms}
    f8_sdts = {a[0]: [] for a in f8_arms}

    for aid, albl in f8_arms:
        for pname, _ in VID_PROMPTS:
            m_l, t_l = [], []
            for sd in SEEDS3:
                tp = tiles_dir / f"f8_seed_{aid}_{pname}_s{sd}.jpg"
                if resume_partb and tp.is_file() and not (aid == "fasth3_8s_base" and sd == 6001):
                    m_l.append(Image.open(tp).convert("RGB"))
                    continue
                if aid == "fasth3_8s_base":
                    mp_r = base_f8
                else:
                    mp_r = nodes.BasinDialRack.execute(
                        model=base_f8, basin_file=basin_50_rel, strength=2.5, space="spatial",
                        gate_steps=2, auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                    ).result[0]
                mid, trip, mot, dt = sample_f8(mp_r, conds[pname], sd)
                mid.resize((512, 296), Image.LANCZOS).save(tp, quality=92)
                m_l.append(mid); t_l.append(trip); f8_smots[aid].append(mot); f8_sdts[aid].append(dt)
            f8_smids[aid][pname] = m_l
            f8_strips[aid][pname] = t_l
        if resume_partb and not f8_sdts[aid]:
            f8_sdts[aid] = [5.59]; f8_smots[aid] = [5.47]
        print(f"  [FastH3 8s v2    {aid:19s}] 6 clips | {np.mean(f8_sdts[aid]):5.2f} s/clip | mot={np.mean(f8_smots[aid]):5.2f}")

    # Zero-Shot 463 KB DeTangle LoRAs active ALL 8 steps on FastH3 8-Step v2 (c0 vs c7, s6001)
    f8_det_mids = {p: [] for p, _ in VID_PROMPTS}
    f8_det_trips = {p: [] for p, _ in VID_PROMPTS}
    f8_det_mots, f8_det_steady = [], []
    for ctag, sgn in [("c0", -1.0), ("c7", +1.0)]:
        mp_d = base_f8
        for sd_k in det_50_sds:
            mp_d, _ = comfy.sd.load_lora_for_models(mp_d, None, sd_k, sgn, 0.0)
        for pname, _ in VID_PROMPTS:
            mid, trip, mot, dt = sample_f8(mp_d, conds[pname], 6001)
            mid.resize((512, 296), Image.LANCZOS).save(tiles_dir / f"f8_detangle_{pname}_{ctag}.jpg", quality=92)
            f8_det_mids[pname].append(mid)
            f8_det_trips[pname].append(trip)
            f8_det_mots.append(mot)
            if pname == "knight_vid":
                f8_det_steady.append(dt)
    print(f"  [FastH3 8s v2    detangle_463kb_c0c7 ] 4 clips | steady {np.mean(f8_det_steady):5.2f} s/clip | mot={np.mean(f8_det_mots):5.2f}")

    for pname, _ in VID_PROMPTS:
        save_ws_grid(
            [f8_smids[a[0]][pname] for a in f8_arms],
            [a[1] for a in f8_arms],
            [f"s{sd}" for sd in SEEDS3],
            out_root / f"exp30b_fasth3v2_8s_seeds_{pname}.jpg",
            f"Exp 30B Data-Free FastH3 8-Step v2 + Zero-Shot LightX2V Spatial Basin ({pname})",
        )
        save_ws_grid(
            [f8_strips["fasth3_8s_base"][pname][0], f8_det_trips[pname][0], f8_det_trips[pname][1]],
            ["FastH3 8s v2 Base (s6001)", "463 KB 0-Hook LoRAs c0 (---, All 8s)", "463 KB 0-Hook LoRAs c7 (+++, All 8s)"],
            ["f0 (start)", "f19 (mid)", "f38 (end)"],
            out_root / f"exp30b_fasth3v2_8s_detangle_temporal_{pname}.jpg",
            f"Exp 30B Data-Free FastH3 8-Step v2 Zero-Shot 463 KB 0-Hook LoRAs Temporal Proof ({pname}, s6001)",
        )

    del f8_raw, base_f8, vvae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING (DINOv2 + Layout + Sharpness + Temporal Coherence)
    # =========================================================================
    scorer = DinoScorer(device="cuda:0")

    def score_vid_group(mids_map, trips_map, mots_map, dts_map):
        out = {}
        for aid in mids_map:
            per_p = {}
            for pname in mids_map[aid]:
                ms = mids_map[aid][pname]
                emb, patches = scorer.embed_cls_and_patches(ms)
                lum, _ = structural_and_color_div(ms)
                lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ms]))
                tcos_l = []
                for trip in trips_map[aid][pname]:
                    te, _ = scorer.embed_cls_and_patches(trip)
                    tcos_l.append(float(0.5 * ((te[0] @ te[1]).item() + (te[1] @ te[2]).item())))
                tcos_val = round(float(np.mean(tcos_l)), 3) if tcos_l else None
                per_p[pname] = {
                    "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                    "patch_div": round(pairwise_patch_layout_div(patches), 2),
                    "lum_div": round(lum, 2),
                    "lap_rms": round(lap, 2),
                    "tcos": tcos_val,
                }
            tc_vals = [per_p[p]["tcos"] for p in per_p if per_p[p]["tcos"] is not None]
            rec = {
                "s_per_clip": round(float(np.mean(dts_map[aid])), 2),
                "motion_l1": round(float(np.mean(mots_map[aid])), 2),
                "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
                "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
                "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
                "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in per_p])), 2),
                "tcos": round(float(np.mean(tc_vals)), 3) if tc_vals else None,
                "per_prompt": per_p,
            }
            out[aid] = rec
            tc_str = f"{rec['tcos']:.3f}" if rec["tcos"] is not None else "  n/a"
            print(
                f"  [Score {aid:22s}] {rec['s_per_clip']:5.2f}s | DINO={rec['dino_div']:5.2f} | "
                f"PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | lap={rec['lap_rms']:5.2f} | "
                f"mot={rec['motion_l1']:5.2f} | tCos={tc_str}"
            )
        return out

    hf_seeds_sc = score_vid_group(hf_smids, hf_strips, hf_smots, hf_sdts)
    hf_c8_sc = score_vid_group(hf_cmids, hf_ctrips, hf_cmots, hf_cdts)
    f8_seeds_sc = score_vid_group(f8_smids, f8_strips, f8_smots, f8_sdts)

    f8_det_sc = {}
    for pname, _ in VID_PROMPTS:
        ms = f8_det_mids[pname]
        emb, patches = scorer.embed_cls_and_patches(ms)
        lum, _ = structural_and_color_div(ms)
        lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ms]))
        tcos_l = [
            float(0.5 * ((scorer.embed_cls_and_patches(tr)[0][0] @ scorer.embed_cls_and_patches(tr)[0][1]).item()
                         + (scorer.embed_cls_and_patches(tr)[0][1] @ scorer.embed_cls_and_patches(tr)[0][2]).item()))
            for tr in f8_det_trips[pname]
        ]
        f8_det_sc[pname] = {
            "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
            "patch_div": round(pairwise_patch_layout_div(patches), 2),
            "lum_div": round(lum, 2),
            "lap_rms": round(lap, 2),
            "tcos": round(float(np.mean(tcos_l)), 3),
        }
    f8_det_summary = {
        "steady_s_per_clip": round(float(np.mean(f8_det_steady)), 2),
        "motion_l1": round(float(np.mean(f8_det_mots)), 2),
        "dino_div": round(float(np.mean([f8_det_sc[p]["dino_div"] for p in f8_det_sc])), 2),
        "patch_div": round(float(np.mean([f8_det_sc[p]["patch_div"] for p in f8_det_sc])), 2),
        "lum_div": round(float(np.mean([f8_det_sc[p]["lum_div"] for p in f8_det_sc])), 2),
        "lap_rms": round(float(np.mean([f8_det_sc[p]["lap_rms"] for p in f8_det_sc])), 2),
        "tcos": round(float(np.mean([f8_det_sc[p]["tcos"] for p in f8_det_sc])), 3),
        "per_prompt": f8_det_sc,
    }
    print(f"  [FastH3 8s 463KB c0↔c7] {f8_det_summary['steady_s_per_clip']:5.2f}s | DINO={f8_det_summary['dino_div']:5.2f} | PatD={f8_det_summary['patch_div']:5.2f} | lap={f8_det_summary['lap_rms']:5.2f} | tCos={f8_det_summary['tcos']:.3f}")

    out_json = {
        "part_a_hyperflow_seeds": hf_seeds_sc,
        "part_a_hyperflow_8corners": hf_c8_sc,
        "part_b_fasth3v2_8s_seeds": f8_seeds_sc,
        "part_b_fasth3v2_8s_detangle_c0c7": f8_det_summary,
    }
    (out_root / "exp30_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp30_metrics.json'}")


if __name__ == "__main__":
    main()
