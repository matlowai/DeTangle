#!/usr/bin/env python3
"""Q18 / Exp 19: Native 4MP (2048x2048) MiniMax-H3-Image Benchmark + Full 50-Block (B00..B49)
Empirical Participation-Ratio Atlas for BOTH MiniMax-H3 Video (39f) & Native 4MP H3-Image.

Why this matters:
  1. MiniMax-H3-Image is trained for high megapixels (4 MP = 2048x2048 up to 16 MP = 4096x4096),
     NOT 1024x1024 (1 MP). Part A re-benchmarks MiniMax-H3-Image at native 2048x2048 (64x64 latent
     tokens, 4x denser!) with full-res 1:1 crop verification + zero-shot video->image basin steering.
  2. In Exp 15 we discovered Krea 2's bimodal diversity bottleneck (Early-Mid spatial PR cliff vs
     Late AdaLN lighting/style bottleneck), unlocking 2D orthogonal camera x lighting control.
     Part B scans ALL 50 blocks (B00..B49) of BOTH MiniMax-H3 Video (Base vs LightX2V 4s vs Pika 6s
     vs MiniMax Acc8 8s) and Native 4MP H3-Image to map H3's full depth landscape and compile an
     Early-Mid Spatial H3 Basin (`h3_early_spatial_counterfactual.basin.safetensors`) ready for
     2D depth-factorized video & 4MP image control in Exp 20!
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
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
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
IMG_SEEDS = [5001, 5002, 5003, 5004]
ATLAS_SEEDS = [7201, 7202, 7203, 7204, 7205, 7206, 7207, 7208]
ALL_50 = list(range(50))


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
    return importlib.import_module("mai_dials.nodes"), importlib.import_module("mai_dials.basins")


def pr_of_samples(X: torch.Tensor) -> float:
    """Participation ratio PR(Cov) from centered sample matrix X [N, F]."""
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    # Gram matrix [N, N] has identical non-zero eigenvalues to Cov [F, F]
    G = (Xc @ Xc.T) / max(Xc.shape[0] - 1, 1)
    ev = torch.linalg.eigvalsh(G).clamp_min(0.0)
    s1 = float(ev.sum().item())
    s2 = float((ev ** 2).sum().item())
    return float((s1 ** 2) / (s2 + 1e-12))


def counterfactual_block_stats(base_x: torch.Tensor, turbo_x: torch.Tensor, k_max: int = 6):
    """Compute cross-seed PR ratio, top-k suppression gamma_k, and mu-orthogonalized suppressed basis."""
    B = base_x.float()
    T = turbo_x.float()
    pr_b = pr_of_samples(B)
    pr_t = pr_of_samples(T)
    ratio = pr_t / (pr_b + 1e-12)

    d = T - B
    mu = d.mean(dim=0)
    B_c = B - B.mean(dim=0, keepdim=True)
    d_c = d - mu.unsqueeze(0)

    # Top base principal axes via SVD on centered B_c [N, F]
    U, S, Vh = torch.linalg.svd(B_c, full_matrices=False)
    k = min(k_max, Vh.shape[0])
    gammas = []
    for i in range(k):
        v = Vh[i]
        pb = B_c @ v
        pd = d_c @ v
        var_b = float((pb ** 2).mean().item()) + 1e-12
        cov_bd = float((pb * pd).mean().item())
        gammas.append(round(-cov_bd / var_b, 4))

    # Orthogonalize top-k suppressed axes against mean shift mu (Gram-Schmidt)
    u_mu = mu / (mu.norm() + 1e-12)
    B_orth = B_c - (B_c @ u_mu).unsqueeze(1) * u_mu.unsqueeze(0)
    _, S_o, Vh_o = torch.linalg.svd(B_orth, full_matrices=False)
    ko = min(k_max, Vh_o.shape[0])
    basis = Vh_o[:ko].contiguous()
    stds = (S_o[:ko] / max(math.sqrt(max(B_orth.shape[0] - 1, 1)), 1.0)).contiguous()
    max_cos = float((basis @ u_mu).abs().max().item()) if float(mu.norm()) > 1e-8 else 0.0
    return {
        "pr_base": round(pr_b, 3),
        "pr_turbo": round(pr_t, 3),
        "pr_ratio": round(ratio, 4),
        "gamma_top6": gammas,
        "gamma_top3_mean": round(float(np.mean(gammas[:3])), 4) if gammas else 0.0,
        "mu_norm": round(float(mu.norm().item()), 4),
        "max_cos_mu": round(max_cos, 6),
        "basis": basis,
        "stds": stds,
    }


def make_h3_50blk_capture(mp, sink: dict, blocks: list[int]):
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
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "exp19_50blk_cap", _CapFwd())
    return m


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp19_h3_4mp_and_50blk_atlas"
    out_root.mkdir(parents=True, exist_ok=True)
    img_dir = out_root / "imgs_4mp"
    img_dir.mkdir(parents=True, exist_ok=True)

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
    nodes, basins_mod = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Exp 19 Native 4MP H3-Image + Full 50-Block H3 PR Atlas on {dev}")

    # 1. Encode BOTH Image & Video prompts with Qwen3-VL-32B NVFP4 AWQ, unload immediately
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        img_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in IMG_PROMPTS.items()}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        vid_conds = {}
        for k, v in VID_PROMPTS.items():
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=v, width=832, height=480, length=39).result
            vid_conds[k] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    print("Encoded H3-Image & H3-Video prompts and unloaded 32B text encoder.")

    # =========================================================================
    # PART A: Native 2048x2048 (4 MP) MiniMax-H3-Image Benchmark + 50-Block PR Atlas
    # =========================================================================
    print("\n================ PART A: NATIVE 2048x2048 (4 MP) MINIMAX-H3-IMAGE ================")
    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    basin_h3_late = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

    @torch.inference_mode()
    def sample_h3_4mp(mp, cond, seed: int, steps: int = 6, res: int = 2048):
        lat = torch.zeros((1, 24, 1, res // 16, res // 16), dtype=torch.float32)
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

    # Warmup at native 2048x2048
    _ = sample_h3_4mp(base_img, img_conds["beach"], 9999, 6, 2048)

    img_arms = [
        ("h3img_4mp_base", "Native 4MP 2048px PDD Base (6s)", lambda s: base_img),
        ("h3img_4mp_basin_s25", "4MP + Video Basin Auto-Spread (s=2.5, g=2)",
         lambda s: nodes.BasinDialRack.execute(
             model=base_img, basin_file=basin_h3_late, strength=2.5, space="both", gate_steps=2,
             auto_spread_radius=1.0, auto_spread_seed=s
         ).result[0]),
        ("h3img_4mp_basin_s40", "4MP + Video Basin Auto-Spread (s=4.0, g=2)",
         lambda s: nodes.BasinDialRack.execute(
             model=base_img, basin_file=basin_h3_late, strength=4.0, space="both", gate_steps=2,
             auto_spread_radius=1.0, auto_spread_seed=s
         ).result[0]),
    ]
    img_res = {a[0]: {} for a in img_arms}
    img_times = {a[0]: [] for a in img_arms}
    for pname, cond in img_conds.items():
        for akey, albl, mk in img_arms:
            ims = []
            for sd in IMG_SEEDS:
                im, dt = sample_h3_4mp(mk(sd), cond, sd, 6, 2048)
                ims.append(im)
                img_times[akey].append(dt)
                im.save(img_dir / f"{akey}__{pname}__s{sd}.jpg", quality=92)
            img_res[akey][pname] = ims
            print(f"  [{akey:22s}] {pname:11s} | 2048x2048 | {np.mean(img_times[akey][-len(IMG_SEEDS):]):5.2f} s/img")

        make_contact_sheet(
            [img_res[a[0]][pname] for a in img_arms],
            [a[1] for a in img_arms],
            [f"s{s}" for s in IMG_SEEDS],
            out_root / f"exp19a_h3img_4mp_{pname}_seeds.jpg",
            tile_size=384,
            title=f"Exp 19A Native 4MP (2048x2048) MiniMax-H3-Image + Zero-Shot Video Basin ({pname})",
        )
        # 1:1 512x512 native-pixel center-crop sheet so Dylan can eyeball true 4MP micro-detail!
        crops = []
        for akey, _, _ in img_arms:
            row_c = []
            for im in img_res[akey][pname]:
                w, h = im.size
                cx, cy = w // 2, h // 2
                row_c.append(im.crop((cx - 256, cy - 256, cx + 256, cy + 256)))
            crops.append(row_c)
        make_contact_sheet(
            crops,
            [a[1] for a in img_arms],
            [f"s{s} 1:1 crop" for s in IMG_SEEDS],
            out_root / f"exp19a_h3img_4mp_{pname}_1to1_crops.jpg",
            tile_size=320,
            title=f"Exp 19A Native 4MP (2048x2048) 1:1 Pixel Center-Crops ({pname})",
        )

    # Fixed-seed s5001 2^3=8 corners at full native 2048x2048!
    corner_labels = [f"c{c} ({''.join('+' if ((c >> b) & 1) else '-' for b in range(3))})" for c in range(8)]
    img_corners = {}
    for pname, cond in img_conds.items():
        c_ims = []
        for c in range(8):
            mp = nodes.BasinDialRack.execute(
                model=base_img, basin_file=basin_h3_late, strength=3.5, space="both", gate_steps=2,
                permute_corner=c, permute_scale=1.0
            ).result[0]
            im, _ = sample_h3_4mp(mp, cond, 5001, 6, 2048)
            c_ims.append(im)
            im.save(img_dir / f"corner__{pname}__c{c}.jpg", quality=92)
        img_corners[pname] = c_ims
        print(f"  [4MP H3-Image 8-corners] {pname} done")

    make_contact_sheet(
        [img_corners["beach"], img_corners["clockmaker"]],
        ["Sunset Beach (4MP s5001, Video->Image Basin)", "Clockmaker (4MP s5001, Video->Image Basin)"],
        corner_labels,
        out_root / "exp19a_h3img_4mp_8corners.jpg",
        tile_size=320,
        title="Exp 19A Native 4MP (2048x2048) H3-Image Zero-Shot Video->Image Basin 2^3=8 Corners",
    )

    # Part A2: Capture ALL 50 blocks (B00..B49) on Native 4MP H3-Image across 8 seeds x 2 prompts
    print("\nCapturing ALL 50 blocks (B00..B49) on Native 4MP (2048x2048) MiniMax-H3-Image...")
    t_a2 = time.time()
    h3img_sp_caps = {b: [] for b in ALL_50}
    h3img_ch_caps = {b: [] for b in ALL_50}
    with torch.inference_mode():
        for pname, cond in img_conds.items():
            for sd in ATLAS_SEEDS:
                sink = {}
                mc = make_h3_50blk_capture(base_img, sink, ALL_50)
                lat = torch.zeros((1, 24, 1, 2048 // 16, 2048 // 16), dtype=torch.float32)
                noise = comfy.sample.prepare_noise(lat, sd, None)
                _ = comfy.sample.sample(
                    mc, noise, 6, 1.0, "euler", "simple", cond, img_neg, lat,
                    denoise=1.0, start_step=0, last_step=1, force_full_denoise=False, disable_pbar=True, seed=sd,
                )
                for b in ALL_50:
                    h3img_sp_caps[b].append(sink[b][0].reshape(-1))
                    h3img_ch_caps[b].append(sink[b][1])
    h3img_50blk = {}
    for b in ALL_50:
        # Compute per-prompt PR then average across the 2 prompts so cross-seed spread isn't confounded by prompt shift!
        sp_prs, ch_prs = [], []
        for pi in range(2):
            sl = slice(pi * len(ATLAS_SEEDS), (pi + 1) * len(ATLAS_SEEDS))
            sp_prs.append(pr_of_samples(torch.stack(h3img_sp_caps[b][sl])))
            ch_prs.append(pr_of_samples(torch.stack(h3img_ch_caps[b][sl])))
        h3img_50blk[b] = {"sp_pr": round(float(np.mean(sp_prs)), 3), "ch_pr": round(float(np.mean(ch_prs)), 3)}
    print(f"4MP H3-Image 50-block capture done in {time.time() - t_a2:.1f}s! "
          f"B00 sp_PR={h3img_50blk[0]['sp_pr']}, B12={h3img_50blk[12]['sp_pr']}, B24={h3img_50blk[24]['sp_pr']}, B44={h3img_50blk[44]['sp_pr']}")

    # Free H3-Image completely before loading H3 FL2VA Video!
    del base_img, ivae, h3img_sp_caps, h3img_ch_caps
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # PART B: Full 50-Block (B00..B49) Counterfactual PR Atlas on H3 Video (832x480, 39f)
    # =========================================================================
    print("\n================ PART B: FULL 50-BLOCK H3 VIDEO COUNTERFACTUAL PR ATLAS ================")
    t_b0 = time.time()
    unet_vid = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vid)
    base_vid = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]

    vid_adapters = [
        ("base_nolora", None, 4),
        ("lightx2v_4s", "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors", 4),
        ("pika_6s", "pika_h3_flex_fl2va_comfy_bf16.safetensors", 6),
        ("acc8_8s", "minimax_h3/h3_acc8_fl2va.safetensors", 8),
    ]

    # Capture Step-1 (sigma=1.0) AND Step-2 (sigma~0.973 for shift=12) across ALL 50 blocks!
    # We use Step 1 on Base + all 3 Turbo LoRAs (min_block=0, max_rank=8 so ALL 50 blocks see the LoRA cleanly!)
    vid_caps: dict[str, dict[int, list]] = {t: {b: [] for b in ALL_50} for t, _, _ in vid_adapters}
    for tag, lrel, steps in vid_adapters:
        if lrel is None:
            mp = base_vid
        else:
            mp = nodes.TurboUnclamp.execute(
                model=base_vid, lora_name=lrel, strength=1.0, mean_clamp=1.0, max_rank=8, min_block=0
            ).result[0]
        with torch.inference_mode():
            for pname, cond in vid_conds.items():
                for sd in ATLAS_SEEDS:
                    sink = {}
                    mc = make_h3_50blk_capture(mp, sink, ALL_50)
                    lat_dict, _ = _empty_av_latent(832, 480, 39)
                    lat = lat_dict["samples"]
                    noise = comfy.sample.prepare_noise(lat, sd, None)
                    _ = comfy.sample.sample(
                        mc, noise, steps, 1.0, "euler", "simple", cond, vid_neg, lat,
                        denoise=1.0, start_step=0, last_step=1, force_full_denoise=False, disable_pbar=True, seed=sd,
                    )
                    for b in ALL_50:
                        vid_caps[tag][b].append(sink[b])
        print(f"  Captured 50 blocks for H3 Video [{tag}]")
    print(f"50-block H3 Video capture done in {time.time() - t_b0:.1f}s!")

    # Compute counterfactual PR ratio & gamma_k across B00..B49 (per-prompt averaged)
    vid_50blk: dict[str, dict[int, dict]] = {t: {} for t in ("lightx2v_4s", "pika_6s", "acc8_8s")}
    lx_full_stats: dict[int, dict] = {}
    for tag in ("lightx2v_4s", "pika_6s", "acc8_8s"):
        for b in ALL_50:
            sp_ratios, ch_ratios, g_sps, g_chs, sp_b_prs, sp_t_prs = [], [], [], [], [], []
            for pi in range(2):
                sl = slice(pi * len(ATLAS_SEEDS), (pi + 1) * len(ATLAS_SEEDS))
                bsp = torch.stack([x[0].reshape(-1) for x in vid_caps["base_nolora"][b][sl]])
                tsp = torch.stack([x[0].reshape(-1) for x in vid_caps[tag][b][sl]])
                bch = torch.stack([x[1] for x in vid_caps["base_nolora"][b][sl]])
                tch = torch.stack([x[1] for x in vid_caps[tag][b][sl]])
                st_sp = counterfactual_block_stats(bsp, tsp, k_max=6)
                st_ch = counterfactual_block_stats(bch, tch, k_max=6)
                sp_ratios.append(st_sp["pr_ratio"])
                ch_ratios.append(st_ch["pr_ratio"])
                g_sps.append(st_sp["gamma_top3_mean"])
                g_chs.append(st_ch["gamma_top3_mean"])
                sp_b_prs.append(st_sp["pr_base"])
                sp_t_prs.append(st_sp["pr_turbo"])
            vid_50blk[tag][b] = {
                "sp_pr_base": round(float(np.mean(sp_b_prs)), 3),
                "sp_pr_turbo": round(float(np.mean(sp_t_prs)), 3),
                "sp_pr_ratio": round(float(np.mean(sp_ratios)), 4),
                "ch_pr_ratio": round(float(np.mean(ch_ratios)), 4),
                "gamma_sp_top3": round(float(np.mean(g_sps)), 4),
                "gamma_ch_top3": round(float(np.mean(g_chs)), 4),
            }

    # Find Early-Mid spatial cliff (in B06..B28) vs Late peak (in B32..B47) on LightX2V 4s!
    early_cands = list(range(6, 29))
    b_early_star = min(early_cands, key=lambda b: vid_50blk["lightx2v_4s"][b]["sp_pr_ratio"])
    b_late_star = min(range(30, 48), key=lambda b: vid_50blk["lightx2v_4s"][b]["sp_pr_ratio"])
    print(f"\n[H3 50-Block Discovery] LightX2V 4s Early-Mid Spatial Cliff: B{b_early_star} ({b_early_star/49*100:.1f}% depth, sp_PR_ratio={vid_50blk['lightx2v_4s'][b_early_star]['sp_pr_ratio']:.4f}, gamma={vid_50blk['lightx2v_4s'][b_early_star]['gamma_sp_top3']:.3f})")
    print(f"[H3 50-Block Discovery] LightX2V 4s Late Bottleneck:         B{b_late_star} ({b_late_star/49*100:.1f}% depth, sp_PR_ratio={vid_50blk['lightx2v_4s'][b_late_star]['sp_pr_ratio']:.4f}, gamma={vid_50blk['lightx2v_4s'][b_late_star]['gamma_sp_top3']:.3f})")

    # Compile Early-Mid Spatial Counterfactual H3 Basin centered on b_early_star (3 spaced blocks)!
    early_triad = sorted({max(6, b_early_star - 4), b_early_star, min(28, b_early_star + 4)})
    if len(early_triad) < 3:
        early_triad = [10, 14, 18]
    print(f"Compiling Early-Mid Spatial H3 Basin on blocks {early_triad}...")
    early_per_block = {}
    early_diag = {}
    for b in early_triad:
        # Pool centered per-prompt activations across both prompts (subtracting each prompt's mean so basis is prompt-general!)
        bsp_list, tsp_list, bch_list, tch_list = [], [], [], []
        for pi in range(2):
            sl = slice(pi * len(ATLAS_SEEDS), (pi + 1) * len(ATLAS_SEEDS))
            bs = torch.stack([x[0].reshape(-1) for x in vid_caps["base_nolora"][b][sl]])
            ts = torch.stack([x[0].reshape(-1) for x in vid_caps["lightx2v_4s"][b][sl]])
            bc = torch.stack([x[1] for x in vid_caps["base_nolora"][b][sl]])
            tc = torch.stack([x[1] for x in vid_caps["lightx2v_4s"][b][sl]])
            bsp_list.append(bs - bs.mean(dim=0, keepdim=True))
            tsp_list.append(ts - bs.mean(dim=0, keepdim=True))
            bch_list.append(bc - bc.mean(dim=0, keepdim=True))
            tch_list.append(tc - bc.mean(dim=0, keepdim=True))
        bsp_all = torch.cat(bsp_list, dim=0)
        tsp_all = torch.cat(tsp_list, dim=0)
        bch_all = torch.cat(bch_list, dim=0)
        tch_all = torch.cat(tch_list, dim=0)
        D = bch_all.shape[-1]
        st_sp = counterfactual_block_stats(bsp_all, tsp_all, k_max=6)
        st_ch = counterfactual_block_stats(bch_all, tch_all, k_max=6)
        early_per_block[b] = {
            "basis_sp": st_sp["basis"].view(-1, 16, D).contiguous(),
            "stds_sp": st_sp["stds"],
            "basis_ch": st_ch["basis"],
            "stds_ch": st_ch["stds"],
        }
        early_diag[f"B{b}"] = {
            "sp_pr_ratio": st_sp["pr_ratio"],
            "ch_pr_ratio": st_ch["pr_ratio"],
            "gamma_sp_top3": st_sp["gamma_top3_mean"],
            "max_cos_mu_sp": st_sp["max_cos_mu"],
        }
        print(f"  B{b}: sp_PR_ratio={st_sp['pr_ratio']:.4f}, gamma_sp={st_sp['gamma_top3_mean']:.3f}, max_cos_mu={st_sp['max_cos_mu']:.6f}")

    basins_dir = models_root / "loras" / "dials" / "basins"
    early_basin_path = basins_dir / "h3_early_spatial_counterfactual.basin.safetensors"
    basins_mod.save_basin_file(
        str(early_basin_path),
        early_per_block,
        model_family="MiniMax H3",
        method="counterfactual_early_spatial_50blk",
        collapsed_block=b_early_star,
        axis_labels=[f"H3 Early-Spatial PC{i+1}" for i in range(6)],
        extra_meta={"blocks": json.dumps(early_triad), "b_early_star": str(b_early_star), "b_late_star": str(b_late_star)},
    )
    print(f"Saved Early-Mid Spatial H3 Basin: {early_basin_path.name} ({early_basin_path.stat().st_size/1e6:.2f} MB)")

    # Plot 4-panel 50-Block H3 PR Atlas
    blks = np.arange(50)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=135)
    fig.patch.set_facecolor("#0f1115")
    for ax in axes.flat:
        ax.set_facecolor("#171a1f")
        ax.tick_params(colors="#c9d1d9")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#f0f6fc")
        for sp in ax.spines.values():
            sp.set_color("#2b2f36")
        ax.grid(True, color="#2b2f36", alpha=0.5, lw=0.7)

    ax = axes[0, 0]
    for tag, col, lbl in [("lightx2v_4s", "#f2c94c", "LightX2V 4s"), ("pika_6s", "#58a6ff", "Pika H3 Flex 6s"), ("acc8_8s", "#3fa66a", "MiniMax Acc8 8s")]:
        ax.plot(blks, [vid_50blk[tag][b]["sp_pr_ratio"] for b in blks], lw=2.0, marker="o", ms=2.5, label=lbl, color=col)
    ax.axhline(1.0, color="#9aa3ad", ls="--", lw=1.0)
    ax.axvline(b_early_star, color="#e06c75", ls=":", lw=1.4, label=f"Early Cliff B{b_early_star}")
    ax.axvline(b_late_star, color="#c678dd", ls=":", lw=1.4, label=f"Late Dip B{b_late_star}")
    ax.set_title("H3 Video 50-Block Spatial PR Ratio (PR_turbo / PR_base)")
    ax.set_xlabel("Block Index (0..49)")
    ax.set_ylabel("Spatial 4×4 PR Ratio")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    ax = axes[0, 1]
    for tag, col, lbl in [("lightx2v_4s", "#f2c94c", "LightX2V 4s"), ("pika_6s", "#58a6ff", "Pika H3 Flex 6s"), ("acc8_8s", "#3fa66a", "MiniMax Acc8 8s")]:
        ax.plot(blks, [vid_50blk[tag][b]["ch_pr_ratio"] for b in blks], lw=2.0, marker="o", ms=2.5, label=lbl, color=col)
    ax.axhline(1.0, color="#9aa3ad", ls="--", lw=1.0)
    ax.set_title("H3 Video 50-Block Channel PR Ratio (PR_turbo / PR_base)")
    ax.set_xlabel("Block Index (0..49)")
    ax.set_ylabel("Channel PR Ratio")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    ax = axes[1, 0]
    for tag, col, lbl in [("lightx2v_4s", "#f2c94c", "LightX2V 4s"), ("pika_6s", "#58a6ff", "Pika H3 Flex 6s"), ("acc8_8s", "#3fa66a", "MiniMax Acc8 8s")]:
        ax.plot(blks, [vid_50blk[tag][b]["gamma_sp_top3"] for b in blks], lw=2.0, label=f"{lbl} γ_sp (top-3)", color=col)
    ax.axhline(0.0, color="#9aa3ad", ls="--", lw=1.0)
    ax.set_title("H3 Video Counterfactual Spatial Suppression Score γ_sp(B0..B49)")
    ax.set_xlabel("Block Index (0..49)")
    ax.set_ylabel("Suppression Score γ (>0 = active collapse)")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    ax = axes[1, 1]
    ax.plot(blks, [h3img_50blk[b]["sp_pr"] for b in blks], lw=2.2, color="#f2c94c", label="Native 4MP H3-Image (6s PDD) Spatial PR")
    ax.plot(blks, [vid_50blk["lightx2v_4s"][b]["sp_pr_base"] for b in blks], lw=1.8, color="#3fa66a", label="H3 Video Base (Uncollapsed) Spatial PR")
    ax.plot(blks, [vid_50blk["lightx2v_4s"][b]["sp_pr_turbo"] for b in blks], lw=1.8, color="#e06c75", label="H3 Video LightX2V 4s Spatial PR")
    ax.set_title("Cross-Modality 50-Block Effective Rank: Native 4MP H3-Image vs H3 Video")
    ax.set_xlabel("Block Index (0..49)")
    ax.set_ylabel("Raw Spatial 4×4 PR (8 seeds)")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    fig.suptitle("Exp 19 · MiniMax-H3 Full 50-Block Empirical PR Atlas (39f Video + Native 4MP 2048px H3-Image)", color="#f0f6fc", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_root / "exp19b_h3_50block_pr_atlas.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Free H3 Video before DINOv2 scoring of Part A 4MP renders
    del base_raw, base_vid, vid_caps
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print("\nScoring Native 4MP H3-Image Renders (DINOv2 + PatD + LumD + Sharpness)...")
    scorer = DinoScorer(device=str(dev))
    h3img_4mp_metrics = {}
    for akey, albl, _ in img_arms:
        per_p = {}
        for pname in IMG_PROMPTS:
            ims = img_res[akey][pname]
            # Resize to 1024 for comparable Patch/Lum/Lap scale AND also record native 2048px lap_rms!
            ims_1k = [im.resize((1024, 1024), Image.Resampling.LANCZOS) for im in ims]
            emb, patches = scorer.embed_cls_and_patches(ims_1k)
            lum_div, _col_div = structural_and_color_div(ims_1k)
            lap_1k = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims_1k]))
            lap_4mp = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_1k": round(lap_1k, 2),
                "lap_4mp": round(lap_4mp, 2),
            }
        h3img_4mp_metrics[akey] = {
            "label": albl,
            "s_per_img": round(float(np.mean(img_times[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in IMG_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in IMG_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in IMG_PROMPTS])), 2),
            "lap_1k": round(float(np.mean([per_p[p]["lap_1k"] for p in IMG_PROMPTS])), 2),
            "lap_4mp": round(float(np.mean([per_p[p]["lap_4mp"] for p in IMG_PROMPTS])), 2),
            "per_prompt": per_p,
        }
        m = h3img_4mp_metrics[akey]
        print(f"  {akey:22s} | {m['s_per_img']:5.2f}s | DINO={m['dino_div']:5.2f} | PatD={m['patch_div']:5.2f} | LumD={m['lum_div']:5.2f} | lap1k={m['lap_1k']:5.2f} | lap4MP={m['lap_4mp']:5.2f}")

    corners_metrics = {}
    for pname in IMG_PROMPTS:
        ims = img_corners[pname]
        ims_1k = [im.resize((1024, 1024), Image.Resampling.LANCZOS) for im in ims]
        emb, patches = scorer.embed_cls_and_patches(ims_1k)
        lum_div, _col_div = structural_and_color_div(ims_1k)
        lap_1k = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims_1k]))
        lap_4mp = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
        corners_metrics[pname] = {
            "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
            "patch_div": round(pairwise_patch_layout_div(patches), 2),
            "lum_div": round(lum_div, 2),
            "lap_1k": round(lap_1k, 2),
            "lap_4mp": round(lap_4mp, 2),
        }
        print(f"  [4MP 8-Corners {pname:10s}] DINO={corners_metrics[pname]['dino_div']:5.2f} | PatD={corners_metrics[pname]['patch_div']:5.2f} | LumD={corners_metrics[pname]['lum_div']:5.2f} | lap1k={corners_metrics[pname]['lap_1k']:5.2f} | lap4MP={corners_metrics[pname]['lap_4mp']:5.2f}")

    out_json = {
        "part_a_4mp_arms": h3img_4mp_metrics,
        "part_a_4mp_corners": corners_metrics,
        "part_a2_h3img_50blk": h3img_50blk,
        "part_b_h3vid_50blk": vid_50blk,
        "b_early_star": b_early_star,
        "b_late_star": b_late_star,
        "early_triad": early_triad,
        "early_basin_diag": early_diag,
    }
    (out_root / "exp19_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp19_metrics.json'}")


if __name__ == "__main__":
    main()
