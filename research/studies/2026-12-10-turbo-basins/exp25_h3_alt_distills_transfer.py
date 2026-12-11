#!/usr/bin/env python3
"""Exp 25 (Q24): MiniMax-H3 Alternative Distillations (`FastVideo VSA Data-Free 4-Step` & `HyperFlow Flash 14B`)
Full-Weight Spectral MI + Live Zero-Shot Video Basin & 463 KB Zero-Hook DeTangle LoRA Transfer!

Tests two completely different full-weight MiniMax-H3 distillation paradigms (NO DMD LoRA bottleneck!):
  1. Part A — Exact Unitarily-Invariant Full-Weight Spectral Diff MI (`int8_convrot` shared Walsh-Hadamard basis):
     - `FastVideo VSA Data-Free 4-Step` (`50` blocks, data-free 1,300-step sparse-attention distillation) - `Base`
     - `HyperFlow H3 Flash 14B` (`47` blocks, layer-pruned `dropped_blocks=[6, 21, 22]`, 6-step) - `Base`
     Computes exact per-block effective rank `PR(B)`, `E@r1`, `E@r4`, and relative Frobenius norm across
     `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2` (plus `adaln_proj.linear.weight` on FastVideo VSA),
     and plots them alongside LightX2V 4s to test whether non-DMD full-weight video distillations obey the
     same late-block (`B28-49`) collapse geometry!

  2. Part B — Live 39-Frame `832x480` Video Cross-Distillation Zero-Shot Transfer onto `FastVideo VSA Data-Free 4-Step`:
     Runs `minimax_h3_fastvideo_vsa_4step.safetensors` (4 NFEs, 0 LightX2V LoRA!) across `clockmaker_vid` & `knight_vid`:
       - Seed Showdown (`4` seeds `s6001-s6004`):
         1. `vsa_4s_base`             : Vanilla merged FastVideo VSA Data-Free 4-Step (baseline)
         2. `vsa_4s_late_autospread`  : + Zero-Shot `MAIDialBasinRack` Late `B36+40+44` Auto-Spread (`s=3.0`)
         3. `vsa_4s_2d_autospread`    : + Zero-Shot Stacked Early `B23+27+28` + Late `B36+40+44` Auto-Spread
       - Locked-Seed `2^3 = 8` Corner Permuter (`s6001`, 4 NFEs):
         1. `vsa_4s_residual_8c`      : Zero-Shot `MAIDialBasinRack` Late `B36+40+44` (Step-1 hook)
         2. `vsa_4s_detangle_463kb`   : Zero-Shot **463 KB x 3 DeTangle Kohya Basin LoRAs** (compiled on LightX2V,
                                        loaded via vanilla `load_lora_for_models` across ALL 4 steps — ZERO hooks!)

Saves plots, contact sheets, temporal strips, individual tiles, and `exp25_metrics.json` under
`$DETANGLE_TURBO_OUT/exp25_h3_alt_distills/`.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from aiohttp import web
from PIL import Image, ImageDraw
from safetensors import safe_open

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
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers while antique pocket "
        "watches and ticking wall clocks surround her, warm dust motes drifting in afternoon sunbeams, shallow depth of field.",
    ),
    (
        "knight_vid",
        "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn "
        "as shafts of golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly.",
    ),
]
SEEDS = [6001, 6002, 6003, 6004]
HYPERFLOW_DROPPED = {6, 21, 22}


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


def save_ws_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 320, th: int = 186):
    pad, lw, top = 8, 250, 42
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
    canvas.save(out_path, quality=91)


@torch.inference_mode()
def svd_diff_stats(dW: torch.Tensor, base_norm: float) -> tuple[float, float, float, float]:
    """Exact singular-value stats of a dense weight delta matrix dW on GPU."""
    # Use Gram eigenvals for wide/tall speedup while keeping full float32 precision
    M, N = dW.shape
    if M <= N:
        G = dW @ dW.T
    else:
        G = dW.T @ dW
    ev = torch.linalg.eigvalsh(G).clamp(min=0.0).flip(0)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return 1.0, 1.0, 1.0, 0.0
    pr = float((ev.sum().pow(2) / (ev.pow(2).sum() + 1e-18)).item())
    e1 = float((ev[0] / tot).item())
    e4 = float((ev[: min(4, len(ev))].sum() / tot).item())
    rel_frob = float(math.sqrt(tot) / max(base_norm, 1e-9))
    return pr, e1, e4, rel_frob


@torch.inference_mode()
def run_part_a_mi(models_root: Path, out_root: Path, dev: torch.device) -> dict:
    print("\n================ PART A: FASTVIDEO VSA & HYPERFLOW FLASH 14B FULL-WEIGHT MI ================")
    t0 = time.time()
    p_base = models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    p_vsa = models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fastvideo_vsa_4step.safetensors"
    p_hf = models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"
    p_lx = models_root / "loras" / "minimax_h3-lightx2v" / "minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"

    projs = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
    vsa_prof, hf_prof, lx_prof = {}, {}, {}

    # Map original 50-block index -> HyperFlow 47-block index (skipping dropped [6, 21, 22])
    orig_to_hf = {}
    hf_idx = 0
    for b in range(50):
        if b not in HYPERFLOW_DROPPED:
            orig_to_hf[b] = hf_idx
            hf_idx += 1

    with safe_open(str(p_base), framework="pt", device="cpu") as fb, \
         safe_open(str(p_vsa), framework="pt", device="cpu") as fv, \
         safe_open(str(p_hf), framework="pt", device="cpu") as fh, \
         safe_open(str(p_lx), framework="pt", device="cpu") as fl:
        lx_ks = set(fl.keys())
        hf_ks = set(fh.keys())
        hf_factored_orig_blks = []
        hf_fullrank_orig_blks = []

        def load_deq(handle, key):
            w = handle.get_tensor(key).to(dev, dtype=torch.float32)
            s = handle.get_tensor(key.replace(".weight", ".weight_scale")).to(dev, dtype=torch.float32)
            return w * s

        for b in range(50):
            v_prs, v_e1s, v_e4s, v_rels = [], [], [], []
            h_prs, h_e1s, h_e4s, h_rels = [], [], [], []
            l_prs, l_e1s = [], []

            if b in orig_to_hf:
                h_i = orig_to_hf[b]
                if f"blocks.{h_i}.mlp.fc2.weight" in hf_ks:
                    hf_fullrank_orig_blks.append(b)
                else:
                    hf_factored_orig_blks.append(b)

            for prj in projs:
                kb = f"blocks.{b}.{prj}.weight"
                wb = load_deq(fb, kb)
                bn = float(wb.norm().item())

                wv = load_deq(fv, kb)
                pr, e1, e4, rf = svd_diff_stats(wv - wb, bn)
                v_prs.append(pr); v_e1s.append(e1); v_e4s.append(e4); v_rels.append(rf)
                del wv

                if b in orig_to_hf:
                    kh = f"blocks.{orig_to_hf[b]}.{prj}.weight"
                    if kh in hf_ks:
                        wh = load_deq(fh, kh)
                        pr_h, e1_h, e4_h, rf_h = svd_diff_stats(wh - wb, bn)
                        h_prs.append(pr_h); h_e1s.append(e1_h); h_e4s.append(e4_h); h_rels.append(rf_h)
                        del wh
                del wb

                ka_l = f"diffusion_model.blocks.{b}.{prj}.lora_A.weight"
                kb_l = f"diffusion_model.blocks.{b}.{prj}.lora_B.weight"
                if ka_l in lx_ks and kb_l in lx_ks:
                    A = fl.get_tensor(ka_l).to(dev, dtype=torch.float32)
                    B = fl.get_tensor(kb_l).to(dev, dtype=torch.float32)
                    Qb, Rb = torch.linalg.qr(B, mode="reduced")
                    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
                    S = torch.linalg.svdvals(Rb @ Ra.T)
                    s2 = S.pow(2)
                    tot = float(s2.sum().item())
                    if tot > 1e-18:
                        l_prs.append(float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-18)).item()))
                        l_e1s.append(float((s2[0] / tot).item()))

            # Also check adaln_proj.linear.weight delta on FastVideo VSA (same shape 96768x8!)
            ab = fb.get_tensor(f"blocks.{b}.adaln_proj.linear.weight").to(dev, dtype=torch.float32)
            av = fv.get_tensor(f"blocks.{b}.adaln_proj.linear.weight").to(dev, dtype=torch.float32)
            pr_a, e1_a, _, rf_a = svd_diff_stats(av - ab, float(ab.norm().item()))
            del ab, av

            vsa_prof[b] = {
                "mean_pr": round(float(np.mean(v_prs)), 2),
                "mean_e1": round(float(np.mean(v_e1s)), 4),
                "mean_e4": round(float(np.mean(v_e4s)), 4),
                "rel_frob": round(float(np.mean(v_rels)), 5),
                "adaln_pr": round(pr_a, 2),
                "adaln_rel_frob": round(rf_a, 5),
            }
            if h_prs:
                hf_prof[b] = {
                    "mean_pr": round(float(np.mean(h_prs)), 2),
                    "mean_e1": round(float(np.mean(h_e1s)), 4),
                    "mean_e4": round(float(np.mean(h_e4s)), 4),
                    "rel_frob": round(float(np.mean(h_rels)), 5),
                }
            if l_prs:
                lx_prof[b] = {
                    "mean_pr": round(float(np.mean(l_prs)), 2),
                    "mean_e1": round(float(np.mean(l_e1s)), 4),
                }

    torch.cuda.empty_cache()

    def band_mean(d, rng, k):
        vals = [d[b][k] for b in rng if b in d]
        return round(float(np.mean(vals)), 3) if vals else 0.0

    summary = {
        "fastvideo_vsa": {
            "early_B0_24_pr": band_mean(vsa_prof, range(0, 25), "mean_pr"),
            "late_B28_49_pr": band_mean(vsa_prof, range(28, 50), "mean_pr"),
            "early_rel_frob": band_mean(vsa_prof, range(0, 25), "rel_frob"),
            "late_rel_frob": band_mean(vsa_prof, range(28, 50), "rel_frob"),
            "late_adaln_rel_frob": band_mean(vsa_prof, range(28, 50), "adaln_rel_frob"),
            "peak_rel_frob_blk": max(vsa_prof, key=lambda b: vsa_prof[b]["rel_frob"]),
            "peak_adaln_blk": max(vsa_prof, key=lambda b: vsa_prof[b]["adaln_rel_frob"]),
        },
        "hyperflow_flash_14b": {
            "dropped_blocks": sorted(HYPERFLOW_DROPPED),
            "factored_blocks": hf_factored_orig_blks,
            "fullrank_blocks": hf_fullrank_orig_blks,
            "early_B0_24_pr": band_mean(hf_prof, range(0, 25), "mean_pr"),
            "late_B28_49_pr": band_mean(hf_prof, range(28, 50), "mean_pr"),
            "early_rel_frob": band_mean(hf_prof, range(0, 25), "rel_frob"),
            "late_rel_frob": band_mean(hf_prof, range(28, 50), "rel_frob"),
            "peak_rel_frob_blk": max(hf_prof, key=lambda b: hf_prof[b]["rel_frob"]) if hf_prof else -1,
        },
        "lightx2v_4s_ref": {
            "early_B0_24_pr": band_mean(lx_prof, range(0, 25), "mean_pr"),
            "late_B28_49_pr": band_mean(lx_prof, range(28, 50), "mean_pr"),
        },
    }
    print(f"  Full-weight MI done in {time.time()-t0:.1f}s!")
    print("  FastVideo VSA:", summary["fastvideo_vsa"])
    print("  HyperFlow 14B:", summary["hyperflow_flash_14b"])
    print("  LightX2V 4s:  ", summary["lightx2v_4s_ref"])

    # Plot 3-panel comparison figure
    blks = list(range(50))
    hf_blks = sorted(hf_prof.keys())
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)

    # Panel 1: Relative Weight Delta ||W_distill - W_base|| / ||W_base|| across all 50 blocks
    axes[0].plot(blks, [vsa_prof[b]["rel_frob"] * 100 for b in blks], lw=2.2, color="#38bdf8", label="FastVideo VSA Data-Free 4s (||ΔW||/||W|| %)")
    axes[0].plot(hf_blks, [hf_prof[b]["rel_frob"] * 100 for b in hf_blks], lw=2.2, color="#c084fc", label="HyperFlow Flash 14B 6s (||ΔW||/||W|| %)")
    for db in sorted(HYPERFLOW_DROPPED):
        axes[0].axvline(db, color="#fb7185", ls=":", lw=1.2, alpha=0.8)
    axes[0].axvline(28, color="#34d399", ls="--", lw=1.2, label="B28 Collapse Edge")
    axes[0].set_title("Full-Weight Delta Magnitude Across Depth (B00..B49)")
    axes[0].set_xlabel("Original MiniMax-H3 Block Index (red dots = HyperFlow dropped B6,21,22)")
    axes[0].set_ylabel("Relative Delta ||ΔW||_F / ||W||_F (%)")
    axes[0].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=7.8)

    # Panel 2: FastVideo VSA AdaLN Delta Magnitude + PR
    axes[1].plot(blks, [vsa_prof[b]["adaln_rel_frob"] * 100 for b in blks], lw=2.3, color="#facc15", label="FastVideo VSA AdaLN ||ΔW||/||W|| (%)")
    axes[1].axvline(44, color="#fb7185", ls=":", lw=1.3, label="H3 Collapsed Block B44 (88%)")
    axes[1].set_title("FastVideo VSA Data-Free AdaLN Shift Magnitude")
    axes[1].set_xlabel("MiniMax-H3 Block Index (0..49)")
    axes[1].set_ylabel("AdaLN Relative Delta (%)")
    axes[1].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    # Panel 3: Effective Rank PR(B) (Log scale)
    axes[2].semilogy(blks, [vsa_prof[b]["mean_pr"] for b in blks], lw=2.2, color="#38bdf8", label="FastVideo VSA 4s (Full-Weight ΔW)")
    axes[2].semilogy(hf_blks, [hf_prof[b]["mean_pr"] for b in hf_blks], lw=2.2, color="#c084fc", label="HyperFlow Flash 14B (Full-Weight ΔW)")
    axes[2].semilogy(sorted(lx_prof.keys()), [lx_prof[b]["mean_pr"] for b in sorted(lx_prof.keys())], lw=2.2, color="#facc15", label="LightX2V 4s DMD LoRA (R128)")
    axes[2].axvline(28, color="#34d399", ls="--", lw=1.2)
    axes[2].set_title("Effective Rank PR(B) — Data-Free Full-Weight vs DMD LoRA")
    axes[2].set_xlabel("MiniMax-H3 Block Index (0..49)")
    axes[2].set_ylabel("Participation Ratio PR (log scale)")
    axes[2].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    fig.suptitle("Exp 25A · MiniMax-H3 Alternative Distillations: FastVideo VSA Data-Free 4s & HyperFlow Flash 14B Full-Weight MI", color="#f0f6fc", fontsize=13.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_root / "exp25a_h3_alt_distills_mi.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    return {"summary": summary, "vsa_prof": vsa_prof, "hf_prof": hf_prof}


def run_part_b_fastvideo_transfer(comfy_root: Path, models_root: Path, out_root: Path, nodes_mod) -> dict:
    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    print("\n================ PART B: LIVE ZERO-SHOT TRANSFER ONTO FASTVIDEO VSA DATA-FREE 4-STEP ================")
    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pname, ptxt in VID_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=ptxt, width=832, height=480, length=39).result
            conds[pname] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    unet_vsa = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fastvideo_vsa_4step.safetensors")
    vae_vid = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vsa)
    base_vsa = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    basin_early = "dials/basins/h3_early_spatial_counterfactual.basin.safetensors"
    basin_late = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    # Load 463 KB x 3 DeTangle Zero-Hook Kohya Basin LoRAs (compiled on LightX2V in Exp 10!)
    detangle_dir = models_root / "loras" / "minimax_h3-lightx2v" / "basin_loras"
    detangle_sds = [
        comfy.utils.load_torch_file(str(detangle_dir / f"h3_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]

    @torch.inference_mode()
    def sample_vsa(mp, cond, seed: int):
        lat_dict, _ = _empty_av_latent(832, 480, 39)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, vid_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else (out_lat[0] if isinstance(out_lat, (list, tuple)) else out_lat)
        dec = vvae.decode(vid_lat)
        frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
        pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
        diffs = [float(np.abs(frames[i + 1] - frames[i]).mean() * 255.0) for i in range(len(frames) - 1)]
        return pils[len(pils) // 2], [pils[0], pils[len(pils) // 2], pils[-1]], float(np.mean(diffs)), dt

    # Warmup
    _ = sample_vsa(base_vsa, conds["clockmaker_vid"], 1)

    # 1. Seed Showdown (4 seeds x 3 arms x 2 prompts = 24 clips)
    seed_arms = [
        ("vsa_4s_base", "FastVideo VSA Data-Free 4s (Base)"),
        ("vsa_4s_late_as", "+ Zero-Shot Late Basin Auto-Spread (s=3.0)"),
        ("vsa_4s_2d_as", "+ Zero-Shot 2D Early+Late Auto-Spread"),
    ]
    seed_mids = {a[0]: {} for a in seed_arms}
    seed_trips = {a[0]: {} for a in seed_arms}
    seed_mots = {a[0]: [] for a in seed_arms}
    seed_dts = {a[0]: [] for a in seed_arms}

    for arm_id, arm_lbl in seed_arms:
        for pname, _ in VID_PROMPTS:
            m_l, t_l = [], []
            for sd in SEEDS:
                if arm_id == "vsa_4s_base":
                    mp_run = base_vsa
                elif arm_id == "vsa_4s_late_as":
                    mp_run = nodes_mod.BasinDialRack.execute(
                        model=base_vsa, basin_file=basin_late, strength=3.0, space="both", gate_steps=2,
                        auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                    ).result[0]
                else:
                    mp_e = nodes_mod.BasinDialRack.execute(
                        model=base_vsa, basin_file=basin_early, strength=2.0, space="both", gate_steps=2,
                        auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                    ).result[0]
                    mp_run = nodes_mod.BasinDialRack.execute(
                        model=mp_e, basin_file=basin_late, strength=2.5, space="both", gate_steps=2,
                        auto_spread_radius=1.0, auto_spread_seed=sd + 100, auto_spread_dims=6,
                    ).result[0]
                mid, trip, mot, dt = sample_vsa(mp_run, conds[pname], sd)
                mid.resize((512, 296), Image.LANCZOS).save(tiles_dir / f"seed_{arm_id}_{pname}_s{sd}.jpg", quality=92)
                m_l.append(mid); t_l.append(trip); seed_mots[arm_id].append(mot); seed_dts[arm_id].append(dt)
            seed_mids[arm_id][pname] = m_l
            seed_trips[arm_id][pname] = t_l
        print(f"  [FastVideo VSA Seeds {arm_id:16s}] 8 clips | {np.mean(seed_dts[arm_id]):.2f} s/clip | mot={np.mean(seed_mots[arm_id]):.2f}")

    for pname, _ in VID_PROMPTS:
        save_ws_grid(
            [seed_mids[a[0]][pname] for a in seed_arms],
            [a[1] for a in seed_arms],
            [f"s{sd}" for sd in SEEDS],
            out_root / f"exp25b_vsa_seeds_{pname}.jpg",
            f"Exp 25B FastVideo VSA Data-Free 4-Step + Zero-Shot LightX2V Basins ({pname})",
        )

    # 2. Locked-Seed 2^3=8 Corner Permuter: Zero-Shot Residual Basin vs Zero-Shot 463 KB DeTangle LoRAs (0 Hooks!)
    c_labels = [f"c{c} ({''.join('+' if ((c >> i) & 1) else '-' for i in range(3))})" for c in range(8)]
    c8_arms = [
        ("vsa_residual_8c", "Zero-Shot Residual Basin (Step-1 Hook)"),
        ("vsa_detangle_463kb", "Zero-Shot 463 KB DeTangle LoRAs (0 HOOKS!)"),
    ]
    c8_mids = {a[0]: {} for a in c8_arms}
    c8_trips = {a[0]: {} for a in c8_arms}
    c8_mots = {a[0]: [] for a in c8_arms}

    for pname, _ in VID_PROMPTS:
        for arm_id, arm_lbl in c8_arms:
            m_l, t_l = [], []
            for c in range(8):
                signs = [1.0 if ((c >> i) & 1) else -1.0 for i in range(3)]
                if arm_id == "vsa_residual_8c":
                    mp_c = nodes_mod.BasinDialRack.execute(
                        model=base_vsa, basin_file=basin_late, strength=3.0, space="both", gate_steps=2,
                        permute_corner=c, permute_scale=1.0,
                    ).result[0]
                else:
                    mp_c = base_vsa
                    for sd_k, sgn in zip(detangle_sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn), 0.0)
                mid, trip, mot, _ = sample_vsa(mp_c, conds[pname], 6001)
                mid.resize((512, 296), Image.LANCZOS).save(tiles_dir / f"c8_{arm_id}_{pname}_c{c}.jpg", quality=92)
                m_l.append(mid); t_l.append(trip); c8_mots[arm_id].append(mot)
            c8_mids[arm_id][pname] = m_l
            c8_trips[arm_id][pname] = t_l
            print(f"  [FastVideo VSA 8c {arm_id:20s}] {pname} done | mot={np.mean(c8_mots[arm_id][-8:]):.2f}")

        save_ws_grid(
            [c8_mids[a[0]][pname] for a in c8_arms],
            [a[1] for a in c8_arms],
            c_labels,
            out_root / f"exp25c_vsa_8corners_{pname}.jpg",
            f"Exp 25C Cross-Distillation Zero-Shot Transfer onto FastVideo VSA Data-Free 4s ({pname}, s6001)",
            tw=240, th=140,
        )
        # Temporal proof strip (c0 vs c7 for both Residual & 463 KB 0-Hook DeTangle!)
        save_ws_grid(
            [
                c8_trips["vsa_residual_8c"][pname][0],
                c8_trips["vsa_residual_8c"][pname][7],
                c8_trips["vsa_detangle_463kb"][pname][0],
                c8_trips["vsa_detangle_463kb"][pname][7],
            ],
            [
                "Residual Basin c0 (---)",
                "Residual Basin c7 (+++)",
                "463 KB 0-Hook LoRA c0 (---)",
                "463 KB 0-Hook LoRA c7 (+++)",
            ],
            ["f0 (start)", "f19 (mid)", "f38 (end)"],
            out_root / f"exp25c_vsa_temporal_c0_c7_{pname}.jpg",
            f"Exp 25C FastVideo VSA Data-Free 4s Temporal Proof (Zero-Shot 463 KB LoRAs c0 vs c7, {pname})",
        )

    del base_raw, base_vsa, vvae, detangle_sds
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score DINOv2 + PatchLayout + LumStruct + Sharpness + Temporal Cosine
    scorer = DinoScorer(device="cuda:0")

    def score_group(mids_d, trips_d, mots_d, dts_d=None):
        out_m = {}
        for aid in mids_d:
            per_p = {}
            tcos_all = []
            for pname, _ in VID_PROMPTS:
                ims = mids_d[aid][pname]
                emb, patches = scorer.embed_cls_and_patches(ims)
                lum, _ = structural_and_color_div(ims)
                lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
                for tr in trips_d[aid][pname]:
                    fe, _ = scorer.embed_cls_and_patches(tr)
                    tcos_all.append(0.5 * (float((fe[0] @ fe[1]).item()) + float((fe[1] @ fe[2]).item())))
                per_p[pname] = {
                    "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                    "patch_div": round(pairwise_patch_layout_div(patches), 2),
                    "lum_div": round(lum, 2),
                    "lap_rms": round(lap, 2),
                }
            rec = {
                "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p, _ in VID_PROMPTS])), 2),
                "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p, _ in VID_PROMPTS])), 2),
                "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p, _ in VID_PROMPTS])), 2),
                "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p, _ in VID_PROMPTS])), 2),
                "motion_l1": round(float(np.mean(mots_d[aid])), 2),
                "tcos": round(float(np.mean(tcos_all)), 3),
                "per_prompt": per_p,
            }
            if dts_d is not None:
                rec["s_per_clip"] = round(float(np.mean(dts_d[aid])), 2)
            out_m[aid] = rec
            print(f"  [Score {aid:20s}] DINO={rec['dino_div']:5.2f} | PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | lap={rec['lap_rms']:5.2f} | mot={rec['motion_l1']:5.2f} | tCos={rec['tcos']:.3f}")
        return out_m

    seeds_scores = score_group(seed_mids, seed_trips, seed_mots, seed_dts)
    c8_scores = score_group(c8_mids, c8_trips, c8_mots)
    return {"seeds": seeds_scores, "corners_8c": c8_scores}


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp25_h3_alt_distills"
    out_root.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import folder_paths
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    nodes_mod = load_mainodes_dials(comfy_root)
    dev = torch.device("cuda:0")
    part_a = run_part_a_mi(models_root, out_root, dev)
    part_b = run_part_b_fastvideo_transfer(comfy_root, models_root, out_root, nodes_mod)

    (out_root / "exp25_metrics.json").write_text(json.dumps({"part_a_mi": part_a, "part_b_fastvideo": part_b}, indent=2))
    print(f"\nSaved {out_root / 'exp25_metrics.json'}")


if __name__ == "__main__":
    main()
