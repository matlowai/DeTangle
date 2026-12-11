#!/usr/bin/env python3
"""Q17 / Exp 18: Ideogram 4.6 Dev (9.3B Zero-Shift NextDiT, 6th DiT Family)
Zero-Sampling MI + Live TurboTime Compression, Zero-Shift Causal M-Unclamp & 5-Step Native Graft.

Architectural significance:
  Unlike MOSS-Image (42-blk), MiniMax-H3 (50-blk), Krea 2 (28-blk), Wan 14B (40-blk), and
  Qwen-Image (60-blk), Ideogram 4 / 4.6 is a single-stream NextDiT/Lumina2 backbone with
  ZERO AdaLN shift vector (only `scale_msa, gate_msa, scale_mlp, gate_mlp` applied to RMSNorm),
  AND natively CFG-free (12 steps, CFG=1.0).

Part A (Zero-Sampling MI, GPU thin-QR & Gram SVD):
  1. `ideogram_4_turbotime_v1.safetensors` (846.8 MB Rank-128 across 34 blocks x 6 projs, incl. adaln_modulation!)
  2. Analytical Zero-Shift Lock-On:
     - `adaln_modulation` chunk split (`scale_msa`, `gate_msa`, `scale_mlp`, `gate_mlp`) & sigma-curve kick
     - Right-singular `|cos(v1, 1 + scale(sigma))|` & `|cos(v1, embed_image_indicator[1])|` across sigma in [0.05..1.0]
  3. Full-weight Diff MI:
     - `ideogram4_cond - ideogram4_uncond` (exact analytical weight-space CFG operator!)
     - `ideogram_4.6_bf16 - ideogram4_cond` (4.0 -> 4.6 CFG-free 12-step + Ref-Edit weight diff)

Part B (Live Ideogram 4.6 GPU Benchmark, 1024x1024, 3 prompts x 4 seeds):
  Compares:
    1. Native 12-step Ideogram 4.6 Dev (Teacher Oracle, CFG=1.0)
    2. 4-step Full 847 MB Rank-128 TurboTime
    3. 4-step Pruned Rank-1 All-34 Blocks (~6.6 MB, 128x smaller)
    4. 4-step Pruned Rank-4 All-34 Blocks (~26.5 MB, 32x smaller)
    5. 4-step Pruned Late-Half Rank-4 (B17-33 + adaln_all, ~14.4 MB, 59x smaller)
    6. 4-step Pruned R4 + Step-1 Spatial-Mean Unclamp (M=0.25 on B17-33 image tokens)
    7. 4-step Pruned R4 + Step-1 Spatial-Mean Unclamp (M=0.00 on B17-33 image tokens)
    8. 5-Step Native Quality Graft (TurboTime R4 M=0.25 Step 1 -> Pure Native IG 4.6 Steps 2-5, 0 LoRA!)
    9. 2-Step Experimental TurboTime (26.5 MB R4)
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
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
    "cafe_sign": (
        "A sunlit Parisian corner cafe window at golden hour with an ornate dark green wooden chalkboard sign in the "
        "foreground reading 'OPEN 24H' in crisp chalk lettering above 'FLAT WHITE $4.50', warm pastries on brass trays "
        "visible inside, cobblestone reflections outside, 35mm film photograph."
    ),
}
SEEDS = [5001, 5002, 5003, 5004]
PROJS = ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]
SIGMA_GRID = [0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.92, 0.97, 1.00]


def thin_qr_svd(B: torch.Tensor, A: torch.Tensor, scale: float = 1.0):
    """Exact thin-QR SVD of delta = scale * B @ A on GPU."""
    Bf = B.float() * scale
    Af = A.float()
    Qb, Rb = torch.linalg.qr(Bf, mode="reduced")
    Qa, Ra = torch.linalg.qr(Af.T, mode="reduced")
    M = Rb @ Ra.T
    Um, S, Vhm = torch.linalg.svd(M, full_matrices=False)
    U = Qb @ Um
    Vh = Vhm @ Qa.T
    return U, S, Vh


def dense_gram_eigs(D: torch.Tensor):
    """Exact singular values and top-1 right singular vector of dense matrix D via GPU Gram."""
    Df = D.float()
    m, n = Df.shape
    if m <= n:
        G = Df @ Df.T
        evals, U = torch.linalg.eigh(G)
        evals = evals.clamp_min(0.0).flip(0)
        S = evals.sqrt()
        U1 = U[:, -1]
        v1 = (Df.T @ U1)
        v1 = v1 / (v1.norm() + 1e-12)
    else:
        G = Df.T @ Df
        evals, V = torch.linalg.eigh(G)
        evals = evals.clamp_min(0.0).flip(0)
        S = evals.sqrt()
        v1 = V[:, -1]
        v1 = v1 / (v1.norm() + 1e-12)
    return S, v1


def spectrum_stats(S: torch.Tensor) -> dict[str, float]:
    s2 = (S.float() ** 2)
    tot = float(s2.sum().item()) + 1e-12
    pr = float((tot ** 2) / (float((s2 ** 2).sum().item()) + 1e-12))
    return {
        "frob": float(math.sqrt(tot)),
        "pr": round(pr, 3),
        "e_r1": round(float(s2[:1].sum().item() / tot), 4),
        "e_r4": round(float(s2[:4].sum().item() / tot), 4),
        "e_r16": round(float(s2[:16].sum().item() / tot), 4),
        "s1": round(float(S[0].item()), 4),
    }


def _sinusoidal_embedding(t: torch.Tensor, dim: int, scale: float = 1e4) -> torch.Tensor:
    t = t.to(torch.float32)
    half = dim // 2
    freq = math.log(scale) / (half - 1)
    freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)
    emb = t.unsqueeze(-1) * freq
    return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


def compute_adaln_inputs(ig46_path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compute exact adaln_input(sigma) for sigma in SIGMA_GRID and load base indicator/adaln weights."""
    with safe_open(str(ig46_path), framework="pt", device="cpu") as f:
        mlp_in_w = f.get_tensor("t_embedding.mlp_in.weight").to(device=device, dtype=torch.float32)
        mlp_in_b = f.get_tensor("t_embedding.mlp_in.bias").to(device=device, dtype=torch.float32)
        mlp_out_w = f.get_tensor("t_embedding.mlp_out.weight").to(device=device, dtype=torch.float32)
        mlp_out_b = f.get_tensor("t_embedding.mlp_out.bias").to(device=device, dtype=torch.float32)
        ap_w = f.get_tensor("adaln_proj.weight").to(device=device, dtype=torch.float32)
        ap_b = f.get_tensor("adaln_proj.bias").to(device=device, dtype=torch.float32)
        emb_ind = f.get_tensor("embed_image_indicator.weight").to(device=device, dtype=torch.float32)
        adaln_base = {}
        for b in range(34):
            adaln_base[b] = (
                f.get_tensor(f"layers.{b}.adaln_modulation.weight").to(device=device, dtype=torch.float32),
                f.get_tensor(f"layers.{b}.adaln_modulation.bias").to(device=device, dtype=torch.float32),
            )

    # Note: Ideogram4Transformer2DModel._forward sets `timesteps = 1.0 - sigmas`!
    sigmas = torch.tensor(SIGMA_GRID, dtype=torch.float32, device=device)
    t_model = 1.0 - sigmas
    emb = _sinusoidal_embedding(1e4 * t_model, mlp_in_w.shape[1])
    t_cond = F.linear(F.silu(F.linear(emb, mlp_in_w, mlp_in_b)), mlp_out_w, mlp_out_b)
    adaln_in = F.silu(F.linear(t_cond, ap_w, ap_b))  # [S, 512]
    return adaln_in, emb_ind, adaln_base


def run_part_a_mi(models_root: Path, out_root: Path, device: torch.device) -> dict[str, Any]:
    print("\n================ PART A: IDEOGRAM 4.6 ZERO-SHIFT WEIGHT-SPACE MI ================")
    t0 = time.time()
    ig46_path = models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"
    ig4_cond_path = models_root / "diffusion_models" / "ig4" / "ideogram4_fp8_scaled.safetensors"
    ig4_uncond_path = models_root / "diffusion_models" / "ig4" / "ideogram4_unconditional_fp8_scaled.safetensors"
    turbo_path = models_root / "loras" / "ig4" / "ideogram_4_turbotime_v1.safetensors"

    adaln_in, emb_ind, adaln_base = compute_adaln_inputs(ig46_path, device)
    ind_img = emb_ind[1] / (emb_ind[1].norm() + 1e-12)
    ind_txt = emb_ind[0] / (emb_ind[0].norm() + 1e-12)
    ones_4608 = torch.ones(4608, device=device) / math.sqrt(4608.0)

    # 1. TurboTime Rank-128 MI + Zero-Shift Lock-On
    turbo_mi: dict[str, dict[int, dict]] = {p: {} for p in PROJS}
    adaln_chunks = {b: {} for b in range(34)}
    adaln_sigma_kick = {b: [] for b in range(34)}
    v1_align = {p: {} for p in ["attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w3"]}

    with safe_open(str(turbo_path), framework="pt", device="cpu") as f:
        for b in range(34):
            w_ad, b_ad = adaln_base[b]
            mod_base = F.linear(adaln_in, w_ad, b_ad)  # [S, 18432]
            sc_msa, gt_msa, sc_mlp, gt_mlp = mod_base.chunk(4, dim=-1)
            eff_sc_msa = F.normalize(1.0 + sc_msa, dim=-1)  # [S, 4608]
            eff_sc_mlp = F.normalize(1.0 + sc_mlp, dim=-1)  # [S, 4608]

            for proj in PROJS:
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                A = f.get_tensor(ka).to(device=device, dtype=torch.float32)
                B = f.get_tensor(kb).to(device=device, dtype=torch.float32)
                # ai-toolkit lora without alpha key defaults alpha = rank -> scale = 1.0
                U, S, Vh = thin_qr_svd(B, A, scale=1.0)
                st = spectrum_stats(S)
                turbo_mi[proj][b] = st
                v1 = Vh[0]

                if proj == "adaln_modulation":
                    dW = B @ A  # [18432, 512]
                    d_chunks = dW.chunk(4, dim=0)
                    tot_e = float((dW ** 2).sum().item()) + 1e-12
                    adaln_chunks[b] = {
                        nm: round(float((ch ** 2).sum().item() / tot_e), 4)
                        for nm, ch in zip(["scale_msa", "gate_msa", "scale_mlp", "gate_mlp"], d_chunks)
                    }
                    d_out = adaln_in @ dW.T  # [S, 18432]
                    base_n = mod_base.norm(dim=-1) + 1e-8
                    rel_kick = (d_out.norm(dim=-1) / base_n).tolist()
                    adaln_sigma_kick[b] = [round(x, 4) for x in rel_kick]
                elif proj in v1_align:
                    # Alignment against 1+scale(sigma), embed_image_indicator, and uniform 1/sqrt(D)
                    ref_sc = eff_sc_msa if proj == "attention.qkv" else eff_sc_mlp
                    cos_sc = (ref_sc @ v1).abs().tolist()
                    v1_align[proj][b] = {
                        "cos_scale_curve": [round(x, 4) for x in cos_sc],
                        "cos_scale_s1": round(cos_sc[-1], 4),
                        "cos_scale_s005": round(cos_sc[0], 4),
                        "cos_ind_img": round(float(torch.dot(v1, ind_img).abs().item()), 4),
                        "cos_ind_txt": round(float(torch.dot(v1, ind_txt).abs().item()), 4),
                        "cos_ones": round(float(torch.dot(v1, ones_4608).abs().item()), 4),
                    }

    # 2. Full-Weight Diff MI: (a) IG4 cond - uncond (pure CFG!), (b) IG4.6 - IG4 cond
    def dequant_fp8(sf, key: str) -> torch.Tensor:
        w = sf.get_tensor(key).to(device=device, dtype=torch.float32)
        sk = key.replace(".weight", ".weight_scale")
        if sk in sf.keys():
            w = w * sf.get_tensor(sk).to(device=device, dtype=torch.float32)
        return w

    cfg_mi: dict[str, dict[int, dict]] = {p: {} for p in ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2"]}
    diff46_mi: dict[str, dict[int, dict]] = {p: {} for p in ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2"]}

    with safe_open(str(ig46_path), framework="pt", device="cpu") as f46, \
         safe_open(str(ig4_cond_path), framework="pt", device="cpu") as fc, \
         safe_open(str(ig4_uncond_path), framework="pt", device="cpu") as fu:
        for b in range(34):
            for proj in cfg_mi:
                k = f"layers.{b}.{proj}.weight"
                wc = dequant_fp8(fc, k)
                wu = dequant_fp8(fu, k)
                w46 = f46.get_tensor(k).to(device=device, dtype=torch.float32)
                S_cfg, _ = dense_gram_eigs(wc - wu)
                cfg_mi[proj][b] = spectrum_stats(S_cfg)
                S_46, _ = dense_gram_eigs(w46 - wc)
                diff46_mi[proj][b] = spectrum_stats(S_46)

    del adaln_base
    torch.cuda.empty_cache()

    # Summaries
    def band_avg(d: dict[int, dict], lo: int, hi: int, k: str) -> float:
        return round(float(np.mean([d[b][k] for b in range(lo, hi)])), 3)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "sigma_grid": SIGMA_GRID,
        "turbotime_847mb": {
            p: {
                "early_B0_16_pr": band_avg(turbo_mi[p], 0, 17, "pr"),
                "late_B17_33_pr": band_avg(turbo_mi[p], 17, 34, "pr"),
                "early_e_r1": band_avg(turbo_mi[p], 0, 17, "e_r1"),
                "late_e_r1": band_avg(turbo_mi[p], 17, 34, "e_r1"),
                "late_e_r4": band_avg(turbo_mi[p], 17, 34, "e_r4"),
                "per_block": turbo_mi[p],
            }
            for p in PROJS
        },
        "adaln_chunks": adaln_chunks,
        "adaln_sigma_kick": adaln_sigma_kick,
        "v1_align": v1_align,
        "ig4_cfg_diff": {
            p: {
                "early_pr": band_avg(cfg_mi[p], 0, 17, "pr"),
                "late_pr": band_avg(cfg_mi[p], 17, 34, "pr"),
                "late_e_r1": band_avg(cfg_mi[p], 17, 34, "e_r1"),
                "per_block": cfg_mi[p],
            }
            for p in cfg_mi
        },
        "ig46_vs_ig4_diff": {
            p: {
                "early_pr": band_avg(diff46_mi[p], 0, 17, "pr"),
                "late_pr": band_avg(diff46_mi[p], 17, 34, "pr"),
                "late_e_r1": band_avg(diff46_mi[p], 17, 34, "e_r1"),
                "per_block": diff46_mi[p],
            }
            for p in diff46_mi
        },
    }

    print(f"Part A MI finished in {summary['elapsed_s']}s!")
    print("  [TurboTime 847 MB R128] Early B0-16 vs Late B17-33 PR / E@r1 / E@r4:")
    for p in PROJS:
        s = summary["turbotime_847mb"][p]
        print(f"    {p:18s}: PR {s['early_B0_16_pr']:6.2f} -> {s['late_B17_33_pr']:6.2f} | E@r1 {s['early_e_r1']:.3f} -> {s['late_e_r1']:.3f} | late E@r4={s['late_e_r4']:.3f}")
    mean_chunks = {k: round(float(np.mean([adaln_chunks[b][k] for b in range(34)])), 3) for k in ["scale_msa", "gate_msa", "scale_mlp", "gate_mlp"]}
    print("  [AdaLN 4-Chunk Energy Split]:", mean_chunks)
    peak_b = max(range(34), key=lambda b: adaln_sigma_kick[b][-1])
    print(f"  [AdaLN Step-1 (sigma=1.0) Relative Kick Peak]: Block B{peak_b} ({peak_b/33*100:.1f}% depth) = {adaln_sigma_kick[peak_b][-1]:.3f} vs sigma=0.05 = {adaln_sigma_kick[peak_b][0]:.3f}")
    for p in ["attention.qkv", "feed_forward.w1"]:
        sc1 = float(np.mean([v1_align[p][b]["cos_scale_s1"] for b in range(17, 34)]))
        sc0 = float(np.mean([v1_align[p][b]["cos_scale_s005"] for b in range(17, 34)]))
        ci = float(np.mean([v1_align[p][b]["cos_ind_img"] for b in range(17, 34)]))
        co = float(np.mean([v1_align[p][b]["cos_ones"] for b in range(17, 34)]))
        print(f"  [Zero-Shift v1 Lock-On {p:15s} B17-33]: |cos(1+scale@s1)|={sc1:.4f} (s0.05={sc0:.4f}) | |cos(img_ind)|={ci:.4f} | |cos(1/sqrtD)|={co:.4f} (rand floor={1/math.sqrt(4608):.4f})")
    print("  [IG4.0 Cond-Uncond Pure CFG Diff] Early -> Late PR:", {p: (summary["ig4_cfg_diff"][p]["early_pr"], summary["ig4_cfg_diff"][p]["late_pr"]) for p in cfg_mi})
    print("  [IG4.6 - IG4.0 Full-Weight Diff]  Early -> Late PR:", {p: (summary["ig46_vs_ig4_diff"][p]["early_pr"], summary["ig46_vs_ig4_diff"][p]["late_pr"]) for p in diff46_mi})

    # Plot 4-panel Zero-Shift MI figure
    blks = np.arange(34)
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

    # Panel 1: TurboTime PR across 34 blocks
    ax = axes[0, 0]
    for p, col in [("adaln_modulation", "#f2c94c"), ("attention.qkv", "#58a6ff"), ("attention.o", "#79c0ff"),
                   ("feed_forward.w1", "#3fa66a"), ("feed_forward.w2", "#e06c75")]:
        ax.plot(blks, [turbo_mi[p][b]["pr"] for b in blks], marker="o", ms=3, lw=1.8, label=p, color=col)
    ax.set_title("Ideogram 4.6 TurboTime (847 MB R128): Effective Rank PR(B0..B33)")
    ax.set_xlabel("Block Index (0..33)")
    ax.set_ylabel("Participation Ratio (PR)")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    # Panel 2: TurboTime E@r1 & E@r4 + Frob norm
    ax = axes[0, 1]
    ax.plot(blks, [turbo_mi["adaln_modulation"][b]["e_r1"] for b in blks], lw=2.0, label="adaln E@r1", color="#f2c94c")
    ax.plot(blks, [turbo_mi["attention.qkv"][b]["e_r1"] for b in blks], lw=1.8, label="qkv E@r1", color="#58a6ff")
    ax.plot(blks, [turbo_mi["feed_forward.w1"][b]["e_r1"] for b in blks], lw=1.8, label="ffn.w1 E@r1", color="#3fa66a")
    ax.plot(blks, [turbo_mi["feed_forward.w1"][b]["e_r4"] for b in blks], lw=1.5, ls="--", label="ffn.w1 E@r4", color="#3fa66a")
    ax.plot(blks, [turbo_mi["adaln_modulation"][b]["e_r4"] for b in blks], lw=1.5, ls="--", label="adaln E@r4", color="#f2c94c")
    ax.set_title("TurboTime Energy Concentration (E@r1 & E@r4)")
    ax.set_xlabel("Block Index (0..33)")
    ax.set_ylabel("Spectral Energy Fraction")
    ax.set_ylim(0, 1.02)
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    # Panel 3: Zero-Shift AdaLN Kick by Sigma + 4-Chunk Energy Split
    ax = axes[1, 0]
    ax.plot(blks, [adaln_sigma_kick[b][-1] for b in blks], lw=2.2, label="Rel AdaLN Kick @ sigma=1.0 (Step 1)", color="#f2c94c")
    ax.plot(blks, [adaln_sigma_kick[b][4] for b in blks], lw=1.6, label="Rel AdaLN Kick @ sigma=0.70", color="#58a6ff")
    ax.plot(blks, [adaln_sigma_kick[b][0] for b in blks], lw=1.6, label="Rel AdaLN Kick @ sigma=0.05", color="#9aa3ad")
    ax.axvline(peak_b, color="#e06c75", ls=":", lw=1.3, label=f"Peak B{peak_b} ({peak_b/33*100:.0f}% depth)")
    ax.set_title(f"Zero-Shift AdaLN Step-1 Kick (scale={mean_chunks['scale_msa']+mean_chunks['scale_mlp']:.0%} vs gate={mean_chunks['gate_msa']+mean_chunks['gate_mlp']:.0%})")
    ax.set_xlabel("Block Index (0..33)")
    ax.set_ylabel("||ΔW_adaln(σ)|| / ||W_adaln(σ)||")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    # Panel 4: Right-Singular Alignment & Full-Weight Diffs
    ax = axes[1, 1]
    sig_arr = np.array(SIGMA_GRID)
    for p, col in [("attention.qkv", "#58a6ff"), ("feed_forward.w1", "#3fa66a"), ("feed_forward.w3", "#e06c75")]:
        curve = [float(np.mean([v1_align[p][b]["cos_scale_curve"][si] for b in range(17, 34)])) for si in range(len(SIGMA_GRID))]
        ax.plot(sig_arr, curve, marker="o", ms=4, lw=2.0, label=f"{p} |cos(v1, 1+scale(σ))|", color=col)
    ax.axhline(1.0 / math.sqrt(4608.0), color="#9aa3ad", ls="--", lw=1.2, label="Random 1/√4608 (0.0147)")
    ax.set_title("Zero-Shift Mechanism: Late-Block (B17–33) v1 Alignment vs σ")
    ax.set_xlabel("Noise Level σ (0.05 → 1.0 Step 1)")
    ax.set_ylabel("Mean |cos(v1, 1 + scale(σ))|")
    ax.legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    fig.suptitle("Exp 18A · Ideogram 4.6 Dev (9.3B Zero-Shift Single-Stream NextDiT, 6th DiT Family) Weight-Space MI", color="#f0f6fc", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_root / "exp18a_ig46_zero_shift_mi.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return summary


def prune_ig4_turbo_lora(
    src_path: Path,
    rank: int,
    block_min: int = 0,
    keep_adaln_all: bool = True,
    device: torch.device = torch.device("cuda"),
) -> tuple[dict[str, torch.Tensor], float]:
    """Prune Ideogram 4 TurboTime LoRA via exact GPU thin-QR SVD to rank `rank` (BF16)."""
    sd_out: dict[str, torch.Tensor] = {}
    n_bytes = 0
    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        for b in range(34):
            for proj in PROJS:
                if b < block_min and not (keep_adaln_all and proj == "adaln_modulation"):
                    continue
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                A = f.get_tensor(ka).to(device=device, dtype=torch.float32)
                B = f.get_tensor(kb).to(device=device, dtype=torch.float32)
                U, S, Vh = thin_qr_svd(B, A, scale=1.0)
                r = min(rank, S.shape[0])
                sq = S[:r].sqrt()
                B_new = (U[:, :r] * sq.unsqueeze(0)).to(torch.bfloat16).cpu().contiguous()
                A_new = (Vh[:r, :] * sq.unsqueeze(1)).to(torch.bfloat16).cpu().contiguous()
                sd_out[ka] = A_new
                sd_out[kb] = B_new
                # Set alpha = rank so ComfyUI scale = alpha / rank = 1.0
                k_alpha = f"diffusion_model.layers.{b}.{proj}.alpha"
                sd_out[k_alpha] = torch.tensor(float(r), dtype=torch.float32)
                n_bytes += A_new.numel() * 2 + B_new.numel() * 2
    torch.cuda.empty_cache()
    return sd_out, round(n_bytes / 1e6, 2)


def attach_ig4_step1_unclamp(
    base_mp,
    lora_sd: dict[str, torch.Tensor],
    mean_clamp: float,
    block_min: int = 17,
    block_max: int = 33,
    img_tokens: int = 4096,
    gate_steps: int = 1,
    graft_lora_step1_only: bool = False,
):
    """Attach exact Step-1 spatial-mean unclamping (h_img = M*mean + dev) on LoRA delta branch of IG 4.6."""
    import comfy.sd

    if graft_lora_step1_only:
        # Build a clean hook-only dynamic LoRA that fires ONLY on Step 1 (and with M-unclamp!)
        mp = base_mp.clone()
        dm = mp.model.diffusion_model
        lora_gpu: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for b in range(34):
            for proj in PROJS:
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                if ka in lora_sd and kb in lora_sd:
                    lora_gpu[(b, proj)] = (lora_sd[ka].float(), lora_sd[kb].float())

        state = {"step_sigmas": None, "cur_sigma": None, "active": False}

        def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
            sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
            s_all = transformer_options.get("sample_sigmas", None)
            if s_all is not None and len(s_all) > gate_steps:
                thr = float(s_all[gate_steps].item()) + 1e-4
                state["active"] = sig >= thr
            else:
                state["active"] = sig >= 0.85
            return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

        mp.add_wrapper_with_key(
            __import__("comfy.patcher_extension", fromlist=["WrappersMP"]).WrappersMP.DIFFUSION_MODEL,
            "ig46_graft_tracker",
            unet_wrap,
        )

        # Wrap each block forward to inject Step-1 LoRA delta (+ M-unclamp) on Step 1 ONLY
        for b in range(34):
            layer = dm.layers[b]
            orig_fwd = layer.forward

            def make_graft_fwd(blk_idx: int, orig_fn):
                def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                    if not state["active"]:
                        return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                    # Temporarily apply Step-1 LoRA hooks on submodules
                    handles = []
                    sub_map = {
                        "adaln_modulation": layer.adaln_modulation,
                        "attention.qkv": layer.attention.qkv,
                        "attention.o": layer.attention.o,
                        "feed_forward.w1": layer.feed_forward.w1,
                        "feed_forward.w2": layer.feed_forward.w2,
                        "feed_forward.w3": layer.feed_forward.w3,
                    }
                    for pname, mod in sub_map.items():
                        if (blk_idx, pname) not in lora_gpu:
                            continue
                        A_c, B_c = lora_gpu[(blk_idx, pname)]

                        def make_h(A_t, B_t, do_m: bool):
                            def _h(_m, inp, out):
                                h = inp[0].float()
                                if do_m and h.shape[1] >= img_tokens and mean_clamp < 1.0:
                                    h = h.clone()
                                    hi = h[:, -img_tokens:, :]
                                    mu = hi.mean(dim=1, keepdim=True)
                                    h[:, -img_tokens:, :] = hi - (1.0 - mean_clamp) * mu
                                A_d = A_t.to(device=h.device)
                                B_d = B_t.to(device=h.device)
                                d = F.linear(F.linear(h, A_d), B_d).to(out.dtype)
                                return out + d
                            return _h

                        do_m = (block_min <= blk_idx <= block_max) and pname in ("attention.qkv", "feed_forward.w1", "feed_forward.w3")
                        handles.append(mod.register_forward_hook(make_h(A_c, B_c, do_m)))
                    try:
                        return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                    finally:
                        for hd in handles:
                            hd.remove()
                return _fwd

            mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_graft_fwd(b, orig_fwd))
        return mp

    # Standard path: load pruned LoRA natively via ComfyUI, and if mean_clamp < 1.0 subtract
    # (1 - mean_clamp) * ΔW @ mean_spatial(h_img) ONLY on Step 1 in blocks [block_min..block_max]!
    mp, _ = comfy.sd.load_lora_for_models(base_mp, None, lora_sd, 1.0, 0.0)
    if mean_clamp >= 1.0 - 1e-6:
        return mp

    dm = mp.model.diffusion_model
    state = {"active": False}

    def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        s_all = transformer_options.get("sample_sigmas", None)
        if s_all is not None and len(s_all) > gate_steps:
            thr = float(s_all[gate_steps].item()) + 1e-4
            state["active"] = sig >= thr
        else:
            state["active"] = sig >= 0.85
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    mp.add_wrapper_with_key(
        __import__("comfy.patcher_extension", fromlist=["WrappersMP"]).WrappersMP.DIFFUSION_MODEL,
        "ig46_unclamp_tracker",
        unet_wrap,
    )

    unclamp_projs = ("attention.qkv", "feed_forward.w1", "feed_forward.w3")
    for b in range(block_min, block_max + 1):
        layer = dm.layers[b]
        orig_fwd = layer.forward
        blk_loras = {}
        for pname in unclamp_projs:
            ka = f"diffusion_model.layers.{b}.{pname}.lora_A.weight"
            kb = f"diffusion_model.layers.{b}.{pname}.lora_B.weight"
            if ka in lora_sd and kb in lora_sd:
                blk_loras[pname] = (lora_sd[ka].float(), lora_sd[kb].float())
        if not blk_loras:
            continue

        def make_blk_fwd(lyr, loras_d, orig_fn):
            sub_map = {
                "attention.qkv": lyr.attention.qkv,
                "feed_forward.w1": lyr.feed_forward.w1,
                "feed_forward.w3": lyr.feed_forward.w3,
            }

            def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                if not state["active"]:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                handles = []
                for pname, (A_c, B_c) in loras_d.items():
                    def make_h(A_t, B_t):
                        def _h(_m, inp, out):
                            h = inp[0]
                            if h.shape[1] < img_tokens:
                                return out
                            mu = h[:, -img_tokens:, :].float().mean(dim=1, keepdim=True)  # [B, 1, D]
                            d_mu = F.linear(F.linear(mu, A_t.to(h.device)), B_t.to(h.device)).to(out.dtype)
                            out = out.clone()
                            out[:, -img_tokens:, :] = out[:, -img_tokens:, :] - (1.0 - mean_clamp) * d_mu
                            return out
                        return _h
                    handles.append(sub_map[pname].register_forward_hook(make_h(A_c, B_c)))
                try:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                finally:
                    for hd in handles:
                        hd.remove()
            return _fwd

        mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_blk_fwd(layer, blk_loras, orig_fwd))

    return mp


class ClipScorer:
    """Local CLIP-ViT-L/14 text-image alignment scorer (same as Exp 17)."""
    def __init__(self, device: str):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()

    @torch.inference_mode()
    def score_batch(self, images: list[Image.Image], prompt: str) -> float:
        inp = self.proc(text=[prompt], images=images, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
        out = self.model(**inp)
        return float(out.logits_per_image.squeeze(-1).mean().item())


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp18_ig46_zero_shift"
    out_root.mkdir(parents=True, exist_ok=True)
    export_dir = models_root / "loras" / "ig4" / "minimal_r1"
    export_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    dev = torch.device("cuda:0")  # CUDA_VISIBLE_DEVICES=1 maps GPU 1 -> cuda:0

    # ---- PART A: Zero-Sampling Weight MI ----
    mi_summary = run_part_a_mi(models_root, out_root, dev)

    # Pre-prune and export ready-to-drop R1 & R4 TurboTime LoRAs!
    turbo_path = models_root / "loras" / "ig4" / "ideogram_4_turbotime_v1.safetensors"
    sd_r1_all, mb_r1_all = prune_ig4_turbo_lora(turbo_path, rank=1, block_min=0, keep_adaln_all=True, device=dev)
    sd_r4_all, mb_r4_all = prune_ig4_turbo_lora(turbo_path, rank=4, block_min=0, keep_adaln_all=True, device=dev)
    sd_r4_late, mb_r4_late = prune_ig4_turbo_lora(turbo_path, rank=4, block_min=17, keep_adaln_all=True, device=dev)
    save_file(sd_r1_all, str(export_dir / "ideogram_4_turbotime_r1_all_bf16.safetensors"))
    save_file(sd_r4_all, str(export_dir / "ideogram_4_turbotime_r4_all_bf16.safetensors"))
    save_file(sd_r4_late, str(export_dir / "ideogram_4_turbotime_r4_B17_33_bf16.safetensors"))
    print(f"\nExported pruned IG 4.6 TurboTime LoRAs: R1_all={mb_r1_all} MB, R4_all={mb_r4_all} MB, R4_B17_33={mb_r4_late} MB")

    # ---- PART B: Live Ideogram 4.6 Dev GPU Benchmark ----
    print("\n================ PART B: LIVE IDEOGRAM 4.6 GPU BENCHMARK (1024x1024) ================")
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    # 1. Encode prompts with Qwen3-VL-8B (`ideogram4` type) and immediately unload TE
    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    conds = {}
    for pid, ptxt in PROMPTS.items():
        conds[pid] = clip.encode_from_tokens_scheduled(clip.tokenize(ptxt))
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    print("Encoded 3 prompts with Qwen3-VL-8B and unloaded text encoder.")

    # 2. Load Ideogram 4.6 BF16 + Flux2 VAE
    unet_path = str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_mp = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    full_lora_sd = comfy.utils.load_torch_file(str(turbo_path), safe_load=True)

    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    sig_5 = ideogram4_sigmas(5, 1024, 1024, 1.25, 2.25, 0.25)
    sig_4 = ideogram4_sigmas(4, 1024, 1024, 1.25, 2.25, 0.25)
    sig_2 = ideogram4_sigmas(2, 1024, 1024, 1.25, 2.25, 0.25)
    print(f"Sigmas 4s: {[round(float(x), 4) for x in sig_4]}")
    print(f"Sigmas 5s: {[round(float(x), 4) for x in sig_5]}")
    print(f"Sigmas 2s: {[round(float(x), 4) for x in sig_2]}")

    @torch.inference_mode()
    def sample_ig46(mp, cond, seed: int, sigmas: torch.Tensor) -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(
            mp, noise, 1.0, sampler, sigmas, cond, neg_cond, lat, disable_pbar=True, seed=seed
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # Warmup
    _ = sample_ig46(base_mp, conds["beach"], 9999, sig_4)

    mp_full, _ = comfy.sd.load_lora_for_models(base_mp, None, full_lora_sd, 1.0, 0.0)
    mp_r1_all = attach_ig4_step1_unclamp(base_mp, sd_r1_all, mean_clamp=1.0)
    mp_r4_all = attach_ig4_step1_unclamp(base_mp, sd_r4_all, mean_clamp=1.0)
    mp_r4_late = attach_ig4_step1_unclamp(base_mp, sd_r4_late, mean_clamp=1.0)
    mp_r4_M025 = attach_ig4_step1_unclamp(base_mp, sd_r4_all, mean_clamp=0.25, block_min=17, block_max=33, gate_steps=1)
    mp_r4_M000 = attach_ig4_step1_unclamp(base_mp, sd_r4_all, mean_clamp=0.00, block_min=17, block_max=33, gate_steps=1)
    mp_graft_5s = attach_ig4_step1_unclamp(base_mp, sd_r4_all, mean_clamp=0.25, block_min=17, block_max=33, gate_steps=1, graft_lora_step1_only=True)

    arms = [
        ("ig46_native_12s", "Native IG 4.6 (12s Teacher, 0 LoRA)", base_mp, sig_12, 0.0),
        ("ig46_turbo_full_4s", "Full 847 MB TurboTime (4s R128)", mp_full, sig_4, 846.8),
        ("ig46_turbo_r1_all_4s", f"Pruned {mb_r1_all:.1f} MB R1 All (4s)", mp_r1_all, sig_4, mb_r1_all),
        ("ig46_turbo_r4_all_4s", f"Pruned {mb_r4_all:.1f} MB R4 All (4s)", mp_r4_all, sig_4, mb_r4_all),
        ("ig46_turbo_r4_late_4s", f"Pruned {mb_r4_late:.1f} MB R4 B17-33 (4s)", mp_r4_late, sig_4, mb_r4_late),
        ("ig46_turbo_r4_M025_4s", f"Pruned {mb_r4_all:.1f} MB R4 + M=0.25 (4s)", mp_r4_M025, sig_4, mb_r4_all),
        ("ig46_turbo_r4_M000_4s", f"Pruned {mb_r4_all:.1f} MB R4 + M=0.00 (4s)", mp_r4_M000, sig_4, mb_r4_all),
        ("ig46_graft_5s", f"5s Native Graft (R4 M=0.25 s1 -> Native s2-5)", mp_graft_5s, sig_5, mb_r4_all),
        ("ig46_turbo_r4_2s", f"2-Step Extreme ({mb_r4_all:.1f} MB R4)", mp_r4_all, sig_2, mb_r4_all),
    ]

    renders: dict[str, dict[str, list[Image.Image]]] = {a[0]: {} for a in arms}
    times: dict[str, list[float]] = {a[0]: [] for a in arms}
    img_dir = out_root / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)

    for pid in PROMPTS:
        for ak, albl, mp_arm, sig_arm, _mb in arms:
            ims = []
            for sd in SEEDS:
                im, dt = sample_ig46(mp_arm, conds[pid], sd, sig_arm)
                ims.append(im)
                times[ak].append(dt)
                im.save(img_dir / f"{ak}__{pid}__s{sd}.jpg", quality=92)
            renders[ak][pid] = ims
            print(f"  [{ak:22s}] {pid:11s} | {np.mean(times[ak][-len(SEEDS):]):5.2f} s/img")

        make_contact_sheet(
            [renders[a[0]][pid] for a in arms],
            [a[1] for a in arms],
            [f"s{s}" for s in SEEDS],
            out_root / f"exp18b_ig46_{pid}_compare.jpg",
            tile_size=320,
            title=f"Exp 18B Ideogram 4.6 Dev (Zero-Shift NextDiT) — {pid} (1024x1024)",
        )

    # Free IG 4.6 before DINOv2 & CLIP scoring
    del base_mp, vae, mp_full, mp_r1_all, mp_r4_all, mp_r4_late, mp_r4_M025, mp_r4_M000, mp_graft_5s, full_lora_sd
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    print("\nComputing DINOv2 + CLIP-ViT-L/14 + Sharpness Metrics...")
    dino = DinoScorer(device=str(dev))
    clip_sc = ClipScorer(device=str(dev))
    ref_tea = {pid: dino.embed(renders["ig46_native_12s"][pid]) for pid in PROMPTS}

    arms_metrics: dict[str, Any] = {}
    for ak, albl, _mp, _sig, mb in arms:
        per_p = {}
        for pid in PROMPTS:
            ims = renders[ak][pid]
            emb, patches = dino.embed_cls_and_patches(ims)
            lum_div, _col_div = structural_and_color_div(ims)
            lap_mean = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            vs_tea = float((1.0 - (emb * ref_tea[pid]).sum(dim=-1)).mean().item() * 100.0)
            per_p[pid] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_rms": round(lap_mean, 2),
                "clip_score": round(clip_sc.score_batch(ims, PROMPTS[pid]), 2),
                "vs_teacher": round(vs_tea, 2),
            }
        arms_metrics[ak] = {
            "label": albl,
            "size_mb": mb,
            "s_per_img": round(float(np.mean(times[ak])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "clip_score": round(float(np.mean([per_p[p]["clip_score"] for p in PROMPTS])), 2),
            "vs_teacher": round(float(np.mean([per_p[p]["vs_teacher"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        m = arms_metrics[ak]
        print(
            f"  {ak:22s} | {m['size_mb']:6.1f} MB | {m['s_per_img']:5.2f}s | CLIP={m['clip_score']:5.2f} "
            f"| DINO={m['dino_div']:5.2f} | PatD={m['patch_div']:5.2f} | LumD={m['lum_div']:5.2f} | lap={m['lap_rms']:5.2f} | vsTea={m['vs_teacher']:5.2f}"
        )

    out_json = {"part_a_mi": mi_summary, "part_b_arms": arms_metrics}
    (out_root / "exp18_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp18_metrics.json'}")


if __name__ == "__main__":
    main()
