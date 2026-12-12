#!/usr/bin/env python3
"""Q39 / Exp 40: 8th DiT Family — Z-Image (6.15B Full-Weight Zero-Shift S3-DiT / NextDiT).

Completes the full 2x2 Universal Distillation Factorial:
  - AdaLN shift + LoRA         : MOSS-Image (5B), MiniMax-H3 (22B), Qwen-Image (20B), Wan 14B, LTX-2.5 (22B)
  - AdaLN shift + Full-Weight  : Krea 2 (13B)  [Exp 9, 11, 13, 14, 15, 39]
  - Zero-Shift  + LoRA         : Ideogram 4.6 (9.3B) [Exp 18, 22, 24, 31, 35]
  - Zero-Shift  + Full-Weight  : Z-Image (6.15B) [THIS SCRIPT!]

Three self-contained parts (all outputs under `$DETANGLE_TURBO_OUT/exp40_zimage_8th_family/`):
  Part A (Exact Full-Weight BF16 - BF16 MI + Zero-Retraining Extraction):
    Streams all 521 BF16 tensors of `zimage-turbo/transformer` minus `zimage/transformer` (30 blocks, dim=3840).
    Measures exact per-block PR, E@r1, E@r4, E@r16, ||dW||_F, and `adaLN_modulation.0` Step-1 (sigma=1.0) vs
    late (sigma=0.2) scale vs gate kick across all 30 blocks. Extracts ComfyUI-compatible zero-retraining
    R1, R4, and R16 LoRA `.safetensors` into `$DETANGLE_MODELS_ROOT/loras/z-image/minimal_r1/`.
  Part B (Live 1024x1024 8-Arm Showdown across Beach, Clockmaker, Cafe Sign x 4 seeds = 96 renders):
    1. `zimage_base_25s`       : 25-step Base Teacher (CFG 4.0)
    2. `zimage_turbo_full_8s`  : 12.3 GB Full Z-Image-Turbo (8s CFG 1.0)
    3. `zimage_base_8s_nolora` : Base alone at 8s CFG 1.0 (control: blurry mush)
    4. `zimage_ext_r1_8s`      : Zero-Retraining Extracted R1 (~6 MB, ~2,000x smaller!)
    5. `zimage_ext_r4_8s`      : Zero-Retraining Extracted R4 (~18 MB)
    6. `zimage_ext_r16_8s`     : Zero-Retraining Extracted R16 (~60 MB)
    7. `zimage_graft_8s`       : Zero-Shift Native Graft (Full/R4 Step 1-2 -> Base Steps 3-8 @ CFG 1.0)
    8. `zimage_turbo_full_4s`  : Full Turbo 4-step stress test
    Scores CLIP-ViT-L/14, DINOv2 CLS/Patch diversity, LumStruct, lapRMS, and vsTeacher!
  Part C (Full 30-Block Empirical PR Atlas B00..B29 + 2D Spatial Basins + 5th-Family Zero-Hook DeTangle LoRAs):
    Captures all 30 blocks via `NextDiT` native `patches["double_block"]`, plots `exp40c_zimage_30block_pr_atlas.png`,
    compiles canonical `zimage_early_spatial_counterfactual.basin.safetensors` & `zimage_late_style_counterfactual.basin.safetensors`,
    renders live 4x4 2D Depth-Factorized Control Grids (s5001), AND compiles 5th-Family Zero-Hook DeTangle Kohya
    Basin LoRAs (~260 KB FP32 each!) via untouched `delta_surgery_seed.core.solve`, verified live with 0 hooks!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


PROMPTS = [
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
    (
        "cafe_sign",
        "A cozy sunlit Parisian corner cafe storefront with a crisp hand-lettered black chalkboard sidewalk sign reading "
        "'OPEN 24H' on the top line and 'FLAT WHITE $4.50' on the second line, beside potted lavender, brass bistro tables, "
        "warm morning sunbeams across cobblestones, 35mm street photograph, sharp focus.",
    ),
]
SEEDS_4 = [5001, 5002, 5003, 5004]
CORNERS_8 = [
    (-1.0, -1.0, -1.0), (-1.0, -1.0, +1.0), (-1.0, +1.0, -1.0), (-1.0, +1.0, +1.0),
    (+1.0, -1.0, -1.0), (+1.0, -1.0, +1.0), (+1.0, +1.0, -1.0), (+1.0, +1.0, +1.0),
]


def load_sharded_dir(tf_dir: Path) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for p in sorted(tf_dir.glob("*.safetensors")):
        sd.update(st.load_file(str(p), device="cpu"))
    return sd


def exact_svd_stats(W: torch.Tensor, device: torch.device) -> tuple[float, float, float, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact SVD on GPU via smaller-side Gram/SVD; returns (pr, e1, e4, e16, fnorm, U, S, Vh)."""
    M = W.to(device=device, dtype=torch.float32)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    s2 = S.double().pow(2)
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return 1.0, 1.0, 1.0, 1.0, 0.0, U.cpu(), S.cpu(), Vh.cpu()
    pr = float((tot * tot) / float((s2 * s2).sum().item()))
    e1 = float(s2[:1].sum().item() / tot)
    e4 = float(s2[:4].sum().item() / tot)
    e16 = float(s2[:16].sum().item() / tot)
    fnorm = math.sqrt(tot)
    return pr, e1, e4, e16, fnorm, U.cpu(), S.cpu(), Vh.cpu()


def load_detangle_core():
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from delta_surgery_seed import core as detangle_core
    return detangle_core


def solve_initial_a(H_target: torch.Tensor, Y_target: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    X = H_target.double()
    Y = Y_target.double()
    N, D = X.shape
    eps = ridge * float(X.square().sum()) / D
    if N < D:
        gram = X @ X.T + eps * torch.eye(N, dtype=torch.float64)
        A = torch.linalg.solve(gram, Y.T).T @ X
    else:
        gram = X.T @ X + eps * torch.eye(D, dtype=torch.float64)
        A = torch.linalg.solve(gram, (Y @ X).T).T
    return A


def calibrate_vec_through_gate(target_vec: torch.Tensor, gate_vec: torch.Tensor) -> tuple[torch.Tensor, float]:
    t = target_vec.float()
    g = gate_vec.float()
    g_rms = float(g.pow(2).mean().sqrt().item())
    eps = 0.25 * max(g_rms, 0.25)
    b_raw = t * (g / (g.pow(2) + eps * eps))
    eff = g * b_raw
    t_norm = float(t.norm().item())
    e_norm = float(eff.norm().item())
    if e_norm > 1e-8 and t_norm > 1e-8:
        b_cal = b_raw * (t_norm / e_norm)
        cos = float(F.cosine_similarity((g * b_cal).unsqueeze(0), t.unsqueeze(0)).item())
    else:
        b_cal = b_raw
        cos = 0.0
    return b_cal, cos


def timestep_embed_256(t_val: float, t_mlp0_w: torch.Tensor, t_mlp0_b: torch.Tensor, t_mlp2_w: torch.Tensor, t_mlp2_b: torch.Tensor) -> torch.Tensor:
    """Exact ComfyUI NextDiT TimestepEmbedder(output_size=256) evaluation for sigma in [0, 1]."""
    half = 128
    freqs = torch.exp(-math.log(10000.0) * torch.arange(0, half, dtype=torch.float32) / half)
    args = torch.tensor([t_val * 1000.0], dtype=torch.float32)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)  # [1, 256]
    h = F.silu(F.linear(emb, t_mlp0_w.float(), t_mlp0_b.float()))
    out = F.linear(h, t_mlp2_w.float(), t_mlp2_b.float())
    return out[0]  # [256]


def participation_ratio_cov(X: torch.Tensor) -> float:
    """X: [N, D] centered float64 matrix -> PR of covariance."""
    N = X.shape[0]
    if N <= 1:
        return 1.0
    G = (X @ X.T) / max(1, N - 1)
    eig = torch.linalg.eigvalsh(G).clamp(min=0.0)
    s1 = float(eig.sum().item())
    s2 = float((eig * eig).sum().item())
    return float((s1 * s1) / max(s2, 1e-18))


def spatial_pool_4x4(img_tok: torch.Tensor) -> torch.Tensor:
    """img_tok: [L, D] where L = H*W (e.g. 64*64=4096) -> [16, D] mean pooled 4x4."""
    L, D = img_tok.shape
    side = int(round(math.sqrt(L)))
    grid = img_tok[: side * side].view(side, side, D).permute(2, 0, 1).unsqueeze(0)  # [1, D, H, W]
    pooled = F.adaptive_avg_pool2d(grid, (4, 4)).squeeze(0).permute(1, 2, 0).reshape(16, D)
    return pooled


def plot_part_a_mi(mi_stats: dict, out_path: Path):
    blocks = list(range(30))
    projs = ["qkv", "out", "w1", "w2", "w3", "adaln"]
    cols = {"qkv": "#38bdf8", "out": "#818cf8", "w1": "#facc15", "w2": "#34d399", "w3": "#fb923c", "adaln": "#f43f5e"}

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes.flat:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    for p in projs:
        axes[0, 0].plot(blocks, [mi_stats["blocks"][b][p]["pr"] for b in blocks], label=p, color=cols[p], lw=2.0)
        axes[0, 1].plot(blocks, [mi_stats["blocks"][b][p]["e1"] * 100 for b in blocks], label=p, color=cols[p], lw=2.0)
        axes[1, 0].plot(blocks, [mi_stats["blocks"][b][p]["fnorm"] for b in blocks], label=p, color=cols[p], lw=2.0)

    axes[0, 0].set_title("Z-Image (6.15B Full-Wt Zero-Shift) · Effective Rank (PR) vs Depth")
    axes[0, 0].set_xlabel("Block Index (0..29)")
    axes[0, 0].set_ylabel("Participation Ratio (PR)")
    axes[0, 0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    axes[0, 1].set_title("Rank-1 Energy Fraction E@r1 (%) Across 30 Blocks")
    axes[0, 1].set_xlabel("Block Index (0..29)")
    axes[0, 1].set_ylabel("E@r1 (%)")
    axes[0, 1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    axes[1, 0].set_title("Full-Weight Delta Norm ||dW||_F Across 30 Blocks")
    axes[1, 0].set_xlabel("Block Index (0..29)")
    axes[1, 0].set_ylabel("Frobenius Norm")
    axes[1, 0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    # Panel 4: Zero-Shift AdaLN Step-1 (sigma=1.0) vs Late (sigma=0.2) Kick + Scale vs Gate Share
    s1_k = [mi_stats["adaln_kick"][b]["kick_s1"] for b in blocks]
    s02_k = [mi_stats["adaln_kick"][b]["kick_s02"] for b in blocks]
    sc_sh = [mi_stats["adaln_kick"][b]["scale_share"] * 100 for b in blocks]
    axes[1, 1].plot(blocks, s1_k, color="#f43f5e", lw=2.2, label="AdaLN ||d_mod(sigma=1.0)||")
    axes[1, 1].plot(blocks, s02_k, color="#38bdf8", lw=1.8, linestyle="--", label="AdaLN ||d_mod(sigma=0.2)||")
    ax2 = axes[1, 1].twinx()
    ax2.plot(blocks, sc_sh, color="#facc15", lw=1.5, alpha=0.85, label="Scale share (%)")
    ax2.set_ylabel("Scale share (%) [vs Gate]", color="#facc15")
    ax2.tick_params(axis="y", colors="#facc15", labelsize=8.5)
    axes[1, 1].set_title("Zero-Shift AdaLN Kick (sigma=1.0 vs 0.2) & Scale Share")
    axes[1, 1].set_xlabel("Block Index (0..29)")
    axes[1, 1].set_ylabel("Delta Modulation L2 Norm")
    axes[1, 1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="upper left")

    fig.suptitle("Exp 40A: 8th DiT Family — Z-Image (6.15B Full-Weight Zero-Shift S3-DiT) Exact BF16-BF16 MI", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_part_c_pr_atlas(atlas: dict, out_path: Path):
    blocks = list(range(30))
    ch_rat = [atlas["blocks"][b]["ch_pr_ratio"] for b in blocks]
    sp_rat = [atlas["blocks"][b]["sp_pr_ratio"] for b in blocks]
    g_sp = [atlas["blocks"][b]["gamma_sp_top1"] for b in blocks]
    g_ch = [atlas["blocks"][b]["gamma_ch_top1"] for b in blocks]

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    axes[0].axhline(1.0, color="#64748b", ls=":", lw=1.2)
    axes[0].plot(blocks, sp_rat, color="#34d399", lw=2.3, marker="o", ms=4, label="4x4 Spatial PR (Turbo / Base)")
    axes[0].plot(blocks, ch_rat, color="#38bdf8", lw=2.1, marker="s", ms=4, label="Channel PR (Turbo / Base)")
    axes[0].set_title("Z-Image 30-Block Empirical Participation-Ratio Collapse")
    axes[0].set_xlabel("Block Index (0..29)")
    axes[0].set_ylabel("PR_turbo / PR_base (lower = collapsed)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8.5)

    axes[1].axhline(0.0, color="#64748b", ls=":", lw=1.2)
    axes[1].plot(blocks, g_sp, color="#facc15", lw=2.3, marker="o", ms=4, label="Top-1 Spatial Suppression gamma_sp")
    axes[1].plot(blocks, g_ch, color="#fb7185", lw=2.1, marker="s", ms=4, label="Top-1 Channel Suppression gamma_ch")
    axes[1].set_title("Counterfactual Suppression Score gamma_k Across 30 Blocks")
    axes[1].set_xlabel("Block Index (0..29)")
    axes[1].set_ylabel("Suppression gamma (closer to 1 = suppressed)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8.5)

    fig.suptitle("Exp 40C: Z-Image (6.15B) Full 30-Block Counterfactual Empirical PR & Suppression Atlas", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp40_zimage_8th_family"
    img_dir = out_root / "images"
    grid_dir = out_root / "grids"
    out_root.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    grid_dir.mkdir(parents=True, exist_ok=True)

    lora_min_dir = models_root / "loras" / "z-image" / "minimal_r1"
    lora_min_dir.mkdir(parents=True, exist_ok=True)
    lora_bas_dir = models_root / "loras" / "z-image" / "basin_loras"
    lora_bas_dir.mkdir(parents=True, exist_ok=True)
    basins_dir = models_root / "loras" / "dials" / "basins"
    basins_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_model_advanced as n_adv
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")
    t_all = time.time()

    # =========================================================================
    # PART A: Exact BF16 - BF16 MI + Zero-Retraining R1 / R4 / R16 Extraction
    # =========================================================================
    print("=== Exp 40A: Loading Z-Image Base & Z-Image-Turbo (BF16 Diffusers Shards) ===")
    t0 = time.time()
    sd_base = load_sharded_dir(models_root / "diffusion_models" / "zimage" / "transformer")
    sd_turbo = load_sharded_dir(models_root / "diffusion_models" / "zimage-turbo" / "transformer")
    assert len(sd_base) == len(sd_turbo) == 521, f"Key mismatch: {len(sd_base)} vs {len(sd_turbo)}"
    print(f"Loaded both 6.15B BF16 state dicts ({len(sd_base)} keys each) in {time.time()-t0:.1f}s")

    mi_cache_path = out_root / "exp40_mi_full.json"
    r16_cache_path = lora_min_dir / "zimage_turbo_extracted_r16_bf16.safetensors"
    if mi_cache_path.is_file() and r16_cache_path.is_file():
        print("=== Exp 40A: Loaded cached MI summary & extracted R1/R4/R16 LoRAs from disk ===")
        mi_summary = json.loads(mi_cache_path.read_text())
        ext_sizes_mb = {int(k): v for k, v in mi_summary["extracted_sizes_mb"].items()}
        extracted = {r: st.load_file(str(lora_min_dir / f"zimage_turbo_extracted_r{r}_bf16.safetensors"), device="cpu") for r in (1, 4, 16)}
    else:
        # Compute exact timestep embeddings for sigma=1.0 and sigma=0.2 on Turbo's t_embedder
        emb_s1 = timestep_embed_256(
            1.0,
            sd_turbo["t_embedder.mlp.0.weight"], sd_turbo["t_embedder.mlp.0.bias"],
            sd_turbo["t_embedder.mlp.2.weight"], sd_turbo["t_embedder.mlp.2.bias"],
        )
        emb_s02 = timestep_embed_256(
            0.2,
            sd_turbo["t_embedder.mlp.0.weight"], sd_turbo["t_embedder.mlp.0.bias"],
            sd_turbo["t_embedder.mlp.2.weight"], sd_turbo["t_embedder.mlp.2.bias"],
        )

        mi_blocks = []
        adaln_kick = []
        extracted: dict[int, dict[str, torch.Tensor]] = {1: {}, 4: {}, 16: {}}

        def store_lora_ranks(comfy_base_key: str, U: torch.Tensor, S: torch.Tensor, Vh: torch.Tensor):
            for r in (1, 4, 16):
                rr = min(r, int(S.shape[0]))
                sq = torch.sqrt(S[:rr].clamp(min=0.0))
                B = (U[:, :rr] * sq[None, :]).to(torch.bfloat16).contiguous()
                A = (sq[:, None] * Vh[:rr, :]).to(torch.bfloat16).contiguous()
                extracted[r][f"diffusion_model.{comfy_base_key}.lora_B.weight"] = B
                extracted[r][f"diffusion_model.{comfy_base_key}.lora_A.weight"] = A
                extracted[r][f"diffusion_model.{comfy_base_key}.alpha"] = torch.tensor(float(rr), dtype=torch.float32)

        print("=== Exp 40A: Running Exact GPU SVD Across All 30 Blocks ===")
        t_svd = time.time()
        for b in range(30):
            bstat = {}
            dq = sd_turbo[f"layers.{b}.attention.to_q.weight"].float() - sd_base[f"layers.{b}.attention.to_q.weight"].float()
            dk = sd_turbo[f"layers.{b}.attention.to_k.weight"].float() - sd_base[f"layers.{b}.attention.to_k.weight"].float()
            dv = sd_turbo[f"layers.{b}.attention.to_v.weight"].float() - sd_base[f"layers.{b}.attention.to_v.weight"].float()
            dqkv = torch.cat([dq, dk, dv], dim=0)
            pr, e1, e4, e16, fn, U, S, Vh = exact_svd_stats(dqkv, device)
            bstat["qkv"] = {"pr": round(pr, 3), "e1": round(e1, 4), "e4": round(e4, 4), "e16": round(e16, 4), "fnorm": round(fn, 3)}
            store_lora_ranks(f"layers.{b}.attention.qkv", U, S, Vh)

            for pname, dkey, ckey in [
                ("out", f"layers.{b}.attention.to_out.0.weight", f"layers.{b}.attention.out"),
                ("w1", f"layers.{b}.feed_forward.w1.weight", f"layers.{b}.feed_forward.w1"),
                ("w2", f"layers.{b}.feed_forward.w2.weight", f"layers.{b}.feed_forward.w2"),
                ("w3", f"layers.{b}.feed_forward.w3.weight", f"layers.{b}.feed_forward.w3"),
                ("adaln", f"layers.{b}.adaLN_modulation.0.weight", f"layers.{b}.adaLN_modulation.0"),
            ]:
                dW = sd_turbo[dkey].float() - sd_base[dkey].float()
                pr, e1, e4, e16, fn, U, S, Vh = exact_svd_stats(dW, device)
                bstat[pname] = {"pr": round(pr, 3), "e1": round(e1, 4), "e4": round(e4, 4), "e16": round(e16, 4), "fnorm": round(fn, 3)}
                store_lora_ranks(ckey, U, S, Vh)

            dW_ad = sd_turbo[f"layers.{b}.adaLN_modulation.0.weight"].float() - sd_base[f"layers.{b}.adaLN_modulation.0.weight"].float()
            db_ad = sd_turbo[f"layers.{b}.adaLN_modulation.0.bias"].float() - sd_base[f"layers.{b}.adaLN_modulation.0.bias"].float()
            dm_s1 = F.linear(emb_s1, dW_ad, db_ad)
            dm_s02 = F.linear(emb_s02, dW_ad, db_ad)
            sc_msa, gt_msa, sc_mlp, gt_mlp = dm_s1.chunk(4, dim=0)
            sc_e = float(sc_msa.pow(2).sum().item() + sc_mlp.pow(2).sum().item())
            gt_e = float(gt_msa.pow(2).sum().item() + gt_mlp.pow(2).sum().item())
            adaln_kick.append({
                "block": b,
                "kick_s1": round(float(dm_s1.norm().item()), 4),
                "kick_s02": round(float(dm_s02.norm().item()), 4),
                "ratio_s1_s02": round(float(dm_s1.norm().item() / max(dm_s02.norm().item(), 1e-8)), 3),
                "scale_share": round(sc_e / max(sc_e + gt_e, 1e-12), 4),
                "scale_msa_share": round(float(sc_msa.pow(2).sum().item()) / max(sc_e + gt_e, 1e-12), 4),
                "scale_mlp_share": round(float(sc_mlp.pow(2).sum().item()) / max(sc_e + gt_e, 1e-12), 4),
            })
            mi_blocks.append(bstat)

            for dk_1d, ck_out in [
                (f"layers.{b}.adaLN_modulation.0.bias", f"layers.{b}.adaLN_modulation.0.diff_b"),
                (f"layers.{b}.attention.norm_q.weight", f"layers.{b}.attention.q_norm.diff"),
                (f"layers.{b}.attention.norm_k.weight", f"layers.{b}.attention.k_norm.diff"),
                (f"layers.{b}.attention_norm1.weight", f"layers.{b}.attention_norm1.diff"),
                (f"layers.{b}.attention_norm2.weight", f"layers.{b}.attention_norm2.diff"),
                (f"layers.{b}.ffn_norm1.weight", f"layers.{b}.ffn_norm1.diff"),
                (f"layers.{b}.ffn_norm2.weight", f"layers.{b}.ffn_norm2.diff"),
            ]:
                if dk_1d in sd_turbo and dk_1d in sd_base:
                    d1 = (sd_turbo[dk_1d].float() - sd_base[dk_1d].float()).to(torch.bfloat16).contiguous()
                    for r in (1, 4, 16):
                        extracted[r][f"diffusion_model.{ck_out}"] = d1

        for pref in ("noise_refiner.0", "noise_refiner.1", "context_refiner.0", "context_refiner.1"):
            dq = sd_turbo[f"{pref}.attention.to_q.weight"].float() - sd_base[f"{pref}.attention.to_q.weight"].float()
            dk = sd_turbo[f"{pref}.attention.to_k.weight"].float() - sd_base[f"{pref}.attention.to_k.weight"].float()
            dv = sd_turbo[f"{pref}.attention.to_v.weight"].float() - sd_base[f"{pref}.attention.to_v.weight"].float()
            _, _, _, _, _, U, S, Vh = exact_svd_stats(torch.cat([dq, dk, dv], dim=0), device)
            store_lora_ranks(f"{pref}.attention.qkv", U, S, Vh)
            for dsub, csub in [
                ("attention.to_out.0.weight", "attention.out"),
                ("feed_forward.w1.weight", "feed_forward.w1"),
                ("feed_forward.w2.weight", "feed_forward.w2"),
                ("feed_forward.w3.weight", "feed_forward.w3"),
                ("adaLN_modulation.0.weight", "adaLN_modulation.0"),
            ]:
                dk_f = f"{pref}.{dsub}"
                if dk_f in sd_turbo and dk_f in sd_base:
                    _, _, _, _, _, U, S, Vh = exact_svd_stats(sd_turbo[dk_f].float() - sd_base[dk_f].float(), device)
                    store_lora_ranks(f"{pref}.{csub}", U, S, Vh)
            for d1s, c1out in [
                ("adaLN_modulation.0.bias", "adaLN_modulation.0.diff_b"),
                ("attention.norm_q.weight", "attention.q_norm.diff"),
                ("attention.norm_k.weight", "attention.k_norm.diff"),
                ("attention_norm1.weight", "attention_norm1.diff"),
                ("attention_norm2.weight", "attention_norm2.diff"),
                ("ffn_norm1.weight", "ffn_norm1.diff"),
                ("ffn_norm2.weight", "ffn_norm2.diff"),
            ]:
                dk_f = f"{pref}.{d1s}"
                if dk_f in sd_turbo and dk_f in sd_base:
                    d1 = (sd_turbo[dk_f].float() - sd_base[dk_f].float()).to(torch.bfloat16).contiguous()
                    for r in (1, 4, 16):
                        extracted[r][f"diffusion_model.{pref}.{c1out}"] = d1

        for ck_out, dk_b in [
            ("final_layer.linear.diff", "all_final_layer.2-1.linear.weight"),
            ("final_layer.linear.diff_b", "all_final_layer.2-1.linear.bias"),
            ("final_layer.adaLN_modulation.1.diff", "all_final_layer.2-1.adaLN_modulation.1.weight"),
            ("final_layer.adaLN_modulation.1.diff_b", "all_final_layer.2-1.adaLN_modulation.1.bias"),
            ("x_embedder.diff", "all_x_embedder.2-1.weight"),
            ("x_embedder.diff_b", "all_x_embedder.2-1.bias"),
            ("x_pad_token.diff", "x_pad_token"),
            ("cap_embedder.0.diff", "cap_embedder.0.weight"),
            ("cap_embedder.1.diff", "cap_embedder.1.weight"),
            ("cap_embedder.1.diff_b", "cap_embedder.1.bias"),
            ("cap_pad_token.diff", "cap_pad_token"),
            ("t_embedder.mlp.0.diff", "t_embedder.mlp.0.weight"),
            ("t_embedder.mlp.0.diff_b", "t_embedder.mlp.0.bias"),
            ("t_embedder.mlp.2.diff", "t_embedder.mlp.2.weight"),
            ("t_embedder.mlp.2.diff_b", "t_embedder.mlp.2.bias"),
        ]:
            if dk_b in sd_turbo and dk_b in sd_base:
                d_aux = (sd_turbo[dk_b].float() - sd_base[dk_b].float()).to(torch.bfloat16).contiguous()
                for r in (1, 4, 16):
                    extracted[r][f"diffusion_model.{ck_out}"] = d_aux

        ext_sizes_mb = {}
        for r in (1, 4, 16):
            ep = lora_min_dir / f"zimage_turbo_extracted_r{r}_bf16.safetensors"
            st.save_file(extracted[r], str(ep), metadata={"source": "zimage-turbo minus zimage-base", "rank": str(r), "method": "zero_retraining_svd"})
            ext_sizes_mb[r] = round(ep.stat().st_size / (1024 * 1024), 2)
            print(f"  Exported {ep.name}: {ext_sizes_mb[r]:.2f} MB ({12300.0 / ext_sizes_mb[r]:.0f}x smaller than 12.3 GB)")

        early_b = range(0, 15)
        late_b = range(15, 30)
        mi_summary = {
            "svd_time_s": round(time.time() - t_svd, 1),
            "extracted_sizes_mb": ext_sizes_mb,
            "early_mean_pr": {p: round(float(np.mean([mi_blocks[b][p]["pr"] for b in early_b])), 2) for p in ("qkv", "out", "w1", "w2", "w3", "adaln")},
            "late_mean_pr": {p: round(float(np.mean([mi_blocks[b][p]["pr"] for b in late_b])), 2) for p in ("qkv", "out", "w1", "w2", "w3", "adaln")},
            "late_mean_e1": {p: round(float(np.mean([mi_blocks[b][p]["e1"] for b in late_b])), 4) for p in ("qkv", "out", "w1", "w2", "w3", "adaln")},
            "late_mean_e16": {p: round(float(np.mean([mi_blocks[b][p]["e16"] for b in late_b])), 4) for p in ("qkv", "out", "w1", "w2", "w3", "adaln")},
            "peak_adaln_kick_block": int(np.argmax([x["kick_s1"] for x in adaln_kick])),
            "peak_adaln_kick_depth_pct": round(100.0 * (int(np.argmax([x["kick_s1"] for x in adaln_kick])) + 1) / 30.0, 1),
            "mean_scale_share_late": round(float(np.mean([adaln_kick[b]["scale_share"] for b in late_b])), 4),
            "mean_s1_vs_s02_ratio_late": round(float(np.mean([adaln_kick[b]["ratio_s1_s02"] for b in late_b])), 3),
            "blocks": mi_blocks,
            "adaln_kick": adaln_kick,
        }
        print("Exp 40A Summary:", json.dumps({k: v for k, v in mi_summary.items() if k not in ("blocks", "adaln_kick")}, indent=2))
        mi_cache_path.write_text(json.dumps(mi_summary, indent=2))
        plot_part_a_mi(mi_summary, out_root / "exp40a_zimage_8th_family_mi.png")

    # =========================================================================
    # PART B: Live 1024x1024 8-Arm Showdown (Base vs Turbo vs Extracted R1/R4/R16 vs Native Graft!)
    # =========================================================================
    print("\n=== Exp 40B: Encoding Prompts with Qwen3-4B (Z-Image) ===")
    te_path = str(models_root / "text_encoders" / "z_qwen_3_4b.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LUMINA2)
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in PROMPTS}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "ae.safetensors")))

    def apply_shift(mp, shift=3.0):
        return n_adv.ModelSamplingAuraFlow().patch_aura(mp.clone(), shift)[0]

    print("=== Loading Z-Image Base & Turbo into ComfyUI NextDiT ===")
    m_base = apply_shift(comfy.sd.load_diffusion_model_state_dict(sd_base), shift=3.0)
    m_turbo = apply_shift(comfy.sd.load_diffusion_model_state_dict(sd_turbo), shift=3.0)
    del sd_base, sd_turbo
    gc.collect()

    def sample_zimage(mp, pos, neg, seed: int, steps: int, cfg: float) -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 16, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = comfy.sample.sample(
                mp, noise, steps, cfg, "euler", "simple", pos, neg, lat,
                denoise=1.0, disable_noise=False, start_step=None, last_step=None,
                force_full_denoise=True, noise_mask=None, callback=None, disable_pbar=True, seed=seed,
            )
            dt = time.time() - t0
            dec = vae.decode(out)
        arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr), dt

    def sample_zimage_graft(mp_s1, mp_rest, pos, neg, seed: int, steps: int = 8, switch_step: int = 2, cfg_rest: float = 1.0) -> tuple[Image.Image, float]:
        """Two-stage Zero-Shift Native Graft: Turbo for Steps 0..switch_step-1, Pure Base for Steps switch_step..steps."""
        lat = torch.zeros((1, 16, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            mid = comfy.sample.sample(
                mp_s1, noise, steps, 1.0, "euler", "simple", pos, neg, lat,
                denoise=1.0, disable_noise=False, start_step=0, last_step=switch_step,
                force_full_denoise=False, noise_mask=None, callback=None, disable_pbar=True, seed=seed,
            )
            out = comfy.sample.sample(
                mp_rest, torch.zeros_like(lat), steps, cfg_rest, "euler", "simple", pos, neg, mid,
                denoise=1.0, disable_noise=True, start_step=switch_step, last_step=steps,
                force_full_denoise=True, noise_mask=None, callback=None, disable_pbar=True, seed=seed,
            )
            dt = time.time() - t0
            dec = vae.decode(out)
        arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(arr), dt

    def build_patched_ext(r: int):
        mp, _ = comfy.sd.load_lora_for_models(m_base.clone(), None, extracted[r], 1.0, 0.0)
        return mp

    arm_specs = [
        ("zimage_base_25s",      "25s Base Teacher (CFG 4.0)",     "base25", None),
        ("zimage_turbo_full_8s", "12.3 GB Full Turbo (8s)",        "turbo8", None),
        ("zimage_base_8s_nolora","Base Alone (8s CFG 1 Control)",  "base8",  None),
        ("zimage_ext_r1_8s",     f"{ext_sizes_mb[1]:.1f}MB Ext R1 (0 retrain!)", "ext", 1),
        ("zimage_ext_r4_8s",     f"{ext_sizes_mb[4]:.1f}MB Ext R4",              "ext", 4),
        ("zimage_ext_r16_8s",    f"{ext_sizes_mb[16]:.1f}MB Ext R16",            "ext", 16),
        ("zimage_graft_r4_8s",   "8s Graft (R4 S1-2->Base CFG 2.5)", "graft", 4),
        ("zimage_graft_full_8s", "8s Full Native Graft (Turbo S1-2->Base)", "graft_full", None),
        ("zimage_turbo_full_4s", "12.3 GB Full Turbo (4s Stress)", "turbo4", None),
    ]

    arm_imgs: dict[str, dict[str, list[Image.Image]]] = {a[0]: {pk: [] for pk, _ in PROMPTS} for a in arm_specs}
    arm_times: dict[str, list[float]] = {a[0]: [] for a in arm_specs}

    for ak, albl, kind, rval in arm_specs:
        print(f"\n--- Exp 40B Arm: {ak} ({albl}) ---")
        all_cached = all((img_dir / f"{ak}__{pk}__s{sd}.jpg").is_file() for pk, _ in PROMPTS for sd in SEEDS_4)
        if all_cached:
            for pk, _ in PROMPTS:
                for sd in SEEDS_4:
                    arm_imgs[ak][pk].append(Image.open(img_dir / f"{ak}__{pk}__s{sd}.jpg").convert("RGB"))
            arm_times[ak].append(0.0)
            print(f"  [{ak}] loaded 12 cached images from disk")
            continue
        mp_cur = None
        if kind == "base25" or kind == "base8":
            mp_cur = m_base
        elif kind in ("turbo8", "turbo4", "graft_full"):
            mp_cur = m_turbo
        elif kind == "ext":
            mp_cur = build_patched_ext(rval)
        elif kind == "graft":
            mp_cur = build_patched_ext(rval)

        for pk, _ in PROMPTS:
            for sd in SEEDS_4:
                ip = img_dir / f"{ak}__{pk}__s{sd}.jpg"
                if kind == "base25":
                    im, dt = sample_zimage(mp_cur, conds[pk], neg_cond, sd, 25, 4.0)
                elif kind == "base8":
                    im, dt = sample_zimage(mp_cur, conds[pk], neg_cond, sd, 8, 1.0)
                elif kind == "turbo8":
                    im, dt = sample_zimage(mp_cur, conds[pk], neg_cond, sd, 8, 1.0)
                elif kind == "turbo4":
                    im, dt = sample_zimage(mp_cur, conds[pk], neg_cond, sd, 4, 1.0)
                elif kind == "ext":
                    im, dt = sample_zimage(mp_cur, conds[pk], neg_cond, sd, 8, 1.0)
                elif kind == "graft":
                    im, dt = sample_zimage_graft(mp_cur, m_base, conds[pk], neg_cond, sd, steps=8, switch_step=2, cfg_rest=2.5)
                elif kind == "graft_full":
                    im, dt = sample_zimage_graft(m_turbo, m_base, conds[pk], neg_cond, sd, steps=8, switch_step=2, cfg_rest=3.0)
                im.save(ip, quality=92)
                arm_imgs[ak][pk].append(im)
                arm_times[ak].append(dt)
        print(f"  [{ak}] avg {np.mean(arm_times[ak]):.2f} s/img")
        if kind in ("ext", "graft"):
            del mp_cur
            mm.unload_all_models()
            mm.soft_empty_cache()

    # Build Part B contact sheets
    for pk, _ in PROMPTS:
        rows = [arm_imgs[ak][pk] for ak, _, _, _ in arm_specs]
        r_lbls = [f"{albl}\n({np.mean(arm_times[ak]):.2f}s)" for ak, albl, _, _ in arm_specs]
        c_lbls = [f"s{sd}" for sd in SEEDS_4]
        make_contact_sheet(
            rows, r_lbls, c_lbls,
            out_root / f"exp40b_zimage_{pk}_compare.jpg",
            tile_size=320,
            title=f"Exp 40B: Z-Image (6.15B Full-Wt Zero-Shift) — {pk} (1024x1024)",
        )

    # =========================================================================
    # PART C: Full 30-Block Empirical PR Atlas + 2D Spatial Basins + 5th-Family Zero-Hook DeTangle LoRAs!
    # =========================================================================
    print("\n=== Exp 40C-1: Full 30-Block Empirical PR & Counterfactual Suppression Atlas (16 Seeds) ===")
    t_c1 = time.time()
    n_cal_seeds = 16
    cal_seeds = [7001 + i for i in range(n_cal_seeds)]
    cal_prompts = ["beach", "clockmaker"]  # 2 prompts x 8 seeds each = 16 trajectories (balanced)

    def capture_30blocks(mp, step_idx_target: int, steps: int, cfg: float) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Returns {block: (ch [N, 3840], sp [N, 16, 3840])} at target step index across 16 cal trajectories."""
        ch_buf = {b: [] for b in range(30)}
        sp_buf = {b: [] for b in range(30)}
        cur_step = [0]
        cur_traj = [0]

        def make_hook():
            def _patch(kwargs):
                b = int(kwargs["block_index"])
                if cur_step[0] == step_idx_target and len(ch_buf[b]) <= cur_traj[0]:
                    img = kwargs["img"]  # [B, L, D] — take first/conditional pass only (guards CFG>1!)
                    t0 = img[0].detach().float()
                    ch_buf[b].append(t0.mean(dim=0).cpu())
                    sp_buf[b].append(spatial_pool_4x4(t0).cpu())
                return {}
            return _patch

        mp_h = mp.clone()
        mp_h.set_model_patch(make_hook(), "double_block")

        for idx, sd in enumerate(cal_seeds):
            cur_traj[0] = idx
            pk = cal_prompts[idx % len(cal_prompts)]
            lat = torch.zeros((1, 16, 128, 128), dtype=torch.float32)
            noise = comfy.sample.prepare_noise(lat, sd, None)
            cur_step[0] = 0

            def _cb(step, x0, x, total_steps):
                cur_step[0] = step + 1

            with torch.inference_mode():
                comfy.sample.sample(
                    mp_h, noise, steps, cfg, "euler", "simple", conds[pk], neg_cond, lat,
                    denoise=1.0, disable_noise=False, start_step=0, last_step=step_idx_target + 1,
                    force_full_denoise=False, noise_mask=None, callback=_cb, disable_pbar=True, seed=sd,
                )
        return {b: (torch.stack(ch_buf[b], dim=0), torch.stack(sp_buf[b], dim=0)) for b in range(30)}

    # Teacher at early commitment (step 4 of 25, sigma ~0.82) vs Student Turbo at Step 1 (step 0 of 8, sigma=1.0)
    base_acts = capture_30blocks(m_base, step_idx_target=4, steps=25, cfg=4.0)
    turbo_acts = capture_30blocks(m_turbo, step_idx_target=0, steps=8, cfg=1.0)

    atlas_blocks = []
    basis_by_block = {}
    for b in range(30):
        Xb_ch, Xb_sp = base_acts[b]     # [16, D], [16, 16, D]
        Xt_ch, Xt_sp = turbo_acts[b]
        # Within-prompt centering (group 0 = even indices, group 1 = odd indices)
        Xb_ch_c = Xb_ch.double().clone()
        Xt_ch_c = Xt_ch.double().clone()
        Xb_sp_c = Xb_sp.double().reshape(n_cal_seeds, -1).clone()
        Xt_sp_c = Xt_sp.double().reshape(n_cal_seeds, -1).clone()
        for g in (0, 1):
            Xb_ch_c[g::2] -= Xb_ch_c[g::2].mean(dim=0, keepdim=True)
            Xt_ch_c[g::2] -= Xt_ch_c[g::2].mean(dim=0, keepdim=True)
            Xb_sp_c[g::2] -= Xb_sp_c[g::2].mean(dim=0, keepdim=True)
            Xt_sp_c[g::2] -= Xt_sp_c[g::2].mean(dim=0, keepdim=True)

        pr_b_ch = participation_ratio_cov(Xb_ch_c)
        pr_t_ch = participation_ratio_cov(Xt_ch_c)
        pr_b_sp = participation_ratio_cov(Xb_sp_c)
        pr_t_sp = participation_ratio_cov(Xt_sp_c)

        # Counterfactual shift & suppression score gamma_k along top base axes
        d_ch = (Xt_ch - Xb_ch).double()
        mu_ch = d_ch.mean(dim=0)
        dt_ch = d_ch - mu_ch[None, :]
        _, S_ch, Vh_ch = torch.linalg.svd(Xb_ch_c, full_matrices=False)
        proj_b_ch = Xb_ch_c @ Vh_ch[:6].T
        proj_d_ch = dt_ch @ Vh_ch[:6].T
        gam_ch = [float(-(proj_b_ch[:, k] * proj_d_ch[:, k]).mean() / max(float((proj_b_ch[:, k] ** 2).mean()), 1e-12)) for k in range(6)]

        d_sp = (Xt_sp - Xb_sp).double().reshape(n_cal_seeds, -1)
        mu_sp = d_sp.mean(dim=0)
        dt_sp = d_sp - mu_sp[None, :]
        _, S_sp, Vh_sp = torch.linalg.svd(Xb_sp_c, full_matrices=False)
        proj_b_sp = Xb_sp_c @ Vh_sp[:6].T
        proj_d_sp = dt_sp @ Vh_sp[:6].T
        gam_sp = [float(-(proj_b_sp[:, k] * proj_d_sp[:, k]).mean() / max(float((proj_b_sp[:, k] ** 2).mean()), 1e-12)) for k in range(6)]

        # Orthogonalize top-6 basis vectors against mean shift mu!
        mu_ch_n = mu_ch / max(float(mu_ch.norm()), 1e-12)
        V_ch = Vh_ch[:6].clone()
        for k in range(6):
            v = V_ch[k] - torch.dot(V_ch[k], mu_ch_n) * mu_ch_n
            for j in range(k):
                v = v - torch.dot(v, V_ch[j]) * V_ch[j]
            V_ch[k] = v / max(float(v.norm()), 1e-12)
        std_ch = (S_ch[:6] / math.sqrt(max(1, n_cal_seeds - 2))).float()

        mu_sp_n = mu_sp / max(float(mu_sp.norm()), 1e-12)
        V_sp = Vh_sp[:6].clone()
        for k in range(6):
            v = V_sp[k] - torch.dot(V_sp[k], mu_sp_n) * mu_sp_n
            for j in range(k):
                v = v - torch.dot(v, V_sp[j]) * V_sp[j]
            V_sp[k] = v / max(float(v.norm()), 1e-12)
        std_sp = (S_sp[:6] / math.sqrt(max(1, n_cal_seeds - 2))).float()

        basis_by_block[b] = {
            "basis_ch": V_ch.float().contiguous(),
            "std_ch": std_ch.contiguous(),
            "basis_sp": V_sp.float().reshape(6, 16, 3840).contiguous(),
            "std_sp": std_sp.contiguous(),
            "max_cos_mu": float(max(abs(float(torch.dot(V_sp[k], mu_sp_n))) for k in range(6))),
        }
        atlas_blocks.append({
            "block": b,
            "pr_base_ch": round(pr_b_ch, 3), "pr_turbo_ch": round(pr_t_ch, 3), "ch_pr_ratio": round(pr_t_ch / max(pr_b_ch, 1e-6), 4),
            "pr_base_sp": round(pr_b_sp, 3), "pr_turbo_sp": round(pr_t_sp, 3), "sp_pr_ratio": round(pr_t_sp / max(pr_b_sp, 1e-6), 4),
            "gamma_ch_top1": round(gam_ch[0], 4), "gamma_sp_top1": round(gam_sp[0], 4),
        })

    atlas_summary = {
        "capture_s": round(time.time() - t_c1, 1),
        "min_sp_pr_block": int(np.argmin([x["sp_pr_ratio"] for x in atlas_blocks])),
        "min_sp_pr_ratio": float(min(x["sp_pr_ratio"] for x in atlas_blocks)),
        "max_gamma_sp_block": int(np.argmax([x["gamma_sp_top1"] for x in atlas_blocks])),
        "blocks": atlas_blocks,
    }
    print("Exp 40C-1 PR Atlas:", {k: v for k, v in atlas_summary.items() if k != "blocks"})
    plot_part_c_pr_atlas(atlas_summary, out_root / "exp40c_zimage_30block_pr_atlas.png")

    # Export canonical `dials_basin_v1` files (Early B4+6+8 & Late B20+23+26)
    EARLY_BLKS = [4, 6, 8]
    LATE_BLKS = [20, 23, 26]

    def export_basin(blks: list[int], fname: str):
        tensors = {}
        for b in blks:
            tensors[f"b{b}.basis_ch"] = basis_by_block[b]["basis_ch"]
            tensors[f"b{b}.std_ch"] = basis_by_block[b]["std_ch"]
            tensors[f"b{b}.basis_sp"] = basis_by_block[b]["basis_sp"]
            tensors[f"b{b}.std_sp"] = basis_by_block[b]["std_sp"]
        meta = {
            "format": "dials_basin_v1",
            "model_family": "Z-Image",
            "blocks": json.dumps(blks),
            "grid": "4",
            "dim": "3840",
            "k_ch": "6",
            "k_sp": "6",
        }
        st.save_file(tensors, str(basins_dir / fname), metadata=meta)

    export_basin(EARLY_BLKS, "zimage_early_spatial_counterfactual.basin.safetensors")
    export_basin(LATE_BLKS, "zimage_late_style_counterfactual.basin.safetensors")

    # Live 4x4 2D Depth-Factorized Control Grid (Early B4+6+8 x Late B20+23+26 on Full Turbo, locked seed s5001!)
    print("\n=== Exp 40C-2: Live 4x4 2D Orthogonal Depth-Factorized Control Grid (Z-Image Turbo, s5001) ===")
    def make_zimage_steerer(early_c: tuple[float, float, float], late_c: tuple[float, float, float], s_early=1.2, s_late=1.6, gate_steps=1):
        """Step-1 bilinear 4x4 spatial steering on NextDiT double_block."""
        steered_early = {b: sum(early_c[k] * basis_by_block[b]["std_sp"][k] * basis_by_block[b]["basis_sp"][k] for k in range(3)) for b in EARLY_BLKS}
        steered_late = {b: sum(late_c[k] * basis_by_block[b]["std_sp"][k] * basis_by_block[b]["basis_sp"][k] for k in range(3)) for b in LATE_BLKS}
        scale_e = s_early / math.sqrt(len(EARLY_BLKS))
        scale_l = s_late / math.sqrt(len(LATE_BLKS))

        def _patch(kwargs):
            opts = kwargs.get("transformer_options", {})
            sig = opts.get("sigmas")
            if sig is not None and float(sig[0].item()) < 0.90:
                return {}
            b = int(kwargs["block_index"])
            if b in steered_early:
                delta_grid = steered_early[b] * scale_e
            elif b in steered_late:
                delta_grid = steered_late[b] * scale_l
            else:
                return {}
            img = kwargs["img"]  # [B, L, D]
            B, L, D = img.shape
            side = int(round(math.sqrt(L)))
            d4 = delta_grid.to(device=img.device, dtype=img.dtype).view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
            dup = F.interpolate(d4, size=(side, side), mode="bilinear", align_corners=False)
            dup = dup.squeeze(0).permute(1, 2, 0).reshape(1, side * side, D)
            out = img.clone()
            out[:, : side * side, :] = out[:, : side * side, :] + dup
            return {"img": out}
        return _patch

    row_corners = [("c0", (-1.0, -1.0, -1.0)), ("c2", (-1.0, +1.0, -1.0)), ("c6", (+1.0, +1.0, -1.0)), ("c7", (+1.0, +1.0, +1.0))]
    col_corners = [("c0", (-1.0, -1.0, -1.0)), ("c1", (-1.0, -1.0, +1.0)), ("c3", (-1.0, +1.0, +1.0)), ("c7", (+1.0, +1.0, +1.0))]
    grid2d_imgs = {}
    for pk in ("beach", "clockmaker"):
        rows_im = []
        for rname, rc in row_corners:
            row_im = []
            for cname, cc in col_corners:
                mp_g = m_turbo.clone()
                mp_g.set_model_patch(make_zimage_steerer(rc, cc, s_early=1.2, s_late=1.6), "double_block")
                im, _ = sample_zimage(mp_g, conds[pk], neg_cond, 5001, 8, 1.0)
                im.save(grid_dir / f"zimage_2d_{pk}_{rname}_{cname}.jpg", quality=92)
                row_im.append(im)
            rows_im.append(row_im)
        grid2d_imgs[pk] = rows_im
        make_contact_sheet(
            rows_im,
            [f"Early B4/6/8 {r}" for r, _ in row_corners],
            [f"Late B20/23/26 {c}" for c, _ in col_corners],
            out_root / f"exp40c_zimage_2d_grid_{pk}.jpg",
            tile_size=320,
            title=f"Exp 40C: Z-Image 4x4 2D Orthogonal Depth Grid ({pk}, s5001, 8 NFEs)",
        )

    # =========================================================================
    # PART C-3: 5th-Family Zero-Hook DeTangle Kohya Basin LoRAs (B20, B23, B26 feed_forward.w2!)
    # =========================================================================
    print("\n=== Exp 40C-3: Compiling 5th-Family Zero-Hook DeTangle Kohya Basin LoRAs (B20, B23, B26) ===")
    detangle_core = load_detangle_core()
    # Capture feed_forward.w2 inputs on Step 1 (Xt) vs Steps 2-8 (Xc) AND ffn_norm2 * tanh(gate_mlp) gain!
    cap_H_s1 = {b: [] for b in LATE_BLKS}
    cap_H_late = {b: [] for b in LATE_BLKS}
    cap_gate = {b: [] for b in LATE_BLKS}
    cur_step_cap = [0]
    hooks = []
    dm = m_turbo.model.diffusion_model

    for b in LATE_BLKS:
        blk = dm.layers[b]

        def _make_w2_hook(bi):
            def _hk(mod, inp, out):
                h = inp[0][0].detach().float()  # [L_all, D_ffn]
                # Pool 16 random/spatial tokens -> compact [16, D_ffn] per forward
                L_tot = h.shape[0]
                img_h = h[-4096:] if L_tot >= 4096 else h
                pooled = spatial_pool_4x4(img_h).cpu()
                if cur_step_cap[0] == 0:
                    cap_H_s1[bi].append(pooled)
                else:
                    cap_H_late[bi].append(pooled)
            return _hk

        def _make_ad_hook(bi, norm_w):
            def _hk(mod, inp, out):
                if cur_step_cap[0] == 0:
                    _, _, _, g_mlp = out[0].detach().float().chunk(4, dim=-1)
                    eff_g = torch.tanh(g_mlp) * norm_w.to(g_mlp.device).float()
                    cap_gate[bi].append(eff_g.cpu())
            return _hk

        hooks.append(blk.feed_forward.w2.register_forward_hook(_make_w2_hook(b)))
        hooks.append(blk.adaLN_modulation.register_forward_hook(_make_ad_hook(b, blk.ffn_norm2.weight.detach())))

    for idx in range(8):
        pk = cal_prompts[idx % len(cal_prompts)]
        sd = 8001 + idx
        lat = torch.zeros((1, 16, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, sd, None)
        cur_step_cap[0] = 0

        def _cb_c(step, x0, x, total_steps):
            cur_step_cap[0] = step + 1

        with torch.inference_mode():
            comfy.sample.sample(
                m_turbo, noise, 8, 1.0, "euler", "simple", conds[pk], neg_cond, lat,
                denoise=1.0, disable_noise=False, start_step=None, last_step=None,
                force_full_denoise=True, noise_mask=None, callback=_cb_c, disable_pbar=True, seed=sd,
            )
    for h in hooks:
        h.remove()

    det_stats = {}
    lora_det_sds = []
    lora_unreg_sds = []
    for k_axis in range(3):
        sd_det = {}
        sd_unreg = {}
        for b in LATE_BLKS:
            H_s1 = torch.cat(cap_H_s1[b], dim=0)     # [8*16=128, D_ffn]
            H_lt = torch.cat(cap_H_late[b], dim=0)   # [8*7*16=896, D_ffn]
            g_med = torch.stack(cap_gate[b], dim=0).median(dim=0).values  # [3840]
            # Split train (first 6 trajectories) vs heldout (last 2 trajectories)
            H_s1_tr, H_s1_ho = H_s1[:96], H_s1[96:]
            H_lt_tr, H_lt_ho = H_lt[:672], H_lt[672:]

            # Target vector at block b for axis k_axis (rank 2: channel + spatial mean -> or rank 2 via SVD of 4x4 grid!)
            # Factor the [16, 3840] spatial pattern into rank-2 (U_sp [16, 2], V_sp [2, 3840])!
            pat = (basis_by_block[b]["std_sp"][k_axis] * basis_by_block[b]["basis_sp"][k_axis]).float()  # [16, 3840]
            U_p, S_p, Vh_p = torch.linalg.svd(pat, full_matrices=False)
            r_use = 2
            # Calibrate each right singular vector through ffn_norm2 * tanh(gate_mlp)
            B_cols = []
            cos_list = []
            for ri in range(r_use):
                b_cal, c_g = calibrate_vec_through_gate(Vh_p[ri] * S_p[ri], g_med)
                B_cols.append(b_cal)
                cos_list.append(c_g)
            B_mat = torch.stack(B_cols, dim=1)  # [3840, 2]
            # Target activations Y_target [2, N_tr] repeated across 6 trajectories
            Y_tr = U_p[:, :r_use].T.repeat(1, 6)  # [2, 96]

            A_unreg = solve_initial_a(H_s1_tr, Y_tr, ridge=1e-2)  # [2, D_ffn] float64
            # Call UNTOUCHED DeTangle closed-form solver!
            A_det_d, _info = detangle_core.solve(
                A_unreg, H_lt_tr.double(), H_s1_tr.double(), mu=0.5, ridge=1e-2, center="zero", method="auto"
            )
            A_det = A_det_d.float()
            A_un_f = A_unreg.float()

            # Held-out self-gating metrics
            m_e = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_s1_ho.double())
            m_l = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_lt_ho.double())

            def _res_rms(Am, Xm):
                out_t = ((Xm.double() @ Am.T) @ B_mat.double().T) * g_med.double().unsqueeze(0)
                return float(out_t.pow(2).mean().sqrt().item())

            u_e, u_l = _res_rms(A_unreg, H_s1_ho), _res_rms(A_unreg, H_lt_ho)
            d_e, d_l = _res_rms(A_det_d, H_s1_ho), _res_rms(A_det_d, H_lt_ho)
            det_stats[f"b{b}_k{k_axis+1}"] = {
                "gate_cos": round(float(np.mean(cos_list)), 4),
                "target_retention": round(float(m_e["retained"]), 4),
                "target_cos": round(float(m_e["cosine"]), 4),
                "late_retention": round(float(m_l["retained"]), 4),
                "late_silencing_x": round(u_l / max(d_l, 1e-12), 2),
                "snr_before": round(u_e / max(u_l, 1e-12), 2),
                "snr_after": round(d_e / max(d_l, 1e-12), 2),
            }

            pfx = f"diffusion_model.layers.{b}.feed_forward.w2"
            sd_det[f"{pfx}.lora_A.weight"] = A_det.contiguous()
            sd_det[f"{pfx}.lora_B.weight"] = B_mat.float().contiguous()
            sd_det[f"{pfx}.alpha"] = torch.tensor(float(r_use), dtype=torch.float32)

            sd_unreg[f"{pfx}.lora_A.weight"] = A_un_f.contiguous()
            sd_unreg[f"{pfx}.lora_B.weight"] = B_mat.float().contiguous()
            sd_unreg[f"{pfx}.alpha"] = torch.tensor(float(r_use), dtype=torch.float32)

        lp = lora_bas_dir / f"zimage_detangle_basin_{k_axis+1}_r2_fp32.safetensors"
        st.save_file(sd_det, str(lp), metadata={"family": "Z-Image", "axis": str(k_axis + 1), "rank": "2"})
        lora_det_sds.append(sd_det)
        lora_unreg_sds.append(sd_unreg)

    det_kb = round((lora_bas_dir / "zimage_detangle_basin_1_r2_fp32.safetensors").stat().st_size / 1024.0, 1)
    print(f"Exported 3 Z-Image Zero-Hook DeTangle Kohya Basin LoRAs ({det_kb:.1f} KB FP32 each)!")
    print("Held-out Self-Gating:", json.dumps(det_stats, indent=2))

    # Live 8-corner proof (0 hooks!) on s5001 Beach & Clockmaker: Unreg vs DeTangle 0-Hook vs Explicit Residual!
    det_live_imgs = {pk: {"unreg_all8": [], "detangle_all8_0hooks": [], "residual_ref": []} for pk in ("beach", "clockmaker")}
    for pk in ("beach", "clockmaker"):
        for ci, cvec in enumerate(CORNERS_8):
            # 1. Unreg all 8 steps
            mp_u = m_turbo.clone()
            for ki, sgn in enumerate(cvec):
                mp_u, _ = comfy.sd.load_lora_for_models(mp_u, None, lora_unreg_sds[ki], float(sgn * 1.5), 0.0)
            im_u, _ = sample_zimage(mp_u, conds[pk], neg_cond, 5001, 8, 1.0)
            det_live_imgs[pk]["unreg_all8"].append(im_u)

            # 2. DeTangle 0-Hook all 8 steps (vanilla load_lora_for_models!)
            mp_d = m_turbo.clone()
            for ki, sgn in enumerate(cvec):
                mp_d, _ = comfy.sd.load_lora_for_models(mp_d, None, lora_det_sds[ki], float(sgn * 1.5), 0.0)
            im_d, _ = sample_zimage(mp_d, conds[pk], neg_cond, 5001, 8, 1.0)
            im_d.save(grid_dir / f"zimage_detangle_{pk}_c{ci}.jpg", quality=92)
            det_live_imgs[pk]["detangle_all8_0hooks"].append(im_d)

            # 3. Explicit Step-1 Residual Ref (Late B20+23+26)
            mp_r = m_turbo.clone()
            mp_r.set_model_patch(make_zimage_steerer((0, 0, 0), cvec, s_early=0.0, s_late=1.6), "double_block")
            im_r, _ = sample_zimage(mp_r, conds[pk], neg_cond, 5001, 8, 1.0)
            det_live_imgs[pk]["residual_ref"].append(im_r)

        make_contact_sheet(
            [det_live_imgs[pk]["unreg_all8"], det_live_imgs[pk]["detangle_all8_0hooks"], det_live_imgs[pk]["residual_ref"]],
            ["Unreg Kohya LoRAs (all 8s)", f"DeTangle {det_kb:.0f}KB (ALL 8s, 0 HOOKS!)", "Explicit Step-1 Residual Ref"],
            [f"c{i}" for i in range(8)],
            out_root / f"exp40c_zimage_detangle_8corners_{pk}.jpg",
            tile_size=280,
            title=f"Exp 40C: 5th-Family Z-Image Zero-Hook DeTangle LoRAs ({pk}, s5001, 8 NFEs)",
        )

    # Unload diffusion models before scoring CLIP + DINOv2
    del m_base, m_turbo, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING: CLIP-ViT-L/14 + DINOv2 across Part B & Part C
    # =========================================================================
    print("\n=== Scoring Exp 40B & 40C with CLIP-ViT-L/14 + DINOv2 ===")
    dino = DinoScorer(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    prompt_map = dict(PROMPTS)

    def clip_score_imgs(imgs: list[Image.Image], text: str) -> float:
        inp = clip_proc(text=[text], images=imgs, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.inference_mode():
            out = clip_model(**inp)
            return float(out.logits_per_image.mean().item())

    # Precompute teacher DINO embeddings
    tea_cls = {pk: dino.embed_cls_and_patches(arm_imgs["zimage_base_25s"][pk])[0] for pk, _ in PROMPTS}

    part_b_summary = {}
    for ak, albl, _, _ in arm_specs:
        c_list, d_list, p_list, l_list, lap_list, vt_list = [], [], [], [], [], []
        for pk, _ in PROMPTS:
            ims = arm_imgs[ak][pk]
            c_list.append(clip_score_imgs(ims, prompt_map[pk]))
            cls_e, pat_e = dino.embed_cls_and_patches(ims)
            d_list.append(pairwise_dino_diversity(cls_e)[0])
            p_list.append(pairwise_patch_layout_div(pat_e))
            l_list.append(structural_and_color_div(ims)[0])
            lap_list.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
            # vs Teacher cosine distance * 100
            sim = (F.normalize(cls_e, dim=-1) @ F.normalize(tea_cls[pk], dim=-1).T).mean().item()
            vt_list.append((1.0 - float(sim)) * 100.0)
        part_b_summary[ak] = {
            "label": albl,
            "s_per_img": round(float(np.mean(arm_times[ak])), 2),
            "clip_score": round(float(np.mean(c_list)), 2),
            "dino_div": round(float(np.mean(d_list)), 2),
            "patch_div": round(float(np.mean(p_list)), 2),
            "lum_div": round(float(np.mean(l_list)), 2),
            "lap_rms": round(float(np.mean(lap_list)), 2),
            "vs_teacher": round(float(np.mean(vt_list)), 2),
        }

    # Score Part C 2D grids & Zero-Hook DeTangle 8-corners
    part_c_2d = {}
    for pk in ("beach", "clockmaker"):
        flat = [im for row in grid2d_imgs[pk] for im in row]
        cls_e, pat_e = dino.embed_cls_and_patches(flat)
        row_pats, row_lums = [], []
        for ci in range(4):
            col_ims = [grid2d_imgs[pk][ri][ci] for ri in range(4)]
            _, pe = dino.embed_cls_and_patches(col_ims)
            row_pats.append(pairwise_patch_layout_div(pe))
            row_lums.append(structural_and_color_div(col_ims)[0])
        col_pats, col_lums = [], []
        for ri in range(4):
            r_ims = grid2d_imgs[pk][ri]
            _, pe = dino.embed_cls_and_patches(r_ims)
            col_pats.append(pairwise_patch_layout_div(pe))
            col_lums.append(structural_and_color_div(r_ims)[0])
        part_c_2d[pk] = {
            "dino_div": round(pairwise_dino_diversity(cls_e)[0], 2),
            "patch_div": round(pairwise_patch_layout_div(pat_e), 2),
            "lum_div": round(structural_and_color_div(flat)[0], 2),
            "lap_rms": round(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in flat])), 2),
            "early_row_pat": round(float(np.mean(row_pats)), 2),
            "late_col_pat": round(float(np.mean(col_pats)), 2),
            "early_row_lum": round(float(np.mean(row_lums)), 2),
            "late_col_lum": round(float(np.mean(col_lums)), 2),
        }

    part_c_detangle = {"file_kb": det_kb, "heldout": det_stats, "live_8corners": {}}
    for pk in ("beach", "clockmaker"):
        part_c_detangle["live_8corners"][pk] = {}
        for mode_k in ("unreg_all8", "detangle_all8_0hooks", "residual_ref"):
            ims = det_live_imgs[pk][mode_k]
            cls_e, pat_e = dino.embed_cls_and_patches(ims)
            part_c_detangle["live_8corners"][pk][mode_k] = {
                "dino_div": round(pairwise_dino_diversity(cls_e)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(pat_e), 2),
                "lum_div": round(structural_and_color_div(ims)[0], 2),
                "lap_rms": round(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])), 2),
            }

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "part_a_mi": {k: v for k, v in mi_summary.items() if k not in ("blocks", "adaln_kick")},
        "part_b_live": part_b_summary,
        "part_c_pr_atlas": {k: v for k, v in atlas_summary.items() if k != "blocks"},
        "part_c_2d_grid": part_c_2d,
        "part_c_detangle": part_c_detangle,
    }
    (out_root / "exp40_summary.json").write_text(json.dumps(summary, indent=2))
    (out_root / "exp40_mi_full.json").write_text(json.dumps(mi_summary, indent=2))
    (out_root / "exp40_pr_atlas_full.json").write_text(json.dumps(atlas_summary, indent=2))
    print("\n=== EXP 40 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
