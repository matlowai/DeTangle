#!/usr/bin/env python3
"""Exp 4A: Direct Weight-Space Mechanistic Interpretability across 3-, 4-, and 8-step MOSS Turbo LoRAs.

Zero image sampling! Runs pure GPU linear algebra on all available MOSS Turbo `.safetensors` plus
the frozen `MOSSImage` `time_embedding` + `shared_block_modulation` weights:
  1. Per-block spectral profiles: ||dW||_F, sigma_1(b), E@r1, E@r4, PR(b) across B00..41 x 6 projs.
  2. Cross-adapter Rank-1 subspace alignment: |cos(u1_A, u1_B)| and |cos(v1_A, v1_B)| comparing
     warm-started (lodestones 8-step -> akhaliq 4-step -> akhaliq 3-step) AND independently
     trained (lvladikov 4-step 15k/30k/39k/60k, darask0 4-step) distillations.
  3. Zero-sampling analytical AdaLN Timestep-Decoder curves:
       a_shift(b, sigma) = sigma_1(b) * <v1(b), shift(sigma)>
       cos(v1(b), shift(sigma)), cos(v1(b), scale(sigma))
     evaluated across 101 sigma knots in [0, 1] directly from `shared_block_modulation`.
  4. Saves `mi_summary.json`, `mi_gain_ratios.safetensors` (for Exp 4B step-alignment), and
     publication-ready diagnostic plots (`mi_block_profiles.png`, `mi_cross_alignment.png`,
     `mi_adaln_curves.png`).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from moss_turbo_pipe import FactoredMossLora, MossTurboPipe, env_path

PROJS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")


def discover_adapters(models_root: Path) -> Dict[str, Path]:
    loras_dir = models_root / "loras" / "moss_image"
    ct = loras_dir / "community_turbo"
    candidates: List[Tuple[str, List[Path]]] = [
        ("lodestones_8step_kromoss", [loras_dir / "lodestones_kromoss_8step_dmd2_lora.safetensors"]),
        ("pf_8step_sft_r4", [ct / "potatoforge_mini/rank4/moss_image_sft_8step_dmd_rank4.safetensors"]),
        ("pf_8step_sft_r1", [ct / "potatoforge_mini/moss_image_sft_8step_dmd_rank1.safetensors"]),
        ("akhaliq_4step_full", [
            ct / "akhaliq_4step/moss_image_sft_4step_v2.0.safetensors",
            ct / "akhaliq_4step/lora.safetensors",
        ]),
        ("pf_4step_r4", [ct / "potatoforge_mini/rank4/moss_image_sft_4step_v2.0_rank4.safetensors"]),
        ("pf_4step_r1", [ct / "potatoforge_mini/moss_image_sft_4step_v2.0_rank1.safetensors"]),
        ("akhaliq_3step_full", [
            ct / "akhaliq_4step/lora_3step.safetensors",
            ct / "akhaliq_4step/moss_image_sft_3step_v1.0.safetensors",
        ]),
        ("pf_3step_r4", [ct / "potatoforge_mini/rank4/moss_image_sft_3step_v1.0_rank4.safetensors"]),
        ("pf_3step_r1", [ct / "potatoforge_mini/moss_image_sft_3step_v1.0_rank1.safetensors"]),
        ("lvl_15k_full", [ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00015000_comfyui.safetensors"]),
        ("lvl_30k_full", [ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00030000_comfyui.safetensors"]),
        ("lvl_39k_full", [ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00039000_comfyui.safetensors"]),
        ("lvl_60k_full", [ct / "lvladikov_4step/_archive/checkpoints/moss_sft_4step_rank_64_lora_chk00060000_comfyui.safetensors"]),
        ("lvl_39k_r4", [ct / "potatoforge_mini/lvladikov_4_step_loras/rank4/moss_sft_4step_chk00039000_rank4.safetensors"]),
        ("lvl_60k_r4", [ct / "potatoforge_mini/lvladikov_4_step_loras/rank4/moss_sft_4step_chk00060000_rank4.safetensors"]),
    ]
    found: Dict[str, Path] = {}
    for name, paths in candidates:
        for p in paths:
            if p.exists() and p.is_file() and p.stat().st_size > 1_000_000:
                found[name] = p
                break
    return found


def adapter_profile(lora: FactoredMossLora) -> Dict:
    n_blocks = lora.n_blocks
    block_norm = np.zeros(n_blocks, dtype=np.float64)
    block_s1 = np.zeros(n_blocks, dtype=np.float64)
    block_er1 = np.zeros(n_blocks, dtype=np.float64)
    block_er4 = np.zeros(n_blocks, dtype=np.float64)
    block_pr = np.zeros(n_blocks, dtype=np.float64)
    proj_s1 = {p: np.zeros(n_blocks, dtype=np.float64) for p in PROJS}
    proj_norm = {p: np.zeros(n_blocks, dtype=np.float64) for p in PROJS}

    for b in range(n_blocks):
        norms, s1s, er1s, er4s, prs = [], [], [], [], []
        for p in PROJS:
            if (b, p) not in lora.eff_svals:
                continue
            s = lora.eff_svals[(b, p)].double().numpy()
            s2 = s * s
            tot = float(s2.sum())
            frob = math.sqrt(tot)
            s1 = float(s[0]) if len(s) else 0.0
            er1 = float(s2[0] / tot) if tot > 1e-30 else 0.0
            er4 = float(s2[:min(4, len(s2))].sum() / tot) if tot > 1e-30 else 0.0
            pr = float((tot * tot) / max(float((s2 * s2).sum()), 1e-30)) if tot > 1e-30 else 0.0
            norms.append(frob)
            s1s.append(s1)
            er1s.append(er1)
            er4s.append(er4)
            prs.append(pr)
            proj_s1[p][b] = s1
            proj_norm[p][b] = frob
        block_norm[b] = float(np.mean(norms)) if norms else 0.0
        block_s1[b] = float(np.mean(s1s)) if s1s else 0.0
        block_er1[b] = float(np.mean(er1s)) if er1s else 0.0
        block_er4[b] = float(np.mean(er4s)) if er4s else 0.0
        block_pr[b] = float(np.mean(prs)) if prs else 0.0

    return {
        "max_rank": max(lora.ranks.values()) if lora.ranks else 0,
        "n_modules": len(lora.factors),
        "block_norm": block_norm.tolist(),
        "block_s1": block_s1.tolist(),
        "block_er1": block_er1.tolist(),
        "block_er4": block_er4.tolist(),
        "block_pr": block_pr.tolist(),
        "proj_s1": {p: proj_s1[p].tolist() for p in PROJS},
        "proj_norm": {p: proj_norm[p].tolist() for p in PROJS},
        "early_norm_mean_0_17": float(block_norm[:18].mean()),
        "late_norm_mean_25_41": float(block_norm[25:].mean()),
        "late_to_early_ratio": float(block_norm[25:].mean() / max(block_norm[:18].mean(), 1e-12)),
        "late_er1_mean_25_41": float(block_er1[25:].mean()),
        "late_pr_mean_25_41": float(block_pr[25:].mean()),
    }


def extract_top1_cpu(lora: FactoredMossLora) -> Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]:
    """Returns unit u1, unit v1, and effective sigma_1 on CPU."""
    out = {}
    for (b, p), (U_s, V) in lora.factors.items():
        u1 = U_s[:, 0].detach().float().cpu()
        s1 = float(u1.norm().item())
        u1_unit = u1 / max(s1, 1e-30)
        v1 = V[:, 0].detach().float().cpu()
        v1_unit = v1 / max(float(v1.norm().item()), 1e-30)
        out[(b, p)] = (u1_unit, v1_unit, s1)
    return out


def main():
    t0 = time.time()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp4a_weight_mi"
    out_dir.mkdir(parents=True, exist_ok=True)

    adapters = discover_adapters(models_root)
    print(f"[exp4a] Discovered {len(adapters)} MOSS Turbo adapters:", flush=True)
    for k, p in adapters.items():
        print(f"  {k:26s} -> {p.name} ({p.stat().st_size / (1024*1024):.1f} MB)", flush=True)

    # Load MOSS-Image-SFT-DeBand just for time_embedding + shared_block_modulation (zero sampling!)
    pipe = MossTurboPipe(
        unet_rel="moss_image/moss_image_sft_deband_int8_convrot.safetensors",
        lora_rel=None,
    )
    dev = pipe.dev

    # Precompute exact modulation curves over 101 sigma knots in [0.001, 1.0]
    sig_grid = np.linspace(0.01, 1.0, 100, dtype=np.float32)
    shift1_grid = torch.zeros((len(sig_grid), 3072), dtype=torch.float32)
    scale1_grid = torch.zeros((len(sig_grid), 3072), dtype=torch.float32)
    gate1_grid = torch.zeros((len(sig_grid), 3072), dtype=torch.float32)
    shift2_grid = torch.zeros((len(sig_grid), 3072), dtype=torch.float32)
    scale2_grid = torch.zeros((len(sig_grid), 3072), dtype=torch.float32)
    gate2_grid = torch.zeros((len(sig_grid), 3072), dtype=torch.float32)
    for idx, sg in enumerate(sig_grid):
        m = pipe.compute_modulation(float(sg), batch_size=1)
        shift1_grid[idx] = m[0].view(-1).cpu()
        scale1_grid[idx] = m[1].view(-1).cpu()
        gate1_grid[idx] = m[2].view(-1).cpu()
        shift2_grid[idx] = m[3].view(-1).cpu()
        scale2_grid[idx] = m[4].view(-1).cpu()
        gate2_grid[idx] = m[5].view(-1).cpu()

    shift1_unit = shift1_grid / shift1_grid.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    shift2_unit = shift2_grid / shift2_grid.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scale1_unit = scale1_grid / scale1_grid.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scale2_unit = scale2_grid / scale2_grid.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    profiles: Dict[str, Dict] = {}
    top1_bank: Dict[str, Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, float]]] = {}
    adaln_curves: Dict[str, Dict] = {}

    for name, path in adapters.items():
        try:
            lora = FactoredMossLora(path, dev, n_blocks=42)
        except Exception as e:
            print(f"[exp4a] [WARN] skipping {name} ({path.name}): {e}", flush=True)
            continue
        prof = adapter_profile(lora)
        t1 = extract_top1_cpu(lora)
        profiles[name] = prof
        top1_bank[name] = t1

        # Exact analytical AdaLN curves for ffn_up_gate (shift2/scale2) and q (shift1/scale1)
        # Aggregate over late blocks B25..41 AND per-block at sigma=1.0
        ffn_kick_sigma = np.zeros((42, len(sig_grid)), dtype=np.float64)
        ffn_cos_shift = np.zeros((42, len(sig_grid)), dtype=np.float64)
        ffn_cos_scale = np.zeros((42, len(sig_grid)), dtype=np.float64)
        q_kick_sigma = np.zeros((42, len(sig_grid)), dtype=np.float64)
        q_cos_shift = np.zeros((42, len(sig_grid)), dtype=np.float64)
        v1_q_ffn_cos = np.zeros(42, dtype=np.float64)
        # Cross-layer highway: cos(u1(ffn_down, b), v1(ffn_up_gate, b+1)) and cos(u1(o, b), v1(ffn_up_gate, b))
        u_o_to_v_ffn = np.zeros(42, dtype=np.float64)
        u_ffn_to_v_ffn_next = np.zeros(41, dtype=np.float64)

        for b in range(42):
            if (b, "ffn_up_gate") in t1:
                u_f, v_f, s_f = t1[(b, "ffn_up_gate")]
                ffn_kick_sigma[b] = (s_f * (shift2_grid @ v_f)).numpy()
                ffn_cos_shift[b] = (shift2_unit @ v_f).abs().numpy()
                ffn_cos_scale[b] = (scale2_unit @ v_f).abs().numpy()
            if (b, "q") in t1:
                u_q, v_q, s_q = t1[(b, "q")]
                q_kick_sigma[b] = (s_q * (shift1_grid @ v_q)).numpy()
                q_cos_shift[b] = (shift1_unit @ v_q).abs().numpy()
            if (b, "q") in t1 and (b, "ffn_up_gate") in t1:
                v1_q_ffn_cos[b] = float(abs(float((t1[(b, "q")][1] @ t1[(b, "ffn_up_gate")][1]).item())))
            if (b, "o") in t1 and (b, "ffn_up_gate") in t1:
                u_o_to_v_ffn[b] = float(abs(float((t1[(b, "o")][0] @ t1[(b, "ffn_up_gate")][1]).item())))
            if b < 41 and (b, "ffn_down") in t1 and (b + 1, "ffn_up_gate") in t1:
                u_ffn_to_v_ffn_next[b] = float(abs(float((t1[(b, "ffn_down")][0] @ t1[(b + 1, "ffn_up_gate")][1]).item())))

        adaln_curves[name] = {
            "ffn_abs_kick_late_mean_by_sigma": np.abs(ffn_kick_sigma[25:]).mean(axis=0).tolist(),
            "ffn_cos_shift_late_mean_by_sigma": ffn_cos_shift[25:].mean(axis=0).tolist(),
            "ffn_cos_scale_late_mean_by_sigma": ffn_cos_scale[25:].mean(axis=0).tolist(),
            "q_abs_kick_late_mean_by_sigma": np.abs(q_kick_sigma[25:]).mean(axis=0).tolist(),
            "q_cos_shift_late_mean_by_sigma": q_cos_shift[25:].mean(axis=0).tolist(),
            "ffn_abs_kick_at_s1_by_block": np.abs(ffn_kick_sigma[:, -1]).tolist(),
            "ffn_cos_shift_at_s1_by_block": ffn_cos_shift[:, -1].tolist(),
            "q_cos_shift_at_s1_by_block": q_cos_shift[:, -1].tolist(),
            "v1_q_ffn_cos_late_mean": float(v1_q_ffn_cos[25:].mean()),
            "u_o_to_v_ffn_late_mean": float(u_o_to_v_ffn[25:].mean()),
            "u_ffn_to_v_ffn_next_late_mean": float(u_ffn_to_v_ffn_next[25:].mean()),
        }
        del lora
        torch.cuda.empty_cache()

    # Cross-adapter alignment matrix on late blocks B25..41 (and early B00..17)
    names = list(top1_bank.keys())
    pair_align: Dict[str, Dict] = {}
    for i, a in enumerate(names):
        for b_name in names[i + 1:]:
            ta, tb = top1_bank[a], top1_bank[b_name]
            v_late, u_late, v_early, u_early = [], [], [], []
            v_by_blk = np.zeros(42, dtype=np.float64)
            u_by_blk = np.zeros(42, dtype=np.float64)
            for blk in range(42):
                vb, ub = [], []
                for p in PROJS:
                    if (blk, p) in ta and (blk, p) in tb:
                        cu = abs(float((ta[(blk, p)][0] @ tb[(blk, p)][0]).item()))
                        cv = abs(float((ta[(blk, p)][1] @ tb[(blk, p)][1]).item()))
                        vb.append(cv)
                        ub.append(cu)
                        if blk >= 25:
                            v_late.append(cv)
                            u_late.append(cu)
                        elif blk <= 17:
                            v_early.append(cv)
                            u_early.append(cu)
                v_by_blk[blk] = float(np.mean(vb)) if vb else 0.0
                u_by_blk[blk] = float(np.mean(ub)) if ub else 0.0
            pair_align[f"{a}__VS__{b_name}"] = {
                "v1_cos_late_25_41": float(np.mean(v_late)) if v_late else 0.0,
                "u1_cos_late_25_41": float(np.mean(u_late)) if u_late else 0.0,
                "v1_cos_early_0_17": float(np.mean(v_early)) if v_early else 0.0,
                "u1_cos_early_0_17": float(np.mean(u_early)) if u_early else 0.0,
                "v1_cos_by_block": v_by_blk.tolist(),
                "u1_cos_by_block": u_by_blk.tolist(),
            }

    # Save gain ratio tensors (4-step / 8-step per block x proj) for Exp 4B manual step-alignment!
    gain_tensors: Dict[str, torch.Tensor] = {}
    k_8 = "pf_8step_sft_r4" if "pf_8step_sft_r4" in profiles else ("lodestones_8step_kromoss" if "lodestones_8step_kromoss" in profiles else None)
    k_4 = "akhaliq_4step_full" if "akhaliq_4step_full" in profiles else ("pf_4step_r4" if "pf_4step_r4" in profiles else None)
    k_3 = "akhaliq_3step_full" if "akhaliq_3step_full" in profiles else ("pf_3step_r4" if "pf_3step_r4" in profiles else None)
    if k_8 and k_4:
        for p in PROJS:
            s8 = torch.tensor(profiles[k_8]["proj_s1"][p], dtype=torch.float32).clamp_min(1e-6)
            s4 = torch.tensor(profiles[k_4]["proj_s1"][p], dtype=torch.float32)
            gain_tensors[f"ratio_4_over_8_{p}"] = s4 / s8
        gain_tensors["block_ratio_4_over_8"] = (
            torch.tensor(profiles[k_4]["block_s1"], dtype=torch.float32)
            / torch.tensor(profiles[k_8]["block_s1"], dtype=torch.float32).clamp_min(1e-6)
        )
    if k_8 and k_3:
        gain_tensors["block_ratio_3_over_8"] = (
            torch.tensor(profiles[k_3]["block_s1"], dtype=torch.float32)
            / torch.tensor(profiles[k_8]["block_s1"], dtype=torch.float32).clamp_min(1e-6)
        )
    if gain_tensors:
        save_file(gain_tensors, str(out_dir / "mi_gain_ratios.safetensors"))

    summary = {
        "elapsed_seconds": time.time() - t0,
        "sigma_grid": sig_grid.tolist(),
        "adapters": {k: str(v.name) for k, v in adapters.items() if k in profiles},
        "profiles": profiles,
        "adaln_curves": adaln_curves,
        "pair_alignment": pair_align,
    }
    (out_dir / "mi_summary.json").write_text(json.dumps(summary, indent=2))

    # --- Plot 1: Per-block sigma_1, ||dW||, E@r1, PR across core adapters ---
    core_keys = [k for k in [
        "lodestones_8step_kromoss", "pf_8step_sft_r4", "akhaliq_4step_full",
        "akhaliq_3step_full", "lvl_15k_full", "lvl_39k_full", "lvl_60k_full"
    ] if k in profiles]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    blks = np.arange(42)
    for k in core_keys:
        pr = profiles[k]
        axes[0, 0].plot(blks, pr["block_s1"], label=k, lw=2)
        axes[0, 1].plot(blks, pr["block_norm"], label=k, lw=2)
        axes[1, 0].plot(blks, pr["block_er1"], label=k, lw=2)
        axes[1, 1].plot(blks, pr["block_pr"], label=k, lw=2)
    axes[0, 0].set_title("Top Singular Value σ₁(b) (mean across 6 projs)")
    axes[0, 1].set_title("Frobenius Norm ||ΔW||_F(b)")
    axes[1, 0].set_title("Rank-1 Energy Fraction E@r1(b)")
    axes[1, 1].set_title("Effective Rank PR(b)")
    for ax in axes.flat:
        ax.axvline(21, color="gray", ls="--", alpha=0.5)
        ax.axvline(34, color="crimson", ls=":", alpha=0.7)
        ax.set_xlabel("MOSS Block Index")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Exp 4A: Direct Weight-Space Spectral Profiles (3-step vs 4-step vs 8-step MOSS Turbo)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "mi_block_profiles.png")
    plt.close(fig)

    # --- Plot 2: Exact Zero-Sampling Analytical AdaLN Timestep-Decoder Curves ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=140)
    for k in core_keys:
        ac = adaln_curves[k]
        axes[0, 0].plot(sig_grid, ac["ffn_abs_kick_late_mean_by_sigma"], label=k, lw=2)
        axes[0, 1].plot(sig_grid, ac["ffn_cos_shift_late_mean_by_sigma"], label=k, lw=2)
        axes[1, 0].plot(sig_grid, ac["q_cos_shift_late_mean_by_sigma"], label=k, lw=2)
        axes[1, 1].plot(blks, ac["ffn_abs_kick_at_s1_by_block"], label=k, lw=2)
    axes[0, 0].set_title("Analytical AdaLN Kick |σ₁ · ⟨v₁(ffn), shift₂(σ)⟩| (B25–41 mean)")
    axes[0, 1].set_title("|cos(v₁(ffn_up_gate), shift₂(σ))| across σ (B25–41 mean)")
    axes[1, 0].set_title("|cos(v₁(q), shift₁(σ))| across σ (B25–41 mean)")
    axes[1, 1].set_title("Step-1 (σ=1.0) Analytical AdaLN Kick by Block (ffn_up_gate)")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xlabel("Noise level σ")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[1, 1].set_xlabel("MOSS Block Index")
    axes[1, 1].axvline(34, color="crimson", ls=":", alpha=0.7)
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("Exp 4A: Zero-Sampling Analytical AdaLN Timestep-Decoder Curves", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "mi_adaln_curves.png")
    plt.close(fig)

    # --- Plot 3: Cross-Adapter Late-Block Alignment Heatmap ---
    hm_keys = [k for k in [
        "lodestones_8step_kromoss", "pf_8step_sft_r4", "akhaliq_4step_full", "akhaliq_3step_full",
        "lvl_15k_full", "lvl_30k_full", "lvl_39k_full", "lvl_60k_full"
    ] if k in top1_bank]
    n_hm = len(hm_keys)
    mat_v = np.eye(n_hm)
    mat_u = np.eye(n_hm)
    for i in range(n_hm):
        for j in range(i + 1, n_hm):
            a, b_n = hm_keys[i], hm_keys[j]
            pk = f"{a}__VS__{b_n}" if f"{a}__VS__{b_n}" in pair_align else f"{b_n}__VS__{a}"
            mat_v[i, j] = mat_v[j, i] = pair_align[pk]["v1_cos_late_25_41"]
            mat_u[i, j] = mat_u[j, i] = pair_align[pk]["u1_cos_late_25_41"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), dpi=140)
    for ax, mat, title in [(axes[0], mat_v, "Input |cos(v₁, v₁')| (B25–41)"), (axes[1], mat_u, "Output |cos(u₁, u₁')| (B25–41)")]:
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="magma")
        ax.set_xticks(range(n_hm))
        ax.set_yticks(range(n_hm))
        ax.set_xticklabels(hm_keys, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(hm_keys, fontsize=8)
        ax.set_title(title)
        for r in range(n_hm):
            for c in range(n_hm):
                ax.text(c, r, f"{mat[r, c]:.2f}", ha="center", va="center", color="white" if mat[r, c] < 0.65 else "black", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Exp 4A: Cross-Adapter Rank-1 Circuit Universality (Warm-Started & Independent Distillations)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "mi_cross_alignment.png")
    plt.close(fig)

    print("\n=== EXP 4A WEIGHT-SPACE MI SUMMARY ===", flush=True)
    print(f"{'adapter':26s} | {'r':>3s} | {'norm0-17':>8s} | {'norm25-41':>9s} | {'ratio':>5s} | {'E@r1_L':>6s} | {'PR_L':>5s} | {'cos(v,sh2)@1':>12s} | {'kick@1':>7s} | {'cos(vq,vf)':>10s}")
    print("-" * 114)
    for k in profiles:
        pr = profiles[k]
        ac = adaln_curves[k]
        print(
            f"{k:26s} | {pr['max_rank']:3d} | {pr['early_norm_mean_0_17']:8.4f} | {pr['late_norm_mean_25_41']:9.4f} | "
            f"{pr['late_to_early_ratio']:5.1f} | {pr['late_er1_mean_25_41']:6.3f} | {pr['late_pr_mean_25_41']:5.2f} | "
            f"{ac['ffn_cos_shift_late_mean_by_sigma'][-1]:12.3f} | {ac['ffn_abs_kick_late_mean_by_sigma'][-1]:7.3f} | {ac['v1_q_ffn_cos_late_mean']:10.3f}"
        )
    print("\n--- Key Cross-Adapter Late-Block (B25-41) Alignments ---", flush=True)
    for pk, vals in pair_align.items():
        if any(x in pk for x in ("akhaliq_4step_full", "lvladikov_4step_full", "lodestones_8step_kromoss", "akhaliq_3step_full", "darask0_4step_full", "pf_8step_sft_r4")):
            if not ("_r1" in pk):
                print(f"  {pk:56s} | v1_L={vals['v1_cos_late_25_41']:.3f} u1_L={vals['u1_cos_late_25_41']:.3f} | v1_E={vals['v1_cos_early_0_17']:.3f}")
    print(f"\n[exp4a] Done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
