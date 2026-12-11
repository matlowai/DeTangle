#!/usr/bin/env python3
"""Q6 / Exp 9: Full-Weight Distilled Turbo MI on Krea 2 (28-block, 13B, hidden=6144 Single-Stream DiT).

Tests whether a THIRD independent DiT architecture — and specifically *full-weight* distillation
(not LoRA-constrained DMD!) — obeys the same late-block low-rank collapse and Step-1 AdaLN lock-on
law discovered on MOSS-Image (42-block) and MiniMax-H3 (50-block):
  1. krea-2-raw-plus-distill-s71.safetensors  minus  krea-2-raw.safetensors  (exact BF16 - BF16)
  2. krea2_turbo_fp8_scaled.safetensors       minus  krea-2-raw.safetensors  (FP8 scaled dequant - BF16)

Runs tensor-by-tensor streaming SVD on GPU (peak < 3 GiB VRAM, zero CPU BLAS saturation).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from moss_turbo_pipe import env_path


SIGMAS = [0.05, 0.20, 0.40, 0.60, 0.75, 0.85, 0.92, 0.97, 1.00]
PROJS = ["mlp.up", "mlp.gate", "mlp.down", "attn.wq", "attn.wo", "attn.gate"]
N_BLOCKS = 28


def load_tensor(f, key: str, device: torch.device) -> torch.Tensor:
    t = f.get_tensor(key).to(device=device, dtype=torch.float32)
    scale_k = f"{key}_scale"
    if scale_k in f.keys():
        s = f.get_tensor(scale_k).to(device=device, dtype=torch.float32)
        t = t * s
    return t


def compute_krea2_adaln_shifts(f_raw, sigmas: list[float], device: torch.device):
    """Exact Krea 2 AdaLN shifts per block across sigma: returns preshift[s, b, D], postshift[s, b, D]."""
    from comfy.ldm.flux.layers import timestep_embedding

    w0 = f_raw.get_tensor("tmlp.0.weight").to(device=device, dtype=torch.float32)
    b0 = f_raw.get_tensor("tmlp.0.bias").to(device=device, dtype=torch.float32)
    w2 = f_raw.get_tensor("tmlp.2.weight").to(device=device, dtype=torch.float32)
    b2 = f_raw.get_tensor("tmlp.2.bias").to(device=device, dtype=torch.float32)
    tp_w = f_raw.get_tensor("tproj.1.weight").to(device=device, dtype=torch.float32)
    tp_b = f_raw.get_tensor("tproj.1.bias").to(device=device, dtype=torch.float32)

    t_in = torch.tensor(sigmas, device=device, dtype=torch.float32)
    emb = timestep_embedding(t_in, 256).to(dtype=torch.float32)
    h = F.gelu(F.linear(emb, w0, b0), approximate="tanh")
    h = F.linear(h, w2, b2)
    tvec = F.linear(F.gelu(h, approximate="tanh"), tp_w, tp_b)  # [S, 6*D]

    D = 6144
    preshift = torch.empty((len(sigmas), N_BLOCKS, D), device=device, dtype=torch.float32)
    postshift = torch.empty((len(sigmas), N_BLOCKS, D), device=device, dtype=torch.float32)
    for b in range(N_BLOCKS):
        lin = f_raw.get_tensor(f"blocks.{b}.mod.lin").to(device=device, dtype=torch.float32)  # [6*D]
        chunks = (tvec + lin.unsqueeze(0)).chunk(6, dim=-1)
        # prescale, preshift, pregate, postscale, postshift, postgate
        preshift[:, b] = chunks[1]
        postshift[:, b] = chunks[4]
    return preshift, postshift


def analyze_diff(name: str, f_raw, f_turbo, preshift: torch.Tensor, postshift: torch.Tensor, device: torch.device):
    t0 = time.time()
    D = 6144
    results = {p: [] for p in PROJS}
    mod_deltas = []

    for b in range(N_BLOCKS):
        # Measure modulation parameter delta too
        m_raw = f_raw.get_tensor(f"blocks.{b}.mod.lin").to(device=device, dtype=torch.float32)
        m_tur = f_turbo.get_tensor(f"blocks.{b}.mod.lin").to(device=device, dtype=torch.float32)
        md = m_tur - m_raw
        mod_deltas.append({
            "block": b,
            "rel_l2": round(float(md.norm() / (m_raw.norm() + 1e-12)), 5),
            "l2": round(float(md.norm()), 4),
        })

        for p in PROJS:
            key = f"blocks.{b}.{p}.weight"
            wr = load_tensor(f_raw, key, device)
            wt = load_tensor(f_turbo, key, device)
            dw = wt - wr
            fro_dw = float(dw.norm().item())
            fro_wr = float(wr.norm().item())
            rel_fro = fro_dw / (fro_wr + 1e-12)

            # Exact Gram eigendecomposition on GPU (60x faster than full rectangular SVD, exact s^2 and v1!)
            if dw.shape[1] <= dw.shape[0]:
                gram = dw.T @ dw  # [in, in] = [6144, 6144]
                evals, evecs = torch.linalg.eigh(gram)
                s2 = evals.clamp_min(0.0).flip(0)
                v1 = evecs[:, -1] if dw.shape[1] == D else None
            else:
                gram = dw @ dw.T  # [out, out] = [6144, 6144] (for mlp.down [6144, 16384])
                evals = torch.linalg.eigvalsh(gram)
                s2 = evals.clamp_min(0.0).flip(0)
                v1 = None
            tot = float(s2.sum().item()) + 1e-12
            s1 = math.sqrt(float(s2[0].item()))
            pr = float((tot ** 2) / (float(s2.pow(2).sum().item()) + 1e-12))
            e1 = float(s2[0].item() / tot)
            e4 = float(s2[:4].sum().item() / tot)
            e16 = float(s2[:16].sum().item() / tot)
            e64 = float(s2[:64].sum().item() / tot)

            # Check AdaLN shift cosine alignment for input-dim=6144 projections (mlp.up, mlp.gate, attn.wq, attn.gate)
            cos_by_sigma = None
            kick_s1 = 0.0
            if v1 is not None and p in ("mlp.up", "mlp.gate", "attn.wq", "attn.gate"):
                sh_mat = postshift[:, b] if p.startswith("mlp.") else preshift[:, b]  # [S, 6144]
                cos_v = (sh_mat @ v1).abs() / (sh_mat.norm(dim=-1) * (v1.norm() + 1e-12) + 1e-12)
                cos_by_sigma = [round(float(x), 4) for x in cos_v.tolist()]
                # Analytical Step-1 kick: |sigma1 * <v1, shift(sigma=1.0)>|
                kick_s1 = float(s1 * abs(float((sh_mat[-1] @ v1).item())))

            results[p].append({
                "block": b,
                "fro": round(fro_dw, 4),
                "rel_fro": round(rel_fro, 5),
                "s1": round(s1, 4),
                "pr": round(pr, 2),
                "e1": round(e1, 4),
                "e4": round(e4, 4),
                "e16": round(e16, 4),
                "e64": round(e64, 4),
                "cos_sigma": cos_by_sigma,
                "kick_s1": round(kick_s1, 4),
            })
            del wr, wt, dw, gram, evals, s2
    torch.cuda.synchronize()
    print(f"[{name}] Done 28 blocks x {len(PROJS)} projs in {time.time() - t0:.1f}s")
    for p in ("mlp.up", "mlp.gate", "mlp.down", "attn.wq"):
        rows = results[p]
        early = rows[:14]
        late = rows[14:]
        print(
            f"  {p:9s} | early(B0-13) PR={np.mean([r['pr'] for r in early]):6.1f} E@r1={np.mean([r['e1'] for r in early]):.3f} E@r16={np.mean([r['e16'] for r in early]):.3f} relF={np.mean([r['rel_fro'] for r in early]):.4f} | "
            f"late(B14-27) PR={np.mean([r['pr'] for r in late]):6.1f} E@r1={np.mean([r['e1'] for r in late]):.3f} E@r16={np.mean([r['e16'] for r in late]):.3f} relF={np.mean([r['rel_fro'] for r in late]):.4f}"
        )
        if rows[0]["cos_sigma"] is not None:
            c_low = np.mean([r["cos_sigma"][0] for r in late])
            c_hi = np.mean([r["cos_sigma"][-1] for r in late])
            best_b = max(rows, key=lambda r: r["kick_s1"])
            max_cos = max(rows, key=lambda r: r["cos_sigma"][-1])
            print(
                f"            | late |cos(v1,shift)| σ=0.05:{c_low:.3f} -> σ=1.0:{c_hi:.3f} (max B{max_cos['block']}={max_cos['cos_sigma'][-1]:.3f}) | peak kick_s1=B{best_b['block']} ({best_b['kick_s1']:.2f})"
            )
    return {"projs": results, "mod_deltas": mod_deltas}


def plot_results(all_res: dict, out_dir: Path):
    plt.style.use("dark_background")
    blocks = np.arange(N_BLOCKS)

    # 1. Block spectral profiles (PR, E@r1, E@r16, Analytical Step-1 Kick)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)
    colors = {"s71_bf16_diff": "#ffc145", "turbo_fp8_diff": "#4f8ff7"}
    labels = {"s71_bf16_diff": "Krea2 Distill-s71 − Raw (exact BF16)", "turbo_fp8_diff": "Krea2 Turbo FP8 − Raw"}

    for key in all_res:
        rows = all_res[key]["projs"]["mlp.up"]
        c = colors[key]
        lbl = labels[key]
        axes[0, 0].plot(blocks, [r["pr"] for r in rows], "-o", ms=3.5, color=c, label=lbl)
        axes[0, 1].plot(blocks, [r["e1"] for r in rows], "-o", ms=3.5, color=c, label=lbl + " (E@r1)")
        axes[0, 1].plot(blocks, [r["e16"] for r in rows], "--", color=c, alpha=0.75, label=lbl + " (E@r16)")
        axes[1, 0].plot(blocks, [r["rel_fro"] for r in rows], "-o", ms=3.5, color=c, label=lbl)
        axes[1, 1].plot(blocks, [r["kick_s1"] for r in rows], "-o", ms=3.5, color=c, label=lbl)

    axes[0, 0].set_title("Krea 2 Full-Weight ΔW Effective Rank (PR, mlp.up)")
    axes[0, 0].set_ylabel("Participation Ratio (PR)")
    axes[0, 1].set_title("Spectral Concentration (E@r1 solid, E@r16 dashed)")
    axes[0, 1].set_ylabel("Cumulative Energy")
    axes[1, 0].set_title("Relative Weight Shift ||ΔW||_F / ||W_raw||_F (mlp.up)")
    axes[1, 0].set_ylabel("Relative Frobenius")
    axes[1, 1].set_title("Zero-Sampling Analytical Step-1 AdaLN Kick |σ1·⟨v1, shift(1.0)⟩|")
    axes[1, 1].set_ylabel("Kick Magnitude")
    for ax in axes.flat:
        ax.set_xlabel("Krea 2 Block (0..27)")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8.5)
    fig.suptitle("Exp 9 — Krea 2 (28-block 13B Full-Weight Distilled DiT) Weight-Diff MI", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "exp9_krea2_block_profiles.png")
    plt.close(fig)

    # 2. AdaLN cosine alignment curves vs sigma
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    for idx, proj in enumerate(("mlp.up", "attn.wq")):
        ax = axes[idx]
        for key in all_res:
            rows = all_res[key]["projs"][proj]
            c = colors[key]
            lbl = labels[key]
            early_curve = np.mean([r["cos_sigma"] for r in rows[:14]], axis=0)
            late_curve = np.mean([r["cos_sigma"] for r in rows[14:]], axis=0)
            ax.plot(SIGMAS, late_curve, "-o", ms=4, color=c, label=f"{lbl} (B14–27)")
            ax.plot(SIGMAS, early_curve, "--", color=c, alpha=0.55, label=f"{lbl} (B0–13)")
        ax.axhline(1.0 / math.sqrt(6144), color="#f08a4b", ls=":", lw=1.2, label="Random 1/√6144 (0.0128)")
        ax.set_title(f"|cos(v1, AdaLN shift(σ))| — {proj}")
        ax.set_xlabel("Noise Level σ (1.0 = Step 1)")
        ax.set_ylabel("|cos|")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    fig.suptitle("Exp 9 — Krea 2 Full-Weight Distill Step-1 AdaLN Alignment vs σ", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "exp9_krea2_adaln_curves.png")
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_dir = env_path("DETANGLE_TURBO_OUT") / "exp9_krea2_mi"
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Exp 9 Krea 2 Full-Weight Diff MI on {dev}")

    krea_dir = models_root / "diffusion_models" / "krea2"
    p_raw = krea_dir / "krea-2-raw.safetensors"
    p_s71 = krea_dir / "krea-2-raw-plus-distill-s71.safetensors"
    p_tur = krea_dir / "krea2_turbo_fp8_scaled.safetensors"

    with safe_open(str(p_raw), framework="pt", device="cpu") as f_raw:
        preshift, postshift = compute_krea2_adaln_shifts(f_raw, SIGMAS, dev)
        all_res = {}
        with safe_open(str(p_s71), framework="pt", device="cpu") as f_s71:
            all_res["s71_bf16_diff"] = analyze_diff("s71_bf16_diff", f_raw, f_s71, preshift, postshift, dev)
        with safe_open(str(p_tur), framework="pt", device="cpu") as f_tur:
            all_res["turbo_fp8_diff"] = analyze_diff("turbo_fp8_diff", f_raw, f_tur, preshift, postshift, dev)

    with open(out_dir / "exp9_krea2_mi.json", "w") as f:
        json.dump({"sigmas": SIGMAS, "results": all_res}, f, indent=2)
    plot_results(all_res, out_dir)
    print(f"\nEXP 9 COMPLETE! Saved to {out_dir}")


if __name__ == "__main__":
    main()
