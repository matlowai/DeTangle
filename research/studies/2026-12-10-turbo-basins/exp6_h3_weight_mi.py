#!/usr/bin/env python3
"""Exp 6: Cross-architecture weight-space MI & AdaLN alignment on MiniMax-H3 Turbo LoRAs.

Zero sampling, zero GPU collision: streams per-block AdaLN weights from a curve-form
MiniMax-H3 base checkpoint and computes exact low-rank SVD via thin QR on each H3
Turbo LoRA across all 50 blocks and 4 projections (qkv_proj, out_proj, fc1, fc2).

Tests whether the MOSS-Image laws generalize to a 50-block 3-modality (video/text/audio)
video DiT:
  1. Late-block Rank-1 phase transition (PR cliff, E@r1 spike).
  2. Step-1 AdaLN detector: |cos(v1, shift_mlp/shift_msa(sigma, modality))| peaking at
     sigma -> 1.0 (t -> 0.0), and which modality (video/text/audio) v1 locks onto.
  3. Zero-sampling analytical Step-1 kick predicting the collapsed block (cf. ReDiverse B45).
  4. Cross-adapter alignment across 4-step vs 8-step, FL2V vs Ref2V, and independent trainers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors import safe_open


DEFAULT_BASE = os.environ.get(
    "H3_BASE_CHECKPOINT",
    "",
)
DEFAULT_OUT = os.path.join(
    os.environ.get("DETANGLE_TURBO_OUT", "."),
    "exp6_h3_mi",
)

PROJS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
MODALITIES = ("video", "text", "audio")  # SEG_TAG: video=0, text=1, audio=2
SIGMA_GRID = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.75, 0.85, 0.90, 0.95, 0.98, 1.0]


def qr_svd(B: torch.Tensor, A: torch.Tensor, scale: float = 1.0):
    """Exact SVD of scale * (B @ A) via thin QR; B: [m, r], A: [r, n]."""
    B = B.float()
    A = A.float()
    qb, rb = torch.linalg.qr(B, mode="reduced")
    qa, ra = torch.linalg.qr(A.T, mode="reduced")
    core = (rb @ ra.T) * float(scale)
    u_c, s, vh_c = torch.linalg.svd(core, full_matrices=False)
    u1 = qb @ u_c[:, 0]
    v1 = qa @ vh_c[0, :]
    # Normalize just in case of numerical drift
    u1 = u1 / u1.norm().clamp_min(1e-12)
    v1 = v1 / v1.norm().clamp_min(1e-12)
    return s, u1, v1


def parse_h3_lora_pairs(path: str):
    """Return dict[(block_idx, proj_name)] -> (k_A, k_B, k_alpha_or_None)."""
    pat = re.compile(
        r"^(?:diffusion_model\.)?blocks\.(\d+)\.(attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))\.(lora_A|lora_B|lora_down|lora_up)\.weight$"
    )
    found: dict[tuple[int, str], dict[str, str]] = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        key_set = set(keys)
    for k in keys:
        m = pat.match(k)
        if not m:
            continue
        b = int(m.group(1))
        proj = m.group(2)
        kind = m.group(3)
        slot = "A" if kind in ("lora_A", "lora_down") else "B"
        entry = found.setdefault((b, proj), {})
        entry[slot] = k
        prefix = k.rsplit(".", 2)[0]
        if f"{prefix}.alpha" in key_set:
            entry["alpha"] = f"{prefix}.alpha"
    return {k: v for k, v in found.items() if "A" in v and "B" in v}


def load_h3_adaln_shifts(base_path: str, n_blocks: int = 50):
    """Load curve-form AdaLN shift_msa and shift_mlp for every block & sigma in SIGMA_GRID.

    Returns:
      shift_msa: [n_blocks, len(SIGMA_GRID), 3, hidden]
      shift_mlp: [n_blocks, len(SIGMA_GRID), 3, hidden]
      scale_mlp: [n_blocks, len(SIGMA_GRID), 3, hidden]
    """
    with safe_open(base_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        if "adaln_t_table" not in keys:
            raise RuntimeError("Base checkpoint is not curve-form (missing adaln_t_table)")
        table = f.get_tensor("adaln_t_table").float()  # [1025, t_dim]
        # Model convention: t = 1 - sigma; pos = t * (N - 1)
        t_vals = torch.tensor([1.0 - s for s in SIGMA_GRID], dtype=torch.float32).clamp(0.0, 1.0)
        pos = t_vals * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))  # [M, 8]

        # Probe hidden dim from block 0
        b0_bias = f.get_tensor("blocks.0.adaln_proj.linear.bias").float()
        hidden = b0_bias.numel() // (6 * 3)
        M = len(SIGMA_GRID)
        shift_msa = torch.empty((n_blocks, M, 3, hidden), dtype=torch.float32)
        shift_mlp = torch.empty((n_blocks, M, 3, hidden), dtype=torch.float32)
        scale_mlp = torch.empty((n_blocks, M, 3, hidden), dtype=torch.float32)
        for b in range(n_blocks):
            w = f.get_tensor(f"blocks.{b}.adaln_proj.linear.weight").float()  # [96768, 8]
            bias = f.get_tensor(f"blocks.{b}.adaln_proj.linear.bias").float()
            # apply_silu = False for curve-form checkpoints (minimax/model.py L526)
            out = t_emb @ w.T + bias  # [M, 3 * 6 * hidden]
            out = out.view(M, 3, 6, hidden)
            # chunk(6, dim=-1): 0=shift_msa, 1=scale_msa, 2=gate_msa, 3=shift_mlp, 4=scale_mlp, 5=gate_mlp
            shift_msa[b] = out[:, :, 0, :]
            shift_mlp[b] = out[:, :, 3, :]
            scale_mlp[b] = out[:, :, 4, :]
    return shift_msa, shift_mlp, scale_mlp


def analyze_adapter(name: str, path: str, shift_msa: torch.Tensor, shift_mlp: torch.Tensor, n_blocks: int = 50):
    t0 = time.time()
    pairs = parse_h3_lora_pairs(path)
    out = {
        "name": name,
        "path_basename": os.path.basename(path),
        "size_mb": os.path.getsize(path) / (1024 * 1024),
        "n_pairs": len(pairs),
        "blocks": {},
    }
    vecs: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, float]] = {}

    with safe_open(path, framework="pt", device="cpu") as f:
        for b in range(n_blocks):
            b_rec = {}
            for proj in PROJS:
                spec = pairs.get((b, proj))
                if spec is None:
                    continue
                A = f.get_tensor(spec["A"]).float()
                B = f.get_tensor(spec["B"]).float()
                rank = A.shape[0]
                if "alpha" in spec:
                    alpha = float(f.get_tensor(spec["alpha"]).item())
                    scale = alpha / rank
                else:
                    scale = 1.0
                s, u1, v1 = qr_svd(B, A, scale=scale)
                e = s * s
                tot = float(e.sum().item())
                if tot <= 0:
                    continue
                er1 = float(e[0].item() / tot)
                er4 = float(e[:4].sum().item() / tot)
                pr = float((tot * tot) / float((e * e).sum().item()))
                frob = math.sqrt(tot)
                s1 = float(s[0].item())
                rec = {
                    "rank": int(rank),
                    "scale": round(scale, 6),
                    "s1": s1,
                    "frob": frob,
                    "e_r1": er1,
                    "e_r4": er4,
                    "pr": pr,
                }
                if proj in ("attn.qkv_proj", "mlp.fc1"):
                    sh_table = shift_msa[b] if proj == "attn.qkv_proj" else shift_mlp[b]  # [M, 3, D]
                    cos_by_mod = {}
                    kick_by_mod = {}
                    for mi, mname in enumerate(MODALITIES):
                        sh = sh_table[:, mi, :]  # [M, D]
                        dots = (sh @ v1).abs()  # [M]
                        norms = sh.norm(dim=-1).clamp_min(1e-12)
                        coses = (dots / norms).tolist()
                        cos_by_mod[mname] = [round(x, 5) for x in coses]
                        # Zero-sampling Step-1 kick: |s1 * <v1, shift(sigma=1.0)>|
                        kick_by_mod[mname] = round(s1 * float(dots[-1].item()), 5)
                    rec["cos_shift"] = cos_by_mod
                    rec["kick_s1"] = kick_by_mod
                b_rec[proj] = rec
                vecs[(b, proj)] = (u1, v1, s1)
            out["blocks"][str(b)] = b_rec
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out, vecs


def make_plots(results: dict, all_vecs: dict, out_dir: Path):
    names = list(results.keys())
    blocks = list(range(50))

    # 1. Block profiles: PR, E@r1, and Step-1 AdaLN kick for mlp.fc1 (video modality)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    for name in names:
        res = results[name]
        prs = [res["blocks"].get(str(b), {}).get("mlp.fc1", {}).get("pr", np.nan) for b in blocks]
        er1s = [res["blocks"].get(str(b), {}).get("mlp.fc1", {}).get("e_r1", np.nan) for b in blocks]
        kicks = [res["blocks"].get(str(b), {}).get("mlp.fc1", {}).get("kick_s1", {}).get("video", np.nan) for b in blocks]
        axes[0].plot(blocks, prs, marker=".", linewidth=1.6, label=name)
        axes[1].plot(blocks, er1s, marker=".", linewidth=1.6, label=name)
        axes[2].plot(blocks, kicks, marker=".", linewidth=1.6, label=name)

    for ax in axes:
        ax.axvline(45, color="crimson", linestyle="--", alpha=0.65, linewidth=1.2, label="ReDiverse H3 b*=45" if ax is axes[0] else None)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Effective Rank (PR)\nmlp.fc1")
    axes[0].set_title("MiniMax-H3 (50 Blocks): Universal Late-Block Rank-1 Cliff & Step-1 AdaLN Kick")
    axes[0].legend(fontsize=8, ncol=3, loc="upper right")
    axes[1].set_ylabel("Rank-1 Energy (E@r1)\nmlp.fc1")
    axes[1].set_ylim(0, 1.02)
    axes[2].set_ylabel("Zero-Sampling Step-1 Kick\n|s1 * <v1, shift_mlp(s=1, vid)>|")
    axes[2].set_xlabel("MiniMax-H3 DiT Block Index (0..49)")
    fig.tight_layout()
    fig.savefig(out_dir / "exp6_h3_block_profiles.png", dpi=150)
    plt.close(fig)

    # 2. AdaLN |cos(v1, shift(sigma))| across sigma for video vs text vs audio (mean over B30..B49)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    rep_models = names[:4]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    for pi, (proj, title) in enumerate([("mlp.fc1", "mlp.fc1 vs shift_mlp(sigma)"), ("attn.qkv_proj", "attn.qkv_proj vs shift_msa(sigma)")]):
        ax = axes[pi]
        for ci, name in enumerate(rep_models):
            res = results[name]
            for mi, (mname, ls) in enumerate([("video", "-"), ("text", "--"), ("audio", ":")]):
                curves = []
                for b in range(30, 50):
                    c = res["blocks"].get(str(b), {}).get(proj, {}).get("cos_shift", {}).get(mname)
                    if c is not None:
                        curves.append(c)
                if curves:
                    mean_c = np.mean(curves, axis=0)
                    lbl = f"{name} ({mname})" if ci == 0 or mname == "video" else None
                    ax.plot(SIGMA_GRID, mean_c, linestyle=ls, color=colors[ci], linewidth=1.8 if mname == "video" else 1.1, alpha=0.95 if mname == "video" else 0.55, label=lbl)
        ax.set_title(f"Late Blocks B30-49: {title}")
        ax.set_xlabel("Noise level sigma (Step 1 = 1.0, t = 1 - sigma)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("Mean |cos(v1, AdaLN shift(sigma))|")
    fig.tight_layout()
    fig.savefig(out_dir / "exp6_h3_adaln_curves.png", dpi=150)
    plt.close(fig)

    # 3. Cross-adapter alignment matrix on late blocks B30..B49 (mlp.fc1 v1 & u1)
    n = len(names)
    mat_v1 = np.zeros((n, n))
    mat_u1 = np.zeros((n, n))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            vs, us = [], []
            for b in range(30, 50):
                ki = all_vecs[ni].get((b, "mlp.fc1"))
                kj = all_vecs[nj].get((b, "mlp.fc1"))
                if ki is not None and kj is not None:
                    vs.append(abs(float(torch.dot(ki[1], kj[1]).item())))
                    us.append(abs(float(torch.dot(ki[0], kj[0]).item())))
            mat_v1[i, j] = float(np.mean(vs)) if vs else 0.0
            mat_u1[i, j] = float(np.mean(us)) if us else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, mat, ttl in [(axes[0], mat_v1, "Late Blocks B30-49 |cos(v1)| (Input Detector)"), (axes[1], mat_u1, "Late Blocks B30-49 |cos(u1)| (Output Steering)")]:
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_title(ttl)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] < 0.6 else "black", fontsize=7.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "exp6_h3_cross_alignment.png", dpi=150)
    plt.close(fig)
    return {"mat_v1": mat_v1.tolist(), "mat_u1": mat_u1.tolist(), "names": names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Path to curve-form MiniMax-H3 base safetensors")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--lora", action="append", required=True, help="name=path pairs")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading H3 AdaLN curves from {os.path.basename(args.base)}...")
    t0 = time.time()
    shift_msa, shift_mlp, _ = load_h3_adaln_shifts(args.base, n_blocks=50)
    print(f"  Loaded 50 blocks AdaLN shift tables in {time.time() - t0:.2f}s (hidden={shift_mlp.shape[-1]})")

    results = {}
    all_vecs = {}
    for item in args.lora:
        name, path = item.split("=", 1)
        if not os.path.exists(path):
            print(f"  [SKIP missing] {name}")
            continue
        print(f"Analyzing {name} ({os.path.basename(path)})...")
        res, vecs = analyze_adapter(name, path, shift_msa, shift_mlp, n_blocks=50)
        results[name] = res
        all_vecs[name] = vecs
        # Print concise summary
        early_er1 = np.mean([res["blocks"][str(b)]["mlp.fc1"]["e_r1"] for b in range(0, 20) if "mlp.fc1" in res["blocks"][str(b)]])
        late_er1 = np.mean([res["blocks"][str(b)]["mlp.fc1"]["e_r1"] for b in range(30, 50) if "mlp.fc1" in res["blocks"][str(b)]])
        late_pr = np.mean([res["blocks"][str(b)]["mlp.fc1"]["pr"] for b in range(30, 50) if "mlp.fc1" in res["blocks"][str(b)]])
        cos_v_s0 = np.mean([res["blocks"][str(b)]["mlp.fc1"]["cos_shift"]["video"][0] for b in range(30, 50) if "mlp.fc1" in res["blocks"][str(b)]])
        cos_v_s1 = np.mean([res["blocks"][str(b)]["mlp.fc1"]["cos_shift"]["video"][-1] for b in range(30, 50) if "mlp.fc1" in res["blocks"][str(b)]])
        cos_t_s1 = np.mean([res["blocks"][str(b)]["mlp.fc1"]["cos_shift"]["text"][-1] for b in range(30, 50) if "mlp.fc1" in res["blocks"][str(b)]])
        cos_a_s1 = np.mean([res["blocks"][str(b)]["mlp.fc1"]["cos_shift"]["audio"][-1] for b in range(30, 50) if "mlp.fc1" in res["blocks"][str(b)]])
        kicks = [(b, res["blocks"][str(b)]["mlp.fc1"]["kick_s1"]["video"]) for b in range(50) if "mlp.fc1" in res["blocks"][str(b)]]
        peak_b, peak_k = max(kicks, key=lambda kv: kv[1])
        mean_k_late = float(np.mean([k for b, k in kicks if b >= 30]))
        print(
            f"  {name:20s} | {res['size_mb']:6.1f}MB | E@r1 early={early_er1:.3f} late={late_er1:.3f} PR_late={late_pr:5.2f} "
            f"| cos_mlp(s=0->1) vid={cos_v_s0:.3f}->{cos_v_s1:.3f} txt={cos_t_s1:.3f} aud={cos_a_s1:.3f} "
            f"| kick peak=B{peak_b:02d} ({peak_k:.2f}) mean_late={mean_k_late:.2f} [{res['elapsed_s']}s]"
        )

    align = make_plots(results, all_vecs, out_dir)

    # Also compute exact minimal Rank-1 size table for MiniMax-H3 (hidden=5376, qkv=21504, out_in=7168, ffn=14336)
    def r1_bytes(n_blks, projs, bpe=2):
        # qkv_proj: (21504+5376), out_proj: (5376+7168), fc1: (28672+5376), fc2: (5376+14336)
        dims = {"qkv": 21504 + 5376, "out": 5376 + 7168, "fc1": 28672 + 5376, "fc2": 5376 + 14336}
        return n_blks * sum(dims[p] for p in projs) * bpe

    size_table = {
        "full_r128_bf16_mb": round(1900.0, 1),
        "r1_all50_all4_bf16_mb": round(r1_bytes(50, ("qkv", "out", "fc1", "fc2"), 2) / (1024 * 1024), 2),
        "r1_B28_49_all4_bf16_mb": round(r1_bytes(22, ("qkv", "out", "fc1", "fc2"), 2) / (1024 * 1024), 2),
        "r1_B28_49_ffn_only_bf16_mb": round(r1_bytes(22, ("fc1", "fc2"), 2) / (1024 * 1024), 2),
        "r1_B28_49_all4_fp32_mb": round(r1_bytes(22, ("qkv", "out", "fc1", "fc2"), 4) / (1024 * 1024), 2),
    }

    summary = {
        "sigma_grid": SIGMA_GRID,
        "modalities": list(MODALITIES),
        "size_table": size_table,
        "alignment_late_b30_49": align,
        "adapters": results,
    }
    with open(out_dir / "exp6_h3_weight_mi.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nH3 Minimal Rank-1 Size Table:", json.dumps(size_table))
    print(f"Saved results and plots to {out_dir}")


if __name__ == "__main__":
    main()
