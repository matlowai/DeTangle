#!/usr/bin/env python3
"""Phase 10 / Exp 51: Multi-Architecture Spectral Law Extensions (GPU thin-QR & Exact SVD MI):

Part A — 9th DiT Variant: MoE Dual-Expert Turbo MI (`Wan 2.2 A14B` High-Noise vs Low-Noise 4-Step Experts)
  In Wan 2.2 MoE, the High-Noise expert ONLY handles early high-sigma steps (sigma > 0.875, incl. Step 1!),
  while the Low-Noise expert ONLY handles late low-sigma detail steps (sigma < 0.875).
  We profile 3 independent paired Wan 2.2 4-step High/Low LoRA pairs (6 adapters, 40 blocks each) plus
  Wan 2.1 R256 reference:
    1. `wan2.2_t2v_lightx2v_4steps_lora_v1.1_{high,low}_noise` (Rank 64)
    2. `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise` (Rank 64)
    3. `Wan2.2-T2V-A14B-4steps-lora-250928{high,low}_noise_model` (Rank 128)
  Measures per-block effective rank PR(b), E@r1(b), Frobenius energy ||dW||_F(b), and cross-expert
  principal-vector alignment |cos(v1_high, v1_low)| & |cos(u1_high, u1_low)|!

Part B — 2nd-Family Anti-Distillation Geometry Law (`Z-Image 6.15B` Zero-Shift NextDiT)
  Compares `zimage_turbo_training_adapter_v1.safetensors` (Ostris De-Distill Rank-32 LoRA) against exact
  BF16 `zimage-turbo - zimage-base` across all 30 blocks (B00..B29) on BOTH `adaLN_modulation.0` AND
  attention/MLP weights (`to_q/k/v/out`, `w1/w2/w3`): PR(b), E@r1(b), ||dW||_F(b), |cos(v1_train, v1_turbo)|,
  |cos(u1_train, u1_turbo)|, and signed Frobenius cosine cos_F!
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import safetensors as st
import torch

from moss_turbo_pipe import env_path


def thin_qr_svd_lora(A: torch.Tensor, B: torch.Tensor, alpha: float | None = None):
    """Exact singular values and top-(u1, v1) of delta = scale * (B @ A) via thin QR on GPU."""
    r = A.shape[0]
    scale = (float(alpha) / float(r)) if alpha is not None else 1.0
    Bf = B.float() * scale
    Af = A.float()
    Qb, Rb = torch.linalg.qr(Bf, mode="reduced")
    Qa, Ra = torch.linalg.qr(Af.T, mode="reduced")
    M = Rb @ Ra.T
    U_m, S, Vh_m = torch.linalg.svd(M, full_matrices=False)
    s2 = S.pow(2)
    tot = float(s2.sum().item())
    pr = float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-12)).item()) if tot > 1e-12 else 0.0
    er1 = float((s2[0] / (tot + 1e-12)).item()) if tot > 1e-12 else 0.0
    frob = float(s2.sum().sqrt().item())
    u1 = (Qb @ U_m[:, 0])
    v1 = (Qa @ Vh_m[0, :])
    return pr, er1, frob, u1, v1


def parse_lora_pairs(path: Path, device: torch.device):
    """Load LoRA (down/A, up/B, alpha) keyed by canonical base module path."""
    groups: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    with st.safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".lora_down.weight") or k.endswith(".lora_A.weight"):
                base = re.sub(r"\.(lora_down|lora_A)\.weight$", "", k)
                groups[base]["A"] = f.get_tensor(k)
            elif k.endswith(".lora_up.weight") or k.endswith(".lora_B.weight"):
                base = re.sub(r"\.(lora_up|lora_B)\.weight$", "", k)
                groups[base]["B"] = f.get_tensor(k)
            elif k.endswith(".alpha"):
                base = k[:-len(".alpha")]
                groups[base]["alpha"] = f.get_tensor(k)
    return groups


def profile_wan22_adapter(path: Path, device: torch.device):
    """Profile all 40 blocks of a Wan 2.2 LoRA adapter."""
    groups = parse_lora_pairs(path, device)
    blk_re = re.compile(r"(?:diffusion_model\.)?blocks\.(\d+)\.(.+)")
    by_blk = defaultdict(lambda: {"pr": [], "er1": [], "frob2": 0.0, "vecs": {}})
    for base, d in groups.items():
        if "A" not in d or "B" not in d:
            continue
        m = blk_re.match(base)
        if not m:
            continue
        b = int(m.group(1))
        sub = m.group(2)
        alpha = float(d["alpha"].item()) if "alpha" in d else None
        A = d["A"].to(device)
        B = d["B"].to(device)
        pr, er1, frob, u1, v1 = thin_qr_svd_lora(A, B, alpha)
        by_blk[b]["pr"].append(pr)
        by_blk[b]["er1"].append(er1)
        by_blk[b]["frob2"] += frob * frob
        by_blk[b]["vecs"][sub] = (u1.cpu(), v1.cpu(), frob)
    n_blks = max(by_blk.keys()) + 1 if by_blk else 40
    out = {
        "n_blocks": n_blks,
        "pr": [round(float(np.mean(by_blk[b]["pr"])), 3) if by_blk[b]["pr"] else 0.0 for b in range(n_blks)],
        "er1": [round(float(np.mean(by_blk[b]["er1"])), 4) if by_blk[b]["er1"] else 0.0 for b in range(n_blks)],
        "frob": [round(float(np.sqrt(by_blk[b]["frob2"])), 3) for b in range(n_blks)],
    }
    return out, by_blk


def cross_expert_alignment(by_hi, by_lo, n_blks: int):
    v_cos_blk, u_cos_blk = [], []
    for b in range(n_blks):
        vc, uc = [], []
        for sub, (uh, vh, _) in by_hi[b]["vecs"].items():
            if sub in by_lo[b]["vecs"]:
                ul, vl, _ = by_lo[b]["vecs"][sub]
                if vh.shape == vl.shape and uh.shape == ul.shape:
                    vc.append(abs(float(torch.dot(vh, vl).item())))
                    uc.append(abs(float(torch.dot(uh, ul).item())))
        v_cos_blk.append(round(float(np.mean(vc)), 4) if vc else 0.0)
        u_cos_blk.append(round(float(np.mean(uc)), 4) if uc else 0.0)
    return v_cos_blk, u_cos_blk


def run_part_a_wan22(models_root: Path, out_root: Path, device: torch.device):
    print("\n=== Exp 51A: Wan 2.2 A14B Dual-Expert MoE High-Noise vs Low-Noise Turbo MI ===")
    loras = models_root / "loras"
    pairs = [
        (
            "t2v_lx2v_v11",
            "Wan2.2 T2V LightX2V v1.1 (R64)",
            loras / "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
            loras / "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors",
        ),
        (
            "i2v_lx2v_v10",
            "Wan2.2 I2V LightX2V v1.0 (R64)",
            loras / "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
            loras / "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
        ),
        (
            "t2v_250928_r128",
            "Wan2.2 T2V A14B 250928 (R128)",
            loras / "wan22/t2v/Wan2.2-T2V-A14B-4steps-lora-250928high_noise_model.safetensors",
            loras / "wan22/t2v/Wan2.2-T2V-A14B-4steps-lora-250928low_noise_model.safetensors",
        ),
    ]
    res = {}
    for pk, plbl, p_hi, p_lo in pairs:
        t0 = time.time()
        hi_prof, by_hi = profile_wan22_adapter(p_hi, device)
        lo_prof, by_lo = profile_wan22_adapter(p_lo, device)
        v_cos, u_cos = cross_expert_alignment(by_hi, by_lo, hi_prof["n_blocks"])
        dt = time.time() - t0
        hi_e, hi_l = float(np.mean(hi_prof["pr"][:15])), float(np.mean(hi_prof["pr"][28:]))
        lo_e, lo_l = float(np.mean(lo_prof["pr"][:15])), float(np.mean(lo_prof["pr"][28:]))
        hi_er1_l = float(np.mean(hi_prof["er1"][28:]))
        lo_er1_l = float(np.mean(lo_prof["er1"][28:]))
        print(
            f"  [{pk}] ({dt:.1f}s) | HIGH PR {hi_e:.2f}->{hi_l:.2f} (late E@r1 {hi_er1_l*100:.1f}%) | "
            f"LOW PR {lo_e:.2f}->{lo_l:.2f} (late E@r1 {lo_er1_l*100:.1f}%) | "
            f"late |v1_cos|={np.mean(v_cos[28:]):.3f} |u1_cos|={np.mean(u_cos[28:]):.3f}"
        )
        res[pk] = {
            "label": plbl,
            "high": hi_prof,
            "low": lo_prof,
            "v1_cos_hi_lo": v_cos,
            "u1_cos_hi_lo": u_cos,
            "summary": {
                "high_early_pr": round(hi_e, 2), "high_late_pr": round(hi_l, 2),
                "high_late_er1": round(hi_er1_l, 4),
                "low_early_pr": round(lo_e, 2), "low_late_pr": round(lo_l, 2),
                "low_late_er1": round(lo_er1_l, 4),
                "early_v1_cos": round(float(np.mean(v_cos[:15])), 4),
                "late_v1_cos": round(float(np.mean(v_cos[28:])), 4),
                "late_u1_cos": round(float(np.mean(u_cos[28:])), 4),
                "high_peak_frob_blk": int(np.argmax(hi_prof["frob"])),
                "low_peak_frob_blk": int(np.argmax(lo_prof["frob"])),
            },
        }
        del by_hi, by_lo
        torch.cuda.empty_cache()

    # Plot 3-panel Wan 2.2 MoE Dual-Expert figure
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)
    xs = np.arange(40)
    colors = {"t2v_lx2v_v11": "#e74c3c", "i2v_lx2v_v10": "#2980b9", "t2v_250928_r128": "#27ae60"}
    for pk, entry in res.items():
        c = colors[pk]
        lbl = entry["label"].split(" (")[0]
        axes[0].plot(xs, entry["high"]["pr"], color=c, lw=2.3, ls="-", label=f"{lbl} HIGH-Noise (Step 1)")
        axes[0].plot(xs, entry["low"]["pr"], color=c, lw=1.9, ls="--", alpha=0.8, label=f"{lbl} LOW-Noise (Detail)")
        axes[1].plot(xs, [v * 100 for v in entry["high"]["er1"]], color=c, lw=2.3, ls="-", label=f"{lbl} HIGH")
        axes[1].plot(xs, [v * 100 for v in entry["low"]["er1"]], color=c, lw=1.9, ls="--", alpha=0.8, label=f"{lbl} LOW")
        axes[2].plot(xs, entry["v1_cos_hi_lo"], color=c, lw=2.3, ls="-", label=f"{lbl} |cos(v1)|")
        axes[2].plot(xs, entry["u1_cos_hi_lo"], color=c, lw=1.7, ls=":", alpha=0.85, label=f"{lbl} |cos(u1)|")
    for ax in axes:
        ax.axvline(28, color="#555", ls="--", lw=1.2, alpha=0.7)
        ax.text(28.4, ax.get_ylim()[1] * 0.90 if ax.get_ylim()[1] > 0 else 0.9, "B28 (72%)\nReDiverse b*", fontsize=8, color="#444")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("Wan 2.2 Transformer Block (0..39)")
    axes[0].set_title("A. Effective Rank PR(b): HIGH-Noise vs LOW-Noise MoE Experts", fontweight="bold")
    axes[0].set_ylabel("Mean Layer Participation Ratio (PR)")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[1].set_title("B. Top-1 Singular Energy E@r1 (%): Step-1 Collapse by Expert", fontweight="bold")
    axes[1].set_ylabel("Rank-1 Energy Share (%)")
    axes[1].legend(fontsize=7.5, loc="upper left")
    axes[2].set_title("C. Cross-Expert Alignment: HIGH-Noise vs LOW-Noise (|v1|, |u1|)", fontweight="bold")
    axes[2].set_ylabel("Mean |Cosine Similarity| (random ~ 0.014)")
    axes[2].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Exp 51A: 9th DiT Variant — Wan 2.2 A14B MoE Dual-Expert Turbo Distillation MI (3 Paired Suites)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_root / "exp51a_wan22_moe_dual_expert_mi.png", bbox_inches="tight")
    plt.close(fig)
    return res


def _open_sharded_index(tf_dir: Path):
    """Map every key to its shard Path without loading weights into RAM."""
    idx = {}
    for p in sorted(tf_dir.glob("*.safetensors")):
        with st.safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                idx[k] = p
    return idx


def run_part_b_zimage_antidistill(models_root: Path, out_root: Path, device: torch.device):
    print("\n=== Exp 51B: 2nd-Family Anti-Distillation Geometry Law (Z-Image 6.15B Zero-Shift NextDiT) ===")
    ta_path = models_root / "loras/z-image/zimage_turbo_training_adapter_v1.safetensors"
    tb_dir = models_root / "diffusion_models/zimage-turbo/transformer"
    bs_dir = models_root / "diffusion_models/zimage/transformer"
    tb_idx = _open_sharded_index(tb_dir)
    bs_idx = _open_sharded_index(bs_dir)
    print(f"  Training Adapter: {ta_path.name} | Sharded keys: turbo={len(tb_idx)}, base={len(bs_idx)}")

    ta_groups = parse_lora_pairs(ta_path, device)
    lay_re = re.compile(r"diffusion_model\.layers\.(\d+)\.(.+)")
    n_blks = 30

    ta_adaln = {"pr": [0.0]*n_blks, "er1": [0.0]*n_blks, "frob": [0.0]*n_blks}
    ta_linear = {"pr": [[] for _ in range(n_blks)], "er1": [[] for _ in range(n_blks)], "frob2": [0.0]*n_blks}
    align_adaln = {"v1_cos": [0.0]*n_blks, "u1_cos": [0.0]*n_blks, "cos_f": [0.0]*n_blks, "turbo_pr": [0.0]*n_blks, "turbo_er1": [0.0]*n_blks, "turbo_frob": [0.0]*n_blks}
    align_linear = {"v1_cos": [[] for _ in range(n_blks)], "u1_cos": [[] for _ in range(n_blks)], "cos_f": [[] for _ in range(n_blks)]}

    # Open shard handles lazily (zero full-checkpoint CPU RAM spike!)
    tb_handles = {p: st.safe_open(str(p), framework="pt", device="cpu") for p in set(tb_idx.values())}
    bs_handles = {p: st.safe_open(str(p), framework="pt", device="cpu") for p in set(bs_idx.values())}

    def _get_diff(mod_key: str) -> torch.Tensor | None:
        k = f"{mod_key}.weight"
        if k in tb_idx and k in bs_idx:
            return tb_handles[tb_idx[k]].get_tensor(k).float() - bs_handles[bs_idx[k]].get_tensor(k).float()
        return None

    try:
        for base, d in sorted(ta_groups.items()):
            if "A" not in d or "B" not in d:
                continue
            m = lay_re.match(base)
            if not m:
                continue
            b = int(m.group(1))
            sub = m.group(2)
            alpha = float(d["alpha"].item()) if "alpha" in d else float(d["A"].shape[0])
            A = d["A"].to(device)
            B = d["B"].to(device)
            pr, er1, frob, u1_ta, v1_ta = thin_qr_svd_lora(A, B, alpha)

            dw = _get_diff(f"layers.{b}.{sub}")
            v_cos = u_cos = cos_f = 0.0
            if dw is not None and dw.shape == (B.shape[0], A.shape[1]):
                dw_g = dw.to(device)
                r = A.shape[0]
                scale = alpha / float(r)
                inner = float(((A.float() @ dw_g.T) * (B.float().T * scale)).sum().item())
                dw_frob = float(dw_g.norm().item())
                cos_f = inner / max(frob * dw_frob, 1e-12)
                if sub == "adaLN_modulation.0":
                    U_d, S_d, Vh_d = torch.linalg.svd(dw_g, full_matrices=False)
                    s2 = S_d.pow(2)
                    align_adaln["turbo_pr"][b] = round(float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-12)).item()), 3)
                    align_adaln["turbo_er1"][b] = round(float((s2[0] / (s2.sum() + 1e-12)).item()), 4)
                    align_adaln["turbo_frob"][b] = round(dw_frob, 2)
                    u1_d, v1_d = U_d[:, 0], Vh_d[0, :]
                else:
                    U_d, S_d, V_d = torch.svd_lowrank(dw_g, q=8, niter=4)
                    u1_d, v1_d = U_d[:, 0], V_d[:, 0]
                v_cos = abs(float(torch.dot(v1_ta, v1_d).item()))
                u_cos = abs(float(torch.dot(u1_ta, u1_d).item()))
                del dw_g

            if sub == "adaLN_modulation.0":
                ta_adaln["pr"][b] = round(pr, 3)
                ta_adaln["er1"][b] = round(er1, 4)
                ta_adaln["frob"][b] = round(frob, 3)
                align_adaln["v1_cos"][b] = round(v_cos, 4)
                align_adaln["u1_cos"][b] = round(u_cos, 4)
                align_adaln["cos_f"][b] = round(cos_f, 4)
            else:
                ta_linear["pr"][b].append(pr)
                ta_linear["er1"][b].append(er1)
                ta_linear["frob2"][b] += frob * frob
                align_linear["v1_cos"][b].append(v_cos)
                align_linear["u1_cos"][b].append(u_cos)
                align_linear["cos_f"][b].append(cos_f)
    finally:
        tb_handles.clear()
        bs_handles.clear()

    ta_lin_agg = {
        "pr": [round(float(np.mean(v)), 3) for v in ta_linear["pr"]],
        "er1": [round(float(np.mean(v)), 4) for v in ta_linear["er1"]],
        "frob": [round(float(np.sqrt(v)), 3) for v in ta_linear["frob2"]],
        "v1_cos": [round(float(np.mean(v)), 4) if v else 0.0 for v in align_linear["v1_cos"]],
        "u1_cos": [round(float(np.mean(v)), 4) if v else 0.0 for v in align_linear["u1_cos"]],
        "cos_f": [round(float(np.mean(v)), 4) if v else 0.0 for v in align_linear["cos_f"]],
    }
    res_b = {
        "training_adapter_adaln": ta_adaln,
        "training_adapter_linear": ta_lin_agg,
        "adaln_alignment_vs_turbo": align_adaln,
        "summary": {
            "ta_adaln_early_pr": round(float(np.mean(ta_adaln["pr"][:10])), 2),
            "ta_adaln_late_pr": round(float(np.mean(ta_adaln["pr"][20:])), 2),
            "ta_adaln_late_er1": round(float(np.mean(ta_adaln["er1"][20:])), 4),
            "ta_lin_early_pr": round(float(np.mean(ta_lin_agg["pr"][:10])), 2),
            "ta_lin_late_pr": round(float(np.mean(ta_lin_agg["pr"][20:])), 2),
            "adaln_mean_v1_cos": round(float(np.mean(align_adaln["v1_cos"])), 4),
            "adaln_late_v1_cos": round(float(np.mean(align_adaln["v1_cos"][20:])), 4),
            "adaln_late_u1_cos": round(float(np.mean(align_adaln["u1_cos"][20:])), 4),
            "adaln_mean_cos_f": round(float(np.mean(align_adaln["cos_f"])), 4),
            "adaln_late_cos_f": round(float(np.mean(align_adaln["cos_f"][20:])), 4),
            "adaln_b28_cos_f": align_adaln["cos_f"][28],
            "lin_mean_cos_f": round(float(np.mean(ta_lin_agg["cos_f"])), 4),
            "lin_late_cos_f": round(float(np.mean(ta_lin_agg["cos_f"][20:])), 4),
            "lin_late_v1_cos": round(float(np.mean(ta_lin_agg["v1_cos"][20:])), 4),
            "adaln_rand_floor_v1": round(float(1.0 / np.sqrt(256.0)), 4),
            "lin_rand_floor_v1": round(float(1.0 / np.sqrt(3840.0)), 4),
        },
    }
    print("  Z-Image Anti-Distillation Summary:", json.dumps(res_b["summary"], indent=2))

    # Plot 3-panel Z-Image Anti-Distillation Geometry figure
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)
    xs = np.arange(n_blks)
    axes[0].plot(xs, ta_adaln["pr"], "o-", color="#e74c3c", lw=2.3, ms=4, label="Training Adapter adaLN PR")
    axes[0].plot(xs, align_adaln["turbo_pr"], "s--", color="#2c3e50", lw=2.0, ms=4, label="Full Turbo−Base adaLN PR")
    axes[0].plot(xs, ta_lin_agg["pr"], "^-", color="#2980b9", lw=2.0, ms=4, label="Training Adapter Attn/MLP PR (R32)")
    axes[0].set_title("A. Effective Rank PR(b): Training Adapter vs Turbo Diff", fontweight="bold")
    axes[0].set_xlabel("Z-Image NextDiT Block (0..29)")
    axes[0].set_ylabel("Participation Ratio (PR)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(xs, align_adaln["v1_cos"], "o-", color="#e74c3c", lw=2.3, ms=4, label="adaLN |cos(v1_TA, v1_Turbo)|")
    axes[1].plot(xs, align_adaln["u1_cos"], "s--", color="#8e44ad", lw=2.0, ms=4, label="adaLN |cos(u1_TA, u1_Turbo)|")
    axes[1].plot(xs, ta_lin_agg["v1_cos"], "^-", color="#2980b9", lw=2.0, ms=4, label="Attn/MLP |cos(v1_TA, v1_Turbo)|")
    axes[1].axhline(1.0 / np.sqrt(256.0), color="#e74c3c", ls=":", lw=1.2, alpha=0.7, label="adaLN random floor (0.0625)")
    axes[1].axhline(1.0 / np.sqrt(3840.0), color="#2980b9", ls=":", lw=1.2, alpha=0.7, label="Attn/MLP random floor (0.0161)")
    axes[1].set_title("B. Principal Subspace Lock-On (Training Adapter vs Turbo)", fontweight="bold")
    axes[1].set_xlabel("Z-Image NextDiT Block (0..29)")
    axes[1].set_ylabel("|Cosine Similarity|")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(xs, align_adaln["cos_f"], "o-", color="#e74c3c", lw=2.3, ms=4, label="adaLN Signed cos_F(TA, Turbo−Base)")
    axes[2].plot(xs, ta_lin_agg["cos_f"], "^-", color="#2980b9", lw=2.0, ms=4, label="Attn/MLP Signed cos_F(TA, Turbo−Base)")
    axes[2].axhline(0.0, color="#333", ls="--", lw=1.0, alpha=0.7)
    axes[2].set_title("C. Signed Frobenius Alignment (Anti-Distill Negation Check)", fontweight="bold")
    axes[2].set_xlabel("Z-Image NextDiT Block (0..29)")
    axes[2].set_ylabel("Signed cos_F (< 0 = direct negation!)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.25)

    fig.suptitle("Exp 51B: 2nd-Family Anti-Distillation Geometry Law — Z-Image 6.15B Training Adapter v1 vs (Turbo − Base)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_root / "exp51b_zimage_antidistill_mi.png", bbox_inches="tight")
    plt.close(fig)
    return res_b


def main():
    t0 = time.time()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp51_wan22_moe_and_zimage_antidistill"
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    part_a = run_part_a_wan22(models_root, out_root, device)
    gc.collect()
    torch.cuda.empty_cache()
    part_b = run_part_b_zimage_antidistill(models_root, out_root, device)

    summary = {
        "total_time_s": round(time.time() - t0, 1),
        "part_a_wan22_moe": part_a,
        "part_b_zimage_antidistill": part_b,
    }
    (out_root / "exp51_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Exp 51 COMPLETE in {summary['total_time_s']}s ===")


if __name__ == "__main__":
    main()
