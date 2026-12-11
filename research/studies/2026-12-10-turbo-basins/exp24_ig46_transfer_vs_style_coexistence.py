#!/usr/bin/env python3
"""Exp 24 (Q23): Ideogram 4.6 Turbo vs Style LoRA Spectral Contrast + TurboTime-Transfer 4.6 + Style-LoRA Coexistence.

Directly answers two core scientific & artist-craft questions on the same 9.3B Ideogram 4.6 backbone:
  1. Part A (Zero-Sampling Spectral MI):
     Compares TWO Turbo distillation LoRAs (`ideogram_4_turbotime_v1`, `ideogram_4_6_turbotime_transfer`)
     against TWO Style/Aesthetic adapters (`ID_Vintage_Beauties_v1` Rank-32 LoRA & `Realism_Engine_Ideogram_V5`
     LoKr via exact Kronecker singular-value outer products) across all 34 blocks (`B00..B33`) — directly proving
     why Turbo LoRAs collapse to literal Rank 1 (`PR ~ 1.2`) in late blocks while Style LoRAs stay high-rank!
     Also converts & prunes `ideogram_4_6_turbotime_transfer` (927 MB Diffusers) to ComfyUI-native
     `6.62 MB R1` and `26.46 MB R4` BF16 `.safetensors` under `$DETANGLE_MODELS_ROOT/loras/ig4/minimal_r1/`.

  2. Part B (Live Creator-Craft Showdown — 5s Native Graft Style-LoRA Coexistence):
     Stacks `Realism_Engine_Ideogram_V5.safetensors` (strength 0.85) across 3 prompts x 4 seeds (84 renders):
       1. `native_12s_no_style`     : Pure Native IG 4.6 (12s, no Style LoRA — no-style reference)
       2. `native_12s_style`        : Native IG 4.6 + Realism_Engine_V5 (12s — Style Teacher Oracle!)
       3. `full_847MB_4s_style`     : 847 MB Full TurboTime v1 (all 4s) + Realism_Engine_V5
       4. `r4_v1_4s_style`          : 26.5 MB R4 v1 (all 4s) + Realism_Engine_V5
       5. `graft_5s_v1_style`       : 26.5 MB R4 v1 Step 1 -> Native + Realism_Engine_V5 Steps 2-5
       6. `r4_transfer_4s_style`    : 26.5 MB R4 Transfer-4.6 (all 4s) + Realism_Engine_V5
       7. `graft_5s_transfer_style` : 26.5 MB R4 Transfer-4.6 Step 1 -> Native + Realism_Engine_V5 Steps 2-5

     Quantifies `vsStyleTeacher` (DINOv2 distance to `native_12s_style` — lower = better Style LoRA preservation!),
     `CLIP-ViT-L/14`, `DINOv2 Div`, `PatchLayout`, `LumStruct`, `Sharpness`, and `s/img`.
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
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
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
    ("beach", "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic sea stacks glow amber in the low sun, seabirds wheel above frothy tide lines strewn with kelp and driftwood, a small white lighthouse sits on the far headland, natural film grain, shallow depth of field."),
    ("clockmaker", "An elderly female clockmaker with silver hair and wire-rimmed spectacles sitting at a cluttered wooden workbench littered with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow depth of field, 35mm film photograph."),
    ("cafe_portrait", "Close-up editorial portrait of a weathered Italian espresso barista in a dark denim apron pulling a golden shot on a gleaming chrome vintage espresso machine inside a sunlit Milanese coffee bar, steam curling in warm morning shafts of light, chalk menu reading 'ESPRESSO €1.50' on the tiled wall behind him, 50mm lens, natural film grain."),
]
SEEDS = [5001, 5002, 5003, 5004]
STYLE_STRENGTH = 0.85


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


def qr_svd_stats(A: torch.Tensor, B: torch.Tensor, scale: float = 1.0) -> tuple[float, float, float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact thin-QR SVD of (scale * B @ A): returns (pr, e1, e4, frob, U, S, Vh)."""
    Af = A.float()
    Bf = B.float() * float(scale)
    Qb, Rb = torch.linalg.qr(Bf, mode="reduced")
    Qa, Ra = torch.linalg.qr(Af.T, mode="reduced")
    core = Rb @ Ra.T
    Uc, S, Vhc = torch.linalg.svd(core, full_matrices=False)
    s2 = S.pow(2)
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return 1.0, 1.0, 1.0, 0.0, Qb @ Uc, S, Vhc @ Qa.T
    pr = float((s2.sum().pow(2) / (s2.pow(2).sum() + 1e-18)).item())
    e1 = float((s2[0] / tot).item())
    e4 = float((s2[: min(4, len(s2))].sum() / tot).item())
    frob = float(math.sqrt(tot))
    return pr, e1, e4, frob, Qb @ Uc, S, Vhc @ Qa.T


def kronecker_stats(w1: torch.Tensor, w2: torch.Tensor, scale: float = 1.0) -> tuple[float, float, float, float]:
    """Exact spectral stats of Kronecker product scale * kron(w1, w2) via outer product of singular values."""
    s1 = torch.linalg.svdvals(w1.float())
    s2 = torch.linalg.svdvals(w2.float())
    S = torch.outer(s1, s2).reshape(-1).sort(descending=True).values * abs(float(scale))
    ev = S.pow(2)
    tot = float(ev.sum().item())
    if tot <= 1e-18:
        return 1.0, 1.0, 1.0, 0.0
    pr = float((ev.sum().pow(2) / (ev.pow(2).sum() + 1e-18)).item())
    e1 = float((ev[0] / tot).item())
    e4 = float((ev[: min(4, len(ev))].sum() / tot).item())
    return pr, e1, e4, float(math.sqrt(tot))


@torch.inference_mode()
def run_part_a_mi_and_convert(models_root: Path, out_root: Path, dev: torch.device) -> dict:
    print("\n================ PART A: TURBO vs STYLE LORA SPECTRAL MI + TRANSFER PRUNE ================")
    t0 = time.time()
    p_v1 = models_root / "loras" / "ig4" / "ideogram_4_turbotime_v1.safetensors"
    p_tr = models_root / "loras" / "ig4" / "ideogram_4_6_turbotime_transfer.safetensors"
    p_vb = models_root / "loras" / "ig4" / "ID_Vintage_Beauties_v1.safetensors"
    p_re = models_root / "loras" / "ig4" / "Realism_Engine_Ideogram_V5.safetensors"

    projs_comfy = ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]
    profiles = {name: {b: {} for b in range(34)} for name in ("turbo_v1", "turbo_transfer", "style_vintage_r32", "style_realism_lokr")}

    # 1. Standard ComfyUI-keyed LoRAs (turbo_v1 and style_vintage_r32)
    for tag, path in (("turbo_v1", p_v1), ("style_vintage_r32", p_vb)):
        with safe_open(str(path), framework="pt", device="cpu") as f:
            ks = set(f.keys())
            for b in range(34):
                prs, e1s, e4s, frobs = [], [], [], []
                for prj in projs_comfy:
                    ka = f"diffusion_model.layers.{b}.{prj}.lora_A.weight"
                    kb = f"diffusion_model.layers.{b}.{prj}.lora_B.weight"
                    if ka not in ks:
                        continue
                    A = f.get_tensor(ka).to(dev)
                    B = f.get_tensor(kb).to(dev)
                    pr, e1, e4, fr, _, _, _ = qr_svd_stats(A, B, scale=1.0)
                    prs.append(pr); e1s.append(e1); e4s.append(e4); frobs.append(fr)
                    if prj == "adaln_modulation":
                        profiles[tag][b]["adaln_pr"] = round(pr, 3)
                        profiles[tag][b]["adaln_e1"] = round(e1, 4)
                        profiles[tag][b]["adaln_frob"] = round(fr, 4)
                profiles[tag][b].update({
                    "mean_pr": round(float(np.mean(prs)), 3),
                    "mean_e1": round(float(np.mean(e1s)), 4),
                    "mean_e4": round(float(np.mean(e4s)), 4),
                    "mean_frob": round(float(np.mean(frobs)), 4),
                })

    # 2. TurboTime-Transfer 4.6 (Diffusers format -> MI + ComfyUI-native R1 & R4 BF16 export!)
    r1_sd, r4_sd = {}, {}
    v1_adaln_u1 = {}
    with safe_open(str(p_v1), framework="pt", device="cpu") as fv1:
        for b in range(34):
            A = fv1.get_tensor(f"diffusion_model.layers.{b}.adaln_modulation.lora_A.weight").to(dev)
            B = fv1.get_tensor(f"diffusion_model.layers.{b}.adaln_modulation.lora_B.weight").to(dev)
            _, _, _, _, U, _, _ = qr_svd_stats(A, B, scale=1.0)
            v1_adaln_u1[b] = U[:, 0]

    adaln_cos_v1_vs_tr = []
    with safe_open(str(p_tr), framework="pt", device="cpu") as f:
        ks = set(f.keys())
        for b in range(34):
            prs, e1s, e4s, frobs = [], [], [], []
            # Direct 1:1 projections
            direct_map = [
                ("adaln_modulation", "adaln_modulation"),
                ("attention.to_out.0", "attention.o"),
                ("feed_forward.w1", "feed_forward.w1"),
                ("feed_forward.w2", "feed_forward.w2"),
                ("feed_forward.w3", "feed_forward.w3"),
            ]
            for d_prj, c_prj in direct_map:
                ka = f"transformer.layers.{b}.{d_prj}.lora_A.weight"
                kb = f"transformer.layers.{b}.{d_prj}.lora_B.weight"
                if ka not in ks:
                    continue
                A = f.get_tensor(ka).to(dev)
                B = f.get_tensor(kb).to(dev)
                pr, e1, e4, fr, U, S, Vh = qr_svd_stats(A, B, scale=1.0)
                prs.append(pr); e1s.append(e1); e4s.append(e4); frobs.append(fr)
                if c_prj == "adaln_modulation":
                    cos_u1 = float(abs((U[:, 0] @ v1_adaln_u1[b]).item()))
                    adaln_cos_v1_vs_tr.append(cos_u1)
                    profiles["turbo_transfer"][b]["adaln_pr"] = round(pr, 3)
                    profiles["turbo_transfer"][b]["adaln_e1"] = round(e1, 4)
                    profiles["turbo_transfer"][b]["adaln_frob"] = round(fr, 4)
                    profiles["turbo_transfer"][b]["adaln_u1_cos_v1"] = round(cos_u1, 4)
                for r_k, dst in ((1, r1_sd), (4, r4_sd)):
                    rk = min(r_k, len(S))
                    sq = S[:rk].sqrt()
                    Bk = (U[:, :rk] * sq.unsqueeze(0)).to(torch.bfloat16).cpu().contiguous()
                    Ak = (sq.unsqueeze(1) * Vh[:rk, :]).to(torch.bfloat16).cpu().contiguous()
                    pfx = f"diffusion_model.layers.{b}.{c_prj}"
                    dst[f"{pfx}.lora_A.weight"] = Ak
                    dst[f"{pfx}.lora_B.weight"] = Bk
                    dst[f"{pfx}.alpha"] = torch.tensor(float(rk), dtype=torch.float32)

            # Fused QKV from Diffusers to_q, to_k, to_v (ComfyUI packs [Q(4608), K(4608), V(4608)])
            B_blocks, A_blocks = [], []
            for idx_qkv, sub in enumerate(("to_q", "to_k", "to_v")):
                ka = f"transformer.layers.{b}.attention.{sub}.lora_A.weight"
                kb = f"transformer.layers.{b}.attention.{sub}.lora_B.weight"
                A_s = f.get_tensor(ka).to(dev).float()
                B_s = f.get_tensor(kb).to(dev).float()
                B_pad = torch.zeros((13824, B_s.shape[1]), device=dev, dtype=torch.float32)
                B_pad[idx_qkv * 4608 : (idx_qkv + 1) * 4608, :] = B_s
                B_blocks.append(B_pad)
                A_blocks.append(A_s)
            B_qkv = torch.cat(B_blocks, dim=1)  # [13824, 384]
            A_qkv = torch.cat(A_blocks, dim=0)  # [384, 4608]
            pr, e1, e4, fr, U, S, Vh = qr_svd_stats(A_qkv, B_qkv, scale=1.0)
            prs.append(pr); e1s.append(e1); e4s.append(e4); frobs.append(fr)
            for r_k, dst in ((1, r1_sd), (4, r4_sd)):
                rk = min(r_k, len(S))
                sq = S[:rk].sqrt()
                Bk = (U[:, :rk] * sq.unsqueeze(0)).to(torch.bfloat16).cpu().contiguous()
                Ak = (sq.unsqueeze(1) * Vh[:rk, :]).to(torch.bfloat16).cpu().contiguous()
                pfx = f"diffusion_model.layers.{b}.attention.qkv"
                dst[f"{pfx}.lora_A.weight"] = Ak
                dst[f"{pfx}.lora_B.weight"] = Bk
                dst[f"{pfx}.alpha"] = torch.tensor(float(rk), dtype=torch.float32)

            profiles["turbo_transfer"][b].update({
                "mean_pr": round(float(np.mean(prs)), 3),
                "mean_e1": round(float(np.mean(e1s)), 4),
                "mean_e4": round(float(np.mean(e4s)), 4),
                "mean_frob": round(float(np.mean(frobs)), 4),
            })

    export_dir = models_root / "loras" / "ig4" / "minimal_r1"
    export_dir.mkdir(parents=True, exist_ok=True)
    p_tr_r1 = export_dir / "ideogram_4_6_turbotime_transfer_r1_all_bf16.safetensors"
    p_tr_r4 = export_dir / "ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors"
    save_file(r1_sd, str(p_tr_r1), metadata={"source": "ideogram_4_6_turbotime_transfer", "rank": "1", "format": "comfyui_fused_qkv"})
    save_file(r4_sd, str(p_tr_r4), metadata={"source": "ideogram_4_6_turbotime_transfer", "rank": "4", "format": "comfyui_fused_qkv"})
    print(f"  Exported ComfyUI-native TurboTime-Transfer 4.6: R1={p_tr_r1.stat().st_size/1e6:.2f} MB, R4={p_tr_r4.stat().st_size/1e6:.2f} MB")

    # 3. Realism_Engine_Ideogram_V5 (LoKr Kronecker product — exact singular values!)
    with safe_open(str(p_re), framework="pt", device="cpu") as f:
        ks = set(f.keys())
        for b in range(34):
            prs, e1s, e4s, frobs = [], [], [], []
            for prj in projs_comfy:
                k1 = f"diffusion_model.layers.{b}.{prj}.lokr_w1"
                k2 = f"diffusion_model.layers.{b}.{prj}.lokr_w2"
                if k1 not in ks or k2 not in ks:
                    continue
                w1 = f.get_tensor(k1).to(dev)
                w2 = f.get_tensor(k2).to(dev)
                pr, e1, e4, fr = kronecker_stats(w1, w2, scale=1.0)
                prs.append(pr); e1s.append(e1); e4s.append(e4); frobs.append(fr)
                if prj == "adaln_modulation":
                    profiles["style_realism_lokr"][b]["adaln_pr"] = round(pr, 3)
                    profiles["style_realism_lokr"][b]["adaln_e1"] = round(e1, 4)
                    profiles["style_realism_lokr"][b]["adaln_frob"] = round(fr, 4)
            profiles["style_realism_lokr"][b].update({
                "mean_pr": round(float(np.mean(prs)), 3),
                "mean_e1": round(float(np.mean(e1s)), 4),
                "mean_e4": round(float(np.mean(e4s)), 4),
                "mean_frob": round(float(np.mean(frobs)), 4),
            })

    summary = {}
    for tag in profiles:
        early = [profiles[tag][b] for b in range(17)]
        late = [profiles[tag][b] for b in range(17, 34)]
        summary[tag] = {
            "early_pr": round(float(np.mean([x["mean_pr"] for x in early])), 2),
            "late_pr": round(float(np.mean([x["mean_pr"] for x in late])), 2),
            "late_adaln_pr": round(float(np.mean([x["adaln_pr"] for x in late])), 2),
            "late_e1": round(float(np.mean([x["mean_e1"] for x in late])), 4),
            "late_e4": round(float(np.mean([x["mean_e4"] for x in late])), 4),
        }
        print(f"  [MI {tag:20s}] early PR={summary[tag]['early_pr']:7.2f} -> late PR={summary[tag]['late_pr']:7.2f} | late adaln PR={summary[tag]['late_adaln_pr']:6.2f} | E@r1={summary[tag]['late_e1']*100:5.1f}% E@r4={summary[tag]['late_e4']*100:5.1f}%")
    late_cos = float(np.mean(adaln_cos_v1_vs_tr[17:]))
    print(f"  TurboTime v1 vs Transfer-4.6 late-block adaln u1 |cos|: mean(B17-33)={late_cos:.3f} (B26={adaln_cos_v1_vs_tr[26]:.3f}) in {time.time()-t0:.1f}s")

    # Plot 3-panel Nature/ICLR-style Turbo vs Style Spectral Contrast Figure!
    blks = list(range(34))
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)

    # Panel 1: Mean Effective Rank PR(B) (Log scale — dramatic contrast between Style LoRAs & Turbo LoRAs!)
    axes[0].semilogy(blks, [profiles["style_realism_lokr"][b]["mean_pr"] for b in blks], lw=2.3, color="#38bdf8", label="Style: Realism Engine V5 (LoKr)")
    axes[0].semilogy(blks, [profiles["style_vintage_r32"][b]["mean_pr"] for b in blks], lw=2.3, color="#c084fc", label="Style: Vintage Beauties (R32)")
    axes[0].semilogy(blks, [profiles["turbo_v1"][b]["mean_pr"] for b in blks], lw=2.4, color="#facc15", label="Turbo: TurboTime v1 (R128)")
    axes[0].semilogy(blks, [profiles["turbo_transfer"][b]["mean_pr"] for b in blks], lw=2.4, ls="--", color="#fb7185", label="Turbo: TurboTime Transfer 4.6 (R128)")
    axes[0].axvline(26, color="#34d399", ls=":", lw=1.3, label="B26 Peak (79% depth)")
    axes[0].set_title("Effective Rank PR(B) — Log Scale: Style vs Turbo")
    axes[0].set_xlabel("Ideogram 4.6 Block Index (0..33)")
    axes[0].set_ylabel("Participation Ratio PR (log scale)")
    axes[0].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    # Panel 2: Rank-1 Energy Fraction E@r1 (%)
    axes[1].plot(blks, [profiles["turbo_v1"][b]["mean_e1"] * 100 for b in blks], lw=2.4, color="#facc15", label="TurboTime v1 E@r1")
    axes[1].plot(blks, [profiles["turbo_transfer"][b]["mean_e1"] * 100 for b in blks], lw=2.4, ls="--", color="#fb7185", label="TurboTime Transfer 4.6 E@r1")
    axes[1].plot(blks, [profiles["style_vintage_r32"][b]["mean_e1"] * 100 for b in blks], lw=2.2, color="#c084fc", label="Style: Vintage Beauties R32 E@r1")
    axes[1].plot(blks, [profiles["style_realism_lokr"][b]["mean_e1"] * 100 for b in blks], lw=2.2, color="#38bdf8", label="Style: Realism Engine V5 E@r1")
    axes[1].set_ylim(0, 102)
    axes[1].set_title("Rank-1 Spectral Energy Share E@r1 (%)")
    axes[1].set_xlabel("Ideogram 4.6 Block Index (0..33)")
    axes[1].set_ylabel("E@r1 (%)")
    axes[1].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    # Panel 3: TurboTime v1 vs Transfer 4.6 AdaLN u1 Alignment + AdaLN ||dW||_F
    axes[2].plot(blks, adaln_cos_v1_vs_tr, lw=2.3, color="#34d399", label="|cos(u1_v1, u1_transfer)| on AdaLN")
    ax2r = axes[2].twinx()
    ax2r.plot(blks, [profiles["turbo_v1"][b]["adaln_frob"] for b in blks], lw=1.8, ls=":", color="#facc15", label="v1 AdaLN ||ΔW||_F")
    ax2r.plot(blks, [profiles["turbo_transfer"][b]["adaln_frob"] for b in blks], lw=1.8, ls="--", color="#fb7185", label="Transfer AdaLN ||ΔW||_F")
    ax2r.tick_params(colors="#facc15", labelsize=8)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Two Independent Turbo LoRAs Lock Onto Same AdaLN Axis!")
    axes[2].set_xlabel("Ideogram 4.6 Block Index (0..33)")
    axes[2].set_ylabel("|cos(u1)|")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=7.5, loc="upper left")

    fig.suptitle("Exp 24A · Same 9.3B Ideogram 4.6 Backbone: Why Turbo LoRAs Collapse to Rank 1 While Style LoRAs Stay High-Rank", color="#f0f6fc", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_root / "exp24a_turbo_vs_style_lora_mi.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "summary": summary,
        "late_adaln_u1_cos_v1_vs_transfer": round(late_cos, 4),
        "b26_adaln_u1_cos_v1_vs_transfer": round(adaln_cos_v1_vs_tr[26], 4),
        "transfer_r1_mb": round(p_tr_r1.stat().st_size / 1e6, 2),
        "transfer_r4_mb": round(p_tr_r4.stat().st_size / 1e6, 2),
        "profiles": profiles,
    }


def run_part_b_style_coexistence(comfy_root: Path, models_root: Path, out_root: Path, nodes_mod) -> dict:
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_ideogram4 as n_ig4

    print("\n================ PART B: LIVE STYLE-LORA COEXISTENCE (REALISM ENGINE V5 @ 0.85) ================")
    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    clip = comfy.sd.load_clip(
        ckpt_paths=[str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")],
        embedding_directory=None,
        clip_type=comfy.sd.CLIPType.IDEOGRAM4,
    )
    conds = {}
    for pname, ptxt in PROMPTS:
        conds[pname] = clip.encode_from_tokens_scheduled(clip.tokenize(ptxt))
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "flux2-vae.safetensors")))

    # Apply Realism_Engine_Ideogram_V5 (LoKr) onto base_mp cleanly via ComfyUI's native LoRA/LoKr loader!
    style_sd = comfy.utils.load_torch_file(str(models_root / "loras" / "ig4" / "Realism_Engine_Ideogram_V5.safetensors"), safe_load=True)
    base_style_mp, _ = comfy.sd.load_lora_for_models(base_mp, None, style_sd, STYLE_STRENGTH, 0.0)
    del style_sd

    sig_12 = n_ig4.Ideogram4Scheduler.execute(steps=12, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_4 = n_ig4.Ideogram4Scheduler.execute(steps=4, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_5 = n_ig4.Ideogram4Scheduler.execute(steps=5, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sampler = comfy.samplers.sampler_object("euler")

    full_v1_rel = "ig4/ideogram_4_turbotime_v1.safetensors"
    r4_v1_rel = "ig4/minimal_r1/ideogram_4_turbotime_r4_all_bf16.safetensors"
    r4_tr_rel = "ig4/minimal_r1/ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors"

    def wrap_turbo(mp_in, lora_rel, max_r, graft_name, graft_start):
        return nodes_mod.TurboUnclamp.execute(
            model=mp_in, lora_name=lora_rel, strength=1.0, mean_clamp=1.0, max_rank=max_r, min_block=0, max_block=-1,
            proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
            s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name=graft_name, graft_strength=1.0,
            graft_start_step=graft_start, graft_max_rank=4, graft_min_block=0,
        ).result[0]

    mp_full_st = wrap_turbo(base_style_mp, full_v1_rel, 0, "none", 3)
    mp_r4v1_st = wrap_turbo(base_style_mp, r4_v1_rel, 4, "none", 3)
    mp_grv1_st = wrap_turbo(base_style_mp, r4_v1_rel, 4, "(native_base)", 2)
    mp_r4tr_st = wrap_turbo(base_style_mp, r4_tr_rel, 4, "none", 3)
    mp_grtr_st = wrap_turbo(base_style_mp, r4_tr_rel, 4, "(native_base)", 2)

    arms = [
        ("native_12s_no_style", "Native IG 4.6 (12s, No Style)", base_mp, sig_12, 0.0),
        ("native_12s_style", "Native IG 4.6 + Realism V5 (12s Oracle)", base_style_mp, sig_12, 0.0),
        ("full_847MB_4s_style", "847 MB Full v1 (4s) + Realism V5", mp_full_st, sig_4, 846.8),
        ("r4_v1_4s_style", "26.5 MB R4 v1 (4s) + Realism V5", mp_r4v1_st, sig_4, 26.46),
        ("graft_5s_v1_style", "5s Graft (R4 v1 S1 -> Native+Realism)", mp_grv1_st, sig_5, 26.46),
        ("r4_transfer_4s_style", "26.5 MB R4 Transfer-4.6 (4s) + Realism", mp_r4tr_st, sig_4, 26.46),
        ("graft_5s_transfer_style", "5s Graft (R4 Transfer S1 -> Native+Realism)", mp_grtr_st, sig_5, 26.46),
    ]

    imgs = {a[0]: {} for a in arms}
    times = {a[0]: [] for a in arms}
    with torch.inference_mode():
        # Warmup 1 pass
        w_lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        _ = comfy.sample.sample_custom(mp_r4v1_st, comfy.sample.prepare_noise(w_lat, 1, None), 1.0, sampler, sig_4, conds["beach"], neg_cond, w_lat, disable_pbar=True, seed=1)

        for arm_id, arm_lbl, mp, sig, _ in arms:
            for pname, _ in PROMPTS:
                plist = []
                for sd in SEEDS:
                    lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
                    noise = comfy.sample.prepare_noise(lat, sd, None)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    out_lat = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sig, conds[pname], neg_cond, lat, disable_pbar=True, seed=sd)
                    torch.cuda.synchronize()
                    dt = time.time() - t0
                    times[arm_id].append(dt)
                    dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
                    im = Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8))
                    im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"{arm_id}__{pname}__s{sd}.jpg", quality=92)
                    plist.append(im)
                imgs[arm_id][pname] = plist
            print(f"  [Exp24B {arm_id:24s}] 12 imgs done | mean {np.mean(times[arm_id]):.2f} s/img")

    for pname, _ in PROMPTS:
        rows = [imgs[a[0]][pname] for a in arms]
        make_contact_sheet(
            rows,
            [a[1] for a in arms],
            [f"s{sd}" for sd in SEEDS],
            out_root / f"exp24b_style_coexistence_{pname}.jpg",
            tile_size=300,
            title=f"Exp 24B Ideogram 4.6 + Realism Engine V5 (0.85) Style Coexistence ({pname})",
        )

    del base_mp, base_style_mp, vae, mp_full_st, mp_r4v1_st, mp_grv1_st, mp_r4tr_st, mp_grtr_st
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score CLIP + DINOv2 + vsStyleTeacher (DINO dist to `native_12s_style`) + vsNoStyle (DINO dist to `native_12s_no_style`)
    scorer = DinoScorer(device="cuda:0")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda:0").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.inference_mode()
    def clip_mean(ims, txt):
        inp = clip_proc(text=[txt], images=ims, return_tensors="pt", padding=True, truncation=True).to("cuda:0")
        out = clip_model(**inp)
        im_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        tx_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((im_f @ tx_f[0]).mean().item() * 100.0)

    ref_style_emb, ref_nostyle_emb = {}, {}
    for pname, _ in PROMPTS:
        ref_style_emb[pname], _ = scorer.embed_cls_and_patches(imgs["native_12s_style"][pname])
        ref_nostyle_emb[pname], _ = scorer.embed_cls_and_patches(imgs["native_12s_no_style"][pname])

    metrics_b = {}
    for arm_id, arm_lbl, _, _, mb in arms:
        per_p = {}
        for pname, ptxt in PROMPTS:
            ims = imgs[arm_id][pname]
            emb, patches = scorer.embed_cls_and_patches(ims)
            lum, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            cs = clip_mean(ims, ptxt)
            vs_st = (1.0 - float((emb @ ref_style_emb[pname].T).diag().mean().item())) * 100.0
            vs_ns = (1.0 - float((emb @ ref_nostyle_emb[pname].T).diag().mean().item())) * 100.0
            per_p[pname] = {
                "clip": round(cs, 2),
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum, 2),
                "lap_rms": round(lap, 2),
                "vs_style_teacher": round(vs_st, 2),
                "vs_no_style": round(vs_ns, 2),
            }
        metrics_b[arm_id] = {
            "label": arm_lbl,
            "size_mb": mb,
            "s_per_img": round(float(np.mean(times[arm_id])), 2),
            "clip": round(float(np.mean([per_p[p]["clip"] for p, _ in PROMPTS])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p, _ in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p, _ in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p, _ in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p, _ in PROMPTS])), 2),
            "vs_style_teacher": round(float(np.mean([per_p[p]["vs_style_teacher"] for p, _ in PROMPTS])), 2),
            "vs_no_style": round(float(np.mean([per_p[p]["vs_no_style"] for p, _ in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        m = metrics_b[arm_id]
        print(
            f"  [Score {arm_id:24s}] {m['s_per_img']:4.2f}s | CLIP={m['clip']:5.2f} | "
            f"DINO={m['dino_div']:5.2f} | PatD={m['patch_div']:5.2f} | lap={m['lap_rms']:5.2f} | "
            f"vsStyleTea={m['vs_style_teacher']:5.2f} (vsNoStyle={m['vs_no_style']:5.2f})"
        )
    return metrics_b


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp24_ig46_style_coexistence"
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
    part_a = run_part_a_mi_and_convert(models_root, out_root, dev)
    part_b = run_part_b_style_coexistence(comfy_root, models_root, out_root, nodes_mod)

    (out_root / "exp24_metrics.json").write_text(json.dumps({"part_a_mi": part_a, "part_b_style": part_b}, indent=2))
    print(f"\nSaved {out_root / 'exp24_metrics.json'}")


if __name__ == "__main__":
    main()
