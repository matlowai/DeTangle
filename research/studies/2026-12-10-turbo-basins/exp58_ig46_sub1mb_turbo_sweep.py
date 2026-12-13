#!/usr/bin/env python3
"""Exp 58: Ideogram 4.6 Dev (9.3B Zero-Shift NextDiT) Sub-1 MB Turbo LoRA Pruning Sweep!

Pushes the 846.8 MB Rank-128 `ideogram_4_turbotime_v1.safetensors` (already proven lossless
at 6.62 MB Rank-1 in Exp 18, 128x smaller) BELOW 1 MB (890x - 2,226x compression!) across
BOTH:
  1. 4-step Pure Turbo (vanilla ComfyUI LoraLoader, zero hooks!)
  2. 5-step Native Quality Graft (Step 1 sub-1MB Turbo LoRA -> Steps 2-5 0 KB pure Native IG 4.6 Base!)

Mechanistic Hypotheses Tested:
  - Pure Native Controls (`0 KB` at `12s`, `5s`, `4s`): establishes exact no-LoRA baseline.
  - Hypothesis A (Pure `adaln_modulation` ONLY — zero attention/FFN weights!):
      Because IG 4.6's late blocks B19-33 have `PR = 1.03-1.20` (`91-98.5%` Rank-1 energy) and
      `rel = ||dW||/||W|| = 4.1-4.4%` (`rel^2/KB` 4-20x higher than attention/FFN), can pure
      modulation (`1.29 MB` all-34, `646 KB` B17-33, `532 KB` B20-33, `380 KB` B24-33) run 4s/5s?
  - Hypothesis B (Pure SwiGLU FFN ONLY — zero `adaln`, zero attention!):
      `B22-33 w1+w3` (`813 KB`, top raw `||dW||_F`).
  - Hypothesis C (Relative-Kick Hybrid `rel^2/byte` & Structured `adaln + w1`):
      Greedy top `(||dW||/||W||)^2 / byte` strictly under `950 KB` & `600 KB`, plus structured
      `B22-33 adaln + w1` (`862 KB`).

Memory Discipline (Blackforge Standing Orders):
  - Sets `args.gpu_only = True` and `args.disable_pinned_memory = True` BEFORE importing
    `comfy.model_management` so Qwen3-VL-8B, IG 4.6 BF16, and Flux2 VAE stay 100% VRAM-resident
    with zero CPU offload copies.
  - Streams tiles directly to disk and calls `trim_host_ram()` (`gc.collect() + malloc_trim(0)`)
    after every model stage.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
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
FULL_TURBO_BYTES = 846_800_000  # 846.8 MB ideogram_4_turbotime_v1.safetensors


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def compute_layer_stats(r1_path: Path, base_path: Path, cache_path: Path) -> list[dict[str, Any]]:
    """Compute per-(block, proj) R1 Frobenius norm, base norm, relative kick, and exact byte size."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text())

    rows: list[dict[str, Any]] = []
    with safe_open(str(r1_path), framework="pt", device="cpu") as fl, \
            safe_open(str(base_path), framework="pt", device="cpu") as fb:
        for b in range(34):
            for proj in PROJS:
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                A = fl.get_tensor(ka).float()
                B = fl.get_tensor(kb).float()
                W = fb.get_tensor(f"layers.{b}.{proj}.weight").float()
                df = float((B.norm() * A.norm()).item())
                wf = float(W.norm().item()) + 1e-12
                rel = df / wf
                nbytes = (A.numel() + B.numel()) * 2 + 4  # bf16 A+B + fp32 alpha
                rows.append({
                    "block": b,
                    "proj": proj,
                    "bytes": nbytes,
                    "df": round(df, 5),
                    "wf": round(wf, 4),
                    "rel": round(rel, 6),
                    "rel2_per_kb": round((rel * rel) / (nbytes / 1000.0) * 1e4, 6),
                    "frob2_per_kb": round((df * df) / (nbytes / 1000.0), 6),
                })
                del A, B, W
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows, indent=2))
    trim_host_ram()
    return rows


def build_candidate_specs(layer_stats: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ordered list of pruning specifications (name, label, family, selected (block, proj) pairs)."""
    by_rel = sorted(layer_stats, key=lambda r: -r["rel2_per_kb"])

    def greedy_cap(rows_sorted: list[dict[str, Any]], max_bytes: int) -> set[tuple[int, str]]:
        # Reserve ~12 KB overhead for safetensors JSON header so final on-disk file stays strictly <= cap!
        budget = max_bytes - 12_000
        acc = 0
        chosen: set[tuple[int, str]] = set()
        for r in rows_sorted:
            if acc + r["bytes"] <= budget:
                acc += r["bytes"]
                chosen.add((r["block"], r["proj"]))
        return chosen

    specs = [
        {
            "key": "r1_all",
            "label": "R1 All-34 All-6 (6.6 MB)",
            "family": "structured",
            "pairs": {(b, p) for b in range(34) for p in PROJS},
        },
        {
            "key": "r1_B17_33_all",
            "label": "R1 B17-33 All-6 (3.3 MB)",
            "family": "structured",
            "pairs": {(b, p) for b in range(17, 34) for p in PROJS},
        },
        {
            "key": "r1_B17_33_ffn_adaln",
            "label": "R1 B17-33 FFN+AdaLN (2.4 MB)",
            "family": "structured",
            "pairs": {(b, p) for b in range(17, 34) for p in ("adaln_modulation", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")},
        },
        {
            "key": "r1_all_adaln",
            "label": "R1 All-34 AdaLN-Only (1.3 MB)",
            "family": "adaln_only",
            "pairs": {(b, "adaln_modulation") for b in range(34)},
        },
        {
            "key": "r1_relkick_950kb",
            "label": "R1 Top-RelKick <950 KB",
            "family": "relkick",
            "pairs": greedy_cap(by_rel, 950_000),
        },
        {
            "key": "r1_B22_33_adaln_w1",
            "label": "R1 B22-33 AdaLN+w1 (862 KB)",
            "family": "hybrid",
            "pairs": {(b, p) for b in range(22, 34) for p in ("adaln_modulation", "feed_forward.w1")},
        },
        {
            "key": "r1_B22_33_w1w3",
            "label": "R1 B22-33 w1+w3 No-AdaLN (813 KB)",
            "family": "ffn_only",
            "pairs": {(b, p) for b in range(22, 34) for p in ("feed_forward.w1", "feed_forward.w3")},
        },
        {
            "key": "r1_B17_33_adaln",
            "label": "R1 B17-33 AdaLN-Only (646 KB)",
            "family": "adaln_only",
            "pairs": {(b, "adaln_modulation") for b in range(17, 34)},
        },
        {
            "key": "r1_relkick_600kb",
            "label": "R1 Top-RelKick <600 KB",
            "family": "relkick",
            "pairs": greedy_cap(by_rel, 600_000),
        },
        {
            "key": "r1_B20_33_adaln",
            "label": "R1 B20-33 AdaLN-Only (532 KB)",
            "family": "adaln_only",
            "pairs": {(b, "adaln_modulation") for b in range(20, 34)},
        },
        {
            "key": "r1_B24_33_adaln",
            "label": "R1 B24-33 AdaLN-Only (380 KB)",
            "family": "adaln_only",
            "pairs": {(b, "adaln_modulation") for b in range(24, 34)},
        },
    ]
    return specs


def export_sliced_loras(
    r1_path: Path,
    specs: list[dict[str, Any]],
    lora_out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Slice `ideogram_4_turbotime_r1_all_bf16.safetensors` into exact candidate files and return metadata."""
    lora_out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict[str, Any]] = {}
    with safe_open(str(r1_path), framework="pt", device="cpu") as f:
        for sp in specs:
            key = sp["key"]
            pairs: set[tuple[int, str]] = sp["pairs"]
            sd: dict[str, torch.Tensor] = {}
            proj_counts: dict[str, int] = {}
            blks: set[int] = set()
            for b, proj in sorted(pairs):
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                kal = f"diffusion_model.layers.{b}.{proj}.alpha"
                sd[ka] = f.get_tensor(ka).contiguous()
                sd[kb] = f.get_tensor(kb).contiguous()
                sd[kal] = f.get_tensor(kal).contiguous() if kal in f.keys() else torch.tensor(1.0, dtype=torch.float32)
                proj_counts[proj] = proj_counts.get(proj, 0) + 1
                blks.add(b)
            out_path = lora_out_dir / f"ig46_turbo_{key}_bf16.safetensors"
            save_file(
                sd,
                str(out_path),
                metadata={
                    "source": "ideogram_4_turbotime_v1.safetensors",
                    "experiment": "exp58_ig46_sub1mb_turbo_sweep",
                    "variant": key,
                    "family": sp["family"],
                    "rank": "1",
                    "num_layers": str(len(pairs)),
                },
            )
            disk_bytes = out_path.stat().st_size
            meta[key] = {
                "path": str(out_path),
                "label": sp["label"],
                "family": sp["family"],
                "num_layers": len(pairs),
                "disk_bytes": disk_bytes,
                "size_kb": round(disk_bytes / 1000.0, 1),
                "size_mb": round(disk_bytes / 1_000_000.0, 3),
                "compression_x": round(FULL_TURBO_BYTES / max(1, disk_bytes), 1),
                "block_range": [min(blks), max(blks)],
                "proj_counts": proj_counts,
            }
    return meta


def attach_step1_native_graft(base_mp, lora_sd: dict[str, torch.Tensor], device: torch.device):
    """Apply `lora_sd` ONLY on Step 1 (`sigma >= sample_sigmas[1] + 1e-4`); Steps 2..N run pure Native IG 4.6 Base."""
    import comfy.patcher_extension as pe

    mp = base_mp.clone()
    dm = mp.model.diffusion_model

    # Group LoRA weights per block directly on GPU (sub-1MB to 6.6MB total -> negligible VRAM!)
    blk_loras: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    for b in range(34):
        for proj in PROJS:
            ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
            kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
            if ka in lora_sd and kb in lora_sd:
                kal = f"diffusion_model.layers.{b}.{proj}.alpha"
                A = lora_sd[ka].to(device=device, dtype=torch.float32)
                B = lora_sd[kb].to(device=device, dtype=torch.float32)
                rank = max(1, A.shape[0])
                alpha = float(lora_sd[kal].item()) if kal in lora_sd else float(rank)
                scale = alpha / float(rank)
                if abs(scale - 1.0) > 1e-6:
                    B = B * scale
                blk_loras.setdefault(b, {})[proj] = (A, B)

    state = {"active": False}

    def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        s_all = transformer_options.get("sample_sigmas", None)
        if s_all is not None and len(s_all) > 1:
            thr = float(s_all[1].item()) + 1e-4
            state["active"] = sig >= thr
        else:
            state["active"] = sig >= 0.85
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "exp58_graft_step1", unet_wrap)

    for b, projs_d in blk_loras.items():
        layer_ref = dm.layers[b]
        orig_fwd = layer_ref.forward

        def make_blk_fwd(lyr, loras_map, orig_fn):
            sub_map = {
                "adaln_modulation": lyr.adaln_modulation,
                "attention.qkv": lyr.attention.qkv,
                "attention.o": lyr.attention.o,
                "feed_forward.w1": lyr.feed_forward.w1,
                "feed_forward.w2": lyr.feed_forward.w2,
                "feed_forward.w3": lyr.feed_forward.w3,
            }

            def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                if not state["active"]:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                handles = []
                for pname, (A_g, B_g) in loras_map.items():
                    def make_h(A_t, B_t):
                        def _h(_m, inp, out):
                            h = inp[0].float()
                            d = F.linear(F.linear(h, A_t), B_t).to(out.dtype)
                            return out + d
                        return _h
                    handles.append(sub_map[pname].register_forward_hook(make_h(A_g, B_g)))
                try:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                finally:
                    for hd in handles:
                        hd.remove()
            return _fwd

        mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_blk_fwd(layer_ref, projs_d, orig_fwd))

    return mp


class LocalClipScorer:
    """Strictly offline local CLIP-ViT-L/14 text-image alignment scorer."""
    def __init__(self, model_dir: Path, device: str):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def score_batch(self, images: list[Image.Image], prompt: str) -> float:
        inp = self.proc(
            text=[prompt], images=images, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.device)
        out = self.model(**inp)
        return float(out.logits_per_image.squeeze(-1).mean().item())


def plot_sub1mb_pareto(metrics: dict[str, Any], out_path: Path) -> None:
    """3-panel Size (KB, log scale) vs CLIP, Sharpness (lapRMS), and Teacher Closeness (vsTea)."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8), dpi=160)
    fig.patch.set_facecolor("#0f131b")

    native_12s = metrics["native_12s"]
    native_5s = metrics["native_5s"]
    native_4s = metrics["native_4s"]

    arms_4s = [m for k, m in metrics.items() if k.endswith("__4s")]
    arms_5g = [m for k, m in metrics.items() if k.endswith("__5s_graft")]
    arms_4s.sort(key=lambda m: m["size_kb"])
    arms_5g.sort(key=lambda m: m["size_kb"])

    panels = [
        ("clip_score", "CLIP-ViT-L/14 Alignment (higher = better)", True),
        ("lap_rms", "High-Freq Sharpness lapRMS (target ~ Native 12s)", False),
        ("vs_teacher", "DINO Distance vs 12s Native Teacher (lower = closer)", False),
    ]

    fam_markers = {"structured": "o", "adaln_only": "D", "relkick": "*", "hybrid": "s", "ffn_only": "^"}

    for ax, (field, ylabel, _hi) in zip(axes, panels):
        ax.set_facecolor("#151b26")
        ax.axvspan(300, 1000, color="#1f4d36", alpha=0.28, label="< 1 MB Sub-1MB Zone")
        ax.axvline(1000.0, color="#4ade80", ls="--", lw=1.2, alpha=0.8)

        # Reference lines
        ax.axhline(native_12s[field], color="#fbbf24", ls="-", lw=1.4, alpha=0.9, label=f"Native 12s (0 KB): {native_12s[field]:.2f}")
        ax.axhline(native_5s[field], color="#94a3b8", ls=":", lw=1.3, alpha=0.85, label=f"Native 5s (0 KB): {native_5s[field]:.2f}")
        ax.axhline(native_4s[field], color="#f87171", ls="-.", lw=1.2, alpha=0.8, label=f"Native 4s (0 KB): {native_4s[field]:.2f}")

        # 4s Pure line + points
        xs4 = [m["size_kb"] for m in arms_4s]
        ys4 = [m[field] for m in arms_4s]
        ax.plot(xs4, ys4, color="#38bdf8", lw=1.6, alpha=0.65, label="4s Pure Turbo (LoraLoader)")
        for m in arms_4s:
            mk = fam_markers.get(m["family"], "o")
            sz = 140 if mk == "*" else 68
            ax.scatter([m["size_kb"]], [m[field]], color="#38bdf8", marker=mk, s=sz, edgecolors="#0b0f17", zorder=5)

        # 5s Native Graft line + points
        xs5 = [m["size_kb"] for m in arms_5g]
        ys5 = [m[field] for m in arms_5g]
        ax.plot(xs5, ys5, color="#c084fc", lw=1.6, alpha=0.75, label="5s Native Graft (s1 LoRA -> s2-5 Base)")
        for m in arms_5g:
            mk = fam_markers.get(m["family"], "o")
            sz = 140 if mk == "*" else 68
            ax.scatter([m["size_kb"]], [m[field]], color="#c084fc", marker=mk, s=sz, edgecolors="#0b0f17", zorder=6)

        # Annotate key points (<1MB)
        for m in arms_5g:
            if m["size_kb"] < 1050:
                short = m["variant"].replace("r1_", "")
                ax.annotate(
                    f"{short}\n({int(round(m['size_kb']))}KB)",
                    (m["size_kb"], m[field]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    fontsize=7.2,
                    color="#e2e8f0",
                )

        ax.set_xscale("log")
        ax.set_xlim(320, 8500)
        ax.set_xticks([380, 530, 650, 950, 1300, 3300, 6600])
        ax.set_xticklabels(["380KB", "530KB", "650KB", "950KB", "1.3MB", "3.3MB", "6.6MB"], color="#cbd5e1", fontsize=8.5)
        ax.tick_params(axis="y", colors="#cbd5e1", labelsize=8.5)
        ax.set_xlabel("Pruned BF16 LoRA Size on Disk (log KB) — Orig Full R128 = 846.8 MB", color="#e2e8f0", fontsize=9)
        ax.set_ylabel(ylabel, color="#e2e8f0", fontsize=9.5)
        ax.grid(True, which="both", color="#334155", alpha=0.35, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    axes[0].legend(loc="lower right", fontsize=7.3, facecolor="#0f131b", edgecolor="#334155", labelcolor="#e2e8f0")
    fig.suptitle(
        "Exp 58 — Ideogram 4.6 Dev (9.3B Zero-Shift) Sub-1 MB Turbo LoRA Pruning Sweep (380 KB to 6.6 MB vs 846.8 MB Full R128)\n"
        "Markers: ★ RelKick Greedy | ◆ Pure AdaLN-Only | ■ AdaLN+w1 Hybrid | ▲ Pure FFN (No AdaLN) | ● Structured Multi-Proj",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 58: Ideogram 4.6 Sub-1MB Turbo LoRA Pruning Sweep")
    parser.add_argument("--slice-only", action="store_true", help="Compute layer stats & export sliced LoRAs on CPU only (zero GPU VRAM)")
    args_cli = parser.parse_args()

    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp58_ig46_sub1mb_turbo"
    tile_dir = out_root / "tiles"
    lora_out_dir = out_root / "pruned_loras"
    for d in (out_root, tile_dir, lora_out_dir):
        d.mkdir(parents=True, exist_ok=True)

    r1_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_turbotime_r1_all_bf16.safetensors"
    base_path = models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"
    assert r1_path.is_file(), f"Missing R1 source LoRA: {r1_path}"
    assert base_path.is_file(), f"Missing IG 4.6 base model: {base_path}"

    print("================ PART A: LAYER ENERGY & SUB-1MB LORA SLICING ================")
    layer_stats = compute_layer_stats(r1_path, base_path, out_root / "layer_stats.json")
    specs = build_candidate_specs(layer_stats)
    lora_meta = export_sliced_loras(r1_path, specs, lora_out_dir)

    print(f"\nSliced {len(lora_meta)} candidate IG 4.6 BF16 Turbo LoRAs from {r1_path.name}:")
    for k, m in lora_meta.items():
        tag = "SUB-1MB" if m["disk_bytes"] < 1_000_000 else "       "
        print(
            f"  [{tag}] {k:22s} | {m['size_kb']:7.1f} KB ({m['compression_x']:6.1f}x) "
            f"| {m['num_layers']:3d} layers | B{m['block_range'][0]:02d}-B{m['block_range'][1]:02d} | {m['proj_counts']}"
        )

    (out_root / "sliced_loras_manifest.json").write_text(json.dumps(lora_meta, indent=2))
    if args_cli.slice_only:
        print(f"\n[--slice-only] Saved manifest & sliced LoRAs to {lora_out_dir} in {time.time()-t_all:.1f}s (0 MiB GPU VRAM).")
        return

    print("\n================ PART B: LIVE IDEOGRAM 4.6 GPU-ONLY BENCHMARK (1024x1024) ================")
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    # CRITICAL: Force 100% VRAM residency with zero CPU offload / pinned RAM buffers BEFORE importing model_management!
    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    dev = torch.device("cuda:0")

    # 1. Encode prompts with Qwen3-VL-8B (`IDEOGRAM4`) on GPU, then completely release TE & trim host RAM
    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    conds = {pid: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pid, ptxt in PROMPTS.items()}
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()
    print(f"Encoded {len(PROMPTS)} prompts with Qwen3-VL-8B and unloaded TE (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB).")

    # 2. Load Ideogram 4.6 BF16 + Flux2 VAE (100% GPU-resident)
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_mp = comfy.sd.load_diffusion_model(str(base_path))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    sig_5 = ideogram4_sigmas(5, 1024, 1024, 1.25, 2.25, 0.25)
    sig_4 = ideogram4_sigmas(4, 1024, 1024, 1.25, 2.25, 0.25)
    print(f"Loaded IG 4.6 BF16 + Flux2 VAE on GPU (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB).")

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

    # Arm schedule: (arm_key, variant, mode, label, family, size_kb, comp_x, sigmas, lora_path_or_None)
    arm_plan: list[dict[str, Any]] = [
        {"arm": "native_12s", "variant": "native_12s", "mode": "native", "label": "Native IG 4.6 12s Teacher (0 KB)", "family": "native", "size_kb": 0.0, "compression_x": 0.0, "sigmas": sig_12, "lora_path": None},
        {"arm": "native_5s", "variant": "native_5s", "mode": "native", "label": "Native IG 4.6 5s Control (0 KB)", "family": "native", "size_kb": 0.0, "compression_x": 0.0, "sigmas": sig_5, "lora_path": None},
        {"arm": "native_4s", "variant": "native_4s", "mode": "native", "label": "Native IG 4.6 4s Control (0 KB)", "family": "native", "size_kb": 0.0, "compression_x": 0.0, "sigmas": sig_4, "lora_path": None},
    ]
    for sp in specs:
        k = sp["key"]
        m = lora_meta[k]
        arm_plan.append({
            "arm": f"{k}__4s",
            "variant": k,
            "mode": "4s_pure",
            "label": f"4s Pure | {m['label']} ({m['size_kb']:.0f}KB)",
            "family": m["family"],
            "size_kb": m["size_kb"],
            "compression_x": m["compression_x"],
            "sigmas": sig_4,
            "lora_path": m["path"],
        })
        arm_plan.append({
            "arm": f"{k}__5s_graft",
            "variant": k,
            "mode": "5s_graft",
            "label": f"5s Graft | {m['label']} ({m['size_kb']:.0f}KB)",
            "family": m["family"],
            "size_kb": m["size_kb"],
            "compression_x": m["compression_x"],
            "sigmas": sig_5,
            "lora_path": m["path"],
        })

    times_file = out_root / "render_times.json"
    times_map: dict[str, list[float]] = json.loads(times_file.read_text()) if times_file.is_file() else {}

    for idx, ap in enumerate(arm_plan, 1):
        ak = ap["arm"]
        all_exist = all((tile_dir / f"{ak}__{pid}__s{sd}.jpg").is_file() for pid in PROMPTS for sd in SEEDS)
        if all_exist and ak in times_map and len(times_map[ak]) == len(PROMPTS) * len(SEEDS):
            print(f"  [{idx:2d}/{len(arm_plan)}] {ak:34s} | CACHED ({np.mean(times_map[ak]):.2f} s/img)")
            continue

        # Build patcher on demand & free immediately afterward to keep VRAM flat!
        if ap["mode"] == "native":
            mp_arm = base_mp
        elif ap["mode"] == "4s_pure":
            lsd = comfy.utils.load_torch_file(ap["lora_path"], safe_load=True)
            mp_arm, _ = comfy.sd.load_lora_for_models(base_mp, None, lsd, 1.0, 0.0)
            del lsd
        elif ap["mode"] == "5s_graft":
            lsd = comfy.utils.load_torch_file(ap["lora_path"], safe_load=True)
            mp_arm = attach_step1_native_graft(base_mp, lsd, dev)
            del lsd
        else:
            raise ValueError(ap["mode"])

        arm_dts: list[float] = []
        for pid in PROMPTS:
            for sd in SEEDS:
                out_jpg = tile_dir / f"{ak}__{pid}__s{sd}.jpg"
                im, dt = sample_ig46(mp_arm, conds[pid], sd, ap["sigmas"])
                im.save(out_jpg, quality=92)
                arm_dts.append(round(dt, 3))
        times_map[ak] = arm_dts
        times_file.write_text(json.dumps(times_map, indent=2))
        print(f"  [{idx:2d}/{len(arm_plan)}] {ak:34s} | {ap['size_kb']:6.1f} KB | {np.mean(arm_dts):5.2f} s/img")

        if mp_arm is not base_mp:
            del mp_arm
        torch.cuda.empty_cache()

    # Release IG 4.6 + VAE before DINOv2 + CLIP scoring
    del base_mp, vae, conds, neg_cond
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    print("\n================ PART C: SCORING, CONTACT SHEETS & PARETO PLOT ================")
    dino = DinoScorer(device=str(dev))
    clip_dir = models_root / "text_encoders" / "clip-vit-large-patch14"
    clip_sc = LocalClipScorer(clip_dir, device=str(dev))

    def load_arm_imgs(ak: str, pid: str) -> list[Image.Image]:
        return [Image.open(tile_dir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in SEEDS]

    ref_tea = {pid: dino.embed(load_arm_imgs("native_12s", pid)) for pid in PROMPTS}
    ref_r1_4s = {pid: dino.embed(load_arm_imgs("r1_all__4s", pid)) for pid in PROMPTS}
    ref_nat4 = {pid: dino.embed(load_arm_imgs("native_4s", pid)) for pid in PROMPTS}
    ref_nat5 = {pid: dino.embed(load_arm_imgs("native_5s", pid)) for pid in PROMPTS}

    metrics: dict[str, Any] = {}
    for ap in arm_plan:
        ak = ap["arm"]
        per_p: dict[str, Any] = {}
        for pid in PROMPTS:
            ims = load_arm_imgs(ak, pid)
            emb, patches = dino.embed_cls_and_patches(ims)
            lum_div, _ = structural_and_color_div(ims)
            lap_mean = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            vs_tea = float((1.0 - (emb * ref_tea[pid]).sum(dim=-1)).mean().item() * 100.0)
            vs_r1 = float((1.0 - (emb * ref_r1_4s[pid]).sum(dim=-1)).mean().item() * 100.0)
            ref_ctrl = ref_nat5[pid] if ap["mode"] == "5s_graft" else ref_nat4[pid]
            vs_ctrl = float((1.0 - (emb * ref_ctrl).sum(dim=-1)).mean().item() * 100.0)
            per_p[pid] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_rms": round(lap_mean, 2),
                "clip_score": round(clip_sc.score_batch(ims, PROMPTS[pid]), 2),
                "vs_teacher": round(vs_tea, 2),
                "vs_r1_all_4s": round(vs_r1, 2),
                "vs_native_ctrl": round(vs_ctrl, 2),
            }
        metrics[ak] = {
            "variant": ap["variant"],
            "mode": ap["mode"],
            "label": ap["label"],
            "family": ap["family"],
            "size_kb": ap["size_kb"],
            "compression_x": ap["compression_x"],
            "s_per_img": round(float(np.mean(times_map[ak])), 2),
            "clip_score": round(float(np.mean([per_p[p]["clip_score"] for p in PROMPTS])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "vs_teacher": round(float(np.mean([per_p[p]["vs_teacher"] for p in PROMPTS])), 2),
            "vs_r1_all_4s": round(float(np.mean([per_p[p]["vs_r1_all_4s"] for p in PROMPTS])), 2),
            "vs_native_ctrl": round(float(np.mean([per_p[p]["vs_native_ctrl"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        m = metrics[ak]
        print(
            f"  {ak:32s} | {m['size_kb']:6.1f} KB | {m['s_per_img']:4.2f}s | CLIP={m['clip_score']:5.2f} "
            f"| lap={m['lap_rms']:5.2f} | vsTea={m['vs_teacher']:5.2f} | vsR1={m['vs_r1_all_4s']:5.2f} "
            f"| vsCtrl={m['vs_native_ctrl']:5.2f} | DINO={m['dino_div']:5.2f}"
        )

    # Stitch 6 crisp contact sheets (4s Pure & 5s Graft x 3 prompts)
    rows_4s = ["native_12s", "native_4s"] + [f"{sp['key']}__4s" for sp in specs]
    rows_5g = ["native_12s", "native_5s"] + [f"{sp['key']}__5s_graft" for sp in specs]

    for pid in PROMPTS:
        make_contact_sheet(
            [load_arm_imgs(ak, pid) for ak in rows_4s],
            [f"{metrics[ak]['label']} | C={metrics[ak]['clip_score']:.1f} L={metrics[ak]['lap_rms']:.1f}" for ak in rows_4s],
            [f"s{s}" for s in SEEDS],
            out_root / f"exp58_ig46_4s_pure_{pid}.jpg",
            tile_size=288,
            title=f"Exp 58 Ideogram 4.6 Sub-1MB Turbo — 4-Step Pure LoraLoader ({pid}, 1024x1024)",
        )
        make_contact_sheet(
            [load_arm_imgs(ak, pid) for ak in rows_5g],
            [f"{metrics[ak]['label']} | C={metrics[ak]['clip_score']:.1f} L={metrics[ak]['lap_rms']:.1f}" for ak in rows_5g],
            [f"s{s}" for s in SEEDS],
            out_root / f"exp58_ig46_5s_graft_{pid}.jpg",
            tile_size=288,
            title=f"Exp 58 Ideogram 4.6 Sub-1MB Turbo — 5-Step Native Graft ({pid}, 1024x1024)",
        )

    plot_sub1mb_pareto(metrics, out_root / "exp58_ig46_sub1mb_pareto.png")

    # Save full summary JSON
    out_json = {
        "experiment": "exp58_ig46_sub1mb_turbo_sweep",
        "elapsed_s": round(time.time() - t_all, 1),
        "sliced_loras": lora_meta,
        "arms": metrics,
    }
    (out_root / "exp58_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\n[DONE] Exp 58 finished in {time.time()-t_all:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
