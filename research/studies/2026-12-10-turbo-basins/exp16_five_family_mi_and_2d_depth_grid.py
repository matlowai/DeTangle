#!/usr/bin/env python3
"""Q14 / Exp 16: Five-Architecture Universal MI (Wan 14B + Qwen-Image 4s/8s) & Live Krea 2 2D Depth-Factorized Grid.

Part A — Zero-Sampling Thin-QR Weight-Space MI Extending the Distillation Law to 5 Independent DiT Families:
  4th Family: Wan 14B (`lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors`, 2,498 MB, 40 blocks, Rank 256)
  5th Family: Qwen-Image 60-Block Dual-Stream MMDiT (`Qwen-Image-Lightning-4steps-V1.0` vs `8steps-V1.0`, 1,699 MB each, Rank 64)
  Computes exact per-block participation ratio (PR), E@r1, E@r4, Frobenius norm ||dW||_F, and stream breakdown
  (Wan self_attn / cross_attn / ffn; Qwen-Image img vs txt streams) across every block.

Part B — Live 4x4 2D Orthogonal Depth-Factorized Control Grid on 13B Krea 2 (`s5001`, 4 NFEs, 9.1 MB R1):
  Chains BOTH shipped `MAIDialBasinRack` nodes exactly as in `dials_krea2_turbo_unclamp_micro_basins.json`:
    - Rows    = Early-Mid `B06+10+14` (Global Camera / Coastline): corners [c0, c2, c6, c7]
    - Columns = Late      `B17+20+23` (Studio Lighting / Props):   corners [c0, c1, c3, c7]
  Renders 4x4 grids on Sunset Beach Woman and 65-word Clockmaker and scores row-axis vs column-axis
  diversity cleanly (verifying independent 2D Camera x Lighting control on a single locked seed).
"""
from __future__ import annotations

import importlib.util
import json
import re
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

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


WAN_RE = re.compile(r"^diffusion_model\.blocks\.(\d+)\.(.+)\.(lora_down|lora_up)\.weight$")
QWEN_RE = re.compile(r"^transformer_blocks\.(\d+)\.(.+)\.(lora_down|lora_up)\.weight$")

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
}


@torch.inference_mode()
def thin_qr_spectrum(B: torch.Tensor, A: torch.Tensor, scale: float, device: torch.device) -> tuple[float, float, float, float]:
    """Exact singular values of scale * (B @ A) via GPU thin-QR: returns (PR, E@r1, E@r4, frob_norm)."""
    Bt = B.to(device=device, dtype=torch.float32)
    At = A.to(device=device, dtype=torch.float32)
    _, Rb = torch.linalg.qr(Bt, mode="reduced")
    _, Ra = torch.linalg.qr(At.T, mode="reduced")
    M = (Rb @ Ra.T) * float(scale)
    s = torch.linalg.svdvals(M).clamp_min(0.0)
    e2 = s.pow(2)
    tot = float(e2.sum().item())
    if tot < 1e-18:
        return 0.0, 0.0, 0.0, 0.0
    pr = float((tot ** 2) / (float(e2.pow(2).sum().item()) + 1e-18))
    er1 = float(e2[0].item() / tot)
    er4 = float(e2[:min(4, e2.shape[0])].sum().item() / tot)
    return pr, er1, er4, float(np.sqrt(tot))


def profile_lora(path: Path, regex: re.Pattern, n_blocks: int, classify_fn, device: torch.device) -> dict:
    grouped: dict[tuple[int, str], dict[str, str]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        key_set = set(f.keys())
        for k in key_set:
            m = regex.match(k)
            if not m:
                continue
            b, proj, kind = int(m.group(1)), m.group(2), m.group(3)
            slot = "A" if kind == "lora_down" else "B"
            e = grouped.setdefault((b, proj), {})
            e[slot] = k
            pfx = k.rsplit(".", 2)[0]
            if f"{pfx}.alpha" in key_set:
                e["alpha"] = f"{pfx}.alpha"

        per_block: dict[int, list[tuple[str, float, float, float, float]]] = {b: [] for b in range(n_blocks)}
        by_group: dict[str, dict[int, list[tuple[float, float, float, float]]]] = {}
        ranks = []
        for (b, proj), spec in sorted(grouped.items()):
            if "A" not in spec or "B" not in spec or b >= n_blocks:
                continue
            A = f.get_tensor(spec["A"])
            B = f.get_tensor(spec["B"])
            r = int(A.shape[0])
            ranks.append(r)
            scale = float(f.get_tensor(spec["alpha"]).item()) / r if "alpha" in spec else 1.0
            pr, er1, er4, fn = thin_qr_spectrum(B, A, scale, device)
            grp = classify_fn(proj)
            per_block[b].append((grp, pr, er1, er4, fn))
            by_group.setdefault(grp, {}).setdefault(b, []).append((pr, er1, er4, fn))

    blk_summary = {}
    for b in range(n_blocks):
        rows = per_block[b]
        if not rows:
            continue
        blk_summary[str(b)] = {
            "pr": round(float(np.mean([x[1] for x in rows])), 3),
            "er1": round(float(np.mean([x[2] for x in rows])), 4),
            "er4": round(float(np.mean([x[3] for x in rows])), 4),
            "frob": round(float(np.sqrt(sum(x[4] ** 2 for x in rows))), 3),
        }

    grp_summary = {}
    for g, bmap in sorted(by_group.items()):
        all_rows = [v for vs in bmap.values() for v in vs]
        early_rows = [v for b, vs in bmap.items() if b < n_blocks // 2 for v in vs]
        late_rows = [v for b, vs in bmap.items() if b >= n_blocks // 2 for v in vs]
        grp_summary[g] = {
            "mean_pr": round(float(np.mean([x[0] for x in all_rows])), 3),
            "early_pr": round(float(np.mean([x[0] for x in early_rows])), 3) if early_rows else 0.0,
            "late_pr": round(float(np.mean([x[0] for x in late_rows])), 3) if late_rows else 0.0,
            "mean_er1": round(float(np.mean([x[1] for x in all_rows])), 4),
            "mean_er4": round(float(np.mean([x[2] for x in all_rows])), 4),
            "total_frob": round(float(np.sqrt(sum(x[3] ** 2 for x in all_rows))), 3),
            "per_block_pr": [round(float(np.mean([x[0] for x in bmap[b]])), 3) if b in bmap else None for b in range(n_blocks)],
            "per_block_frob": [round(float(np.sqrt(sum(x[3] ** 2 for x in bmap[b]))), 3) if b in bmap else None for b in range(n_blocks)],
        }

    half = n_blocks // 2
    early_pr = float(np.mean([blk_summary[str(b)]["pr"] for b in range(half) if str(b) in blk_summary]))
    late_pr = float(np.mean([blk_summary[str(b)]["pr"] for b in range(half, n_blocks) if str(b) in blk_summary]))
    early_er1 = float(np.mean([blk_summary[str(b)]["er1"] for b in range(half) if str(b) in blk_summary]))
    late_er1 = float(np.mean([blk_summary[str(b)]["er1"] for b in range(half, n_blocks) if str(b) in blk_summary]))
    peak_frob_b = max(blk_summary.keys(), key=lambda k: blk_summary[k]["frob"])
    min_pr_b = min(blk_summary.keys(), key=lambda k: blk_summary[k]["pr"])

    return {
        "file": path.name,
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "n_blocks": n_blocks,
        "nominal_rank": max(ranks) if ranks else 0,
        "n_layers": sum(len(v) for v in per_block.values()),
        "early_pr": round(early_pr, 3),
        "late_pr": round(late_pr, 3),
        "early_er1": round(early_er1, 4),
        "late_er1": round(late_er1, 4),
        "min_pr_block": int(min_pr_b),
        "min_pr_val": blk_summary[min_pr_b]["pr"],
        "peak_frob_block": int(peak_frob_b),
        "peak_frob_depth_pct": round(100.0 * int(peak_frob_b) / max(n_blocks - 1, 1), 1),
        "per_block": blk_summary,
        "by_group": grp_summary,
    }


def plot_five_family_mi(wan_m: dict, q4_m: dict, q8_m: dict, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9), dpi=160)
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

    # Panel 1: Wan 14B Rank-256 LightX2V (40 blocks)
    wb = list(range(40))
    w_pr = [wan_m["per_block"][str(b)]["pr"] for b in wb]
    w_fr = [wan_m["per_block"][str(b)]["frob"] for b in wb]
    ax0 = axes[0]
    ax0.plot(wb, w_pr, color="#38bdf8", lw=2.2, marker="o", ms=3.2, label="Mean PR (of Rank 256)")
    ax0.axvline(28, color="#f43f5e", ls="--", lw=1.3, label="ReDiverse Wan b*=28")
    ax0.set_title(f"4th Family: Wan 14B LightX2V (R256, {wan_m['size_mb']} MB)")
    ax0.set_xlabel("Wan 14B Block (0..39)")
    ax0.set_ylabel("Effective Rank (PR)", color="#38bdf8")
    ax0_r = ax0.twinx()
    ax0_r.plot(wb, w_fr, color="#f59e0b", lw=1.8, alpha=0.85, label="Block ||dW||_F")
    ax0_r.tick_params(colors="#f59e0b", labelsize=8)
    ax0_r.set_ylabel("||dW||_F", color="#f59e0b")
    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_r.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.5, loc="upper left")

    # Panel 2: Qwen-Image 60-Block MMDiT (4-step vs 8-step Lightning, Rank 64)
    qb = list(range(60))
    q4_pr = [q4_m["per_block"][str(b)]["pr"] for b in qb]
    q8_pr = [q8_m["per_block"][str(b)]["pr"] for b in qb]
    axes[1].plot(qb, q4_pr, color="#fb7185", lw=2.1, label=f"4-Step Lightning (late PR={q4_m['late_pr']:.2f})")
    axes[1].plot(qb, q8_pr, color="#34d399", lw=2.1, label=f"8-Step Lightning (late PR={q8_m['late_pr']:.2f})")
    axes[1].set_title("5th Family: Qwen-Image 60-Blk MMDiT (R64)")
    axes[1].set_xlabel("Qwen-Image Transformer Block (0..59)")
    axes[1].set_ylabel("Effective Rank (PR of Rank 64)")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    # Panel 3: Qwen-Image 4-step Dual-Stream Modality Selectivity (img vs txt)
    img_fr = q4_m["by_group"]["img"]["per_block_frob"]
    txt_fr = q4_m["by_group"]["txt"]["per_block_frob"]
    axes[2].plot(qb, img_fr, color="#facc15", lw=2.2, label=f"Image stream ||dW||_F (tot={q4_m['by_group']['img']['total_frob']:.1f})")
    axes[2].plot(qb, txt_fr, color="#a78bfa", lw=2.0, label=f"Text stream ||dW||_F (tot={q4_m['by_group']['txt']['total_frob']:.1f})")
    axes[2].set_title("Qwen-Image 4s Dual-Stream Selectivity (img vs txt)")
    axes[2].set_xlabel("Qwen-Image Transformer Block (0..59)")
    axes[2].set_ylabel("Block Frobenius Norm ||dW||_F")
    axes[2].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    fig.suptitle("Exp 16A: Universal Low-Rank & Modality-Selective Distillation Law Extended to 5 Independent DiT Families", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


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


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp16_five_family_and_2d_grid"
    out_root.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths

    dev = mm.get_torch_device()
    print(f"Exp 16A (5-Family MI) + Exp 16B (Krea 2 2D Depth-Factorized Grid) on {dev}")

    # === PART A: Zero-Sampling Weight-Space MI on 4th (Wan 14B) & 5th (Qwen-Image 60-blk) Families ===
    t0 = time.time()
    loras_dir = models_root / "loras"
    wan_m = profile_lora(
        loras_dir / "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors",
        WAN_RE, 40,
        lambda p: "self_attn" if p.startswith("self_attn") else ("cross_attn" if p.startswith("cross_attn") else "ffn"),
        dev,
    )
    print(f"  [Wan 14B R256] {wan_m['size_mb']} MB | early PR={wan_m['early_pr']:.2f} late PR={wan_m['late_pr']:.2f} | "
          f"min_pr=B{wan_m['min_pr_block']} ({wan_m['min_pr_val']:.2f}) | peak_frob=B{wan_m['peak_frob_block']} ({wan_m['peak_frob_depth_pct']}%) | "
          f"groups={ {g: (d['early_pr'], d['late_pr'], d['mean_er1']) for g, d in wan_m['by_group'].items()} }")

    q4_m = profile_lora(
        loras_dir / "Qwen-Image-Lightning-4steps-V1.0.safetensors",
        QWEN_RE, 60,
        lambda p: "txt" if ("txt_mlp" in p or "add_" in p or "to_add_out" in p or "txt_mod" in p) else "img",
        dev,
    )
    q8_m = profile_lora(
        loras_dir / "Qwen-Image-Lightning-8steps-V1.0.safetensors",
        QWEN_RE, 60,
        lambda p: "txt" if ("txt_mlp" in p or "add_" in p or "to_add_out" in p or "txt_mod" in p) else "img",
        dev,
    )
    print(f"  [Qwen-Image 4s R64] early PR={q4_m['early_pr']:.2f} late PR={q4_m['late_pr']:.2f} | late E@r1={q4_m['late_er1']:.3f} | "
          f"img_frob={q4_m['by_group']['img']['total_frob']:.1f} vs txt_frob={q4_m['by_group']['txt']['total_frob']:.1f}")
    print(f"  [Qwen-Image 8s R64] early PR={q8_m['early_pr']:.2f} late PR={q8_m['late_pr']:.2f} | late E@r1={q8_m['late_er1']:.3f} | "
          f"img_frob={q8_m['by_group']['img']['total_frob']:.1f} vs txt_frob={q8_m['by_group']['txt']['total_frob']:.1f}")
    plot_five_family_mi(wan_m, q4_m, q8_m, out_root / "exp16a_five_family_mi.png")
    mi_sec = time.time() - t0
    print(f"Part A MI completed in {mi_sec:.1f}s")

    # === PART B: Live 4x4 2D Orthogonal Depth-Factorized Control Grid on 13B Krea 2 ===
    folder_paths.add_model_folder_path("loras", str(loras_dir))
    nodes = load_mainodes_dials(comfy_root)

    te_path = str(models_root / "text_encoders" / "krea2" / "qwen3vl_4b_fp8_scaled.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    krea_dir = models_root / "diffusion_models" / "krea2"
    base_model = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")))

    r1_rel = "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors"
    early_rel = "dials/basins/krea2_b6_10_14_counterfactual.basin.safetensors"
    late_rel = "dials/basins/krea2_b17_20_23_counterfactual.basin.safetensors"
    m_r1 = nodes.TurboUnclamp.execute(model=base_model, lora_name=r1_rel, strength=1.0, mean_clamp=1.0).result[0]

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8))

    # Warmup
    _ = sample_one(m_r1, conds["beach"], 9999)

    row_corners = [0, 2, 6, 7]  # Early-Mid B06+10+14 (Camera / Coastline)
    col_corners = [0, 1, 3, 7]  # Late B17+20+23 (Lighting / Props)
    row_labels = [f"Early B06-14 c{c} ({''.join('+' if ((c>>b)&1) else '-' for b in range(3))})" for c in row_corners]
    col_labels = [f"Late B17-23 c{c} ({''.join('+' if ((c>>b)&1) else '-' for b in range(3))})" for c in col_corners]

    grids = {}
    for pname, cond in conds.items():
        rows_im = []
        for rc in row_corners:
            mp_early = nodes.BasinDialRack.execute(
                model=m_r1, basin_file=early_rel, strength=2.5, space="both", permute_corner=rc, permute_scale=1.0
            ).result[0]
            row_cells = []
            for cc in col_corners:
                mp_both = nodes.BasinDialRack.execute(
                    model=mp_early, basin_file=late_rel, strength=2.5, space="both", permute_corner=cc, permute_scale=1.0
                ).result[0]
                row_cells.append(sample_one(mp_both, cond, 5001))
            rows_im.append(row_cells)
        grids[pname] = rows_im
        make_contact_sheet(
            rows_im,
            row_labels,
            col_labels,
            out_root / f"exp16b_krea2_2d_grid_{pname}.jpg",
            tile_size=320,
            title=f"Exp 16B Krea 2 2D Depth-Factorized Control Grid: Rows=Early B06-14 (Camera) x Cols=Late B17-23 (Lighting) ({pname}, s5001)",
        )
        print(f"  Rendered 4x4 2D grid for {pname}")

    del base_model, m_r1, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    # Quantify Row-axis (Early Camera) vs Col-axis (Late Lighting) variation independently!
    scorer = DinoScorer(device=str(dev))
    grid_metrics = {}
    for pname, rows_im in grids.items():
        # Across-row variation (holding Late col fixed, varying Early row)
        r_dino, r_pat, r_lum = [], [], []
        for ci in range(len(col_corners)):
            col_slice = [rows_im[ri][ci] for ri in range(len(row_corners))]
            ce, pe = scorer.embed_cls_and_patches(col_slice)
            r_dino.append(pairwise_dino_diversity(ce)[0])
            r_pat.append(pairwise_patch_layout_div(pe))
            r_lum.append(structural_and_color_div(col_slice)[0])
        # Across-col variation (holding Early row fixed, varying Late col)
        c_dino, c_pat, c_lum = [], [], []
        for ri in range(len(row_corners)):
            row_slice = rows_im[ri]
            ce, pe = scorer.embed_cls_and_patches(row_slice)
            c_dino.append(pairwise_dino_diversity(ce)[0])
            c_pat.append(pairwise_patch_layout_div(pe))
            c_lum.append(structural_and_color_div(row_slice)[0])
        # Full 16-cell spread & sharpness
        flat = [im for r in rows_im for im in r]
        ce, pe = scorer.embed_cls_and_patches(flat)
        lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in flat]))
        grid_metrics[pname] = {
            "early_row_axis": {"dino": round(float(np.mean(r_dino)), 2), "pat": round(float(np.mean(r_pat)), 2), "lum": round(float(np.mean(r_lum)), 2)},
            "late_col_axis": {"dino": round(float(np.mean(c_dino)), 2), "pat": round(float(np.mean(c_pat)), 2), "lum": round(float(np.mean(c_lum)), 2)},
            "full_16cell": {"dino": round(pairwise_dino_diversity(ce)[0], 2), "pat": round(pairwise_patch_layout_div(pe), 2), "lum": round(structural_and_color_div(flat)[0], 2), "lap": round(lap, 2)},
        }
        gm = grid_metrics[pname]
        print(f"  [2D GRID {pname:10s}] Early(Rows) PatD={gm['early_row_axis']['pat']:5.2f} LumD={gm['early_row_axis']['lum']:5.2f} | "
              f"Late(Cols) PatD={gm['late_col_axis']['pat']:5.2f} LumD={gm['late_col_axis']['lum']:5.2f} | "
              f"Full16 DINO={gm['full_16cell']['dino']:5.2f} PatD={gm['full_16cell']['pat']:5.2f} LumD={gm['full_16cell']['lum']:5.2f} lap={gm['full_16cell']['lap']:5.2f}")

    with open(out_root / "exp16_metrics.json", "w") as f:
        json.dump({
            "part_a_mi_seconds": round(mi_sec, 1),
            "wan14b_lightx2v": {k: v for k, v in wan_m.items() if k != "per_block"},
            "qwen_image_4s": {k: v for k, v in q4_m.items() if k != "per_block"},
            "qwen_image_8s": {k: v for k, v in q8_m.items() if k != "per_block"},
            "part_b_krea2_2d_grid": grid_metrics,
        }, f, indent=2)
    print(f"\nEXP 16 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
