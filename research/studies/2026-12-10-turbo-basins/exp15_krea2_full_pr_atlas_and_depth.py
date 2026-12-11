#!/usr/bin/env python3
"""Q13 / Exp 15: Full 28-Block Krea 2 (13B) Counterfactual PR Atlas & Depth-Factorized Basin Ablation.

Tests the exact depth-factorization hypothesis surfaced in Exp 13:
Why did B17+20+23 steering strongly flip lighting, props & lamps on Clockmaker (+43% DINO) while
keeping global Sunset Beach coastline framing subtler (PatD 15.1-16.7)?

1. Captures ALL 28 SingleStreamDiT blocks (B0..B27) on `krea-2-raw` (early commitment step 4/20,
   CFG 3.0) vs `krea2_turbo_int8_convrot` (Step 1, CFG 1.0) across 6 diverse prompts x 4 seeds.
2. Computes per-block PR_base(b), PR_turbo(b), PR_ratio(b) = PR_turbo/PR_base, spatial & channel
   suppression scores gamma_k(b), and saves a clean 28-block diagnostic atlas plot.
3. Compiles an early-mid counterfactual basin (B06+B10+B14) and a hybrid depth basin (B08+B14+B20),
   then directly compares fixed-seed s5001 2^3=8 corners on `9.1 MB` R1 (1024x1024, 4 NFEs) across:
     - Early-Mid (`B06+B10+B14`, 21%-50% depth)
     - Hybrid    (`B08+B14+B20`, 29%-71% depth)
     - Late      (`B17+B20+B23`, 61%-82% depth — Exp 12/13 reference)
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


CALIB_PROMPTS = [
    "A lone weathered knight in dented plate armor standing in a misty pine forest at dawn, cinematic 35mm film grain.",
    "A cozy rainy European corner cafe at twilight with warm interior glow, reflections on wet cobblestones, candid photography.",
    "A vintage red sports car parked along a winding alpine mountain pass at dusk, dramatic twilight clouds.",
    "A bustling Moroccan spice market with pyramids of saffron, paprika, and hanging brass lanterns, warm sunlight.",
    "An ancient stone lighthouse on a jagged rocky cliff overlooking stormy dark waves under dramatic clouds.",
    "A bright minimalist Scandinavian living room with oak furniture, linen sofa, and afternoon sunbeams.",
]
EVAL_PROMPTS = {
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
ALL_BLOCKS = list(range(28))
CALIB_SEEDS = [8101, 8102, 8103, 8104]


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
    return importlib.import_module("mai_dials.nodes"), importlib.import_module("mai_dials.basins")


def fit_suppressed_pca(base_vecs: torch.Tensor, turbo_vecs: torch.Tensor, k_max: int = 6):
    P, S, Fdim = base_vecs.shape
    mu_shift = (turbo_vecs - base_vecs).mean(dim=(0, 1))
    u_mu = mu_shift / (mu_shift.norm() + 1e-12)

    b_c = (base_vecs - base_vecs.mean(dim=1, keepdim=True)).reshape(P * S, Fdim).float()
    t_c = (turbo_vecs - turbo_vecs.mean(dim=1, keepdim=True)).reshape(P * S, Fdim).float()
    b_orth = b_c - (b_c @ u_mu).unsqueeze(1) * u_mu.unsqueeze(0)
    _, Sv, Vh = torch.linalg.svd(b_orth, full_matrices=False)
    k_cand = min(16, Vh.shape[0])
    V_cand = Vh[:k_cand]

    pb = b_c @ V_cand.T
    pd = (t_c - b_c) @ V_cand.T
    var_b = pb.pow(2).mean(dim=0) + 1e-12
    cov_bd = (pb * pd).mean(dim=0)
    gamma = (-cov_bd / var_b).clamp(-1.0, 2.0)

    stds_all = Sv[:k_cand] / max(np.sqrt(max(P * S - P, 1)), 1.0)
    scores = stds_all * gamma.clamp_min(0.1)
    order = torch.argsort(scores, descending=True)[:min(k_max, k_cand)]
    basis = V_cand[order].contiguous()
    stds = stds_all[order].contiguous()
    gammas_top = [round(float(gamma[i].item()), 3) for i in order]
    max_cos_mu = float((basis @ u_mu).abs().max().item())
    return basis, stds, gammas_top, round(max_cos_mu, 6)


def pr_of(vecs: torch.Tensor) -> float:
    # vecs: [P, S, F]
    P, S, Fdim = vecs.shape
    c = (vecs - vecs.mean(dim=1, keepdim=True)).reshape(P * S, Fdim).float()
    # Use Gram [N, N] for instant exact eigenvalues
    G = c @ c.T
    ev = torch.linalg.eigvalsh(G).clamp_min(0.0)
    return float((ev.sum() ** 2) / (ev.pow(2).sum() + 1e-12))


def plot_28block_atlas(atlas: dict, out_path: Path):
    bs = ALL_BLOCKS
    pr_ch_ratio = [atlas[f"B{b}"]["pr_ch_ratio"] for b in bs]
    pr_sp_ratio = [atlas[f"B{b}"]["pr_sp_ratio"] for b in bs]
    pr_ch_base = [atlas[f"B{b}"]["pr_ch_base"] for b in bs]
    pr_ch_turb = [atlas[f"B{b}"]["pr_ch_turbo"] for b in bs]
    gam_sp = [atlas[f"B{b}"]["gamma_sp_top3_mean"] for b in bs]
    gam_ch = [atlas[f"B{b}"]["gamma_ch_top3_mean"] for b in bs]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)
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
        ax.axvspan(6, 14, color="#38bdf8", alpha=0.10, label="Early-Mid (B6-14)")
        ax.axvspan(17, 23, color="#f59e0b", alpha=0.10, label="Late (B17-23)")

    axes[0].plot(bs, pr_ch_base, color="#60a5fa", lw=2.0, marker="o", ms=3.5, label="Base Raw (step 4/20)")
    axes[0].plot(bs, pr_ch_turb, color="#f97316", lw=2.0, marker="s", ms=3.5, label="Full Turbo (Step 1)")
    axes[0].set_title("Channel Participation Ratio (PR)")
    axes[0].set_xlabel("Krea 2 SingleStream Block (0..27)")
    axes[0].set_ylabel("Effective Rank (PR)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    axes[1].plot(bs, pr_ch_ratio, color="#facc15", lw=2.2, marker="o", ms=3.8, label="Channel PR_turbo / PR_base")
    axes[1].plot(bs, pr_sp_ratio, color="#34d399", lw=2.2, marker="^", ms=3.8, label="4x4 Spatial PR_turbo / PR_base")
    axes[1].axhline(1.0, color="#94a3b8", ls=":", lw=1.0)
    axes[1].set_title("Diversity Retention Ratio (Turbo / Base)")
    axes[1].set_xlabel("Krea 2 SingleStream Block (0..27)")
    axes[1].set_ylabel("PR_turbo / PR_base")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    axes[2].plot(bs, gam_sp, color="#c084fc", lw=2.2, marker="^", ms=3.8, label="Top-3 Spatial Suppression gamma")
    axes[2].plot(bs, gam_ch, color="#fb7185", lw=2.2, marker="o", ms=3.8, label="Top-3 Channel Suppression gamma")
    axes[2].axhline(0.0, color="#94a3b8", ls=":", lw=1.0)
    axes[2].set_title("Counterfactual Suppression Score (gamma)")
    axes[2].set_xlabel("Krea 2 SingleStream Block (0..27)")
    axes[2].set_ylabel("Mean Top-3 gamma_k")
    axes[2].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    fig.suptitle("Exp 15: Full 28-Block Krea 2 (13B) Counterfactual Diversity & Suppression Atlas", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp15_krea2_full_pr_atlas"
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
    from comfy.patcher_extension import WrappersMP

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes, basins_mod = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()
    print(f"Exp 15 Full 28-Block Krea 2 PR Atlas & Depth Ablation on {dev}")

    # 1. Encode prompts with Qwen3-VL-4B, unload CLIP
    te_path = str(models_root / "text_encoders" / "krea2" / "qwen3vl_4b_fp8_scaled.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        calib_conds = [clip.encode_from_tokens_scheduled(clip.tokenize(t)) for t in CALIB_PROMPTS]
        eval_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in EVAL_PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    krea_dir = models_root / "diffusion_models" / "krea2"

    def capture_all28(mp, cond, seed: int, steps: int, cfg: float, capture_step: int):
        sink = {}

        class _CapAll:
            def __init__(self):
                self.calls = 0

            def to(self, _d):
                return self

            def __call__(self, executor, x, timestep, context, *pargs, **kwargs):
                dm = executor.class_obj
                txtlen = int(context.shape[1])
                patch = int(getattr(dm, "patch", 2))
                hp, wp = int(x.shape[-2]) // patch, int(x.shape[-1]) // patch
                hw = hp * wp
                step_now = self.calls // (2 if cfg > 1.0 else 1)
                is_cond = (self.calls % 2 == 0) if cfg > 1.0 else True
                self.calls += 1
                handles = []
                prev_graphs = getattr(dm, "diffusion_graphs", False)
                if step_now == capture_step and is_cond:
                    dm.diffusion_graphs = False
                    for b in ALL_BLOCKS:
                        def _mk(bi):
                            def _hk(_m, _inp, out):
                                if bi not in sink:
                                    img = out[0, txtlen:txtlen + hw, :].float().view(hp, wp, -1)
                                    sp4 = F.adaptive_avg_pool2d(img.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]
                                    sink[bi] = (
                                        sp4.flatten(1).transpose(0, 1).to(torch.float16).contiguous().cpu(),
                                        img.mean(dim=(0, 1)).to(torch.float16).contiguous().cpu(),
                                    )
                            return _hk
                        handles.append(dm.blocks[b].register_forward_hook(_mk(b)))
                try:
                    return executor(x, timestep, context, *pargs, **kwargs)
                finally:
                    dm.diffusion_graphs = prev_graphs
                    for h in handles:
                        h.remove()

        mc = mp.clone()
        mc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "exp15_cap_all28", _CapAll())
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        with torch.inference_mode():
            _ = comfy.sample.sample(
                mc, noise, steps, cfg, "euler", "simple", cond, neg_cond, lat,
                denoise=1.0, start_step=0, last_step=capture_step + 1, force_full_denoise=False, disable_pbar=True, seed=seed,
            )
        return sink

    # 2. Capture ALL 28 blocks on Base krea-2-raw (step 4/20, CFG 3.0)
    t0 = time.time()
    print("Capturing Base krea-2-raw (all 28 blocks, 6 prompts x 4 seeds)...")
    m_raw = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    base_sp = {b: [] for b in ALL_BLOCKS}
    base_ch = {b: [] for b in ALL_BLOCKS}
    for cond in calib_conds:
        rsp = {b: [] for b in ALL_BLOCKS}
        rch = {b: [] for b in ALL_BLOCKS}
        for sd in CALIB_SEEDS:
            s = capture_all28(m_raw, cond, sd, steps=20, cfg=3.0, capture_step=3)
            for b in ALL_BLOCKS:
                rsp[b].append(s[b][0])
                rch[b].append(s[b][1])
        for b in ALL_BLOCKS:
            base_sp[b].append(torch.stack(rsp[b]))
            base_ch[b].append(torch.stack(rch[b]))
    del m_raw
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. Capture ALL 28 blocks on Full-Weight krea2_turbo_int8_convrot (Step 1, CFG 1.0)
    print("Capturing Full-Weight krea2_turbo_int8_convrot (all 28 blocks, Step 1)...")
    m_tur = comfy.sd.load_diffusion_model(str(krea_dir / "krea2_turbo_int8_convrot.safetensors"))
    tur_sp = {b: [] for b in ALL_BLOCKS}
    tur_ch = {b: [] for b in ALL_BLOCKS}
    for cond in calib_conds:
        rsp = {b: [] for b in ALL_BLOCKS}
        rch = {b: [] for b in ALL_BLOCKS}
        for sd in CALIB_SEEDS:
            s = capture_all28(m_tur, cond, sd, steps=4, cfg=1.0, capture_step=0)
            for b in ALL_BLOCKS:
                rsp[b].append(s[b][0])
                rch[b].append(s[b][1])
        for b in ALL_BLOCKS:
            tur_sp[b].append(torch.stack(rsp[b]))
            tur_ch[b].append(torch.stack(rch[b]))
    del m_tur
    mm.unload_all_models()
    mm.soft_empty_cache()
    cap_sec = time.time() - t0
    print(f"28-block counterfactual capture done in {cap_sec:.1f}s")

    # 4. Compute full 28-block PR & gamma atlas, and fit early-mid & hybrid basins
    atlas = {}
    fitted_blocks = {}
    compile_targets = {6, 8, 10, 14, 20}
    for b in ALL_BLOCKS:
        bsp = torch.stack(base_sp[b]).float()  # [6, 4, 16, 6144]
        tsp = torch.stack(tur_sp[b]).float()
        bch = torch.stack(base_ch[b]).float()  # [6, 4, 6144]
        tch = torch.stack(tur_ch[b]).float()
        P, S, _, D = bsp.shape

        pr_cb = pr_of(bch)
        pr_ct = pr_of(tch)
        pr_sb = pr_of(bsp.reshape(P, S, 16 * D))
        pr_st = pr_of(tsp.reshape(P, S, 16 * D))

        basis_sp_f, stds_sp, gam_sp, cos_sp = fit_suppressed_pca(bsp.reshape(P, S, 16 * D), tsp.reshape(P, S, 16 * D), k_max=6)
        basis_ch_m, stds_ch, gam_ch, cos_ch = fit_suppressed_pca(bch, tch, k_max=6)
        atlas[f"B{b}"] = {
            "pr_ch_base": round(pr_cb, 2),
            "pr_ch_turbo": round(pr_ct, 2),
            "pr_ch_ratio": round(pr_ct / max(pr_cb, 1e-8), 3),
            "pr_sp_base": round(pr_sb, 2),
            "pr_sp_turbo": round(pr_st, 2),
            "pr_sp_ratio": round(pr_st / max(pr_sb, 1e-8), 3),
            "gamma_sp_top3_mean": round(float(np.mean(gam_sp[:3])), 3),
            "gamma_ch_top3_mean": round(float(np.mean(gam_ch[:3])), 3),
            "gamma_sp_top3": gam_sp[:3],
            "max_cos_mu": max(cos_sp, cos_ch),
        }
        if b in compile_targets:
            fitted_blocks[b] = {
                "basis_sp": basis_sp_f.view(-1, 16, D).contiguous(),
                "stds_sp": stds_sp,
                "basis_ch": basis_ch_m,
                "stds_ch": stds_ch,
            }
        print(
            f"  B{b:02d}: ch_PR={pr_ct:4.2f}/{pr_cb:4.2f} ({pr_ct/max(pr_cb,1e-8):.3f}) | "
            f"sp_PR={pr_st:4.2f}/{pr_sb:4.2f} ({pr_st/max(pr_sb,1e-8):.3f}) | "
            f"gam_sp={np.mean(gam_sp[:3]):+.3f} gam_ch={np.mean(gam_ch[:3]):+.3f}"
        )

    del base_sp, base_ch, tur_sp, tur_ch
    plot_28block_atlas(atlas, out_root / "exp15_krea2_28block_pr_atlas.png")

    # Export early-mid & hybrid basin files
    early_rel = "dials/basins/krea2_b6_10_14_counterfactual.basin.safetensors"
    hybrid_rel = "dials/basins/krea2_b8_14_20_counterfactual.basin.safetensors"
    late_rel = "dials/basins/krea2_b17_20_23_counterfactual.basin.safetensors"
    basins_mod.save_basin_file(
        str(models_root / "loras" / early_rel),
        {b: fitted_blocks[b] for b in (6, 10, 14)},
        model_family="Krea 2",
        method="counterfactual_rollout_early_mid",
        collapsed_block=14,
        axis_labels=[f"Krea2 Early-Mid Axis {i+1}" for i in range(6)],
    )
    basins_mod.save_basin_file(
        str(models_root / "loras" / hybrid_rel),
        {b: fitted_blocks[b] for b in (8, 14, 20)},
        model_family="Krea 2",
        method="counterfactual_rollout_hybrid_depth",
        collapsed_block=20,
        axis_labels=[f"Krea2 Hybrid-Depth Axis {i+1}" for i in range(6)],
    )
    print(f"Saved {early_rel} and {hybrid_rel}")

    # 5. Live Depth Ablation on BF16 krea-2-raw + 9.1 MB R1 (s5001 2^3=8 corners on beach & clockmaker)
    base_model = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")))
    r1_rel = "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors"
    m_r1 = nodes.TurboUnclamp.execute(model=base_model, lora_name=r1_rel, strength=1.0, mean_clamp=1.0).result[0]

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0_s = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0_s
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    _ = sample_one(m_r1, eval_conds["beach"], 9999)

    depth_specs = [
        ("early_B6_10_14", "Early-Mid B06+10+14 (21-50% depth, s=2.5)", early_rel),
        ("hybrid_B8_14_20", "Hybrid B08+14+20 (29-71% depth, s=2.5)", hybrid_rel),
        ("late_B17_20_23", "Late B17+20+23 (61-82% depth, Exp 12 ref)", late_rel),
    ]
    corner_labels = [f"c{c} ({''.join('+' if ((c >> b) & 1) else '-' for b in range(3))})" for c in range(8)]
    rendered = {k: {} for k, _, _ in depth_specs}
    timings = {k: [] for k, _, _ in depth_specs}

    for pname, cond in eval_conds.items():
        for dkey, dlbl, brel in depth_specs:
            c_ims = []
            for c in range(8):
                mp = nodes.BasinDialRack.execute(
                    model=m_r1, basin_file=brel, strength=2.5, space="both", permute_corner=c, permute_scale=1.0
                ).result[0]
                im, dt = sample_one(mp, cond, 5001)
                c_ims.append(im)
                timings[dkey].append(dt)
            rendered[dkey][pname] = c_ims
            print(f"  [{dkey:18s}] {pname:11s}: {np.mean(timings[dkey][-8:]):.2f} s/img")

        make_contact_sheet(
            [rendered[k][pname] for k, _, _ in depth_specs],
            [lbl for _, lbl, _ in depth_specs],
            corner_labels,
            out_root / f"exp15_krea2_depth_8corners_{pname}.jpg",
            tile_size=280,
            title=f"Exp 15 Krea 2 Depth-Factorized Basin Steering: Early-Mid vs Hybrid vs Late ({pname}, s5001, 4 NFEs)",
        )

    del base_model, m_r1, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    depth_metrics = {}
    for dkey, _, _ in depth_specs:
        per_p = {}
        for p in EVAL_PROMPTS:
            ims = rendered[dkey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        depth_metrics[dkey] = {
            "s_per_img": round(float(np.mean(timings[dkey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in EVAL_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in EVAL_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in EVAL_PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in EVAL_PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = depth_metrics[dkey]
        print(f"  [METRICS {dkey:18s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    with open(out_root / "exp15_metrics.json", "w") as f:
        json.dump({
            "capture_seconds": round(cap_sec, 1),
            "atlas_28blocks": atlas,
            "depth_ablation_8corners": depth_metrics,
        }, f, indent=2)
    print(f"\nEXP 15 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
