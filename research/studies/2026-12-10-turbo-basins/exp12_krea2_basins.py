#!/usr/bin/env python3
"""Q10 / Exp 12: Krea 2 (13B) Counterfactual Basin Compilation & Live MAIDialBasinRack Verification on Full-Weight Turbo.

Compiles a canonical `dials_basin_v1` (`model_family="Krea 2"`) residual-stream basin file targeting
`B17, B20, B23` (centered right on Exp 9's predicted 82%-depth Step-1 AdaLN kick block `B23`) from
fast counterfactual base-commitment vs. Step-1 Turbo captures, then evaluates shipped `MAIDialBasinRack`
directly on native full-weight `1.86 s/img` `krea2_turbo_int8_convrot.safetensors` (ZERO extra steps!):
  - Suite A: Auto-Spread across 4 seeds on Sunset Beach Woman & 65-word Clockmaker
  - Suite B: Fixed-seed (`s5001`) 2^3 = 8 local-minima corners on both prompts
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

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
TARGET_BLOCKS = [17, 20, 23]
CALIB_SEEDS = [8101, 8102, 8103, 8104]
EVAL_SEEDS = [5001, 5002, 5003, 5004]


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
    """Compute top-k base cross-seed PCA axes weighted by suppression, orthogonalized against Turbo mean shift mu."""
    # base_vecs, turbo_vecs: [P, S, F]
    P, S, Fdim = base_vecs.shape
    mu_shift = (turbo_vecs - base_vecs).mean(dim=(0, 1))  # [F]
    u_mu = mu_shift / (mu_shift.norm() + 1e-12)

    # Center across seeds per prompt
    b_c = (base_vecs - base_vecs.mean(dim=1, keepdim=True)).reshape(P * S, Fdim).float()
    t_c = (turbo_vecs - turbo_vecs.mean(dim=1, keepdim=True)).reshape(P * S, Fdim).float()
    # Orthogonalize base spread against Turbo mean shift mu
    b_orth = b_c - (b_c @ u_mu).unsqueeze(1) * u_mu.unsqueeze(0)
    U, Sv, Vh = torch.linalg.svd(b_orth, full_matrices=False)
    k_cand = min(16, Vh.shape[0])
    V_cand = Vh[:k_cand]  # [k_cand, F]

    # Suppression score gamma_k = -Cov(v^T b_c, v^T (t_c - b_c)) / Var(v^T b_c)
    pb = b_c @ V_cand.T          # [N, k]
    pd = (t_c - b_c) @ V_cand.T  # [N, k]
    var_b = pb.pow(2).mean(dim=0) + 1e-12
    cov_bd = (pb * pd).mean(dim=0)
    gamma = (-cov_bd / var_b).clamp(-1.0, 2.0)

    # Rank by base std * max(gamma, 0.1) so we pick high-variance strongly-suppressed axes
    stds_all = Sv[:k_cand] / max(np.sqrt(max(P * S - P, 1)), 1.0)
    scores = stds_all * gamma.clamp_min(0.1)
    order = torch.argsort(scores, descending=True)[:min(k_max, k_cand)]
    basis = V_cand[order].contiguous()
    stds = stds_all[order].contiguous()
    gammas_top = [round(float(gamma[i].item()), 3) for i in order]
    # Re-verify orthogonality against mu
    max_cos_mu = float((basis @ u_mu).abs().max().item())
    return basis, stds, gammas_top, round(max_cos_mu, 6)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp12_krea2_basins"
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
    print(f"Exp 12 Krea 2 Counterfactual Basins + Live MAIDialBasinRack on {dev}")

    # 1. Encode prompts with Qwen3-VL-4B (CLIPType.KREA2), unload CLIP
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

    # Helper to capture Krea 2 block outputs at target_step (0-indexed)
    def capture_krea2_blocks(mp, cond, seed: int, steps: int, cfg: float, capture_step: int):
        sink = {}

        class _CapFwd:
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
                # With CFG=1, 1 call/step; with CFG>1, 2 calls/step (cond first)
                step_now = self.calls // (2 if cfg > 1.0 else 1)
                is_cond_call = (self.calls % 2 == 0) if cfg > 1.0 else True
                self.calls += 1
                handles = []
                prev_graphs = getattr(dm, "diffusion_graphs", False)
                if step_now == capture_step and is_cond_call:
                    dm.diffusion_graphs = False
                    for b in TARGET_BLOCKS:
                        def _mk(bi):
                            def _hk(_m, _inp, out):
                                if bi not in sink:
                                    img = out[0, txtlen:txtlen + hw, :].float().view(hp, wp, -1)
                                    sp4 = F.adaptive_avg_pool2d(img.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]
                                    sink[bi] = (
                                        sp4.flatten(1).transpose(0, 1).contiguous().cpu(),  # [16, 6144]
                                        img.mean(dim=(0, 1)).contiguous().cpu(),            # [6144]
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
        mc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "exp12_k2_cap", _CapFwd())
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        with torch.inference_mode():
            _ = comfy.sample.sample(
                mc, noise, steps, cfg, "euler", "simple", cond, neg_cond, lat,
                denoise=1.0, start_step=0, last_step=capture_step + 1, force_full_denoise=False, disable_pbar=True, seed=seed,
            )
        return sink

    # 2. Capture Base krea-2-raw early-commitment cloud (step 4 of 20-step CFG=3.0, sigma ~ 0.80)
    t_cap0 = time.time()
    print("Capturing Base krea-2-raw early-commitment cloud (6 prompts x 4 seeds)...")
    m_raw = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    base_sp = {b: [] for b in TARGET_BLOCKS}
    base_ch = {b: [] for b in TARGET_BLOCKS}
    for pi, cond in enumerate(calib_conds):
        row_sp = {b: [] for b in TARGET_BLOCKS}
        row_ch = {b: [] for b in TARGET_BLOCKS}
        for sd in CALIB_SEEDS:
            s = capture_krea2_blocks(m_raw, cond, sd, steps=20, cfg=3.0, capture_step=3)
            for b in TARGET_BLOCKS:
                row_sp[b].append(s[b][0])
                row_ch[b].append(s[b][1])
        for b in TARGET_BLOCKS:
            base_sp[b].append(torch.stack(row_sp[b]))
            base_ch[b].append(torch.stack(row_ch[b]))
    del m_raw
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. Capture Full-Weight krea2_turbo_int8_convrot Step-1 activations on the exact same seeds!
    print("Capturing Full-Weight krea2_turbo_int8_convrot Step-1 activations...")
    m_tur = comfy.sd.load_diffusion_model(str(krea_dir / "krea2_turbo_int8_convrot.safetensors"))
    tur_sp = {b: [] for b in TARGET_BLOCKS}
    tur_ch = {b: [] for b in TARGET_BLOCKS}
    for pi, cond in enumerate(calib_conds):
        row_sp = {b: [] for b in TARGET_BLOCKS}
        row_ch = {b: [] for b in TARGET_BLOCKS}
        for sd in CALIB_SEEDS:
            s = capture_krea2_blocks(m_tur, cond, sd, steps=4, cfg=1.0, capture_step=0)
            for b in TARGET_BLOCKS:
                row_sp[b].append(s[b][0])
                row_ch[b].append(s[b][1])
        for b in TARGET_BLOCKS:
            tur_sp[b].append(torch.stack(row_sp[b]))
            tur_ch[b].append(torch.stack(row_ch[b]))
    cap_sec = time.time() - t_cap0
    print(f"Counterfactual capture complete in {cap_sec:.1f}s")

    # 4. Fit suppressed mu-orthogonalized PCA and export canonical dials_basin_v1 (`model_family="Krea 2"`)
    per_block = {}
    basin_diag = {}
    for b in TARGET_BLOCKS:
        bsp_t = torch.stack(base_sp[b])  # [P, S, 16, 6144]
        tsp_t = torch.stack(tur_sp[b])
        bch_t = torch.stack(base_ch[b])  # [P, S, 6144]
        tch_t = torch.stack(tur_ch[b])
        P, S, _, D = bsp_t.shape

        # Participation ratio base vs turbo
        bc_flat = (bch_t - bch_t.mean(dim=1, keepdim=True)).reshape(P * S, D).float()
        tc_flat = (tch_t - tch_t.mean(dim=1, keepdim=True)).reshape(P * S, D).float()
        sb = torch.linalg.svdvals(bc_flat).pow(2)
        st = torch.linalg.svdvals(tc_flat).pow(2)
        pr_b = float((sb.sum() ** 2) / (sb.pow(2).sum() + 1e-12))
        pr_t = float((st.sum() ** 2) / (st.pow(2).sum() + 1e-12))

        basis_sp_flat, stds_sp, gam_sp, cos_sp = fit_suppressed_pca(bsp_t.reshape(P, S, 16 * D), tsp_t.reshape(P, S, 16 * D), k_max=6)
        basis_ch_m, stds_ch, gam_ch, cos_ch = fit_suppressed_pca(bch_t, tch_t, k_max=6)
        per_block[b] = {
            "basis_sp": basis_sp_flat.view(-1, 16, D).contiguous(),
            "stds_sp": stds_sp,
            "basis_ch": basis_ch_m,
            "stds_ch": stds_ch,
        }
        basin_diag[f"B{b}"] = {
            "pr_base": round(pr_b, 2), "pr_turbo": round(pr_t, 2), "pr_ratio": round(pr_t / max(pr_b, 1e-8), 3),
            "gamma_sp_top6": gam_sp, "gamma_ch_top6": gam_ch, "max_cos_mu": max(cos_sp, cos_ch),
        }
        print(f"  B{b}: PR_base={pr_b:.2f} PR_turbo={pr_t:.2f} (ratio={pr_t/max(pr_b,1e-8):.3f}) | top gamma_sp={gam_sp[:3]} | max_cos_mu={max(cos_sp, cos_ch):.6f}")

    basin_rel = "dials/basins/krea2_b17_20_23_counterfactual.basin.safetensors"
    basin_abs = models_root / "loras" / basin_rel
    basins_mod.save_basin_file(
        str(basin_abs),
        per_block,
        model_family="Krea 2",
        method="counterfactual_rollout",
        collapsed_block=23,
        axis_labels=[f"Krea2 Suppressed Axis {i+1}" for i in range(6)],
    )
    print(f"Saved {basin_abs.name}: {basin_abs.stat().st_size/1e6:.2f} MB")

    # 5. Live Evaluation Directly on Full-Weight `1.86 s/img` `krea2_turbo_int8_convrot` via shipped `MAIDialBasinRack`!
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")))

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    _ = sample_one(m_tur, eval_conds["beach"], 9999)

    suite_a_specs = [
        ("krea2_turbo_base", "Full 26 GB Krea 2 Turbo (base, 4s)", lambda s: m_tur),
        ("krea2_basin_as15", "Krea 2 Turbo + Basin Auto-Spread (s=1.5)",
         lambda s: nodes.BasinDialRack.execute(model=m_tur, basin_file=basin_rel, strength=1.5, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
        ("krea2_basin_as25", "Krea 2 Turbo + Basin Auto-Spread (s=2.5)",
         lambda s: nodes.BasinDialRack.execute(model=m_tur, basin_file=basin_rel, strength=2.5, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
        ("krea2_basin_as35", "Krea 2 Turbo + Basin Auto-Spread (s=3.5)",
         lambda s: nodes.BasinDialRack.execute(model=m_tur, basin_file=basin_rel, strength=3.5, space="both", auto_spread_radius=1.0, auto_spread_seed=s).result[0]),
    ]
    res_a = {k: {} for k, _, _ in suite_a_specs}
    tim_a = {k: [] for k, _, _ in suite_a_specs}

    for pname, cond in eval_conds.items():
        for akey, albl, mk in suite_a_specs:
            ims = []
            for sd in EVAL_SEEDS:
                im, dt = sample_one(mk(sd), cond, sd)
                ims.append(im)
                tim_a[akey].append(dt)
            res_a[akey][pname] = ims
            print(f"  [Suite A {akey:18s}] {pname:11s}: {np.mean(tim_a[akey][-4:]):.2f} s/img")

        make_contact_sheet(
            [res_a[k][pname] for k, _, _ in suite_a_specs],
            [lbl for _, lbl, _ in suite_a_specs],
            [f"s{s}" for s in EVAL_SEEDS],
            out_root / f"exp12_krea2_autospread_{pname}.jpg",
            tile_size=320,
            title=f"Exp 12 Full-Weight Krea 2 Turbo (1.86s) + MAIDialBasinRack Auto-Spread ({pname}, 4 NFEs)",
        )

    # Suite B: Fixed-seed s5001 2^3=8 corners on Full-Weight Krea 2 Turbo!
    corner_labels = [f"c{c} ({''.join('+' if ((c >> b) & 1) else '-' for b in range(3))})" for c in range(8)]
    res_b = {}
    for pname, cond in eval_conds.items():
        c_ims = []
        for c in range(8):
            mp = nodes.BasinDialRack.execute(
                model=m_tur, basin_file=basin_rel, strength=2.5, space="both", permute_corner=c, permute_scale=1.0
            ).result[0]
            im, _ = sample_one(mp, cond, 5001)
            c_ims.append(im)
        res_b[pname] = c_ims
        print(f"  [Suite B 8-corners] {pname} done")

    make_contact_sheet(
        [res_b["beach"], res_b["clockmaker"]],
        ["Sunset Beach (s5001, Full Krea 2 Turbo)", "65-word Clockmaker (s5001, Full Krea 2 Turbo)"],
        corner_labels,
        out_root / "exp12_krea2_8corners_full_turbo.jpg",
        tile_size=300,
        title="Exp 12 Full-Weight Krea 2 Turbo (1.86s) + MAIDialBasinRack 2^3=8 Fixed-Seed Corners (4 NFEs)",
    )

    del m_tur, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    metrics_a, metrics_b = {}, {}
    for akey, albl, _ in suite_a_specs:
        per_p = {}
        for p in EVAL_PROMPTS:
            ims = res_a[akey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        metrics_a[akey] = {
            "s_per_img": round(float(np.mean(tim_a[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in EVAL_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in EVAL_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in EVAL_PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in EVAL_PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = metrics_a[akey]
        print(f"  [METRICS A {akey:18s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    for p in EVAL_PROMPTS:
        ims = res_b[p]
        cls_e, pat_e = scorer.embed_cls_and_patches(ims)
        d_div, _ = pairwise_dino_diversity(cls_e)
        p_div = pairwise_patch_layout_div(pat_e)
        l_div, _ = structural_and_color_div(ims)
        lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
        metrics_b[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        print(f"  [METRICS B 8-corners {p:10s}] DINO={d_div:5.2f} PatD={p_div:5.2f} LumD={l_div:5.2f} lap={lap:5.2f}")

    with open(out_root / "exp12_metrics.json", "w") as f:
        json.dump({
            "capture_seconds": round(cap_sec, 1),
            "basin_mb": round(basin_abs.stat().st_size / 1e6, 2),
            "basin_diag": basin_diag,
            "suite_a": metrics_a,
            "suite_b_8corners": metrics_b,
        }, f, indent=2)
    print(f"\nEXP 12 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
