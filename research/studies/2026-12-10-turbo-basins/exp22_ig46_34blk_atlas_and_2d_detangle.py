#!/usr/bin/env python3
"""Q21 / Exp 22: Ideogram 4.6 Dev (Zero-Shift NextDiT) Full 34-Block Empirical PR Atlas (B00..B33),
Depth-Factorized 4x4 2D Control Grid on 5-Step Native Graft, & Zero-Hook DeTangle Kohya Basin LoRAs!

Part A (Full 34-Block Empirical PR Atlas, B00..B33):
  Captures Step-1 4x4 spatial [16, 4608] & channel [4608] image-token activations across ALL 34 blocks
  (2 prompts x 8 seeds = 16 states) on Native IG 4.6 vs 4-step TurboTime (847 MB full & 26.5 MB R4),
  tests whether Zero-Shift NextDiT exhibits a bimodal Early-Mid spatial cliff + Late B26 bottleneck,
  and compiles TWO canonical `dials_basin_v1` (`model_family="Ideogram 4.6"`) `.basin.safetensors` files:
    - `ig46_early_spatial_counterfactual.basin.safetensors`
    - `ig46_late_style_counterfactual.basin.safetensors`

Part B (Live 4x4 2D Orthogonal Depth Grid on Breakthrough 5s Native Graft):
  Chains Early Spatial Basin (Rows: c0, c2, c6, c7) + Late Style Basin (Cols: c0, c1, c3, c7)
  on locked seed s5001 running our 5s Native Graft (26.5 MB R4 Step 1 -> Native IG 4.6 Steps 2-5).

Part C (Zero-Hook DeTangle Compiled Kohya Basin LoRAs — 4th DiT Family!):
  Captures `layers.{b_late_triad}.feed_forward.w2` (12288 -> 4608) activations across Step 1 (Xt) vs
  Steps 2-5 (Xc) of the 5s Native Graft and solves 3 standalone FP32 Kohya Basin LoRAs (~380 KB each!)
  via DeTangle's untouched `delta_surgery_seed.core.solve`, verifying vanilla `comfy.sd.load_lora_for_models`
  (0 activation hooks!) self-gating and fixed-seed 2^3=8 corner traversal!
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
import torch.nn.functional as F
from aiohttp import web
from PIL import Image
from safetensors.torch import save_file

from exp18_ig46_mi_and_live import attach_ig4_step1_unclamp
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
}
ATLAS_SEEDS = [7301, 7302, 7303, 7304, 7305, 7306, 7307, 7308]
ALL_34 = list(range(34))
EARLY_CORNERS = [0, 2, 6, 7]
LATE_CORNERS = [0, 1, 3, 7]
ROW_LABELS = ["Early c0 (---)", "Early c2 (-+-)", "Early c6 (-++)", "Early c7 (+++)"]
COL_LABELS = ["Late c0 (---)", "Late c1 (+--)", "Late c3 (++-)", "Late c7 (+++)"]
IMG_TOKENS = 4096  # 64 x 64 for 1024x1024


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


def load_detangle_core():
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from delta_surgery_seed import core as detangle_core
    return detangle_core


def pr_of_samples(X: torch.Tensor) -> float:
    Xc = X.float() - X.float().mean(dim=0, keepdim=True)
    G = (Xc @ Xc.T) / max(Xc.shape[0] - 1, 1)
    ev = torch.linalg.eigvalsh(G).clamp_min(0.0)
    s1 = float(ev.sum().item())
    s2 = float((ev ** 2).sum().item())
    return float((s1 ** 2) / (s2 + 1e-12))


def cf_stats(B: torch.Tensor, T: torch.Tensor, k_max: int = 6) -> dict:
    B, T = B.float(), T.float()
    pr_b, pr_t = pr_of_samples(B), pr_of_samples(T)
    d = T - B
    mu = d.mean(dim=0)
    B_c = B - B.mean(dim=0, keepdim=True)
    d_c = d - mu.unsqueeze(0)
    _, _, Vh = torch.linalg.svd(B_c, full_matrices=False)
    k = min(k_max, Vh.shape[0])
    gammas = []
    for i in range(k):
        v = Vh[i]
        pb, pd = B_c @ v, d_c @ v
        gammas.append(round(-float((pb * pd).mean().item()) / (float((pb ** 2).mean().item()) + 1e-12), 4))
    u_mu = mu / (mu.norm() + 1e-12)
    B_orth = B_c - (B_c @ u_mu).unsqueeze(1) * u_mu.unsqueeze(0)
    _, S_o, Vh_o = torch.linalg.svd(B_orth, full_matrices=False)
    ko = min(k_max, Vh_o.shape[0])
    basis = Vh_o[:ko].contiguous()
    stds = (S_o[:ko] / max(math.sqrt(max(B_orth.shape[0] - 1, 1)), 1.0)).contiguous()
    max_cos = float((basis @ u_mu).abs().max().item()) if float(mu.norm()) > 1e-8 else 0.0
    return {
        "pr_base": round(pr_b, 3),
        "pr_turbo": round(pr_t, 3),
        "pr_ratio": round(pr_t / (pr_b + 1e-12), 4),
        "gamma_top3": round(float(np.mean(gammas[:3])), 4) if gammas else 0.0,
        "max_cos_mu": round(max_cos, 6),
        "basis": basis,
        "stds": stds,
    }


def solve_initial_a(H_target: torch.Tensor, Y_target: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    X, Y = H_target.double(), Y_target.double()
    N, D = X.shape
    eps = ridge * float(X.square().sum()) / D
    if N < D:
        gram = X @ X.T + eps * torch.eye(N, dtype=torch.float64)
        return torch.linalg.solve(gram, Y.T).T @ X
    gram = X.T @ X + eps * torch.eye(D, dtype=torch.float64)
    return torch.linalg.solve(gram, (Y @ X).T).T


def attach_ig4_residual_basins(base_mp, block_deltas: dict[int, torch.Tensor], gate_steps: int = 1):
    """Add exact Step-1 residual deltas `[4096, 4608]` (bilinearly upsampled from 4x4 + channel) to IG 4.6 layers."""
    from comfy.patcher_extension import WrappersMP
    mp = base_mp.clone()
    dm = mp.model.diffusion_model
    state = {"active": False}

    def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        s_all = transformer_options.get("sample_sigmas", None)
        if s_all is not None and len(s_all) > gate_steps:
            state["active"] = sig >= float(s_all[gate_steps].item()) + 1e-4
        else:
            state["active"] = sig >= 0.85
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    mp.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, f"ig46_basin_gate_{id(block_deltas)}", unet_wrap)

    for b, delta_4096 in block_deltas.items():
        # Chain cleanly onto existing patched layer.forward if already patched (e.g. 5s Graft!)
        key = f"diffusion_model.layers.{b}.forward"
        orig_fwd = mp.object_patches.get(key, dm.layers[b].forward)
        d_cpu = delta_4096.float().contiguous()

        def make_bfwd(orig_fn, d_t):
            def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                out = orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                if state["active"] and out.shape[1] >= IMG_TOKENS:
                    out = out.clone()
                    out[:, -IMG_TOKENS:, :] = out[:, -IMG_TOKENS:, :] + d_t.to(device=out.device, dtype=out.dtype).unsqueeze(0)
                return out
            return _fwd

        mp.add_object_patch(key, make_bfwd(orig_fwd, d_cpu))
    return mp


def build_corner_deltas(per_block: dict[int, dict], corner: int, strength: float = 2.5) -> dict[int, torch.Tensor]:
    """Compute bilinearly upsampled 64x64 + channel delta per block for 2^3 corner c in 0..7."""
    signs = [1.0 if ((corner >> i) & 1) else -1.0 for i in range(3)]
    scale = strength / math.sqrt(max(len(per_block), 1))
    out = {}
    for b, entry in per_block.items():
        bsp, ssp = entry["basis_sp"], entry["stds_sp"]  # [K, 16, D]
        bch, sch = entry["basis_ch"], entry["stds_ch"]  # [K, D]
        D = bch.shape[-1]
        d_sp4 = torch.zeros((16, D), dtype=torch.float32)
        d_ch = torch.zeros((D,), dtype=torch.float32)
        for i, sgn in enumerate(signs):
            if i < bsp.shape[0]:
                d_sp4 = d_sp4 + sgn * ssp[i] * bsp[i]
            if i < bch.shape[0]:
                d_ch = d_ch + sgn * sch[i] * bch[i]
        # Bilinear upsample 4x4 -> 64x64
        grid4 = d_sp4.transpose(0, 1).view(1, D, 4, 4)
        grid64 = F.interpolate(grid4, size=(64, 64), mode="bilinear", align_corners=False)[0]
        tok_sp = grid64.flatten(1).transpose(0, 1)  # [4096, D]
        out[b] = scale * (0.7 * tok_sp + 0.3 * d_ch.unsqueeze(0))
    return out


def score_2d_grid(grid: list[list[Image.Image]], scorer: DinoScorer) -> dict:
    flat = [im.resize((512, 512), Image.Resampling.LANCZOS) for row in grid for im in row]
    emb, patches = scorer.embed_cls_and_patches(flat)
    lum_all, _ = structural_and_color_div(flat)
    lap_all = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in flat]))
    row_pat, row_lum, col_pat, col_lum = [], [], [], []
    for ci in range(4):
        cims = [grid[ri][ci].resize((512, 512), Image.Resampling.LANCZOS) for ri in range(4)]
        _, p = scorer.embed_cls_and_patches(cims)
        row_pat.append(pairwise_patch_layout_div(p))
        row_lum.append(structural_and_color_div(cims)[0])
    for ri in range(4):
        rims = [grid[ri][ci].resize((512, 512), Image.Resampling.LANCZOS) for ci in range(4)]
        _, p = scorer.embed_cls_and_patches(rims)
        col_pat.append(pairwise_patch_layout_div(p))
        col_lum.append(structural_and_color_div(rims)[0])
    return {
        "grid16_dino": round(pairwise_dino_diversity(emb)[0], 2),
        "grid16_pat": round(pairwise_patch_layout_div(patches), 2),
        "grid16_lum": round(lum_all, 2),
        "lap_rms": round(lap_all, 2),
        "early_row_pat": round(float(np.mean(row_pat)), 2),
        "early_row_lum": round(float(np.mean(row_lum)), 2),
        "late_col_pat": round(float(np.mean(col_pat)), 2),
        "late_col_lum": round(float(np.mean(col_lum)), 2),
    }


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp22_ig46_34blk_2d_detangle"
    out_root.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes, basins_mod = load_mainodes_dials(comfy_root)
    detangle_core = load_detangle_core()
    dev = mm.get_torch_device()
    print(f"Exp 22 Ideogram 4.6 Full 34-Block PR Atlas + Live 4th-Family Shipped Nodes 2D Grid + DeTangle Zero-Hook LoRAs on {dev}")

    # 1. Encode prompts with Qwen3-VL-8B and unload immediately
    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load Ideogram 4.6 BF16 + Flux2 VAE + Pruned 26.5 MB R4 LoRA
    unet_path = str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    r4_rel = "ig4/minimal_r1/ideogram_4_turbotime_r4_all_bf16.safetensors"
    r4_path = models_root / "loras" / r4_rel
    full_path = models_root / "loras" / "ig4" / "ideogram_4_turbotime_v1.safetensors"

    base_mp = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    sd_r4 = comfy.utils.load_torch_file(str(r4_path), safe_load=True)
    sd_full = comfy.utils.load_torch_file(str(full_path), safe_load=True)
    mp_full, _ = comfy.sd.load_lora_for_models(base_mp, None, sd_full, 1.0, 0.0)
    mp_r4, _ = comfy.sd.load_lora_for_models(base_mp, None, sd_r4, 1.0, 0.0)
    # Clean 5s Native Graft driven LIVE through our shipped 4th-family MAIDialTurboUnclamp V3 node!
    mp_graft_5s = nodes.TurboUnclamp.execute(
        model=base_mp, lora_name=r4_rel, strength=1.0, mean_clamp=1.0, max_rank=4,
        graft_lora_name="(native_base)", graft_start_step=2,
    ).result[0]

    sampler = comfy.samplers.sampler_object("euler")
    sig_12 = ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    sig_5 = ideogram4_sigmas(5, 1024, 1024, 1.25, 2.25, 0.25)
    sig_4 = ideogram4_sigmas(4, 1024, 1024, 1.25, 2.25, 0.25)

    # =========================================================================
    # PART A: Full 34-Block Empirical PR Atlas (Native 12s vs Full 4s vs R4 4s)
    # =========================================================================
    print("\n================ PART A: IDEOGRAM 4.6 34-BLOCK PR ATLAS (B00..B33) ================")
    t0 = time.time()

    @torch.inference_mode()
    def capture_step1_34blks(mp, cond, seed: int, sig_step1: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        sink = {}
        dm = mp.model.diffusion_model
        handles = []
        for b in ALL_34:
            def mk(bi):
                def _hk(_m, _inp, out):
                    if bi not in sink and out.shape[1] >= IMG_TOKENS:
                        hi = out[0, -IMG_TOKENS:, :].float()  # [4096, 4608]
                        D = hi.shape[-1]
                        g64 = hi.view(64, 64, D).permute(2, 0, 1).unsqueeze(0)
                        sp4 = F.adaptive_avg_pool2d(g64, (4, 4))[0].flatten(1).transpose(0, 1).contiguous().cpu()
                        ch = hi.mean(dim=0).contiguous().cpu()
                        sink[bi] = (sp4, ch)
                return _hk
            handles.append(dm.layers[b].register_forward_hook(mk(b)))
        try:
            lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
            noise = comfy.sample.prepare_noise(lat, seed, None)
            _ = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sig_step1, cond, neg_cond, lat, disable_pbar=True, seed=seed)
        finally:
            for h in handles:
                h.remove()
        return sink

    caps = {tag: {b: [] for b in ALL_34} for tag in ("native", "turbo_full", "turbo_r4")}
    for tag, mp_arm, sig_arm in [("native", base_mp, sig_12[:2]), ("turbo_full", mp_full, sig_4[:2]), ("turbo_r4", mp_r4, sig_4[:2])]:
        for pname, cond in conds.items():
            for sd in ATLAS_SEEDS:
                s = capture_step1_34blks(mp_arm, cond, sd, sig_arm)
                for b in ALL_34:
                    caps[tag][b].append(s[b])
        print(f"  Captured all 34 blocks for [{tag}]")
    print(f"34-block capture finished in {time.time() - t0:.1f}s!")

    atlas_34 = {}
    for b in ALL_34:
        sp_r_f, ch_r_f, g_sp_f, sp_r_4, pr_n_sp, pr_t_sp = [], [], [], [], [], []
        for pi in range(2):
            sl = slice(pi * len(ATLAS_SEEDS), (pi + 1) * len(ATLAS_SEEDS))
            bn_sp = torch.stack([x[0].reshape(-1) for x in caps["native"][b][sl]])
            tf_sp = torch.stack([x[0].reshape(-1) for x in caps["turbo_full"][b][sl]])
            t4_sp = torch.stack([x[0].reshape(-1) for x in caps["turbo_r4"][b][sl]])
            bn_ch = torch.stack([x[1] for x in caps["native"][b][sl]])
            tf_ch = torch.stack([x[1] for x in caps["turbo_full"][b][sl]])
            sf_sp = cf_stats(bn_sp, tf_sp)
            sf_ch = cf_stats(bn_ch, tf_ch)
            s4_sp = cf_stats(bn_sp, t4_sp)
            sp_r_f.append(sf_sp["pr_ratio"])
            ch_r_f.append(sf_ch["pr_ratio"])
            g_sp_f.append(sf_sp["gamma_top3"])
            sp_r_4.append(s4_sp["pr_ratio"])
            pr_n_sp.append(sf_sp["pr_base"])
            pr_t_sp.append(sf_sp["pr_turbo"])
        atlas_34[b] = {
            "sp_pr_native": round(float(np.mean(pr_n_sp)), 3),
            "sp_pr_turbo": round(float(np.mean(pr_t_sp)), 3),
            "sp_pr_ratio_full": round(float(np.mean(sp_r_f)), 4),
            "ch_pr_ratio_full": round(float(np.mean(ch_r_f)), 4),
            "sp_pr_ratio_r4": round(float(np.mean(sp_r_4)), 4),
            "gamma_sp_top3": round(float(np.mean(g_sp_f)), 4),
        }

    b_early_star = min(range(4, 17), key=lambda b: atlas_34[b]["sp_pr_ratio_full"])
    b_late_star = min(range(18, 32), key=lambda b: atlas_34[b]["sp_pr_ratio_full"])
    early_triad = sorted({max(4, b_early_star - 3), b_early_star, min(16, b_early_star + 3)})
    late_triad = sorted({max(18, b_late_star - 3), b_late_star, min(31, b_late_star + 3)})
    print(f"IG 4.6 Early-Mid Spatial Cliff: B{b_early_star} ({b_early_star/33*100:.1f}%, sp_PR_ratio={atlas_34[b_early_star]['sp_pr_ratio_full']}) -> triad {early_triad}")
    print(f"IG 4.6 Late Bottleneck:         B{b_late_star} ({b_late_star/33*100:.1f}%, sp_PR_ratio={atlas_34[b_late_star]['sp_pr_ratio_full']}) -> triad {late_triad}")

    def compile_triad(triad: list[int]) -> dict[int, dict]:
        out = {}
        for b in triad:
            bsp_l, tsp_l, bch_l, tch_l = [], [], [], []
            for pi in range(2):
                sl = slice(pi * len(ATLAS_SEEDS), (pi + 1) * len(ATLAS_SEEDS))
                bs = torch.stack([x[0].reshape(-1) for x in caps["native"][b][sl]])
                ts = torch.stack([x[0].reshape(-1) for x in caps["turbo_r4"][b][sl]])
                bc = torch.stack([x[1] for x in caps["native"][b][sl]])
                tc = torch.stack([x[1] for x in caps["turbo_r4"][b][sl]])
                bsp_l.append(bs - bs.mean(dim=0, keepdim=True))
                tsp_l.append(ts - bs.mean(dim=0, keepdim=True))
                bch_l.append(bc - bc.mean(dim=0, keepdim=True))
                tch_l.append(tc - bc.mean(dim=0, keepdim=True))
            st_sp = cf_stats(torch.cat(bsp_l, 0), torch.cat(tsp_l, 0), k_max=6)
            st_ch = cf_stats(torch.cat(bch_l, 0), torch.cat(tch_l, 0), k_max=6)
            D = st_ch["basis"].shape[-1]
            out[b] = {"basis_sp": st_sp["basis"].view(-1, 16, D).contiguous(), "stds_sp": st_sp["stds"],
                      "basis_ch": st_ch["basis"], "stds_ch": st_ch["stds"]}
        return out

    early_pb = compile_triad(early_triad)
    late_pb = compile_triad(late_triad)
    basins_dir = models_root / "loras" / "dials" / "basins"
    basins_mod.save_basin_file(
        str(basins_dir / "ig46_early_spatial_counterfactual.basin.safetensors"), early_pb,
        model_family="Ideogram 4.6", method="counterfactual_early_spatial_34blk",
        collapsed_block=b_early_star, axis_labels=[f"IG4.6 Early-Spatial PC{i+1}" for i in range(6)],
        extra_meta={"blocks": json.dumps(early_triad)},
    )
    basins_mod.save_basin_file(
        str(basins_dir / "ig46_late_style_counterfactual.basin.safetensors"), late_pb,
        model_family="Ideogram 4.6", method="counterfactual_late_style_34blk",
        collapsed_block=b_late_star, axis_labels=[f"IG4.6 Late-Style PC{i+1}" for i in range(6)],
        extra_meta={"blocks": json.dumps(late_triad)},
    )
    print("Saved ig46_early_spatial_counterfactual & ig46_late_style_counterfactual .basin.safetensors!")

    # Plot 34-block PR Atlas
    blks = np.arange(34)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=135)
    fig.patch.set_facecolor("#0f1115")
    for ax in axes:
        ax.set_facecolor("#171a1f")
        ax.tick_params(colors="#c9d1d9")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#f0f6fc")
        for sp in ax.spines.values():
            sp.set_color("#2b2f36")
        ax.grid(True, color="#2b2f36", alpha=0.5, lw=0.7)

    axes[0].plot(blks, [atlas_34[b]["sp_pr_ratio_full"] for b in blks], lw=2.0, color="#f2c94c", label="847 MB Full Spatial PR Ratio")
    axes[0].plot(blks, [atlas_34[b]["sp_pr_ratio_r4"] for b in blks], lw=1.7, ls="--", color="#58a6ff", label="26.5 MB R4 Spatial PR Ratio")
    axes[0].plot(blks, [atlas_34[b]["ch_pr_ratio_full"] for b in blks], lw=1.7, color="#3fa66a", label="847 MB Channel PR Ratio")
    axes[0].axhline(1.0, color="#9aa3ad", ls="--", lw=1.0)
    axes[0].axvline(b_early_star, color="#e06c75", ls=":", lw=1.3, label=f"Early B{b_early_star}")
    axes[0].axvline(b_late_star, color="#c678dd", ls=":", lw=1.3, label=f"Late B{b_late_star}")
    axes[0].set_title("IG 4.6 34-Block PR Ratio (Turbo / Native)")
    axes[0].set_xlabel("Block Index (0..33)")
    axes[0].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    axes[1].plot(blks, [atlas_34[b]["sp_pr_native"] for b in blks], lw=2.0, color="#3fa66a", label="Native 12s Spatial PR")
    axes[1].plot(blks, [atlas_34[b]["sp_pr_turbo"] for b in blks], lw=2.0, color="#e06c75", label="TurboTime 4s Spatial PR")
    axes[1].set_title("Raw Step-1 Spatial PR (Native vs Turbo)")
    axes[1].set_xlabel("Block Index (0..33)")
    axes[1].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    axes[2].plot(blks, [atlas_34[b]["gamma_sp_top3"] for b in blks], lw=2.0, color="#f2c94c", label="Counterfactual γ_sp (top-3)")
    axes[2].axhline(0.0, color="#9aa3ad", ls="--", lw=1.0)
    axes[2].axvline(26, color="#e06c75", ls=":", lw=1.3, label="Exp 18A AdaLN Peak B26")
    axes[2].set_title("Counterfactual Spatial Suppression γ_sp(B0..B33)")
    axes[2].set_xlabel("Block Index (0..33)")
    axes[2].legend(facecolor="#1f232a", edgecolor="#2b2f36", labelcolor="#e8eaed", fontsize=8)

    fig.suptitle("Exp 22A · Ideogram 4.6 (9.3B Zero-Shift NextDiT) Full 34-Block Empirical PR Atlas", color="#f0f6fc", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_root / "exp22a_ig46_34block_pr_atlas.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    del caps, mp_full, sd_full
    mm.soft_empty_cache()

    @torch.inference_mode()
    def sample_ig46(mp, cond, seed: int, sigmas: torch.Tensor) -> Image.Image:
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        out_lat = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sigmas, cond, neg_cond, lat, disable_pbar=True, seed=seed)
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8))

    # =========================================================================
    # PART B: Live 4x4 2D Depth-Factorized Control Grid via Shipped 4th-Family V3 Nodes!
    # =========================================================================
    print("\n================ PART B: LIVE 4x4 2D DEPTH GRID VIA SHIPPED V3 NODES ================")
    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    early_rel = "dials/basins/ig46_early_spatial_counterfactual.basin.safetensors"
    late_rel = "dials/basins/ig46_late_style_counterfactual.basin.safetensors"
    grids_2d = {}
    for pname, cond in conds.items():
        grid = []
        for ri, ec in enumerate(EARLY_CORNERS):
            mp_e = nodes.BasinDialRack.execute(
                model=mp_graft_5s, basin_file=early_rel, strength=2.0, space="both", gate_steps=1,
                permute_corner=ec, permute_scale=1.0
            ).result[0]
            row = []
            for ci, lc in enumerate(LATE_CORNERS):
                mp_2d = nodes.BasinDialRack.execute(
                    model=mp_e, basin_file=late_rel, strength=2.0, space="both", gate_steps=1,
                    permute_corner=lc, permute_scale=1.0
                ).result[0]
                im = sample_ig46(mp_2d, cond, 5001, sig_5)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"2d_{pname}_r{ri}_c{ci}.jpg", quality=92)
                row.append(im)
            grid.append(row)
            print(f"  [IG 4.6 2D {pname}] row {ri} ({ROW_LABELS[ri]}) done")
        grids_2d[pname] = grid
        make_contact_sheet(
            grid, ROW_LABELS, COL_LABELS,
            out_root / f"exp22b_ig46_2d_grid_{pname}.jpg",
            tile_size=320,
            title=f"Exp 22B Ideogram 4.6 Shipped V3 Nodes 5s Native Graft 4x4 2D Depth Grid ({pname}, s5001)",
        )

    # =========================================================================
    # PART C: DeTangle Compiled Zero-Hook Self-Gating Kohya Basin LoRAs (4th Family!)
    # =========================================================================
    print("\n================ PART C: DETANGLE ZERO-HOOK KOHYA BASIN LORAS (IG 4.6) ================")
    # Capture 4x4 pooled `layers.{b}.feed_forward.w2` inputs on Step 1 (Xt) vs Steps 2-5 (Xc)
    # AND effective post-w2 RMSNorm + tanh(gate_mlp) gain so B_k hits exact residual-stream amplitude!
    cap_s1 = {b: [] for b in late_triad}
    cap_late = {b: [] for b in late_triad}
    held_s1 = {b: [] for b in late_triad}
    held_late = {b: [] for b in late_triad}
    eff_gains = {b: [] for b in late_triad}

    dm = mp_graft_5s.model.diffusion_model
    step_ctr = {"idx": 0, "heldout": False}
    last_gate_mlp = {}
    handles = []
    for b in late_triad:
        def mk_adaln(bi):
            def _hk(_m, _inp, out):
                if step_ctr["idx"] == 0:
                    _, _, _, g_mlp = out.chunk(4, dim=-1)
                    last_gate_mlp[bi] = torch.tanh(g_mlp[0, 0].detach().float().cpu())
            return _hk
        def mk_w2(bi):
            def _hk(_m, inp, out):
                h = inp[0]
                if h.shape[1] >= IMG_TOKENS:
                    hi = h[0, -IMG_TOKENS:, :].detach().float()  # [4096, 12288]
                    hi_4x4 = hi.view(64, 64, -1).permute(2, 0, 1).unsqueeze(0)
                    hi_p = F.adaptive_avg_pool2d(hi_4x4, (4, 4)).squeeze(0).permute(1, 2, 0).reshape(16, -1).cpu()
                    is_s1 = (step_ctr["idx"] == 0)
                    if step_ctr["heldout"]:
                        (held_s1 if is_s1 else held_late)[bi].append(hi_p)
                    else:
                        (cap_s1 if is_s1 else cap_late)[bi].append(hi_p)
                    if is_s1 and (not step_ctr["heldout"]) and bi in last_gate_mlp:
                        wo = out[0, -IMG_TOKENS:, :].detach().float()
                        rms_pre = float(wo.pow(2).mean(dim=-1).sqrt().mean().item())
                        wn = dm.layers[bi].ffn_norm2.weight.detach().float().cpu()
                        eff_gains[bi].append(last_gate_mlp[bi] * wn / max(rms_pre, 1e-4))
            return _hk
        handles.append(dm.layers[b].adaln_modulation.register_forward_hook(mk_adaln(b)))
        handles.append(dm.layers[b].feed_forward.w2.register_forward_hook(mk_w2(b)))

    from comfy.patcher_extension import WrappersMP
    mp_cap = mp_graft_5s.clone()
    def _cnt_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        step_ctr["idx"] = 0 if sig >= float(sig_5[1].item()) + 1e-4 else 1
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)
    mp_cap.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "exp22_w2_step_cnt", _cnt_wrap)

    try:
        with torch.inference_mode():
            for pname, cond in conds.items():
                for sd in (7301, 7302, 7303, 7399):
                    step_ctr["heldout"] = (sd == 7399)
                    lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
                    noise = comfy.sample.prepare_noise(lat, sd, None)
                    _ = comfy.sample.sample_custom(mp_cap, noise, 1.0, sampler, sig_5, cond, neg_cond, lat, disable_pbar=True, seed=sd)
    finally:
        for h in handles:
            h.remove()

    # Solve 3 standalone Rank-2 Kohya Basin LoRAs via untouched DeTangle core.solve!
    basin_lora_dir = models_root / "loras" / "ig4" / "basin_loras"
    basin_lora_dir.mkdir(parents=True, exist_ok=True)
    unreg_sds = [{}, {}, {}]
    detangle_sds = [{}, {}, {}]
    detangle_diag = {}
    for b in late_triad:
        Xt_tr = torch.cat(cap_s1[b], dim=0)     # [6*16, 12288]
        Xc_tr = torch.cat(cap_late[b], dim=0)   # [6*4*16, 12288]
        Xt_va = torch.cat(held_s1[b], dim=0)    # [2*16, 12288]
        Xc_va = torch.cat(held_late[b], dim=0)  # [2*4*16, 12288]
        n_s1 = len(cap_s1[b])

        g_mean = torch.stack(eff_gains[b], dim=0).mean(dim=0)  # [4608]
        g_med = float(g_mean.abs().median().item())
        g_safe = torch.where(g_mean >= 0, g_mean.clamp(min=max(0.35 * g_med, 0.05)), g_mean.clamp(max=-max(0.35 * g_med, 0.05)))
        # Keep effective inverse gain bounded so a single near-zero gate channel can't explode w2 norm
        inv_g = (1.0 / g_safe).clamp(-4.0, 4.0)

        bch = late_pb[b]["basis_ch"]  # [K, 4608]
        sch = late_pb[b]["stds_ch"]
        bsp = late_pb[b]["basis_sp"]  # [K, 16, 4608]
        ssp = late_pb[b]["stds_sp"]
        scale_b = 2.0 / math.sqrt(len(late_triad))
        for k_idx in range(3):
            sp_mat = (bsp[k_idx] * ssp[k_idx] * scale_b).float()  # [16, 4608]
            u_sp, s_sp, vh_sp = torch.linalg.svd(sp_mat, full_matrices=False)
            ch_vec = (bch[k_idx] * sch[k_idx] * scale_b).float() * inv_g
            sp_vec = (vh_sp[0] * s_sp[0]).float() * inv_g
            B_mat = torch.stack([ch_vec, sp_vec], dim=1).contiguous()  # [4608, 2]

            y0 = torch.ones(16, dtype=torch.float32)
            y1 = u_sp[:, 0].float()
            Y_tr = torch.stack([y0, y1], dim=0).repeat(1, n_s1)  # [2, 6*16]

            A_unreg = solve_initial_a(Xt_tr, Y_tr, ridge=1e-2)  # [2, 12288]
            A_dt, _info = detangle_core.solve(A_unreg, Xc_tr, Xt_tr, mu=0.5, ridge=1e-2, center="zero", method="auto")

            m_e = detangle_core.response_metrics(A_unreg, B_mat, A_dt, Xt_va)
            m_l = detangle_core.response_metrics(A_unreg, B_mat, A_dt, Xc_va)

            def rms_norm(Am, Xm):
                out_m = (Xm.double() @ Am.double().T) @ B_mat.double().T
                return float(out_m.pow(2).mean().sqrt().item())

            u_e, u_l = rms_norm(A_unreg, Xt_va), rms_norm(A_unreg, Xc_va)
            d_e, d_l = rms_norm(A_dt, Xt_va), rms_norm(A_dt, Xc_va)
            snr_u = u_e / max(u_l, 1e-12)
            snr_d = d_e / max(d_l, 1e-12)

            detangle_diag[f"b{b}_k{k_idx+1}"] = {
                "eff_gain_med": round(g_med, 4),
                "step1_retain": round(float(m_e["retained"]), 4),
                "step1_cos": round(float(m_e["cosine"]), 4),
                "late_retain": round(float(m_l["retained"]), 4),
                "late_quiet_x": round(u_l / max(d_l, 1e-12), 2),
                "snr_unreg": round(snr_u, 2),
                "snr_detangle": round(snr_d, 2),
            }
            print(
                f"  [DeTangle IG4.6 b{b}_k{k_idx+1}] g_med={g_med:.3f} | S1 ret={m_e['retained']:.3f} cos={m_e['cosine']:.3f} | "
                f"late_quiet={u_l/max(d_l,1e-12):.2f}x | SNR {snr_u:.2f} -> {snr_d:.2f}x"
            )

            pfx = f"diffusion_model.layers.{b}.feed_forward.w2"
            for dst_d, A_use in ((unreg_sds[k_idx], A_unreg), (detangle_sds[k_idx], A_dt)):
                dst_d[f"{pfx}.lora_A.weight"] = A_use.float().contiguous()
                dst_d[f"{pfx}.lora_B.weight"] = B_mat.float().contiguous()
                dst_d[f"{pfx}.alpha"] = torch.tensor(2.0, dtype=torch.float32)

    lora_kb = []
    for k_idx in range(3):
        p_out = basin_lora_dir / f"ig46_detangle_basin_{k_idx+1}_r2_fp32.safetensors"
        save_file(detangle_sds[k_idx], str(p_out))
        lora_kb.append(round(p_out.stat().st_size / 1024.0, 1))
    print(f"Exported 3 zero-hook IG 4.6 Kohya Basin LoRAs: {lora_kb} KB each!")

    # Live fixed-seed s5001 2^3=8 corner comparison: Unreg (vanilla) vs DeTangle 0-Hooks (vanilla) vs Residual Ref!
    corner_labels = [f"c{c} ({''.join('+' if ((c >> i) & 1) else '-' for i in range(3))})" for c in range(8)]
    c8_ims = {arm: {} for arm in ("unreg_all5", "detangle_all5_0hooks", "residual_ref")}
    for pname, cond in conds.items():
        for arm in c8_ims:
            ims = []
            for c in range(8):
                signs = [1.0 if ((c >> i) & 1) else -1.0 for i in range(3)]
                if arm == "residual_ref":
                    mp_c = nodes.BasinDialRack.execute(
                        model=mp_graft_5s, basin_file=late_rel, strength=2.0, space="both", gate_steps=1,
                        permute_corner=c, permute_scale=1.0
                    ).result[0]
                else:
                    sds = unreg_sds if arm == "unreg_all5" else detangle_sds
                    mp_c = mp_graft_5s
                    for sd_k, sgn in zip(sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn), 0.0)
                im = sample_ig46(mp_c, cond, 5001, sig_5)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"c8_{arm}_{pname}_c{c}.jpg", quality=92)
                ims.append(im)
            c8_ims[arm][pname] = ims
            print(f"  [IG 4.6 8-Corners {arm:20s}] {pname} done")

        make_contact_sheet(
            [c8_ims["unreg_all5"][pname], c8_ims["detangle_all5_0hooks"][pname], c8_ims["residual_ref"][pname]],
            ["Unreg Kohya LoRAs (all 5s)", f"DeTangle {lora_kb[0]:.0f} KB (0 HOOKS!)", "Residual Basin Ref (Step 1)"],
            corner_labels,
            out_root / f"exp22c_ig46_detangle_8corners_{pname}.jpg",
            tile_size=280,
            title=f"Exp 22C Ideogram 4.6 Zero-Hook DeTangle {lora_kb[0]:.0f} KB Kohya Basin LoRAs ({pname}, s5001)",
        )

    del base_mp, vae, mp_r4, mp_graft_5s, mp_cap
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score Part B (2D Grids) & Part C (Zero-Hook 8-Corners)
    scorer = DinoScorer(device=str(dev))
    part_b_metrics = {p: score_2d_grid(grids_2d[p], scorer) for p in PROMPTS}
    part_c_metrics = {}
    for arm in c8_ims:
        per_p = {}
        for p in PROMPTS:
            ims = c8_ims[arm][p]
            emb, patches = scorer.embed_cls_and_patches(ims)
            lum, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(pairwise_dino_diversity(emb)[0], 2), "patch_div": round(pairwise_patch_layout_div(patches), 2), "lum_div": round(lum, 2), "lap_rms": round(lap, 2)}
        part_c_metrics[arm] = {
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
    print("Part B 2D Grids:", part_b_metrics)
    print("Part C Zero-Hook 8-Corners:", part_c_metrics)

    out_json = {
        "part_a_34blk": atlas_34,
        "b_early_star": b_early_star,
        "b_late_star": b_late_star,
        "early_triad": early_triad,
        "late_triad": late_triad,
        "part_b_2d_grids": part_b_metrics,
        "part_c_detangle_kb": lora_kb,
        "part_c_detangle_diag": detangle_diag,
        "part_c_8corners": part_c_metrics,
    }
    (out_root / "exp22_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp22_metrics.json'}")


if __name__ == "__main__":
    main()
