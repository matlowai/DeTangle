#!/usr/bin/env python3
"""Phase 11 / Exp 54: 8th LIVE DiT Family (`FLUX.2-Klein-9B` — First Hybrid Double+Single-Stream MMDiT,
8 Double Blocks + 24 Single Blocks = 32 Blocks, D=4096):

Part A — Full 32-Block Hybrid Empirical Step-1 PR Atlas (double_blocks[0..7] -> single_blocks[0..23]):
  Captures Step-1 post-block spatial (4x4) and channel activations across 16 seeds on all 32 blocks,
  mapping the exact Double->Single transition PR curve and exporting canonical:
    - `flux2_klein_double_spatial.basin.safetensors` (Early Double-Stream B2/4/6)
    - `flux2_klein_single_spatial.basin.safetensors` (Late Single-Stream B22/25/28 = single_blocks[14/17/20])

Part B — Live Shipped 8-Family `MAIDialBasinRack` Validation (`1024x1024`, CFG 4.0, 20s Flux2Scheduler):
  1. Cross-Seed Auto-Spread (4 seeds x 3 prompts: beach, clockmaker, cafe_sign)
  2. Live 4x4 2D Orthogonal Double-Stream (Rows) x Single-Stream (Cols) Depth Grids on beach & clockmaker!

Part C — 7th Zero-Hook DeTangle Family (`FLUX.2-Klein-9B` Pre-Norm `single_blocks.{14,17,20}.linear2`):
  Compiles 3 standalone FP32 Zero-Hook DeTangle Kohya Basin LoRAs and runs live 8-corner showdown
  via plain vanilla `comfy.sd.load_lora_for_models` (0 hooks!) vs shipped `MAIDialBasinRack`!
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import safetensors.torch as st
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import exp33_h3_temporal_derope as e33
from exp40_zimage_8th_family_factorial import (
    CORNERS_8,
    PROMPTS as CAL_PROMPTS,
    load_detangle_core,
    solve_initial_a,
    spatial_pool_4x4,
)
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


STEPS = 20
CFG = 4.0
W, H = 1024, 1024
DOUBLE_BLKS = [2, 4, 6]
SINGLE_UNIFIED_BLKS = [22, 25, 28]  # single_blocks[14, 17, 20] (since n_double = 8)
N_DOUBLE = 8
N_TOTAL = 32


def compute_pca_pr(X: torch.Tensor, k_out: int = 6):
    Xd = X.double()
    _, S, Vh = torch.linalg.svd(Xd, full_matrices=False)
    e = S.pow(2)
    pr = float((e.sum().pow(2) / e.pow(2).sum().clamp_min(1e-18)).item())
    std_norm = float(Xd.pow(2).sum(dim=1).mean().sqrt().item())
    denom = math.sqrt(max(1, Xd.shape[0] - 2))
    return pr, std_norm, Vh[:k_out].float().contiguous(), (S[:k_out] / denom).float().contiguous()


def calibrate_vec_through_gate(target_vec: torch.Tensor, g_med: torch.Tensor, lam: float = 0.05):
    t = target_vec.double()
    g = g_med.double()
    g_rms = float(g.pow(2).mean().sqrt().item())
    b = (t * g) / (g.pow(2) + (lam * g_rms) ** 2 + 1e-12)
    eff = b * g
    cos = float(F.cosine_similarity(eff.unsqueeze(0), t.unsqueeze(0)).item())
    scale = float(t.norm().item() / max(eff.norm().item(), 1e-12))
    return (b * scale).float(), cos


def plot_flux2_hybrid_atlas(blocks_data: list[dict], out_path: Path):
    bs = [x["block"] for x in blocks_data]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        ax.axvline(7.5, color="#f59e0b", ls="--", lw=1.4, alpha=0.85)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    axes[0].plot(bs, [x["sp_pr"] for x in blocks_data], color="#34d399", lw=2.3, marker="o", ms=3.5, label="4x4 Spatial PR")
    axes[0].plot(bs, [x["ch_pr"] for x in blocks_data], color="#38bdf8", lw=2.1, marker="s", ms=3.5, label="Channel PR")
    axes[0].text(7.9, max(x["sp_pr"] for x in blocks_data) * 0.92, "Double (0..7) -> Single (8..31)", color="#fbbf24", fontsize=8.5, fontweight="bold")
    axes[0].set_title("FLUX.2-Klein-9B (8 Double + 24 Single) · Step-1 PR")
    axes[0].set_xlabel("Unified Block Index (0..7 Double, 8..31 Single)")
    axes[0].set_ylabel("Cross-Seed Participation Ratio (PR)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8.5)

    axes[1].plot(bs, [x["sp_std_norm"] for x in blocks_data], color="#facc15", lw=2.2, label="Spatial Cross-Seed Std Norm")
    axes[1].plot(bs, [x["ch_std_norm"] for x in blocks_data], color="#fb7185", lw=2.0, ls="--", label="Channel Cross-Seed Std Norm")
    axes[1].set_title("Cross-Seed Activation Spread Across Double->Single Streams")
    axes[1].set_xlabel("Unified Block Index (0..7 Double, 8..31 Single)")
    axes[1].set_ylabel("Std Norm")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8.5)

    fig.suptitle("Exp 54A: 8th LIVE DiT Family (FLUX.2-Klein-9B Hybrid Double+Single MMDiT) Empirical Step-1 Atlas", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp54_flux2_klein_8th_family"
    tile_dir = out_root / "tiles"
    lora_dir = models_root / "loras/flux2-klein-9b-basin-loras"
    basins_dir = models_root / "loras/dials/basins"
    for d in (out_root, tile_dir, lora_dir, basins_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_flux as n_flux
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    _, _, dials_nodes = e33.load_mainodes_modules(comfy_root)
    device = torch.device("cuda:0")

    # 1. Encode prompts with Qwen3-8B (FLUX2 Klein text encoder)
    te_path = str(models_root / "text_encoders/flux2-klein-9b/qwen_3_8b_fp8mixed.safetensors")
    print("=== Exp 54: Encoding Prompts with Qwen3-8B (FLUX.2-Klein-9B) ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.FLUX2)
        neg_c = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        conds = {pk: (clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)), neg_c) for pk, ptxt in CAL_PROMPTS}
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load FLUX.2-Klein-9B Transformer + Flux2 VAE
    print("=== Loading FLUX.2-Klein-9B (8 Double + 24 Single) + Flux2 VAE ===")
    unet_path = str(models_root / "diffusion_models/flux-klein/flux-2-klein-base-9b.safetensors")
    vae_path = str(models_root / "vae/flux2-vae.safetensors")
    m_flx = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    sigmas_20 = n_flux.Flux2Scheduler.execute(steps=STEPS, width=W, height=H).result[0]
    hp, wp = H // 16, W // 16
    hw = hp * wp  # 4096 tokens at 1024x1024

    @torch.inference_mode()
    def sample_flux2(mp, pk: str, seed: int, cfg: float = CFG, last_step: int | None = None, callback=None, decode: bool = True):
        pos_c, neg_cond = conds[pk]
        lat = torch.zeros([1, 128, hp, wp], dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        sig_use = sigmas_20[: last_step + 1] if last_step is not None else sigmas_20
        torch.cuda.synchronize()
        t0 = time.time()
        out = comfy.sample.sample_custom(
            mp, noise, cfg,
            comfy.samplers.sampler_object("euler"), sig_use,
            pos_c, neg_cond, lat,
            callback=callback, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        if not decode:
            return None, dt
        dec = vae.decode(out)
        arr = (dec[0, ..., :3].detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB"), dt

    # =========================================================================
    # PART A: Full 32-Block Hybrid Double+Single Empirical Step-1 PR Atlas
    # =========================================================================
    print("\n=== Exp 54A: Full 32-Block Hybrid Empirical Step-1 PR Atlas (16 Seeds) ===")
    dm = m_flx.model.diffusion_model
    n_dbl = len(dm.double_blocks)
    n_sgl = len(dm.single_blocks)
    assert n_dbl == N_DOUBLE and n_dbl + n_sgl == N_TOTAL, f"Unexpected blocks: {n_dbl}+{n_sgl}"

    sp_feats = {b: [] for b in range(N_TOTAL)}
    ch_feats = {b: [] for b in range(N_TOTAL)}
    cap_on = [True]

    hooks = []
    for i, blk in enumerate(dm.double_blocks):
        def _mk_dbl(b_idx):
            def _hk(_mod, _inp, out):
                if not cap_on[0]:
                    return
                img = out[0] if isinstance(out, tuple) else out
                # CFG batch has [cond, uncond]; capture cond row 0 only!
                h_img = img[0, :hw].detach().float()
                sp_feats[b_idx].append(spatial_pool_4x4(h_img).cpu())
                ch_feats[b_idx].append(h_img.mean(dim=0).cpu())
            return _hk
        hooks.append(blk.register_forward_hook(_mk_dbl(i)))

    for j, blk in enumerate(dm.single_blocks):
        def _mk_sgl(b_idx):
            def _hk(_mod, _inp, out):
                if not cap_on[0]:
                    return
                img = out[0] if isinstance(out, tuple) else out
                h_img = img[0, -hw:].detach().float()
                sp_feats[b_idx].append(spatial_pool_4x4(h_img).cpu())
                ch_feats[b_idx].append(h_img.mean(dim=0).cpu())
            return _hk
        hooks.append(blk.register_forward_hook(_mk_sgl(n_dbl + j)))

    t_atlas = time.time()
    for si in range(16):
        pk = "beach" if si < 8 else "clockmaker"
        cap_on[0] = True
        sample_flux2(m_flx, pk, 7101 + si, cfg=1.0, last_step=1, decode=False)
    for h in hooks:
        h.remove()
    dt_atlas = time.time() - t_atlas

    blocks_data = []
    per_blk_pca = {}
    for b in range(N_TOTAL):
        X_sp = torch.stack(sp_feats[b], dim=0)  # [16, 16, D]
        X_ch = torch.stack(ch_feats[b], dim=0)  # [16, D]
        # Within-prompt centering (8 beach + 8 clockmaker)
        X_sp[:8] = X_sp[:8] - X_sp[:8].mean(dim=0, keepdim=True)
        X_sp[8:] = X_sp[8:] - X_sp[8:].mean(dim=0, keepdim=True)
        X_ch[:8] = X_ch[:8] - X_ch[:8].mean(dim=0, keepdim=True)
        X_ch[8:] = X_ch[8:] - X_ch[8:].mean(dim=0, keepdim=True)
        sp_pr, sp_std, sp_basis, sp_stds = compute_pca_pr(X_sp.reshape(16, -1), k_out=6)
        ch_pr, ch_std, ch_basis, ch_stds = compute_pca_pr(X_ch, k_out=6)
        blocks_data.append({
            "block": b,
            "stream": "double" if b < n_dbl else "single",
            "sp_pr": round(sp_pr, 3), "ch_pr": round(ch_pr, 3),
            "sp_std_norm": round(sp_std, 2), "ch_std_norm": round(ch_std, 2),
        })
        per_blk_pca[b] = {
            "basis_sp": sp_basis.reshape(6, 16, -1).contiguous(),
            "std_sp": sp_stds.contiguous(),
            "basis_ch": ch_basis.contiguous(),
            "std_ch": ch_stds.contiguous(),
        }

    plot_flux2_hybrid_atlas(blocks_data, out_root / "exp54a_flux2_klein_32block_hybrid_pr_atlas.png")

    # Export canonical Double-Stream & Single-Stream basins!
    def _save_flux2_basin(fname: str, blks: list[int], tag: str):
        tensors = {}
        for b in blks:
            for k, v in per_blk_pca[b].items():
                tensors[f"b{b}.{k}"] = v.float().contiguous()
        meta = {
            "format": "dials_basin_v1",
            "model_family": "Flux",
            "method": f"flux2_klein_step1_pca_{tag}",
            "blocks": json.dumps(blks),
            "grid": "4",
            "dim": "4096",
            "k_ch": "6",
            "k_sp": "6",
        }
        st.save_file(tensors, str(basins_dir / fname), metadata=meta)

    _save_flux2_basin("flux2_klein_double_spatial.basin.safetensors", DOUBLE_BLKS, "double")
    _save_flux2_basin("flux2_klein_single_spatial.basin.safetensors", SINGLE_UNIFIED_BLKS, "single")
    print(f"Exported FLUX.2-Klein Double ({DOUBLE_BLKS}) & Single ({SINGLE_UNIFIED_BLKS}) basins in {dt_atlas:.1f}s!")

    # =========================================================================
    # PART B: Live Shipped 8-Family `MAIDialBasinRack` Auto-Spread & 2D Grids!
    # =========================================================================
    print("\n=== Exp 54B-1: Live Cross-Seed Auto-Spread (Base vs +2D Double+Single Spatial) ===")
    seeds_4 = [5001, 5002, 5003, 5004]
    b1_imgs = {pk: {"base": [], "spatial2d": []} for pk, _ in CAL_PROMPTS}
    b1_times = {"base": [], "spatial2d": []}
    for pk, _ in CAL_PROMPTS:
        for sd in seeds_4:
            im0, dt0 = sample_flux2(m_flx, pk, sd)
            im0.save(tile_dir / f"b1_base_{pk}_s{sd}.jpg", quality=92)
            b1_imgs[pk]["base"].append(im0)
            b1_times["base"].append(dt0)

            m_s = dials_nodes.BasinDialRack.execute(
                model=m_flx, basin_file="dials/basins/flux2_klein_double_spatial.basin.safetensors",
                strength=1.2, space="spatial", gate_steps=1, auto_spread_radius=1.0, auto_spread_seed=sd,
            ).result[0]
            m_s = dials_nodes.BasinDialRack.execute(
                model=m_s, basin_file="dials/basins/flux2_klein_single_spatial.basin.safetensors",
                strength=1.3, space="spatial", gate_steps=1, auto_spread_radius=1.0, auto_spread_seed=sd + 10000,
            ).result[0]
            im1, dt1 = sample_flux2(m_s, pk, sd)
            im1.save(tile_dir / f"b1_2d_{pk}_s{sd}.jpg", quality=92)
            b1_imgs[pk]["spatial2d"].append(im1)
            b1_times["spatial2d"].append(dt1)
            del m_s
        mm.soft_empty_cache()

    print("\n=== Exp 54B-2: Live 4x4 2D Hybrid Double-Stream (Rows) x Single-Stream (Cols) Depth Grids ===")
    grid_corners = [0, 1, 3, 7]
    grid_imgs = {pk: [] for pk in ("beach", "clockmaker")}
    for pk in ("beach", "clockmaker"):
        for rc in grid_corners:
            row_ims = []
            m_row = dials_nodes.BasinDialRack.execute(
                model=m_flx, basin_file="dials/basins/flux2_klein_double_spatial.basin.safetensors",
                strength=1.2, space="spatial", gate_steps=1, permute_corner=rc, permute_scale=1.0,
            ).result[0]
            for cc in grid_corners:
                m_cell = dials_nodes.BasinDialRack.execute(
                    model=m_row, basin_file="dials/basins/flux2_klein_single_spatial.basin.safetensors",
                    strength=1.3, space="spatial", gate_steps=1, permute_corner=cc, permute_scale=1.0,
                ).result[0]
                im, _ = sample_flux2(m_cell, pk, 5001)
                im.save(tile_dir / f"b2_2d_{pk}_r{rc}_c{cc}.jpg", quality=92)
                row_ims.append(im)
                del m_cell
            del m_row
            grid_imgs[pk].append(row_ims)
        mm.soft_empty_cache()

    # =========================================================================
    # PART C: 7th Zero-Hook DeTangle Family (FLUX.2-Klein Pre-Norm single_blocks.linear2!)
    # =========================================================================
    print("\n=== Exp 54C: Compiling 7th Zero-Hook DeTangle Family (single_blocks.{14,17,20}.linear2) ===")
    detangle_core = load_detangle_core()
    sgl_idxs = [b - N_DOUBLE for b in SINGLE_UNIFIED_BLKS]
    cap_H_s1 = {sb: [] for sb in sgl_idxs}
    cap_H_lt = {sb: [] for sb in sgl_idxs}
    cap_gate = []
    cur_step = [0]

    dhooks = []
    for sb in sgl_idxs:
        blk = dm.single_blocks[sb]
        def _mk_l2(s_idx):
            def _hk(_mod, inp, _out):
                h = inp[0]  # [B, txt+hw, D_in]
                if h.shape[1] < hw:
                    return
                img_h = h[0, -hw:].detach().float()
                pooled = spatial_pool_4x4(img_h).cpu()  # [16, D_in]
                if cur_step[0] == 0:
                    cap_H_s1[s_idx].append(pooled)
                else:
                    cap_H_lt[s_idx].append(pooled)
            return _hk
        dhooks.append(blk.linear2.register_forward_hook(_mk_l2(sb)))

    # Capture Step-1 single_stream_modulation gate vector
    def _gate_hk(_mod, _inp, out):
        if cur_step[0] == 0:
            mod = out[0] if isinstance(out, tuple) else out
            g = mod.gate if hasattr(mod, "gate") else mod
            cap_gate.append(g[0].reshape(-1).detach().float().cpu())
    if hasattr(dm, "single_stream_modulation"):
        dhooks.append(dm.single_stream_modulation.register_forward_hook(_gate_hk))

    for idx in range(6):
        pk = "beach" if idx < 3 else "clockmaker"
        cur_step[0] = 0
        def _cb(step, x0, x, total_steps):
            cur_step[0] = step + 1
        sample_flux2(m_flx, pk, 8401 + idx, cfg=1.0, callback=_cb, decode=False)
    for h in dhooks:
        h.remove()

    g_med = torch.stack(cap_gate, dim=0).median(dim=0).values if cap_gate else torch.ones(4096)
    det_stats = {}
    det_sds = []
    for k_axis in range(3):
        sd_det = {}
        for sb, ub in zip(sgl_idxs, SINGLE_UNIFIED_BLKS):
            H_s1 = torch.cat(cap_H_s1[sb], dim=0)
            H_lt = torch.cat(cap_H_lt[sb], dim=0)
            n_tr1 = (len(cap_H_s1[sb]) * 2 // 3) * 16
            n_trl = (len(cap_H_lt[sb]) * 2 // 3) * 16
            H_s1_tr, H_s1_ho = H_s1[:n_tr1], H_s1[n_tr1:]
            H_lt_tr, H_lt_ho = H_lt[:n_trl], H_lt[n_trl:]
            pat = (per_blk_pca[ub]["std_sp"][k_axis] * per_blk_pca[ub]["basis_sp"][k_axis]).float()
            U_p, S_p, Vh_p = torch.linalg.svd(pat, full_matrices=False)
            B_cols, c_list = [], []
            for ri in range(2):
                b_cal, cg = calibrate_vec_through_gate(Vh_p[ri] * S_p[ri], g_med)
                B_cols.append(b_cal); c_list.append(cg)
            B_mat = torch.stack(B_cols, dim=1)
            n_tr_reps = n_tr1 // 16
            n_ho_reps = (H_s1.shape[0] - n_tr1) // 16
            Y_tr = U_p[:, :2].T.repeat(1, n_tr_reps)
            Y_ho = U_p[:, :2].T.repeat(1, n_ho_reps).double()
            A_unreg = solve_initial_a(H_s1_tr, Y_tr, ridge=1e-2)
            pred_ho = (H_s1_ho.double() @ A_unreg.T).T
            r2_sp = 1.0 - float(((pred_ho - Y_ho) ** 2).sum() / max(float((Y_ho ** 2).sum()), 1e-12))
            A_det_d, _ = detangle_core.solve(A_unreg, H_lt_tr.double(), H_s1_tr.double(), mu=0.5, ridge=1e-2, center="zero", method="auto")
            m_e = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_s1_ho.double())
            m_l = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_lt_ho.double())
            def _rms(Am, Xm):
                out_t = ((Xm.double() @ Am.T) @ B_mat.double().T) * g_med.double().unsqueeze(0)
                return float(out_t.pow(2).mean().sqrt().item())
            u_e, u_l = _rms(A_unreg, H_s1_ho), _rms(A_unreg, H_lt_ho)
            d_e, d_l = _rms(A_det_d, H_s1_ho), _rms(A_det_d, H_lt_ho)
            det_stats[f"s{sb}_k{k_axis+1}"] = {
                "gate_cos": round(float(np.mean(c_list)), 4),
                "spatial_r2_unreg": round(r2_sp, 4),
                "target_cos": round(float(m_e["cosine"]), 4),
                "late_silencing_x": round(u_l / max(d_l, 1e-12), 2),
                "snr_before": round(u_e / max(u_l, 1e-12), 2),
                "snr_after": round(d_e / max(d_l, 1e-12), 2),
            }
            kp = f"diffusion_model.single_blocks.{sb}.linear2"
            sd_det[f"{kp}.lora_A.weight"] = A_det_d.float().contiguous()
            sd_det[f"{kp}.lora_B.weight"] = B_mat.float().contiguous()
            sd_det[f"{kp}.alpha"] = torch.tensor(2.0, dtype=torch.float32)
        p_out = lora_dir / f"flux2_klein_detangle_basin_{k_axis+1}_r2_fp32.safetensors"
        st.save_file(sd_det, str(p_out))
        det_sds.append(sd_det)
    lora_kb = round((lora_dir / "flux2_klein_detangle_basin_1_r2_fp32.safetensors").stat().st_size / 1024.0, 1)
    print(f"Exported 3 FLUX.2-Klein Zero-Hook DeTangle LoRAs ({lora_kb} KB FP32 each)!")
    print(json.dumps(det_stats, indent=2))

    # Live 8-corner showdown: 7th-Family Zero-Hook LoRAs vs Shipped MAIDialBasinRack Single-Stream
    print("\n=== Exp 54C-2: Live 8-Corner Showdown (7th-Family 0-Hook LoRAs vs Shipped BasinRack) ===")
    c_imgs = {pk: {"detangle_0hook": [], "basin_rack_single": []} for pk in ("beach", "clockmaker")}
    for ci, cvec in enumerate(CORNERS_8):
        mp_det = m_flx.clone()
        for ki, sg in enumerate(cvec):
            mp_det, _ = comfy.sd.load_lora_for_models(mp_det, None, det_sds[ki], float(sg * 1.5), 0.0)
        mp_rack = dials_nodes.BasinDialRack.execute(
            model=m_flx, basin_file="dials/basins/flux2_klein_single_spatial.basin.safetensors",
            strength=1.3, space="spatial", gate_steps=1, permute_corner=ci, permute_scale=1.0,
        ).result[0]
        for pk in ("beach", "clockmaker"):
            im0, _ = sample_flux2(mp_det, pk, 5001)
            im0.save(tile_dir / f"c_det0h_{pk}_c{ci}.jpg", quality=92)
            c_imgs[pk]["detangle_0hook"].append(im0)
            im1, _ = sample_flux2(mp_rack, pk, 5001)
            im1.save(tile_dir / f"c_rack_{pk}_c{ci}.jpg", quality=92)
            c_imgs[pk]["basin_rack_single"].append(im1)
        del mp_det, mp_rack
        mm.soft_empty_cache()

    del m_flx, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING WITH DINOv2 + CLIP-ViT-L/14 + CONTACT SHEETS!
    # =========================================================================
    print("\n=== Scoring Exp 54 (FLUX.2-Klein-9B 8th LIVE Family) with DINOv2 + CLIP-ViT-L/14 ===")
    dino = DinoScorer(device)
    clip_dir = models_root / "text_encoders/clip-vit-large-patch14"
    clip_m = CLIPModel.from_pretrained(str(clip_dir)).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained(str(clip_dir))
    prompt_map = dict(CAL_PROMPTS)

    @torch.inference_mode()
    def clip_score_imgs(ims: list[Image.Image], txt: str) -> float:
        inp = clip_p(text=[txt], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
        out = clip_m(**inp)
        return float(out.logits_per_image.mean().item())

    b1_summary = {}
    for arm in ("base", "spatial2d"):
        cs, ds, ps, ls, laps = [], [], [], [], []
        for pk, _ in CAL_PROMPTS:
            ims = b1_imgs[pk][arm]
            ce, pe = dino.embed_cls_and_patches(ims)
            ds.append(pairwise_dino_diversity(ce)[0])
            ps.append(pairwise_patch_layout_div(pe))
            ls.append(structural_and_color_div(ims)[0])
            laps.append(float(np.mean([sharpness_metrics(x)["lap_rms"] for x in ims])))
            cs.append(clip_score_imgs(ims, prompt_map[pk]))
        b1_summary[arm] = {
            "s_per_img": round(float(np.mean(b1_times[arm][1:])), 2),
            "clip_score": round(float(np.mean(cs)), 2),
            "dino_div": round(float(np.mean(ds)), 2),
            "patch_div": round(float(np.mean(ps)), 2),
            "lum_div": round(float(np.mean(ls)), 2),
            "lap_rms": round(float(np.mean(laps)), 2),
        }

    for pk in ("beach", "clockmaker", "cafe_sign"):
        make_contact_sheet(
            [b1_imgs[pk]["base"], b1_imgs[pk]["spatial2d"]],
            [f"FLUX.2-Klein Base ({b1_summary['base']['s_per_img']:.2f}s)", f"+2D Double+Single ({b1_summary['spatial2d']['s_per_img']:.2f}s)"],
            [f"s{s}" for s in seeds_4],
            out_root / f"exp54b_flux2_seeds_{pk}.jpg",
            tile_size=340,
            title=f"Exp 54B-1: 8th LIVE DiT Family (FLUX.2-Klein-9B) Auto-Spread — {pk}",
        )

    b2_summary = {}
    for pk in ("beach", "clockmaker"):
        rows_g = grid_imgs[pk]
        flat = [im for r in rows_g for im in r]
        ce, pe = dino.embed_cls_and_patches(flat)
        row_d, row_p, row_l = [], [], []
        for ci in range(4):
            col = [rows_g[ri][ci] for ri in range(4)]
            ce_c, pe_c = dino.embed_cls_and_patches(col)
            row_d.append(pairwise_dino_diversity(ce_c)[0])
            row_p.append(pairwise_patch_layout_div(pe_c))
            row_l.append(structural_and_color_div(col)[0])
        col_d, col_p, col_l = [], [], []
        for ri in range(4):
            ce_r, pe_r = dino.embed_cls_and_patches(rows_g[ri])
            col_d.append(pairwise_dino_diversity(ce_r)[0])
            col_p.append(pairwise_patch_layout_div(pe_r))
            col_l.append(structural_and_color_div(rows_g[ri])[0])
        b2_summary[pk] = {
            "grid16_dino": round(pairwise_dino_diversity(ce)[0], 2),
            "double_row_dino": round(float(np.mean(row_d)), 2),
            "double_row_patd": round(float(np.mean(row_p)), 2),
            "double_row_lumd": round(float(np.mean(row_l)), 2),
            "single_col_dino": round(float(np.mean(col_d)), 2),
            "single_col_patd": round(float(np.mean(col_p)), 2),
            "single_col_lumd": round(float(np.mean(col_l)), 2),
        }
        make_contact_sheet(
            rows_g,
            [f"Double c{c}" for c in grid_corners],
            [f"Single c{c}" for c in grid_corners],
            out_root / f"exp54b_flux2_2d_grid_{pk}.jpg",
            tile_size=320,
            title=f"Exp 54B-2: FLUX.2-Klein-9B 4x4 Double-Stream (Rows) x Single-Stream (Cols) Grid — {pk}",
        )

    c_summary = {}
    for pk in ("beach", "clockmaker"):
        c_summary[pk] = {}
        rows_c, rlbls_c = [], []
        for ak, lbl in [("detangle_0hook", f"NEW {lora_kb:.0f}KB 0-Hook DeTangle"), ("basin_rack_single", "Shipped BasinRack Single")]:
            ims = c_imgs[pk][ak]
            ce, pe = dino.embed_cls_and_patches(ims)
            d = round(pairwise_dino_diversity(ce)[0], 2)
            p = round(pairwise_patch_layout_div(pe), 2)
            l = round(structural_and_color_div(ims)[0], 2)
            lap = round(float(np.mean([sharpness_metrics(x)["lap_rms"] for x in ims])), 2)
            c_summary[pk][ak] = {"dino_div": d, "patch_div": p, "lum_div": l, "lap_rms": lap}
            rows_c.append(ims)
            rlbls_c.append(f"{lbl}\nDINO {d:.2f} | PatD {p:.1f} | LumD {l:.1f}")
        make_contact_sheet(
            rows_c, rlbls_c, [f"c{i}" for i in range(8)],
            out_root / f"exp54c_flux2_0hook_8corners_{pk}.jpg",
            tile_size=260,
            title=f"Exp 54C: 7th Zero-Hook DeTangle Family (FLUX.2-Klein {lora_kb:.0f}KB) vs Shipped BasinRack — {pk}",
        )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "atlas_time_s": round(dt_atlas, 1),
        "part_a_32block_atlas": blocks_data,
        "part_b1_autospread": b1_summary,
        "part_b2_2d_double_x_single": b2_summary,
        "part_c_detangle_kb": lora_kb,
        "part_c_detangle_stats": det_stats,
        "part_c_8corners": c_summary,
    }
    (out_root / "exp54_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXP 54 COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "part_a_32block_atlas"}, indent=2))


if __name__ == "__main__":
    main()
