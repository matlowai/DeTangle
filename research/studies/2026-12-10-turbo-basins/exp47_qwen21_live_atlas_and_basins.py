#!/usr/bin/env python3
"""Q46 / Exp 47: 7th LIVE DiT Family (`Qwen-Image 2.1`, 32-Block Zero-Shift Single-Stream MMDiT `int8_convrot`) —
Full 32-Block Empirical Step-1 Activation PR Atlas (B00..B31) + Live 4x4 2D Depth-Factorized Spatial Basins!

Expands our LIVE validated DiT family coverage to 7 independent live backbones (MOSS-Image 5B, MiniMax-H3 22B,
Krea 2 13B, Ideogram 4.6 9.3B, Z-Image 6.15B, LTX-2.5 22B AV, and NOW Qwen-Image 2.1 32-Block Zero-Shift Single-Stream!):
  Part A (Full 32-Block Empirical Step-1 PR Atlas, B00..B31):
    Captures image-token hidden_states[:, -H*W:, :] across ALL 32 transformer blocks on Step 1 across 16 seeds
    (2 prompts x 8 seeds @ 1024x1024), plotting Spatial 4x4 PR, Channel PR & Cross-Seed Std Norm vs depth!
    Exports canonical `qwen21_early_spatial.basin.safetensors` & `qwen21_late_spatial.basin.safetensors`!
  Part B (Live 1024x1024 Cross-Seed Auto-Spread + 4x4 2D Depth Grids + Locked-Seed 8-Corners!):
    1. Auto-Spread (4 seeds x 3 prompts: beach, clockmaker, cafe_sign): Base 20s vs + 2D Spatial Basins!
    2. Live 4x4 2D Orthogonal Depth Grids (Early Rows x Late Cols, s5001) on `beach` & `clockmaker` (32 renders)!
    Scores CLIP-ViT-L/14 + DINOv2 + PatchLayout + LumStruct + lapRMS!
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

from exp40_zimage_8th_family_factorial import CORNERS_8, PROMPTS, SEEDS_4, spatial_pool_4x4
from exp43_ltx25_22b_live_basins import pr_cov
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


def plot_qwen21_32block_atlas(blocks_data: list[dict], out_path: Path):
    bs = [x["block"] for x in blocks_data]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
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

    axes[0].plot(bs, [x["sp_pr"] for x in blocks_data], color="#34d399", lw=2.3, marker="o", ms=3.5, label="4x4 Spatial PR")
    axes[0].plot(bs, [x["ch_pr"] for x in blocks_data], color="#38bdf8", lw=2.1, marker="s", ms=3.5, label="Channel PR")
    axes[0].set_title("Qwen-Image 2.1 (32-Blk Zero-Shift Single-Stream) · Step-1 PR")
    axes[0].set_xlabel("Block Index (0..31)"); axes[0].set_ylabel("Cross-Seed Participation Ratio (PR)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8.5)

    axes[1].plot(bs, [x["sp_std_norm"] for x in blocks_data], color="#facc15", lw=2.2, label="Spatial Cross-Seed Std Norm")
    axes[1].plot(bs, [x["ch_std_norm"] for x in blocks_data], color="#fb7185", lw=2.0, ls="--", label="Channel Cross-Seed Std Norm")
    axes[1].set_title("Cross-Seed Activation Spread Across All 32 Blocks")
    axes[1].set_xlabel("Block Index (0..31)"); axes[1].set_ylabel("Std Norm")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8.5)

    fig.suptitle("Exp 47A: 7th LIVE DiT Family (Qwen-Image 2.1 32-Block Zero-Shift) Empirical Step-1 Atlas", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp47_qwen21_live_basins"
    tile_dir = out_root / "tiles"
    for d in (out_root, tile_dir):
        d.mkdir(parents=True, exist_ok=True)
    basins_dir = models_root / "loras" / "dials" / "basins"
    basins_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_qwen as n_qwen
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")
    t_all = time.time()

    # 1. Encode prompts with Qwen3VL-8B (`qwen_image`) once and unload
    te_path = str(models_root / "text_encoders" / "qwen-image-2.1" / "qwen3vl_8b_int8_convrot.safetensors")
    print("=== Exp 47: Encoding Prompts with Qwen3VL-8B (Qwen-Image 2.1) ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        conds = {}
        for pk, ptxt in PROMPTS:
            pos_c, neg_c, lat_d = n_qwen.TextEncodeQwenImage21.execute(
                clip=clip, prompt=ptxt, negative_prompt="", vae=None, resolution=1024, images={}
            ).result
            conds[pk] = (pos_c, neg_c, lat_d["samples"].shape)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load Qwen-Image 2.1 (`int8_convrot`) + BF16 VAE
    print("=== Loading Qwen-Image 2.1 (32-Block int8_convrot) + BF16 VAE ===")
    unet_path = str(models_root / "diffusion_models" / "qwen-image-2.1" / "qwen_image_2.1_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "qwen-image-2.1" / "qwen_image_2.1_vae_bf16.safetensors")
    m_q21 = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    STEPS = 20

    def sample_q21(mp, pk: str, seed: int, steps: int = STEPS, last_step: int | None = None, decode: bool = True):
        pos_c, neg_c, lshape = conds[pk]
        lat = torch.zeros(lshape, dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = comfy.sample.sample(
                mp, noise, steps, 1.0, "euler", "simple", pos_c, neg_c, lat,
                denoise=1.0, start_step=0, last_step=last_step,
                force_full_denoise=(last_step is None), disable_pbar=True, seed=seed,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            if not decode:
                return None, dt
            dec = vae.decode(out)
        arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        return Image.fromarray(arr), dt

    # =========================================================================
    # PART A: Full 32-Block Empirical Step-1 PR Atlas (B00..B31, 16 Seeds)
    # =========================================================================
    print("\n=== Exp 47A: Capturing All 32 Blocks on Step 1 Across 16 Seeds ===")
    t_a = time.time()
    n_cal = 16
    cal_prompts = ["beach", "clockmaker"]
    ch_buf = {b: [] for b in range(32)}
    sp_buf = {b: [] for b in range(32)}

    mp_cap = m_q21.clone()
    def _cap_patch(kwargs):
        b = int(kwargs["block_index"])
        img_all = kwargs["img"]
        x_in = kwargs["x"]
        n_img = int(x_in.shape[-2] * x_in.shape[-1])
        t0 = img_all[0, -n_img:, :].detach().float()
        ch_buf[b].append(t0.mean(dim=0).cpu())
        sp_buf[b].append(spatial_pool_4x4(t0).cpu())
        return {"img": img_all}
    mp_cap.set_model_patch(_cap_patch, "single_block")

    for idx in range(n_cal):
        pk = cal_prompts[idx % 2]
        sample_q21(mp_cap, pk, 7401 + idx, steps=STEPS, last_step=1, decode=False)
    del mp_cap
    mm.soft_empty_cache()

    D_q = int(ch_buf[0][0].shape[0])
    atlas_blocks = []
    basis_by_block = {}
    EARLY_BLKS = [4, 7, 10]
    LATE_BLKS = [22, 25, 28]
    for b in range(32):
        X_ch = torch.stack(ch_buf[b], dim=0).double()
        X_sp = torch.stack(sp_buf[b], dim=0).double().reshape(n_cal, -1)
        for g in (0, 1):
            X_ch[g::2] -= X_ch[g::2].mean(dim=0, keepdim=True)
            X_sp[g::2] -= X_sp[g::2].mean(dim=0, keepdim=True)
        atlas_blocks.append({
            "block": b,
            "ch_pr": round(pr_cov(X_ch), 3),
            "sp_pr": round(pr_cov(X_sp), 3),
            "ch_std_norm": round(float(X_ch.pow(2).sum(dim=1).mean().sqrt().item()), 3),
            "sp_std_norm": round(float(X_sp.pow(2).sum(dim=1).mean().sqrt().item()), 3),
        })
        if b in EARLY_BLKS or b in LATE_BLKS:
            _, S_ch, Vh_ch = torch.linalg.svd(X_ch, full_matrices=False)
            _, S_sp, Vh_sp = torch.linalg.svd(X_sp, full_matrices=False)
            basis_by_block[b] = {
                "basis_ch": Vh_ch[:6].float().contiguous(),
                "std_ch": (S_ch[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
                "basis_sp": Vh_sp[:6].float().reshape(6, 16, D_q).contiguous(),
                "std_sp": (S_sp[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
            }

    print(f"Exp 47A captured 32 blocks in {time.time()-t_a:.1f}s | D={D_q} | min sp_pr block={int(np.argmin([x['sp_pr'] for x in atlas_blocks]))}")
    plot_qwen21_32block_atlas(atlas_blocks, out_root / "exp47a_qwen21_32block_pr_atlas.png")

    st.save_file(
        {f"b{b}.{k}": v for b in EARLY_BLKS for k, v in basis_by_block[b].items()},
        str(basins_dir / "qwen21_early_spatial.basin.safetensors"),
        metadata={"format": "dials_basin_v1", "model_family": "Qwen-Image-2.1", "blocks": json.dumps(EARLY_BLKS), "grid": "4", "dim": str(D_q), "k_ch": "6", "k_sp": "6"},
    )
    st.save_file(
        {f"b{b}.{k}": v for b in LATE_BLKS for k, v in basis_by_block[b].items()},
        str(basins_dir / "qwen21_late_spatial.basin.safetensors"),
        metadata={"format": "dials_basin_v1", "model_family": "Qwen-Image-2.1", "blocks": json.dumps(LATE_BLKS), "grid": "4", "dim": str(D_q), "k_ch": "6", "k_sp": "6"},
    )

    def make_q21_steerer(ec, lc, s_early=1.4, s_late=1.8):
        deltas = {}
        if ec is not None:
            sc = s_early / math.sqrt(len(EARLY_BLKS))
            for b in EARLY_BLKS:
                deltas[b] = sum(ec[k] * basis_by_block[b]["std_sp"][k] * basis_by_block[b]["basis_sp"][k] for k in range(3)) * sc
        if lc is not None:
            sc = s_late / math.sqrt(len(LATE_BLKS))
            for b in LATE_BLKS:
                deltas[b] = sum(lc[k] * basis_by_block[b]["std_sp"][k] * basis_by_block[b]["basis_sp"][k] for k in range(3)) * sc

        def _patch(kwargs):
            opts = kwargs.get("transformer_options", {})
            sig = opts.get("sigmas")
            if sig is not None and float(sig[0].item()) < 0.92:
                return {"img": kwargs["img"]}
            b = int(kwargs["block_index"])
            if b not in deltas:
                return {"img": kwargs["img"]}
            img_all = kwargs["img"]
            x_in = kwargs["x"]
            gh, gw = int(x_in.shape[-2]), int(x_in.shape[-1])
            n_img = gh * gw
            D = img_all.shape[-1]
            d4 = deltas[b].to(device=img_all.device, dtype=img_all.dtype).view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
            dup = F.interpolate(d4, size=(gh, gw), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0).reshape(1, n_img, D)
            out = img_all.clone()
            out[:, -n_img:, :] = out[:, -n_img:, :] + dup
            return {"img": out}
        return _patch

    # =========================================================================
    # PART B-1: Cross-Seed Auto-Spread (4 Seeds x 3 Prompts: beach, clockmaker, cafe_sign)
    # =========================================================================
    print("\n=== Exp 47B-1: Qwen-Image 2.1 Cross-Seed Auto-Spread (4 Seeds x 3 Prompts @ 1024px) ===")
    seed_arms = [("qwen21_base", "Qwen-Image 2.1 Base (20s)"), ("qwen21_2d_spatial", "★ + 2D Spatial Auto-Spread")]
    seed_imgs = {ak: {pk: [] for pk, _ in PROMPTS} for ak, _ in seed_arms}
    seed_times = {ak: [] for ak, _ in seed_arms}
    for pk, _ in PROMPTS:
        for sd in SEEDS_4:
            im_b, dt_b = sample_q21(m_q21, pk, sd)
            im_b.save(tile_dir / f"seed_qwen21_base_{pk}_s{sd}.jpg", quality=92)
            seed_imgs["qwen21_base"][pk].append(im_b); seed_times["qwen21_base"].append(dt_b)

            gen = torch.Generator().manual_seed(sd * 10007 + 31)
            ce = torch.randn(3, generator=gen); ce = ce / ce.norm().clamp(min=1e-6) * math.sqrt(3.0)
            cl = torch.randn(3, generator=gen); cl = cl / cl.norm().clamp(min=1e-6) * math.sqrt(3.0)
            mp_s = m_q21.clone()
            mp_s.set_model_patch(make_q21_steerer((float(ce[0]), float(ce[1]), float(ce[2])), (float(cl[0]), float(cl[1]), float(cl[2]))), "single_block")
            im_s, dt_s = sample_q21(mp_s, pk, sd)
            im_s.save(tile_dir / f"seed_qwen21_2d_spatial_{pk}_s{sd}.jpg", quality=92)
            seed_imgs["qwen21_2d_spatial"][pk].append(im_s); seed_times["qwen21_2d_spatial"].append(dt_s)
            del mp_s

    # =========================================================================
    # PART B-2: Live 4x4 2D Orthogonal Depth Grids (Early B4/7/10 x Late B22/25/28)
    # =========================================================================
    print("\n=== Exp 47B-2: Qwen-Image 2.1 4x4 2D Orthogonal Depth Grids (beach & clockmaker, s5001) ===")
    row_cs = [CORNERS_8[0], CORNERS_8[2], CORNERS_8[6], CORNERS_8[7]]
    col_cs = [CORNERS_8[0], CORNERS_8[1], CORNERS_8[3], CORNERS_8[7]]
    grid_imgs = {}
    for pk in ("beach", "clockmaker"):
        rows_im = []
        for ri, rc in enumerate(row_cs):
            row_im = []
            for ci, cc in enumerate(col_cs):
                mp_g = m_q21.clone()
                mp_g.set_model_patch(make_q21_steerer(rc, cc, s_early=1.5, s_late=1.8), "single_block")
                im, _ = sample_q21(mp_g, pk, 5001)
                im.save(tile_dir / f"2d_{pk}_r{ri}_c{ci}.jpg", quality=92)
                row_im.append(im)
                del mp_g
            rows_im.append(row_im)
        grid_imgs[pk] = rows_im

    del m_q21, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING WITH CLIP-ViT-L/14 + DINOv2
    # =========================================================================
    print("\n=== Scoring Exp 47 with CLIP-ViT-L/14 + DINOv2 ===")
    dino = DinoScorer(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    seed_summary = {}
    for ak, albl in seed_arms:
        clips, dinos, pats, lums, laps = [], [], [], [], []
        for pk, ptxt in PROMPTS:
            ims = seed_imgs[ak][pk]
            inp = clip_proc(text=[ptxt], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.inference_mode():
                clips.append(float(clip_model(**inp).logits_per_image.mean().item()))
            ce, pe = dino.embed_cls_and_patches(ims)
            dinos.append(pairwise_dino_diversity(ce)[0])
            pats.append(pairwise_patch_layout_div(pe))
            lums.append(structural_and_color_div(ims)[0])
            laps.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
        seed_summary[ak] = {
            "s_per_img": round(float(np.mean(seed_times[ak])), 2),
            "clip_score": round(float(np.mean(clips)), 2),
            "dino_div": round(float(np.mean(dinos)), 2),
            "patch_div": round(float(np.mean(pats)), 2),
            "lum_div": round(float(np.mean(lums)), 2),
            "lap_rms": round(float(np.mean(laps)), 2),
        }
    for pk, _ in PROMPTS:
        make_contact_sheet(
            [seed_imgs[ak][pk] for ak, _ in seed_arms],
            [f"{albl}\nCLIP {seed_summary[ak]['clip_score']:.2f} | DINO {seed_summary[ak]['dino_div']:.2f}" for ak, albl in seed_arms],
            [f"s{sd}" for sd in SEEDS_4],
            out_root / f"exp47b_qwen21_seeds_{pk}.jpg",
            tile_size=340,
            title=f"Exp 47B: Qwen-Image 2.1 (7th LIVE Family) Auto-Spread — {pk} (1024px)",
        )

    grid_summary = {}
    for pk in ("beach", "clockmaker"):
        rows_im = grid_imgs[pk]
        all16 = [im for r in rows_im for im in r]
        ce, pe = dino.embed_cls_and_patches(all16)
        r_pats, c_pats, r_lums, c_lums = [], [], [], []
        for ci in range(4):
            col_ims = [rows_im[ri][ci] for ri in range(4)]
            _, p_col = dino.embed_cls_and_patches(col_ims)
            r_pats.append(pairwise_patch_layout_div(p_col))
            r_lums.append(structural_and_color_div(col_ims)[0])
        for ri in range(4):
            _, p_row = dino.embed_cls_and_patches(rows_im[ri])
            c_pats.append(pairwise_patch_layout_div(p_row))
            c_lums.append(structural_and_color_div(rows_im[ri])[0])
        grid_summary[pk] = {
            "grid16_dino": round(pairwise_dino_diversity(ce)[0], 2),
            "grid16_pat": round(pairwise_patch_layout_div(pe), 2),
            "grid16_lum": round(structural_and_color_div(all16)[0], 2),
            "early_row_pat": round(float(np.mean(r_pats)), 2),
            "late_col_pat": round(float(np.mean(c_pats)), 2),
            "early_row_lum": round(float(np.mean(r_lums)), 2),
            "late_col_lum": round(float(np.mean(c_lums)), 2),
            "lap_rms": round(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in all16])), 2),
        }
        make_contact_sheet(
            rows_im,
            ["Early B4/7/10 c0", "Early B4/7/10 c2", "Early B4/7/10 c6", "Early B4/7/10 c7"],
            ["Late B22/25/28 c0", "Late B22/25/28 c1", "Late B22/25/28 c3", "Late B22/25/28 c7"],
            out_root / f"exp47b_qwen21_2d_grid_{pk}.jpg",
            tile_size=320,
            title=f"Exp 47B: Qwen-Image 2.1 (32-Blk Zero-Shift) 4x4 2D Depth Grid — {pk} (s5001)",
        )

    (out_root / "exp47_atlas_32blocks.json").write_text(json.dumps(atlas_blocks, indent=2))
    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "dim": D_q,
        "min_sp_pr_block": int(np.argmin([x["sp_pr"] for x in atlas_blocks])),
        "part_b_seeds": seed_summary,
        "part_b_2d_grid": grid_summary,
    }
    (out_root / "exp47_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 47 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
