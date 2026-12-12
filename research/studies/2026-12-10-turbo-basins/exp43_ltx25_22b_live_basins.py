#!/usr/bin/env python3
"""Q42 / Exp 43: Live 7th-Family LTX-2.5 22B (48-Block Audio-Visual DiT) — 48-Block Empirical PR Atlas + Live Multi-Basin Video Steering!

Directly tests Exp 37A's weight-space MI discovery (6.69x late-block rank collapse across B28->B47
alongside Audio stream surge across B35-46) LIVE on `ltx-2.5-22b-distilled-transformer-comfy-int8-convrot`:
  Part A (48-Block Empirical Video + Audio Step-1 PR Atlas, B00..B47):
    Captures ALL 48 blocks (`vx` [T*H*W, D_v] & `ax` [T_a, D_a]) on Step 1 across 16 diverse seeds
    (2 prompts x 8 seeds) at 768x512 x 49f (24fps, 8-step distilled schedule).
    Plots `exp43a_ltx25_48block_empirical_pr_atlas.png` comparing Video Spatial/Channel PR & Audio PR vs depth!
  Part B (Live 22B Audio-Visual Spatial Basin Compilation & Steering):
    Compiles canonical `ltx25_b32_36_40_spatial.basin.safetensors` (`dials_basin_v1`, `model_family="LTX-2.5"`)
    directly into `$DETANGLE_MODELS_ROOT/loras/dials/basins/`.
    Renders:
      1. Cross-Seed Auto-Spread (4 seeds x 2 prompts): Base Distilled vs + Spatial Basin Auto-Spread (s=1.8, gate_steps=2)!
      2. Locked-Seed 2^3=8 Basin Corners (s6001 x 2 prompts): 8 distinct camera/scene basins on a single seed,
         saving H.264+AAC MP4s (c0 vs c7 + base) and temporal filmstrips (f0 -> f24 -> f48) + DINOv2 / PatD / Motion / tCos!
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

import exp33_h3_temporal_derope as e33
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


LTX_DISTILLED_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]

PROMPTS = [
    (
        "clockmaker_vid",
        "An elderly female clockmaker with silver hair and wire-rimmed spectacles sits at a cluttered wooden workbench "
        "littered with tiny gold gears and warm brass banker's lamps, gently lifting a shining brass gear with precision "
        "tweezers toward her magnifying loupe while a tabby cat sleeps beside a porcelain teacup, 35mm film cinema, "
        "ambient ticking clocks and soft brass clinks.",
    ),
    (
        "knight_vid",
        "A weathered medieval knight in scratched steel plate armor and a dark wool cloak strides forward through a "
        "misty sunlit pine forest, sweeping a longsword smoothly upward in a glittering arc as golden sunbeams cut "
        "through swirling forest mist, 35mm cinema, crunching pine needles and ringing steel.",
    ),
]
CORNERS_8 = [
    (-1.0, -1.0, -1.0), (-1.0, -1.0, +1.0), (-1.0, +1.0, -1.0), (-1.0, +1.0, +1.0),
    (+1.0, -1.0, -1.0), (+1.0, -1.0, +1.0), (+1.0, +1.0, -1.0), (+1.0, +1.0, +1.0),
]


def pr_cov(X: torch.Tensor) -> float:
    N = X.shape[0]
    if N <= 1:
        return 1.0
    G = (X @ X.T) / max(1, N - 1)
    eig = torch.linalg.eigvalsh(G).clamp(min=0.0)
    s1 = float(eig.sum().item())
    s2 = float((eig * eig).sum().item())
    return float((s1 * s1) / max(s2, 1e-18))


def pool_ltx_video_4x4(vx: torch.Tensor, lat_t: int, lat_h: int, lat_w: int) -> torch.Tensor:
    """vx: [T*H*W, D] -> temporal mean -> 4x4 spatial adaptive pool -> [16, D]."""
    D = vx.shape[-1]
    grid = vx[: lat_t * lat_h * lat_w].view(lat_t, lat_h, lat_w, D).mean(dim=0)  # [H, W, D]
    p4 = F.adaptive_avg_pool2d(grid.permute(2, 0, 1).unsqueeze(0), (4, 4)).squeeze(0).permute(1, 2, 0).reshape(16, D)
    return p4


def plot_48block_atlas(blocks_data: list[dict], out_path: Path):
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
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    axes[0].plot(bs, [x["vid_sp_pr"] for x in blocks_data], color="#34d399", lw=2.3, marker="o", ms=3.5, label="Video 4x4 Spatial PR")
    axes[0].plot(bs, [x["vid_ch_pr"] for x in blocks_data], color="#38bdf8", lw=2.1, marker="s", ms=3.5, label="Video Channel PR")
    axes[0].plot(bs, [x["aud_ch_pr"] for x in blocks_data], color="#f43f5e", lw=2.0, linestyle="--", label="Audio Channel PR")
    axes[0].axvline(28, color="#facc15", ls=":", lw=1.4, label="Exp 37A Weight Collapse Onset (B28)")
    axes[0].set_title("LTX-2.5 22B (48 Blocks) · Empirical Step-1 Effective Rank (PR)")
    axes[0].set_xlabel("Block Index (0..47)")
    axes[0].set_ylabel("Cross-Seed Participation Ratio (PR)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    axes[1].plot(bs, [x["vid_sp_std_norm"] for x in blocks_data], color="#facc15", lw=2.2, label="Video Spatial Cross-Seed Std Norm")
    ax2 = axes[1].twinx()
    ax2.plot(bs, [x["aud_std_norm"] for x in blocks_data], color="#f43f5e", lw=2.0, linestyle="--", label="Audio Cross-Seed Std Norm")
    ax2.set_ylabel("Audio Activation Std Norm", color="#f43f5e")
    ax2.tick_params(axis="y", colors="#f43f5e", labelsize=8.5)
    axes[1].axvline(28, color="#facc15", ls=":", lw=1.4)
    axes[1].set_title("Video vs Audio Cross-Seed Activation Spread Across 48 Blocks")
    axes[1].set_xlabel("Block Index (0..47)")
    axes[1].set_ylabel("Video Spatial Std Norm")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8, loc="upper left")

    fig.suptitle("Exp 43A: Live 7th-Family LTX-2.5 22B (48-Block AV DiT) Empirical Step-1 Activation Atlas", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp43_ltx25_22b_live_basins"
    vid_dir = out_root / "videos"
    out_root.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)
    basins_dir = models_root / "loras" / "dials" / "basins"
    basins_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    import comfy_extras.nodes_lt as n_lt
    import comfy_extras.nodes_lt_audio as n_lta
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")
    t_all = time.time()

    # 1. Encode prompts with Gemma4-12B (LTX-2.5) and unload
    te_path = str(models_root / "text_encoders" / "ltx25" / "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
    print("=== Exp 43: Encoding Prompts with Gemma4-12B (LTX-2.5) ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LTXV)
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize("blurry, low quality, distorted, static"))
        conds = {}
        for pk, ptxt in PROMPTS:
            pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(ptxt))
            pos_c, neg_c = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=24.0).result
            conds[pk] = (pos_c, neg_c)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load LTX-2.5 22B Distilled Transformer + Video VAE + Audio VAE
    print("=== Loading LTX-2.5 22B Distilled Transformer + Video/Audio VAEs ===")
    unet_path = str(models_root / "diffusion_models" / "ltx25" / "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors")
    vvae_path = str(models_root / "vae" / "ltx25" / "ltx-2.5-video-vae-bf16.safetensors")
    avae_path = str(models_root / "vae" / "ltx25" / "ltx-2.5-audio-vae-bf16.safetensors")
    m_ltx = comfy.sd.load_diffusion_model(unet_path)
    sd_v, meta_v = comfy.utils.load_torch_file(vvae_path, return_metadata=True)
    vvae = comfy.sd.VAE(sd=sd_v, metadata=meta_v)
    sd_a, meta_a = comfy.utils.load_torch_file(avae_path, return_metadata=True)
    avae = comfy.sd.VAE(sd=sd_a, metadata=meta_a)

    W, H, LEN = 768, 512, 49
    LAT_T, LAT_H, LAT_W = ((LEN - 1) // 8) + 1, H // 32, W // 32  # 7, 16, 24
    sigmas_8 = torch.tensor(LTX_DISTILLED_SIGMAS, dtype=torch.float32)
    sigmas_1 = torch.tensor(LTX_DISTILLED_SIGMAS[:2], dtype=torch.float32)  # Step 1 only!

    def make_empty_av():
        v_lat = n_lt.EmptyLTXVLatentVideo.execute(width=W, height=H, length=LEN, batch_size=1).result[0]
        a_lat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
        return n_lt.LTXVConcatAVLatent.execute(video_latent=v_lat, audio_latent=a_lat).result[0]

    @torch.inference_mode()
    def sample_ltx(mp, pk: str, seed: int, sigmas_t: torch.Tensor, decode: bool = True):
        pos_c, neg_c = conds[pk]
        av_lat = make_empty_av()
        noise = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_lt.LTXVDualCFGGuider.execute(model=mp, positive=pos_c, negative=neg_c, video_cfg=1.0, audio_cfg=1.0).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
        torch.cuda.synchronize()
        t0 = time.time()
        out_av, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise, guider=guider, sampler=sampler, sigmas=sigmas_t, latent_image=av_lat
        ).result
        torch.cuda.synchronize()
        dt = time.time() - t0
        if not decode:
            return None, None, dt
        v_out, a_out = n_lt.LTXVSeparateAVLatent.execute(av_latent=out_av).result
        imgs_t = core_nodes.VAEDecode().decode(vae=vvae, samples=v_out)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=a_out, vae=avae).result[0]
        u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return u8, aud, dt

    # =========================================================================
    # PART A: 48-Block Step-1 Empirical Video + Audio PR Atlas (16 Seeds)
    # =========================================================================
    print("\n=== Exp 43A: Capturing All 48 Blocks (Video + Audio) on Step 1 Across 16 Seeds ===")
    t_a = time.time()
    n_cal = 16
    v_ch_buf = {b: [] for b in range(48)}
    v_sp_buf = {b: [] for b in range(48)}
    a_ch_buf = {b: [] for b in range(48)}

    mp_cap = m_ltx.clone()
    for b in range(48):
        def _make_cap(bi):
            def _wrap(block_args, extra_args):
                out = extra_args["original_block"](block_args)
                vx, ax = out["img"]
                v0 = vx[0].detach().float()
                a0 = ax[0].detach().float()
                v_ch_buf[bi].append(v0.mean(dim=0).cpu())
                v_sp_buf[bi].append(pool_ltx_video_4x4(v0, LAT_T, LAT_H, LAT_W).cpu())
                a_ch_buf[bi].append(a0.mean(dim=0).cpu())
                return out
            return _wrap
        mp_cap.set_model_patch_replace(_make_cap(b), "dit", "double_block", b)

    for idx in range(n_cal):
        pk = PROMPTS[idx % len(PROMPTS)][0]
        _, _, _ = sample_ltx(mp_cap, pk, 7201 + idx, sigmas_1, decode=False)
    del mp_cap
    mm.soft_empty_cache()

    atlas_blocks = []
    basis_by_block = {}
    D_v = int(v_ch_buf[0][0].shape[0])
    for b in range(48):
        Xv_ch = torch.stack(v_ch_buf[b], dim=0).double()                    # [16, D_v]
        Xv_sp = torch.stack(v_sp_buf[b], dim=0).double().reshape(n_cal, -1) # [16, 16*D_v]
        Xa_ch = torch.stack(a_ch_buf[b], dim=0).double()                    # [16, D_a]
        for g in (0, 1):
            Xv_ch[g::2] -= Xv_ch[g::2].mean(dim=0, keepdim=True)
            Xv_sp[g::2] -= Xv_sp[g::2].mean(dim=0, keepdim=True)
            Xa_ch[g::2] -= Xa_ch[g::2].mean(dim=0, keepdim=True)

        pr_vch = pr_cov(Xv_ch)
        pr_vsp = pr_cov(Xv_sp)
        pr_ach = pr_cov(Xa_ch)
        std_vsp = float(Xv_sp.pow(2).sum(dim=1).mean().sqrt().item())
        std_ach = float(Xa_ch.pow(2).sum(dim=1).mean().sqrt().item())

        atlas_blocks.append({
            "block": b,
            "vid_ch_pr": round(pr_vch, 3), "vid_sp_pr": round(pr_vsp, 3), "aud_ch_pr": round(pr_ach, 3),
            "vid_sp_std_norm": round(std_vsp, 3), "aud_std_norm": round(std_ach, 3),
        })

        if b in (32, 36, 40):
            _, S_ch, Vh_ch = torch.linalg.svd(Xv_ch, full_matrices=False)
            _, S_sp, Vh_sp = torch.linalg.svd(Xv_sp, full_matrices=False)
            basis_by_block[b] = {
                "basis_ch": Vh_ch[:6].float().contiguous(),
                "std_ch": (S_ch[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
                "basis_sp": Vh_sp[:6].float().reshape(6, 16, D_v).contiguous(),
                "std_sp": (S_sp[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
            }

    print(f"Exp 43A captured 48 blocks in {time.time()-t_a:.1f}s | D_v={D_v} | min vid_sp_pr block={int(np.argmin([x['vid_sp_pr'] for x in atlas_blocks]))}")
    plot_48block_atlas(atlas_blocks, out_root / "exp43a_ltx25_48block_empirical_pr_atlas.png")

    # Export canonical `dials_basin_v1` file for LTX-2.5!
    STEER_BLKS = [32, 36, 40]
    b_tensors = {}
    for b in STEER_BLKS:
        for tk, tv in basis_by_block[b].items():
            b_tensors[f"b{b}.{tk}"] = tv
    st.save_file(
        b_tensors,
        str(basins_dir / "ltx25_b32_36_40_spatial.basin.safetensors"),
        metadata={"format": "dials_basin_v1", "model_family": "LTX-2.5", "blocks": json.dumps(STEER_BLKS), "grid": "4", "dim": str(D_v), "k_ch": "6", "k_sp": "6"},
    )

    # =========================================================================
    # PART B: Live LTX-2.5 22B Multi-Basin Steering (Auto-Spread + Locked-Seed 8-Corners!)
    # =========================================================================
    def attach_ltx_basin(mp_in, coeffs: tuple[float, float, float], strength: float = 1.8):
        mp_out = mp_in.clone()
        sc = strength / math.sqrt(len(STEER_BLKS))
        for b in STEER_BLKS:
            d4_cpu = sum(coeffs[k] * basis_by_block[b]["std_sp"][k] * basis_by_block[b]["basis_sp"][k] for k in range(3)) * sc

            def _make_steer(d4c):
                def _wrap(block_args, extra_args):
                    out = extra_args["original_block"](block_args)
                    opts = block_args.get("transformer_options", {})
                    sig = opts.get("sigmas")
                    # Gate to first 2 distilled steps (sigma >= 0.990)
                    if sig is not None and float(sig[0].item()) < 0.990:
                        return out
                    vx, ax = out["img"]
                    B, L, D = vx.shape
                    d4 = d4c.to(device=vx.device, dtype=vx.dtype).view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
                    dup = F.interpolate(d4, size=(LAT_H, LAT_W), mode="bilinear", align_corners=False)  # [1, D, H, W]
                    dup = dup.squeeze(0).permute(1, 2, 0).reshape(1, 1, LAT_H * LAT_W, D)
                    vx_new = vx.clone()
                    vx_view = vx_new[:, : LAT_T * LAT_H * LAT_W, :].view(B, LAT_T, LAT_H * LAT_W, D)
                    vx_view.add_(dup)
                    return {"img": (vx_new, ax)}
                return _wrap

            mp_out.set_model_patch_replace(_make_steer(d4_cpu), "dit", "double_block", b)
        return mp_out

    print("\n=== Exp 43B-1: LTX-2.5 22B Cross-Seed Auto-Spread (4 Seeds x 2 Prompts, 49f) ===")
    seeds_4 = [6001, 6002, 6003, 6004]
    seed_clips = {arm: {pk: [] for pk, _ in PROMPTS} for arm in ("ltx25_base", "ltx25_spatial_s18")}
    seed_times = {"ltx25_base": [], "ltx25_spatial_s18": []}

    for pk, _ in PROMPTS:
        for sd in seeds_4:
            u8_b, aud_b, dt_b = sample_ltx(m_ltx, pk, sd, sigmas_8, decode=True)
            seed_clips["ltx25_base"][pk].append(u8_b)
            seed_times["ltx25_base"].append(dt_b)
            if sd == 6001:
                e33.write_mp4(u8_b, aud_b, vid_dir / f"ltx25_{pk}_base_s6001.mp4", fps=24)

            gen = torch.Generator().manual_seed(sd * 10007 + 7)
            c = torch.randn(3, generator=gen)
            c = c / c.norm().clamp(min=1e-6) * math.sqrt(3.0)
            mp_s = attach_ltx_basin(m_ltx, (float(c[0]), float(c[1]), float(c[2])), strength=1.8)
            u8_s, aud_s, dt_s = sample_ltx(mp_s, pk, sd, sigmas_8, decode=True)
            seed_clips["ltx25_spatial_s18"][pk].append(u8_s)
            seed_times["ltx25_spatial_s18"].append(dt_s)
            if sd == 6001:
                e33.write_mp4(u8_s, aud_s, vid_dir / f"ltx25_{pk}_autospread_s6001.mp4", fps=24)

    print("\n=== Exp 43B-2: LTX-2.5 22B Locked-Seed s6001 2^3=8 Spatial Basin Corners ===")
    c8_clips = {pk: [] for pk, _ in PROMPTS}
    c8_times = []
    for pk, _ in PROMPTS:
        for ci, cvec in enumerate(CORNERS_8):
            mp_c = attach_ltx_basin(m_ltx, cvec, strength=1.8)
            u8_c, aud_c, dt_c = sample_ltx(mp_c, pk, 6001, sigmas_8, decode=True)
            c8_clips[pk].append(u8_c)
            c8_times.append(dt_c)
            if ci in (0, 7):
                e33.write_mp4(u8_c, aud_c, vid_dir / f"ltx25_{pk}_corner_c{ci}_s6001.mp4", fps=24)

    del m_ltx, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score & build contact sheets
    dino = DinoScorer(device)

    def score_clip_set(clips_u8: list[np.ndarray]) -> dict:
        mids = [Image.fromarray(c[len(c) // 2]) for c in clips_u8]
        ce, pe = dino.embed_cls_and_patches(mids)
        mots, tcos_l, laps = [], [], []
        for c in clips_u8:
            m = e33.clip_metrics(c, [12, 18, 24, 30, 36], dino)
            mots.append(m["motion_L1"])
            tcos_l.append(m["tCos"])
            laps.append(m["full_lapRMS"])
        return {
            "dino_div": round(pairwise_dino_diversity(ce)[0], 2),
            "patch_div": round(pairwise_patch_layout_div(pe), 2),
            "lum_div": round(structural_and_color_div(mids)[0], 2),
            "lap_rms": round(float(np.mean(laps)), 2),
            "motion_L1": round(float(np.mean(mots)), 2),
            "tCos": round(float(np.mean(tcos_l)), 4),
        }

    seeds_summary = {}
    for arm in ("ltx25_base", "ltx25_spatial_s18"):
        per_p = {pk: score_clip_set(seed_clips[arm][pk]) for pk, _ in PROMPTS}
        seeds_summary[arm] = {
            "s_per_clip": round(float(np.mean(seed_times[arm])), 2),
            "dino_div": round(float(np.mean([per_p[pk]["dino_div"] for pk, _ in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[pk]["patch_div"] for pk, _ in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[pk]["lum_div"] for pk, _ in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[pk]["lap_rms"] for pk, _ in PROMPTS])), 2),
            "motion_L1": round(float(np.mean([per_p[pk]["motion_L1"] for pk, _ in PROMPTS])), 2),
            "tCos": round(float(np.mean([per_p[pk]["tCos"] for pk, _ in PROMPTS])), 4),
            "per_prompt": per_p,
        }

    c8_summary = {pk: score_clip_set(c8_clips[pk]) for pk, _ in PROMPTS}

    # Build contact sheets (Auto-Spread seeds + 8-Corners + Temporal c0 vs c7)
    for pk, _ in PROMPTS:
        make_contact_sheet(
            [[Image.fromarray(c[24]) for c in seed_clips["ltx25_base"][pk]],
             [Image.fromarray(c[24]) for c in seed_clips["ltx25_spatial_s18"][pk]]],
            [f"LTX-2.5 22B Base ({seeds_summary['ltx25_base']['s_per_clip']:.1f}s)\nDINO {seeds_summary['ltx25_base']['per_prompt'][pk]['dino_div']:.1f}",
             f"+ B32/36/40 Spatial Auto-Spread ({seeds_summary['ltx25_spatial_s18']['s_per_clip']:.1f}s)\nDINO {seeds_summary['ltx25_spatial_s18']['per_prompt'][pk]['dino_div']:.1f}"],
            [f"s{sd}" for sd in seeds_4],
            out_root / f"exp43b_ltx25_seeds_{pk}.jpg",
            tile_size=320,
            title=f"Exp 43B: Live LTX-2.5 22B (48-Blk AV DiT) Auto-Spread — {pk} (768x512 x 49f)",
        )
        make_contact_sheet(
            [[Image.fromarray(c[24]) for c in c8_clips[pk]]],
            [f"Locked s6001 8-Corners\nDINO {c8_summary[pk]['dino_div']:.1f} | PatD {c8_summary[pk]['patch_div']:.1f}"],
            [f"c{i}" for i in range(8)],
            out_root / f"exp43b_ltx25_8corners_{pk}.jpg",
            tile_size=280,
            title=f"Exp 43B: LTX-2.5 22B Locked-Seed 2^3=8 Spatial Basins — {pk} (s6001, f24)",
        )
        make_contact_sheet(
            [[Image.fromarray(seed_clips["ltx25_base"][pk][0][fi]) for fi in (0, 12, 24, 36, 48)],
             [Image.fromarray(c8_clips[pk][0][fi]) for fi in (0, 12, 24, 36, 48)],
             [Image.fromarray(c8_clips[pk][7][fi]) for fi in (0, 12, 24, 36, 48)]],
            ["LTX-2.5 Base (s6001)", "Spatial Basin c0 (---)", "Spatial Basin c7 (+++)"],
            ["f00", "f12", "f24", "f36", "f48"],
            out_root / f"exp43b_ltx25_temporal_{pk}.jpg",
            tile_size=280,
            title=f"Exp 43B: LTX-2.5 22B Temporal Strip (Base vs c0 vs c7, Locked s6001) — {pk}",
        )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "dim_video": D_v,
        "min_vid_sp_pr_block": int(np.argmin([x["vid_sp_pr"] for x in atlas_blocks])),
        "part_b_autospread": seeds_summary,
        "part_b_8corners": c8_summary,
        "c8_s_per_clip": round(float(np.mean(c8_times)), 2),
    }
    (out_root / "exp43_summary.json").write_text(json.dumps(summary, indent=2))
    (out_root / "exp43_atlas_48blocks.json").write_text(json.dumps(atlas_blocks, indent=2))
    print("\n=== EXP 43 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
