#!/usr/bin/env python3
"""Q43 / Exp 44: LTX-2.5 22B (48-Block Audio-Visual DiT) — Pre-Cliff (B10/16/22) x Post-Cliff (B32/36/40)
2D Depth Factorization + Joint Audio-Visual Steering + 12-Prompt Unseen OOD Video Pareto (192 49f AV Clips)!

Directly tests our Exp 43A discovery (primary Video 4x4 Spatial PR cliff at B25->B26: 13.35->8.88,
plus late Audio stream std surge across B42-47):
  Part A1 (2D Orthogonal Depth Factorization, 32 49f AV clips):
    Compiles canonical `ltx25_early_b10_16_22_spatial.basin.safetensors` (PRE-CLIFF) &
    `ltx25_audio_b36_40_44.basin.safetensors` (Audio stream), then renders live 4x4 2D Depth Grids
    (Early B10/16/22 Rows x Late B32/36/40 Cols) on `clockmaker_vid` & `knight_vid` (s6001)!
  Part A2 (Joint Audio-Visual Basin Steering, 14 49f AV clips):
    Compares Base vs Video-Only (c0/c7) vs Audio-Only (c0/c7) vs Joint AV (c0/c7) on locked seed s6001,
    quantifying BOTH visual (DINO/PatD/LumD) AND acoustic (waveform L1 & log-spectrogram L2) steering!
  Part B (12-Prompt Completely Unseen OOD Video Pareto, 192 49f AV clips):
    Exact same 12 unseen video prompts as Exp 38 (H3 Video) x 4 seeds (9601..9604) across 4 arms:
      1. `ltx25_base_8s`       : Stock LTX-2.5 22B Distilled (8s, 49f AV)
      2. `ltx25_early_spatial` : + Pre-Cliff B10/16/22 Spatial Auto-Spread (s=2.2)
      3. `ltx25_2d_depth`      : + 2D Depth (Early B10/16/22 + Late B32/36/40) Auto-Spread
      4. `ltx25_2d_av_joint`   : + 2D Depth + Audio B36/40/44 Joint AV Auto-Spread
    Scores CLIP-ViT-L/14 + DINOv2 + PatchLayout + LumStruct + lapRMS + Motion + tCos + Audio SpecDiv (95% CI)!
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
from exp17_unseen20_clip_pareto import bootstrap_ci95
from exp38_h3_video_ood12_pareto import SEEDS as OOD_SEEDS, SHOW_IDXS, UNSEEN_VID_PROMPTS
from exp43_ltx25_22b_live_basins import CORNERS_8, LTX_DISTILLED_SIGMAS, PROMPTS as CAL_PROMPTS, pool_ltx_video_4x4
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


def audio_to_mono_np(aud: dict | None) -> np.ndarray | None:
    if not aud or "waveform" not in aud:
        return None
    w = aud["waveform"].detach().float().cpu().numpy()
    if w.ndim == 3:
        w = w[0]
    if w.ndim == 2:
        w = w.mean(axis=0)
    return w.astype(np.float32)


def audio_spec_div(waves: list[np.ndarray]) -> float:
    """Mean pairwise log-magnitude STFT cosine/L2 distance (scaled x100) across audio waveforms."""
    valid = [w for w in waves if w is not None and w.size >= 1024]
    if len(valid) < 2:
        return 0.0
    n_min = min(w.size for w in valid)
    specs = []
    for w in valid:
        wt = torch.from_numpy(w[:n_min])
        win = torch.hann_window(1024)
        S = torch.stft(wt, n_fft=1024, hop_length=256, window=win, return_complex=True).abs()
        logS = torch.log1p(S * 10.0).reshape(-1)
        logS = logS / logS.norm().clamp(min=1e-6)
        specs.append(logS)
    dists = []
    for i in range(len(specs)):
        for j in range(i + 1, len(specs)):
            dists.append(float((1.0 - (specs[i] * specs[j]).sum()).item()) * 100.0)
    return round(float(np.mean(dists)), 2)


def audio_rms_db(w: np.ndarray | None) -> float:
    if w is None or w.size == 0:
        return -80.0
    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    return round(20.0 * math.log10(max(rms, 1e-6)), 2)


def plot_ltx25_ood12_pareto(summary: dict, out_path: Path):
    arms = [
        ("ltx25_base_8s", "LTX-2.5 22B Base (8s, 49f AV)", "#94a3b8", "o", 120),
        ("ltx25_early_spatial", "★ + Pre-Cliff B10/16/22 Spatial (s=2.2)", "#facc15", "*", 250),
        ("ltx25_2d_depth", "★ + 2D Depth (B10/16/22 + B32/36/40)", "#34d399", "*", 260),
        ("ltx25_2d_av_joint", "+ 2D Depth + Audio B36/40/44 Joint AV", "#38bdf8", "^", 150),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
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

    for ak, lbl, col, mk, sz in arms:
        r = summary[ak]
        axes[0].errorbar(
            r["dino_div"], r["clip_score"],
            xerr=r["dino_div_ci95"], yerr=r["clip_score_ci95"],
            fmt="none", ecolor=col, elinewidth=1.4, capsize=3, alpha=0.8,
        )
        axes[0].scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
        axes[1].scatter([r["lum_div"]], [r["audio_spec_div"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=f"{lbl} (tCos {r['tCos']:.3f})", zorder=5)

    axes[0].set_title("LTX-2.5 22B (12 Unseen OOD Prompts, 192 Clips): Visual Diversity vs CLIP")
    axes[0].set_xlabel("Cross-Seed DINOv2 CLS Diversity ↑")
    axes[0].set_ylabel("CLIP-ViT-L/14 Alignment ↑")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    axes[1].set_title("Joint Audio-Visual Diversity: Visual LumStruct vs Acoustic SpecDiv")
    axes[1].set_xlabel("Visual LumStruct Diversity ↑")
    axes[1].set_ylabel("Acoustic Log-STFT Spectral Diversity ↑")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    fig.suptitle("Exp 44B: Live 22B LTX-2.5 Pre-Cliff & Joint AV Basins — 12-Prompt Unseen OOD Pareto (95% CI)", color="#f8fafc", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp44_ltx25_2d_audio_ood12"
    vid_dir = out_root / "videos"
    mid_dir = out_root / "midframes"
    tile_dir = out_root / "tiles_2d"
    for d in (out_root, vid_dir, mid_dir, tile_dir):
        d.mkdir(parents=True, exist_ok=True)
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

    # 1. Encode ALL prompts (2 calibration + 12 unseen OOD) with Gemma4-12B once and unload
    te_path = str(models_root / "text_encoders" / "ltx25" / "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
    print("=== Exp 44: Encoding 2 Cal + 12 Unseen OOD Video Prompts with Gemma4-12B ===")
    all_prompts = list(CAL_PROMPTS) + list(UNSEEN_VID_PROMPTS)
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LTXV)
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize("blurry, low quality, distorted, static"))
        conds = {}
        for pk, ptxt in all_prompts:
            pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(ptxt))
            pos_c, neg_c = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=24.0).result
            conds[pk] = (pos_c, neg_c)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 2. Load LTX-2.5 22B Distilled Transformer + Video/Audio VAEs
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
    LAT_T, LAT_H, LAT_W = ((LEN - 1) // 8) + 1, H // 32, W // 32
    sigmas_8 = torch.tensor(LTX_DISTILLED_SIGMAS, dtype=torch.float32)
    sigmas_1 = torch.tensor(LTX_DISTILLED_SIGMAS[:2], dtype=torch.float32)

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
    # STEP 1: Capture Pre-Cliff (B10,16,22), Post-Cliff (B32,36,40) & Audio (B36,40,44)
    # =========================================================================
    EARLY_BLKS = [10, 16, 22]
    LATE_BLKS = [32, 36, 40]
    AUD_BLKS = [36, 40, 44]
    CAP_BLKS = sorted(set(EARLY_BLKS + LATE_BLKS + AUD_BLKS))
    n_cal = 16
    print(f"\n=== Exp 44: Capturing Step-1 Pre-Cliff {EARLY_BLKS}, Post-Cliff {LATE_BLKS} & Audio {AUD_BLKS} (16 seeds) ===")
    v_sp_buf = {b: [] for b in CAP_BLKS}
    v_ch_buf = {b: [] for b in CAP_BLKS}
    a_ch_buf = {b: [] for b in CAP_BLKS}
    mp_cap = m_ltx.clone()
    for b in CAP_BLKS:
        def _mk(bi):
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
        mp_cap.set_model_patch_replace(_mk(b), "dit", "double_block", b)
    for idx in range(n_cal):
        pk = CAL_PROMPTS[idx % len(CAL_PROMPTS)][0]
        sample_ltx(mp_cap, pk, 7301 + idx, sigmas_1, decode=False)
    del mp_cap
    mm.soft_empty_cache()

    D_v = int(v_ch_buf[EARLY_BLKS[0]][0].shape[0])
    D_a = int(a_ch_buf[AUD_BLKS[0]][0].shape[0])
    vid_basis, aud_basis = {}, {}
    for b in CAP_BLKS:
        Xv_ch = torch.stack(v_ch_buf[b], dim=0).double()
        Xv_sp = torch.stack(v_sp_buf[b], dim=0).double().reshape(n_cal, -1)
        Xa_ch = torch.stack(a_ch_buf[b], dim=0).double()
        for g in (0, 1):
            Xv_ch[g::2] -= Xv_ch[g::2].mean(dim=0, keepdim=True)
            Xv_sp[g::2] -= Xv_sp[g::2].mean(dim=0, keepdim=True)
            Xa_ch[g::2] -= Xa_ch[g::2].mean(dim=0, keepdim=True)
        _, S_ch, Vh_ch = torch.linalg.svd(Xv_ch, full_matrices=False)
        _, S_sp, Vh_sp = torch.linalg.svd(Xv_sp, full_matrices=False)
        vid_basis[b] = {
            "basis_ch": Vh_ch[:6].float().contiguous(),
            "std_ch": (S_ch[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
            "basis_sp": Vh_sp[:6].float().reshape(6, 16, D_v).contiguous(),
            "std_sp": (S_sp[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
        }
        if b in AUD_BLKS:
            _, Sa, Vha = torch.linalg.svd(Xa_ch, full_matrices=False)
            aud_basis[b] = {
                "basis_ch": Vha[:6].float().contiguous(),
                "std_ch": (Sa[:6] / math.sqrt(max(1, n_cal - 2))).float().contiguous(),
            }

    # Export canonical pre-cliff video basin & audio basin!
    st.save_file(
        {f"b{b}.{k}": v for b in EARLY_BLKS for k, v in vid_basis[b].items()},
        str(basins_dir / "ltx25_early_b10_16_22_spatial.basin.safetensors"),
        metadata={"format": "dials_basin_v1", "model_family": "LTX-2.5", "blocks": json.dumps(EARLY_BLKS), "grid": "4", "dim": str(D_v), "k_ch": "6", "k_sp": "6"},
    )
    st.save_file(
        {f"b{b}.{k}": v for b in AUD_BLKS for k, v in aud_basis[b].items()},
        str(basins_dir / "ltx25_audio_b36_40_44.basin.safetensors"),
        metadata={"format": "dials_basin_v1", "model_family": "LTX-2.5-Audio", "blocks": json.dumps(AUD_BLKS), "grid": "0", "dim": str(D_a), "k_ch": "6", "k_sp": "0"},
    )
    print(f"Exported canonical Pre-Cliff (D_v={D_v}) & Audio (D_a={D_a}) LTX-2.5 basins!")

    def attach_ltx_steerer(
        mp_in,
        early_c: tuple[float, float, float] | None = None,
        late_c: tuple[float, float, float] | None = None,
        aud_c: tuple[float, float, float] | None = None,
        s_early: float = 2.2,
        s_late: float = 1.8,
        s_aud: float = 2.2,
    ):
        mp_out = mp_in.clone()
        v_deltas = {}
        if early_c is not None:
            sc = s_early / math.sqrt(len(EARLY_BLKS))
            for b in EARLY_BLKS:
                v_deltas[b] = sum(early_c[k] * vid_basis[b]["std_sp"][k] * vid_basis[b]["basis_sp"][k] for k in range(3)) * sc
        if late_c is not None:
            sc = s_late / math.sqrt(len(LATE_BLKS))
            for b in LATE_BLKS:
                v_deltas[b] = sum(late_c[k] * vid_basis[b]["std_sp"][k] * vid_basis[b]["basis_sp"][k] for k in range(3)) * sc
        a_deltas = {}
        if aud_c is not None:
            sc = s_aud / math.sqrt(len(AUD_BLKS))
            for b in AUD_BLKS:
                a_deltas[b] = sum(aud_c[k] * aud_basis[b]["std_ch"][k] * aud_basis[b]["basis_ch"][k] for k in range(3)) * sc

        for b in sorted(set(v_deltas.keys()) | set(a_deltas.keys())):
            vd_cpu = v_deltas.get(b)
            ad_cpu = a_deltas.get(b)

            def _mk_s(vdc, adc):
                def _wrap(block_args, extra_args):
                    out = extra_args["original_block"](block_args)
                    opts = block_args.get("transformer_options", {})
                    sig = opts.get("sigmas")
                    if sig is not None and float(sig[0].item()) < 0.990:
                        return out
                    vx, ax = out["img"]
                    if vdc is not None:
                        B, _, D = vx.shape
                        d4 = vdc.to(device=vx.device, dtype=vx.dtype).view(4, 4, D).permute(2, 0, 1).unsqueeze(0)
                        dup = F.interpolate(d4, size=(LAT_H, LAT_W), mode="bilinear", align_corners=False)
                        dup = dup.squeeze(0).permute(1, 2, 0).reshape(1, 1, LAT_H * LAT_W, D)
                        vx = vx.clone()
                        vx[:, : LAT_T * LAT_H * LAT_W, :].view(B, LAT_T, LAT_H * LAT_W, D).add_(dup)
                    if adc is not None:
                        ax = ax.clone()
                        ax.add_(adc.to(device=ax.device, dtype=ax.dtype).view(1, 1, -1))
                    return {"img": (vx, ax)}
                return _wrap

            mp_out.set_model_patch_replace(_mk_s(vd_cpu, ad_cpu), "dit", "double_block", b)
        return mp_out

    # =========================================================================
    # PART A1: Live 4x4 2D Depth Grids (Pre-Cliff B10/16/22 Rows x Post-Cliff B32/36/40 Cols)
    # =========================================================================
    print("\n=== Exp 44A-1: LTX-2.5 22B 4x4 2D Depth Grid (Early B10/16/22 x Late B32/36/40, 32 Clips) ===")
    row_cs = [CORNERS_8[0], CORNERS_8[2], CORNERS_8[6], CORNERS_8[7]]
    col_cs = [CORNERS_8[0], CORNERS_8[1], CORNERS_8[3], CORNERS_8[7]]
    row_lbls = ["Early c0 (---)", "Early c2 (-+-)", "Early c6 (-++)", "Early c7 (+++)"]
    col_lbls = ["Late c0 (---)", "Late c1 (+--)", "Late c3 (++-)", "Late c7 (+++)"]
    grid_2d_clips = {pk: [[None] * 4 for _ in range(4)] for pk, _ in CAL_PROMPTS}
    for pk, _ in CAL_PROMPTS:
        for ri, rc in enumerate(row_cs):
            for ci, cc in enumerate(col_cs):
                mp_g = attach_ltx_steerer(m_ltx, early_c=rc, late_c=cc, s_early=2.2, s_late=1.8)
                u8, aud, _ = sample_ltx(mp_g, pk, 6001, sigmas_8, decode=True)
                grid_2d_clips[pk][ri][ci] = u8
                mid_im = Image.fromarray(u8[len(u8) // 2])
                mid_im.save(tile_dir / f"2d_{pk}_r{ri}_c{ci}.jpg", quality=92)
                if (ri, ci) in ((0, 0), (3, 0), (3, 3)):
                    e33.write_mp4(u8, aud, vid_dir / f"ltx25_2d_{pk}_r{ri}_c{ci}.mp4", fps=24)

    # =========================================================================
    # PART A2: Joint Audio-Visual Basin Steering Check (s6001)
    # =========================================================================
    print("\n=== Exp 44A-2: LTX-2.5 22B Joint Audio-Visual Steering Showdown ===")
    av_results = {}
    for pk, _ in CAL_PROMPTS:
        av_arms = {}
        specs_av = [
            ("base", None, None, None),
            ("vid_c0", CORNERS_8[0], None, None),
            ("vid_c7", CORNERS_8[7], None, None),
            ("aud_c0", None, None, CORNERS_8[0]),
            ("aud_c7", None, None, CORNERS_8[7]),
            ("joint_c0", CORNERS_8[0], None, CORNERS_8[0]),
            ("joint_c7", CORNERS_8[7], None, CORNERS_8[7]),
        ]
        for ak, ec, lc, ac in specs_av:
            mp_a = m_ltx if (ec is None and lc is None and ac is None) else attach_ltx_steerer(m_ltx, early_c=ec, late_c=lc, aud_c=ac, s_early=2.4, s_aud=2.6)
            u8, aud, dt = sample_ltx(mp_a, pk, 6001, sigmas_8, decode=True)
            av_arms[ak] = (u8, audio_to_mono_np(aud), dt)
            if ak in ("base", "joint_c0", "joint_c7", "aud_c0", "aud_c7"):
                e33.write_mp4(u8, aud, vid_dir / f"ltx25_av_{pk}_{ak}.mp4", fps=24)
        av_results[pk] = av_arms

    # =========================================================================
    # PART B: 12-Prompt Completely Unseen OOD Video Pareto (192 49f AV Clips!)
    # =========================================================================
    print("\n=== Exp 44B: LTX-2.5 22B 12-Prompt Completely Unseen OOD Video Pareto (192 49f AV Clips!) ===")
    arm_keys = ["ltx25_base_8s", "ltx25_early_spatial", "ltx25_2d_depth", "ltx25_2d_av_joint"]
    ood_times = {ak: [] for ak in arm_keys}
    ood_data = {ak: {pk: {"mids": [], "mots": [], "tcos": [], "laps": [], "waves": []} for pk, _ in UNSEEN_VID_PROMPTS} for ak in arm_keys}

    # Pre-instantiate DinoScorer on GPU? Better: free LTX first before loading CLIP/DINO, store lightweight metrics + midframes!
    for ak in arm_keys:
        print(f"\n--- Generating OOD12 Arm: {ak} (12 unseen prompts x 4 seeds = 48 clips) ---")
        for pi, (pk, _) in enumerate(UNSEEN_VID_PROMPTS):
            for sd in OOD_SEEDS:
                if ak == "ltx25_base_8s":
                    mp_r = m_ltx
                else:
                    gen = torch.Generator().manual_seed(int(sd) * 10007 + 19)
                    ce = torch.randn(3, generator=gen); ce = ce / ce.norm().clamp(min=1e-6) * math.sqrt(3.0)
                    cl = torch.randn(3, generator=gen); cl = cl / cl.norm().clamp(min=1e-6) * math.sqrt(3.0)
                    ca = torch.randn(3, generator=gen); ca = ca / ca.norm().clamp(min=1e-6) * math.sqrt(3.0)
                    ec = (float(ce[0]), float(ce[1]), float(ce[2]))
                    lc = (float(cl[0]), float(cl[1]), float(cl[2])) if ak in ("ltx25_2d_depth", "ltx25_2d_av_joint") else None
                    ac = (float(ca[0]), float(ca[1]), float(ca[2])) if ak == "ltx25_2d_av_joint" else None
                    mp_r = attach_ltx_steerer(m_ltx, early_c=ec, late_c=lc, aud_c=ac, s_early=2.2 if lc is None else 2.0, s_late=1.6, s_aud=2.2)
                u8, aud, dt = sample_ltx(mp_r, pk, sd, sigmas_8, decode=True)
                ood_times[ak].append(dt)
                mid_im = Image.fromarray(u8[len(u8) // 2])
                mid_im.save(mid_dir / f"{ak}__{pk}__s{sd}_mid.jpg", quality=92)
                ood_data[ak][pk]["mids"].append(mid_im)
                # Fast motion & sharpness directly from u8 frames
                f32 = u8.astype(np.float32)
                ood_data[ak][pk]["mots"].append(float(np.abs(f32[1:] - f32[:-1]).mean()))
                ood_data[ak][pk]["laps"].append(float(sharpness_metrics(mid_im)["lap_rms"]))
                ood_data[ak][pk]["waves"].append(audio_to_mono_np(aud))
                # Save 5-frame temporal subsample for tCos computation on GPU after unloading LTX
                ood_data[ak][pk].setdefault("sub5", []).append([Image.fromarray(u8[idx]) for idx in (0, 12, 24, 36, 48)])
            if (pi + 1) % 4 == 0:
                print(f"  [{ak}] {pi+1:2d}/12 prompts | avg {np.mean(ood_times[ak]):.2f} s/clip")

    del m_ltx, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING ALL PARTS (2D Grids + Joint AV + 192-Clip OOD12 Pareto)
    # =========================================================================
    print("\n=== Scoring Exp 44 (2D Grids + Joint AV + 192 Unseen OOD Clips) with DINOv2 + CLIP-ViT-L/14 ===")
    dino = DinoScorer(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    part_a_2d = {}
    for pk, _ in CAL_PROMPTS:
        rows_im = [[Image.fromarray(grid_2d_clips[pk][ri][ci][24]) for ci in range(4)] for ri in range(4)]
        all16 = [im for r in rows_im for im in r]
        ce, pe = dino.embed_cls_and_patches(all16)
        r_pats, c_pats, r_lums, c_lums = [], [], [], []
        for ci in range(4):
            col_ims = [rows_im[ri][ci] for ri in range(4)]
            _, p_col = dino.embed_cls_and_patches(col_ims)
            r_pats.append(pairwise_patch_layout_div(p_col))
            r_lums.append(structural_and_color_div(col_ims)[0])
        for ri in range(4):
            row_ims = rows_im[ri]
            _, p_row = dino.embed_cls_and_patches(row_ims)
            c_pats.append(pairwise_patch_layout_div(p_row))
            c_lums.append(structural_and_color_div(row_ims)[0])
        part_a_2d[pk] = {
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
            rows_im, row_lbls, col_lbls,
            out_root / f"exp44a_ltx25_2d_grid_{pk}.jpg",
            tile_size=320,
            title=f"Exp 44A: LTX-2.5 22B 4x4 2D Depth Grid (Early B10/16/22 x Late B32/36/40) — {pk} (s6001)",
        )

    part_a_av = {}
    for pk, _ in CAL_PROMPTS:
        av = av_results[pk]
        def pair_stats(k0, k1):
            im0, im1 = Image.fromarray(av[k0][0][24]), Image.fromarray(av[k1][0][24])
            ce, pe = dino.embed_cls_and_patches([im0, im1])
            return {
                "dino_div": round(pairwise_dino_diversity(ce)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(pe), 2),
                "lum_div": round(structural_and_color_div([im0, im1])[0], 2),
                "audio_spec_div": audio_spec_div([av[k0][1], av[k1][1]]),
                "rms_db_pair": [audio_rms_db(av[k0][1]), audio_rms_db(av[k1][1])],
            }
        part_a_av[pk] = {
            "video_only_c0_vs_c7": pair_stats("vid_c0", "vid_c7"),
            "audio_only_c0_vs_c7": pair_stats("aud_c0", "aud_c7"),
            "joint_av_c0_vs_c7": pair_stats("joint_c0", "joint_c7"),
        }
        make_contact_sheet(
            [[Image.fromarray(av[k][0][24]) for k in ("base", "vid_c0", "vid_c7", "aud_c0", "aud_c7", "joint_c0", "joint_c7")]],
            [f"{pk}\ns6001"],
            ["Base", "Vid c0", "Vid c7", "Aud c0", "Aud c7", "Joint c0", "Joint c7"],
            out_root / f"exp44a_ltx25_av_joint_{pk}.jpg",
            tile_size=260,
            title=f"Exp 44A-2: LTX-2.5 22B Joint Audio-Visual Basin Steering — {pk} (s6001)",
        )

    ood_summary = {}
    for ak in arm_keys:
        per_p_clip, per_p_dino, per_p_pat, per_p_lum, per_p_lap, per_p_mot, per_p_tcos, per_p_aud = [], [], [], [], [], [], [], []
        for pk, ptxt in UNSEEN_VID_PROMPTS:
            d = ood_data[ak][pk]
            ims = d["mids"]
            inp = clip_proc(text=[ptxt], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
            with torch.inference_mode():
                cs = float(clip_model(**inp).logits_per_image.mean().item())
            ce, pe = dino.embed_cls_and_patches(ims)
            tcos_vals = []
            for sub5 in d["sub5"]:
                f_emb, _ = dino.embed_cls_and_patches(sub5)
                f_n = F.normalize(f_emb, dim=-1)
                tcos_vals.append(float((f_n[:-1] * f_n[1:]).sum(dim=-1).mean().item()))
            per_p_clip.append(cs)
            per_p_dino.append(pairwise_dino_diversity(ce)[0])
            per_p_pat.append(pairwise_patch_layout_div(pe))
            per_p_lum.append(structural_and_color_div(ims)[0])
            per_p_lap.append(float(np.mean(d["laps"])))
            per_p_mot.append(float(np.mean(d["mots"])))
            per_p_tcos.append(float(np.mean(tcos_vals)))
            per_p_aud.append(audio_spec_div(d["waves"]))
        ood_summary[ak] = {
            "sec_per_clip": round(float(np.mean(ood_times[ak])), 2),
            "clip_score": round(float(np.mean(per_p_clip)), 2),
            "clip_score_ci95": round(bootstrap_ci95(per_p_clip)[1], 2),
            "dino_div": round(float(np.mean(per_p_dino)), 2),
            "dino_div_ci95": round(bootstrap_ci95(per_p_dino)[1], 2),
            "patch_div": round(float(np.mean(per_p_pat)), 2),
            "lum_div": round(float(np.mean(per_p_lum)), 2),
            "lap_rms": round(float(np.mean(per_p_lap)), 2),
            "motion_L1": round(float(np.mean(per_p_mot)), 2),
            "tCos": round(float(np.mean(per_p_tcos)), 4),
            "audio_spec_div": round(float(np.mean(per_p_aud)), 2),
        }

    plot_ltx25_ood12_pareto(ood_summary, out_root / "exp44b_ltx25_ood12_pareto.png")
    show_prompts = [UNSEEN_VID_PROMPTS[i] for i in SHOW_IDXS]
    arm_labels = {
        "ltx25_base_8s": "LTX-2.5 22B Base (8s)",
        "ltx25_early_spatial": "+ Pre-Cliff B10/16/22 Spatial",
        "ltx25_2d_depth": "+ 2D Depth (Early + Late)",
        "ltx25_2d_av_joint": "+ 2D Depth + Audio Joint AV",
    }
    make_contact_sheet(
        [[ood_data[ak][pk]["mids"][0] for pk, _ in show_prompts] for ak in arm_keys],
        [f"{arm_labels[ak]}\nCLIP {ood_summary[ak]['clip_score']:.2f} | DINO {ood_summary[ak]['dino_div']:.2f} | Aud {ood_summary[ak]['audio_spec_div']:.1f}" for ak in arm_keys],
        [pk for pk, _ in show_prompts],
        out_root / "exp44b_ltx25_ood6_showcase_s9601.jpg",
        tile_size=320,
        title="Exp 44B: Live 22B LTX-2.5 AV — 6 Completely Unseen OOD Video Prompts (Seed s9601, f24)",
    )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "dim_video": D_v,
        "dim_audio": D_a,
        "part_a_2d_grid": part_a_2d,
        "part_a_joint_av": part_a_av,
        "part_b_ood12": ood_summary,
    }
    (out_root / "exp44_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 44 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
