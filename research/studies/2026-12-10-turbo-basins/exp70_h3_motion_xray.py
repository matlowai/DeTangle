#!/usr/bin/env python3
"""Exp 70 — MiniMax-H3 Inference-Time Motion X-Ray Microscope (6 Mechanistic Probes).

Measures *inside* MiniMax-H3 inference why fast motion "threads out" into wispy smears on
4x-temporally-compressed latent tokens while 2-Pass DeRoPE stays razor-sharp — before tuning dials blind.

Six falsifiable mechanistic probes on swordswoman_cartwheel (plus VAE ceiling on knight_sword_arc):
  Probe 1 — VAE Temporal Compression Ceiling (ZERO DiT):
      VAE.encode -> VAE.decode on crystal-clear 2-Pass DeRoPE 73-frame gold videos, grouped by
      H3's FRAME_PER_TOKEN = (1, 4, 4, 4, 4) slot phase (singleton 1f anchors f0,17,34,51,68 vs 4f interior).
  Probe 2 — Step-by-Step x0_pred "Birth of Threading" Filmstrip (Base 25s, s=0..24):
      Captures exact sampler denoised x0_pred & v_pred at every step; decodes 8 key sigmas on the
      peak cartwheel frame + tracks foreground vs background trajectory wobble ||x0_s - x0_{s-1}||.
  Probe 3 — (1,4,4,4,4) Token "Realness" & Velocity-Commitment Scanner (All T_lat tokens):
      Measures per-token spatial HF energy, channel norm, latent Participation Ratio, and step-to-step
      velocity cosine stability cos(v_s, v_{s-1}) across singleton (k%5==0) vs compressed (k%5!=0) tokens.
  Probe 4 — 3D Self-Attention X-Ray (Q·K^T Temporal Spread, Spatial Fan-Out & Entropy):
      Hooks exact Q, K at B04, B12, B20, B28, B36, B44 across 4 sigma stages for foreground peak-jerk
      tokens vs foreground singleton-anchor tokens vs static torii-gate background tokens.
  Probe 5 — Residual Stream Attribution (||Δh_attn|| vs ||Δh_mlp|| across all 50 blocks):
      Measures attention vs MLP residual update norms on threading foreground vs static background.
  Probe 6 — Counterfactual Block-by-Block Divergence Atlas (h_DeRoPE_gold - h_Normal, B00..B49):
      Matches noisy state x_t = (1-σ)z + σ·ε for z_gold (VAE(Pane C)) vs z_normal at σ=0.85, 0.55, 0.25
      with IDENTICAL noise ε; plots cos(h_gold, h_norm), relative diff, and PR_gold/PR_norm across all 50 blocks!

Outputs (under $DETANGLE_TURBO_OUT/exp70_h3_motion_xray/):
  - exp70_metrics.json
  - exp70_probe1_vae_ceiling.jpg       (1:1 visual proof: DeRoPE Gold vs VAE(Gold) vs Normal vs Exp65 Guide)
  - exp70_probe2_x0_birth_strip.jpg    (1:1 peak cartwheel x0_pred evolution across 8 denoising steps)
  - exp70_xray_dashboard.png           (6-panel quantitative scientific figure covering all 6 probes!)
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import sharpness_metrics  # noqa: E402
import exp63_h3_1pass_antispaghetti as e63  # noqa: E402

COMFY_ROOT = env_path("DETANGLE_COMFYUI")
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

import comfy.model_management as mm  # noqa: E402
import comfy.patcher_extension as pe  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import comfy_extras.nodes_custom_sampler as n_cs  # noqa: E402
from comfy_extras.nodes_minimax_h3 import _empty_av_latent  # noqa: E402
import folder_paths  # noqa: E402
import nodes as core_nodes  # noqa: E402


WIDTH = 832
HEIGHT = 480
LENGTH = 73
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def frame_to_token_map(n_frames: int) -> tuple[list[int], list[list[int]], list[int]]:
    """Map pixel frame idx -> latent token idx and token idx -> pixel frame list & slot size (1 or 4)."""
    f2t: list[int] = []
    t2f: list[list[int]] = []
    slot_sizes: list[int] = []
    k = 0
    f = 0
    while f < n_frames:
        sz = FRAME_PER_TOKEN[k % 5]
        flist = list(range(f, min(n_frames, f + sz)))
        t2f.append(flist)
        slot_sizes.append(sz)
        for _ in flist:
            f2t.append(k)
        f += sz
        k += 1
    return f2t, t2f, slot_sizes


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-8:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def participation_ratio(mat: torch.Tensor) -> float:
    """Compute effective rank / participation ratio (tr(S))^2 / tr(S^2) of [N, D] token features."""
    x = mat.float()
    x = x - x.mean(dim=0, keepdim=True)
    # Use Gram matrix [N, N] when N < D (huge speedup!)
    if x.shape[0] <= x.shape[1]:
        g = x @ x.T
    else:
        g = x.T @ x
    tr1 = float(torch.trace(g).item())
    tr2 = float((g * g).sum().item())
    if tr2 <= 1e-12:
        return 0.0
    return float((tr1 * tr1) / tr2)


def latent_spatial_hf(z_5d: torch.Tensor) -> np.ndarray:
    """Per-token spatial Laplacian RMS in latent space: z_5d is [1, C, T, H, W] -> [T]."""
    z = z_5d[0].float()  # [C, T, H, W]
    lap = (
        z[:, :, 2:, 1:-1] + z[:, :, :-2, 1:-1] + z[:, :, 1:-1, 2:] + z[:, :, 1:-1, :-2]
        - 4.0 * z[:, :, 1:-1, 1:-1]
    )
    return lap.pow(2).mean(dim=(0, 2, 3)).sqrt().cpu().numpy()


def unpack_video_from_packed(x_packed: torch.Tensor, v_shape: tuple[int, ...]) -> torch.Tensor:
    """Unpack video latent [1, 24, T, H, W] from ComfyUI's packed [B, 1, N_vid + N_aud] or NestedTensor."""
    if getattr(x_packed, "is_nested", False) and hasattr(x_packed, "tensors"):
        return x_packed.tensors[0]
    if x_packed.dim() == 5:
        return x_packed
    n_vid = int(np.prod(v_shape))
    return x_packed.reshape(-1)[:n_vid].view(*v_shape)


def build_bbox_token_mask(bbox_px: tuple[int, int, int, int], H_tok: int, W_tok: int) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks [H_tok, W_tok] for foreground (peak motion bbox) and static background (upper-left sky/torii)."""
    x0, y0, x1, y1 = bbox_px
    fg = np.zeros((H_tok, W_tok), dtype=bool)
    c0 = max(0, int(round(x0 * W_tok / WIDTH)))
    c1 = min(W_tok, max(c0 + 1, int(round(x1 * W_tok / WIDTH))))
    r0 = max(0, int(round(y0 * H_tok / HEIGHT)))
    r1 = min(H_tok, max(r0 + 1, int(round(y1 * H_tok / HEIGHT))))
    fg[r0:r1, c0:c1] = True

    # Static background: torii pillar / clouds on the left & right flanks outside fg
    bg = np.zeros((H_tok, W_tok), dtype=bool)
    bg[1:min(H_tok - 1, 7), 1:min(W_tok - 1, 6)] = True
    bg[1:min(H_tok - 1, 7), max(0, W_tok - 6):W_tok - 1] = True
    bg &= ~fg
    return fg, bg


@torch.no_grad()
def run_probe1_vae_ceiling(vvae, out_dir: Path, turbo_out: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor], tuple[int, int, int, int], list[int]]:
    print("\n=== PROBE 1: VAE Temporal Compression Ceiling (Zero DiT!) ===", flush=True)
    vae_enc = core_nodes.VAEEncode()
    vae_dec = core_nodes.VAEDecode()

    targets = [
        ("sw_base25_derope", "swordswoman_cartwheel", turbo_out / "exp33_h3_temporal_derope/videos/swordswoman_cartwheel_base_25s_derope.mp4"),
        ("sw_pika6_derope",  "swordswoman_cartwheel", turbo_out / "exp33_h3_temporal_derope/videos/swordswoman_cartwheel_pika_full_6s_derope.mp4"),
        ("kn_base25_derope", "knight_sword_arc",      turbo_out / "exp33_h3_temporal_derope/videos/knight_sword_arc_base_25s_derope.mp4"),
    ]
    sw_norm_mp4 = turbo_out / "exp65_h3_mini_jerk_guide/videos/base25s__swordswoman_cartwheel__ctrl_normal.mp4"
    sw_g65_mp4  = turbo_out / "exp65_h3_mini_jerk_guide/videos/base25s__swordswoman_cartwheel__guide_hidden_10.mp4"

    f2t, t2f, slot_sizes = frame_to_token_map(LENGTH)
    res: dict[str, Any] = {}
    encoded_latents: dict[str, torch.Tensor] = {}
    sw_bbox = (288, 112, 544, 368)
    sw_burst = [37, 39, 41, 43, 45, 47]
    sw_strip_rows: list[tuple[str, list[Image.Image]]] = []

    for tag, scene, mp4_path in targets:
        u8 = e63.read_mp4_frames(mp4_path, WIDTH, HEIGHT)[:LENGTH]
        if len(u8) < LENGTH:
            u8 = np.concatenate([u8, np.repeat(u8[-1:], LENGTH - len(u8), axis=0)], axis=0)
        peak_f, burst, bbox = e63.find_peak_burst_and_bbox(u8, count=6, step=2, crop_sz=256)
        if tag == "sw_base25_derope":
            sw_bbox = bbox
            sw_burst = burst
        imgs_t = torch.from_numpy(u8.astype(np.float32) / 255.0)
        t0 = time.perf_counter()
        lat = vae_enc.encode(vae=vvae, pixels=imgs_t)[0]["samples"]  # [1, 24, T_lat, H_lat, W_lat]
        rec_t = vae_dec.decode(vae=vvae, samples={"samples": lat})[0]
        dt = time.perf_counter() - t0
        rec_u8 = (rec_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        encoded_latents[tag] = lat.detach().cpu()

        orig_laps, rec_laps, orig_crops, rec_crops, psnrs = [], [], [], [], []
        for fi in range(LENGTH):
            im_o = Image.fromarray(u8[fi])
            im_r = Image.fromarray(rec_u8[fi])
            orig_laps.append(float(sharpness_metrics(im_o)["lap_rms"]))
            rec_laps.append(float(sharpness_metrics(im_r)["lap_rms"]))
            orig_crops.append(float(sharpness_metrics(im_o.crop(bbox))["lap_rms"]))
            rec_crops.append(float(sharpness_metrics(im_r.crop(bbox))["lap_rms"]))
            psnrs.append(psnr_u8(u8[fi], rec_u8[fi]))

        s1_idx = [fi for fi in range(LENGTH) if slot_sizes[f2t[fi]] == 1]
        s4_idx = [fi for fi in range(LENGTH) if slot_sizes[f2t[fi]] == 4]
        b_orig_c = float(np.mean([orig_crops[i] for i in burst]))
        b_rec_c  = float(np.mean([rec_crops[i] for i in burst]))
        res[tag] = {
            "scene": scene,
            "latent_shape": list(lat.shape),
            "vae_rt_s": round(dt, 2),
            "peak_frame": peak_f,
            "burst_frames": burst,
            "bbox": list(bbox),
            "singleton_1f_psnr": round(float(np.mean([psnrs[i] for i in s1_idx])), 2),
            "compressed_4f_psnr": round(float(np.mean([psnrs[i] for i in s4_idx])), 2),
            "singleton_1f_lap_retention": round(float(np.mean([rec_laps[i] for i in s1_idx]) / max(1e-5, np.mean([orig_laps[i] for i in s1_idx]))), 4),
            "compressed_4f_lap_retention": round(float(np.mean([rec_laps[i] for i in s4_idx]) / max(1e-5, np.mean([orig_laps[i] for i in s4_idx]))), 4),
            "burst_crop_orig_lap": round(b_orig_c, 3),
            "burst_crop_vae_rt_lap": round(b_rec_c, 3),
            "burst_crop_vae_retention": round(b_rec_c / max(1e-5, b_orig_c), 4),
            "per_frame_psnr": [round(x, 2) for x in psnrs],
            "per_frame_orig_crop_lap": [round(x, 2) for x in orig_crops],
            "per_frame_rec_crop_lap": [round(x, 2) for x in rec_crops],
            "latent_hf_per_token": [round(float(x), 4) for x in latent_spatial_hf(lat)],
        }
        print(
            f"  [VAE RT] {tag:18s} | z={tuple(lat.shape)} | 1f PSNR={res[tag]['singleton_1f_psnr']:.2f} vs 4f PSNR={res[tag]['compressed_4f_psnr']:.2f} "
            f"| Burst CropL {b_orig_c:.2f} -> {b_rec_c:.2f} ({100*res[tag]['burst_crop_vae_retention']:.1f}% retained!)",
            flush=True,
        )

        if tag in ("sw_base25_derope", "sw_pika6_derope"):
            # Include f34 (singleton 1f anchor right before cartwheel!) + 5 peak burst frames
            show_fs = [34, 39, 41, 43, 45, 51]
            lbl_o = f"{'Base25s' if 'base' in tag else 'Pika6s'} 2-Pass DeRoPE Gold\n(Sharpness Ceiling | CropL {b_orig_c:.1f})"
            lbl_r = f"VAE Encode->Decode (ZERO DiT!)\n1f PSNR {res[tag]['singleton_1f_psnr']:.1f} | 4f PSNR {res[tag]['compressed_4f_psnr']:.1f} | {100*res[tag]['burst_crop_vae_retention']:.0f}% CropL"
            sw_strip_rows.append((lbl_o, [Image.fromarray(u8[fi]).crop(sw_bbox) for fi in show_fs]))
            sw_strip_rows.append((lbl_r, [Image.fromarray(rec_u8[fi]).crop(sw_bbox) for fi in show_fs]))

    # Add Normal 1-Pass (Pane A) and Exp 65 Guide (Pane B) right below for true 1:1 visual comparison!
    show_fs = [34, 39, 41, 43, 45, 51]
    for lbl_p, mp4_p in (
        ("Normal 1-Pass Base 25s (Pane A)\n(Severe Threading — DiT Collapse!)", sw_norm_mp4),
        ("Exp 65 1-Pass 5.4MB Guide (Pane B)\n(B38+B44: Sword/Boot Solid, Torso Ghost)", sw_g65_mp4),
    ):
        if mp4_p.exists():
            u_cmp = e63.read_mp4_frames(mp4_p, WIDTH, HEIGHT)[:LENGTH]
            if len(u_cmp) < LENGTH:
                u_cmp = np.concatenate([u_cmp, np.repeat(u_cmp[-1:], LENGTH - len(u_cmp), axis=0)], axis=0)
            c_lap = float(np.mean([sharpness_metrics(Image.fromarray(u_cmp[fi]).crop(sw_bbox))["lap_rms"] for fi in sw_burst]))
            sw_strip_rows.append((f"{lbl_p}\nCropL {c_lap:.1f}", [Image.fromarray(u_cmp[fi]).crop(sw_bbox) for fi in show_fs]))

    col_lbls = [f"f{fi} ({'1f ANCHOR' if slot_sizes[f2t[fi]]==1 else '4f compr'})" for fi in show_fs]
    e63.save_strip_sheet(
        sw_strip_rows, col_lbls, out_dir / "exp70_probe1_vae_ceiling.jpg",
        "Exp 70 Probe 1 · 1:1 VAE Temporal Compression Ceiling vs DiT Threading (ZERO DiT VAE Round-Trip!)",
        tw=240, th=240,
    )
    return res, encoded_latents, sw_bbox, sw_burst


@torch.no_grad()
def run_probes_2_3_4_5(
    base_unshifted,
    vvae,
    cond,
    sig_base25: torch.Tensor,
    bbox_px: tuple[int, int, int, int],
    out_dir: Path,
) -> tuple[dict[str, Any], torch.Tensor, np.ndarray]:
    """Single Base 25s run instrumented with Probes 2, 3, 4, and 5 simultaneously (~42s total!)."""
    print("\n=== PROBES 2–5: Instrumented Base 25s Run (x0 Birth + Realness + 3D Attention + Residual Attr) ===", flush=True)
    lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
    v_shape = tuple(lat_init["samples"].tensors[0].shape)  # (1, 24, T_lat, H_lat, W_lat)
    T_lat, H_lat, W_lat = v_shape[2], v_shape[3], v_shape[4]
    H_tok, W_tok = H_lat // 2, W_lat // 2
    fg_mask_2d, bg_mask_2d = build_bbox_token_mask(bbox_px, H_tok, W_tok)
    fg_idx_local = np.flatnonzero(fg_mask_2d.reshape(-1))
    bg_idx_local = np.flatnonzero(bg_mask_2d.reshape(-1))
    print(f"  Grid: T_lat={T_lat}, H_tok={H_tok}, W_tok={W_tok} | FG query tokens/frame={len(fg_idx_local)}, BG={len(bg_idx_local)}", flush=True)

    f2t, t2f, slot_sizes = frame_to_token_map(LENGTH)
    t_peak = f2t[41]      # compressed 4f token covering peak cartwheel (f39-42)
    t_anchor = 10         # singleton 1f anchor right before cartwheel (f34)
    anchor_tokens = [k for k in range(T_lat) if k % 5 == 0]

    # Probe state containers
    probe_steps_attn = {4, 10, 16, 22}
    probe_steps_res  = {6, 12, 18}
    probe_blocks_attn = {4, 12, 20, 28, 36, 44}
    pr_blocks = {15, 30, 44}

    step_counter = {"idx": -1}
    x0_history: list[torch.Tensor] = []    # [25] CPU fp16 [1, 24, T, H, W]
    v_history: list[torch.Tensor] = []     # [25] CPU fp16 [1, 24, T, H, W]
    sigma_history: list[float] = []
    attn_logs: dict[str, dict[str, Any]] = {}
    res_logs: dict[int, dict[int, dict[str, float]]] = {s: {} for s in probe_steps_res}
    token_pr_logs: dict[int, dict[int, list[float]]] = {b: {} for b in pr_blocks}

    mp = base_unshifted.clone()
    dm = mp.model.diffusion_model

    # 1. DIFFUSION_MODEL wrapper to track step index & capture v_pred cleanly
    def dm_wrapper(executor, *args, **kwargs):
        x_in = args[0]
        ts = args[1]
        sigma_val = float(ts.flatten()[0].item()) / 1000.0
        # Map sigma_val to exact step index
        s_idx = int((sig_base25[:-1].to(ts.device) - sigma_val).abs().argmin().item())
        step_counter["idx"] = s_idx
        out = executor(*args, **kwargs)
        if len(v_history) <= s_idx:
            v_history.append(out[0].detach().to(torch.float16).cpu())
            sigma_history.append(round(sigma_val, 5))
        return out

    mp.add_wrapper(pe.WrappersMP.DIFFUSION_MODEL, dm_wrapper)

    # 2. Per-block patches for Probe 3 (PR), Probe 4 (3D Q·K^T X-Ray), Probe 5 (||Δh_attn|| vs ||Δh_mlp||)
    def make_xray_block(bi: int):
        block = dm.blocks[bi]
        attn_mod = block.attn

        def block_patch(args, extra):
            s_idx = step_counter["idx"]
            do_attn_xray = (bi in probe_blocks_attn) and (s_idx in probe_steps_attn)
            do_res_attr  = (s_idx in probe_steps_res)
            do_pr        = (bi in pr_blocks) and (s_idx in {6, 14, 21})

            if not (do_attn_xray or do_res_attr or do_pr):
                return extra["original_block"](args)

            layout = args["layout"]
            va, vb, T, H, W = e63._find_video_seg(layout)
            n_hw = H * W
            # Identify text segment span
            text_a, text_b = 0, 0
            for a, b, kind in layout.segments:
                if kind == "text":
                    text_a, text_b = a, b
                    break

            h_in = args["img"].clone() if do_res_attr else args["img"]
            attn_out_capture: dict[str, torch.Tensor] = {}

            def custom_attn(x_norm, rope_freqs=None, transformer_options={}):
                s_len = x_norm.shape[0]
                q, k, v = attn_mod.qkv_proj(x_norm).split(attn_mod.heads * attn_mod.head_dim, dim=-1)
                v = v.view(s_len, attn_mod.heads, attn_mod.head_dim)
                if rope_freqs is not None:
                    q = q.view(1, s_len, attn_mod.heads, attn_mod.head_dim)
                    k = k.view(1, s_len, attn_mod.heads, attn_mod.head_dim)
                    qw = mm.cast_to(attn_mod.q_norm.weight, device=x_norm.device)
                    kw = mm.cast_to(attn_mod.k_norm.weight, device=x_norm.device)
                    rot = rope_freqs.shape[-3] * 2
                    comfy.quant_ops.ck.rms_rope_split_half_(
                        q, k, rope_freqs, qw, kw, epsilon=attn_mod.q_norm.eps, rot_dim=rot
                    )
                    q = q[0]
                    k = k[0]
                else:
                    q = attn_mod.q_norm(q.view(s_len, attn_mod.heads, attn_mod.head_dim))
                    k = attn_mod.k_norm(k.view(s_len, attn_mod.heads, attn_mod.head_dim))

                # --- PROBE 4: Exact 3D Attention X-Ray on 3 query subsets ---
                if do_attn_xray:
                    scale = 1.0 / math.sqrt(attn_mod.head_dim)
                    k_h = k.transpose(0, 1).float()  # [heads, S, D]
                    # Build spatial coordinate lookup for video keys
                    ys_grid = torch.arange(H, device=x_norm.device, dtype=torch.float32).view(1, H, 1).expand(T, H, W).reshape(-1)
                    xs_grid = torch.arange(W, device=x_norm.device, dtype=torch.float32).view(1, 1, W).expand(T, H, W).reshape(-1)
                    ts_grid = torch.arange(T, device=x_norm.device, dtype=torch.float32).view(T, 1, 1).expand(T, H, W).reshape(-1)
                    anc_mask = torch.zeros(T * n_hw, device=x_norm.device, dtype=torch.bool)
                    for ak in anchor_tokens:
                        if ak < T:
                            anc_mask[ak * n_hw : (ak + 1) * n_hw] = True

                    q_sets = {
                        "fg_peak_4f":   (t_peak,   va + t_peak * n_hw + torch.from_numpy(fg_idx_local).to(x_norm.device)),
                        "fg_anchor_1f": (t_anchor, va + t_anchor * n_hw + torch.from_numpy(fg_idx_local).to(x_norm.device)),
                        "bg_static":    (t_peak,   va + t_peak * n_hw + torch.from_numpy(bg_idx_local).to(x_norm.device)),
                    }
                    entry_b: dict[str, Any] = {}
                    for qname, (qt, q_idx) in q_sets.items():
                        q_sub = q[q_idx].transpose(0, 1).float()  # [heads, Q, D]
                        logits = torch.bmm(q_sub, k_h.transpose(1, 2)) * scale  # [heads, Q, S]
                        probs = torch.softmax(logits, dim=-1)
                        # Entropy averaged over heads & query tokens
                        ent = float(-(probs * probs.clamp(min=1e-12).log()).sum(dim=-1).mean().item())
                        p_mean = probs.mean(dim=0)  # [Q, S]
                        w_text = float(p_mean[:, text_a:text_b].sum(dim=-1).mean().item())
                        p_vid = p_mean[:, va:vb]  # [Q, T*H*W]
                        w_vid_tot = float(p_vid.sum(dim=-1).mean().item())
                        p_vid_t = p_vid.view(-1, T, n_hw).sum(dim=-1)  # [Q, T]
                        w_self = float(p_vid_t[:, qt].mean().item())
                        nb_idx = [j for j in (qt - 1, qt + 1) if 0 <= j < T]
                        w_nb = float(p_vid_t[:, nb_idx].sum(dim=-1).mean().item()) if nb_idx else 0.0
                        dist_idx = [j for j in range(T) if abs(j - qt) >= 2]
                        w_dist = float(p_vid_t[:, dist_idx].sum(dim=-1).mean().item()) if dist_idx else 0.0
                        w_anc = float(p_vid[:, anc_mask].sum(dim=-1).mean().item())

                        # Spatial dispersion (std of attended (y,x) across neighbor frames t±1)
                        sp_stds = []
                        for j in nb_idx:
                            pj = p_vid[:, j * n_hw : (j + 1) * n_hw]  # [Q, H*W]
                            pj_norm = pj / pj.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                            yj = ys_grid[j * n_hw : (j + 1) * n_hw]
                            xj = xs_grid[j * n_hw : (j + 1) * n_hw]
                            my = (pj_norm * yj[None, :]).sum(dim=-1)
                            mx = (pj_norm * xj[None, :]).sum(dim=-1)
                            vy = (pj_norm * (yj[None, :] - my[:, None]).pow(2)).sum(dim=-1)
                            vx = (pj_norm * (xj[None, :] - mx[:, None]).pow(2)).sum(dim=-1)
                            sp_stds.append(float((vy + vx).sqrt().mean().item()))
                        entry_b[qname] = {
                            "entropy": round(ent, 3),
                            "w_text": round(w_text, 4),
                            "w_video": round(w_vid_tot, 4),
                            "w_self_dt0": round(w_self, 4),
                            "w_nb_dt1": round(w_nb, 4),
                            "w_dist_dt2p": round(w_dist, 4),
                            "w_singleton_anchors": round(w_anc, 4),
                            "nb_spatial_std_tok": round(float(np.mean(sp_stds)) if sp_stds else 0.0, 3),
                        }
                    attn_logs[f"s{s_idx:02d}_B{bi:02d}"] = entry_b

                from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
                q_c = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
                k_c = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
                v_c = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
                out = optimized_attention(
                    q_c, k_c, v_c, attn_mod.heads,
                    preferred_attention=attn_mod.comfy_attention, mask=None, skip_reshape=True,
                    transformer_options=transformer_options,
                )
                proj = attn_mod.out_proj(out.squeeze(0))
                if do_res_attr:
                    attn_out_capture["proj"] = proj[va:vb].detach().float()
                return proj

            if do_attn_xray or do_res_attr:
                new_args = dict(args)
                new_args["attention"] = custom_attn
                out_d = extra["original_block"](new_args)
            else:
                out_d = extra["original_block"](args)

            h_out = out_d["img"]
            if do_res_attr:
                # Reconstruct exact gated attn residual vs mlp residual on fg_peak vs bg_static!
                shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(args["t_emb"])
                # Find video segment mod_row
                v_row = None
                for a, b, row in args["mod_segments"]:
                    if a == va and b == vb:
                        v_row = row
                        break
                dh_tot = (h_out[va:vb] - h_in[va:vb]).float().view(T, n_hw, -1)
                if v_row is not None and "proj" in attn_out_capture:
                    g_msa = gate_msa[v_row].float()
                    dh_attn = (attn_out_capture["proj"] * g_msa).view(T, n_hw, -1)
                    dh_mlp = dh_tot - dh_attn
                else:
                    dh_attn = dh_tot * 0.5
                    dh_mlp = dh_tot * 0.5
                hv_out = h_out[va:vb].float().view(T, n_hw, -1)
                fg_t = torch.from_numpy(fg_idx_local).to(hv_out.device)
                bg_t = torch.from_numpy(bg_idx_local).to(hv_out.device)
                res_logs[s_idx][bi] = {
                    "fg_attn_norm": round(float(dh_attn[t_peak, fg_t].norm(dim=-1).mean().item()), 3),
                    "fg_mlp_norm":  round(float(dh_mlp[t_peak, fg_t].norm(dim=-1).mean().item()), 3),
                    "fg_h_norm":    round(float(hv_out[t_peak, fg_t].norm(dim=-1).mean().item()), 3),
                    "bg_attn_norm": round(float(dh_attn[t_peak, bg_t].norm(dim=-1).mean().item()), 3),
                    "bg_mlp_norm":  round(float(dh_mlp[t_peak, bg_t].norm(dim=-1).mean().item()), 3),
                    "bg_h_norm":    round(float(hv_out[t_peak, bg_t].norm(dim=-1).mean().item()), 3),
                }

            if do_pr:
                hv = h_out[va:vb].float().view(T, n_hw, -1)
                fg_t = torch.from_numpy(fg_idx_local).to(hv.device)
                token_pr_logs[bi][s_idx] = [round(participation_ratio(hv[t, fg_t]), 2) for t in range(T)]

            return out_d

        return block_patch

    for bi in range(50):
        mp.set_model_patch_replace(make_xray_block(bi), "dit", "double_block", bi)

    # 3. Sampler wrapper to capture exact denoised x0_pred at every step s=0..24
    base_sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    class _XRaySampler:
        def __init__(self, inner):
            self.inner = inner

        def max_denoise(self, model_wrap, sigmas):
            return self.inner.max_denoise(model_wrap, sigmas)

        def sample(self, model_wrap, sigmas, extra_args, callback, noise,
                   latent_image=None, denoise_mask=None, disable_pbar=False):
            def cb(i, denoised, x, total):
                x0_v = unpack_video_from_packed(denoised, v_shape)
                x0_history.append(x0_v.detach().to(torch.float16).cpu())
                if callback is not None:
                    callback(i, denoised, x, total)
            return self.inner.sample(model_wrap, sigmas, extra_args, cb, noise,
                                     latent_image, denoise_mask, disable_pbar)

    noise_obj = n_cs.RandomNoise.execute(noise_seed=e63.PROMPTS["swordswoman_cartwheel"]["seed"]).result[0]
    guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
        noise=noise_obj, guider=guider, sampler=_XRaySampler(base_sampler),
        sigmas=sig_base25, latent_image=lat_init,
    ).result
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"  Instrumented Base 25s finished in {dt:.1f}s | captured x0={len(x0_history)}, v={len(v_history)}", flush=True)

    z_normal_final = out_lat["samples"].tensors[0].detach().cpu()  # [1, 24, T_lat, H_lat, W_lat]

    # --- Compute Probe 2 (x0 Birth) & Probe 3 (1,4,4,4,4 Token Realness) metrics ---
    # Spatial foreground & background masks at latent resolution [H_lat, W_lat]
    fg_lat_mask, bg_lat_mask = build_bbox_token_mask(bbox_px, H_lat, W_lat)
    fg_lat_t = torch.from_numpy(fg_lat_mask)
    bg_lat_t = torch.from_numpy(bg_lat_mask)

    n_steps = len(x0_history)
    step_fg_wobble, step_bg_wobble = [], []
    step_fg_vcos, step_bg_vcos = [], []
    step_fg_hf, step_bg_hf = [], []
    token_vcos_mid = np.zeros(T_lat, dtype=np.float64)
    token_wobble_mid = np.zeros(T_lat, dtype=np.float64)
    mid_cnt = 0

    for s in range(n_steps):
        x0 = x0_history[s][0].float()  # [24, T, H, W]
        # Latent spatial HF on fg vs bg at peak token
        lap = (
            x0[:, :, 2:, 1:-1] + x0[:, :, :-2, 1:-1] + x0[:, :, 1:-1, 2:] + x0[:, :, 1:-1, :-2]
            - 4.0 * x0[:, :, 1:-1, 1:-1]
        )
        fg_i = fg_lat_t[1:-1, 1:-1]
        bg_i = bg_lat_t[1:-1, 1:-1]
        step_fg_hf.append(round(float(lap[:, t_peak][:, fg_i].pow(2).mean().sqrt().item()), 4))
        step_bg_hf.append(round(float(lap[:, t_peak][:, bg_i].pow(2).mean().sqrt().item()), 4))

        if s > 0:
            dx = (x0 - x0_history[s - 1][0].float())
            step_fg_wobble.append(round(float(dx[:, t_peak][:, fg_lat_t].pow(2).mean().sqrt().item()), 4))
            step_bg_wobble.append(round(float(dx[:, t_peak][:, bg_lat_t].pow(2).mean().sqrt().item()), 4))
            if s < len(v_history):
                v1 = v_history[s][0].float()
                v0 = v_history[s - 1][0].float()
                vf1 = v1[:, t_peak][:, fg_lat_t].reshape(-1)
                vf0 = v0[:, t_peak][:, fg_lat_t].reshape(-1)
                vb1 = v1[:, t_peak][:, bg_lat_t].reshape(-1)
                vb0 = v0[:, t_peak][:, bg_lat_t].reshape(-1)
                step_fg_vcos.append(round(float(F.cosine_similarity(vf1[None], vf0[None]).item()), 4))
                step_bg_vcos.append(round(float(F.cosine_similarity(vb1[None], vb0[None]).item()), 4))
                if 4 <= s <= 18:
                    mid_cnt += 1
                    for t in range(T_lat):
                        vt1 = v1[:, t][:, fg_lat_t].reshape(-1)
                        vt0 = v0[:, t][:, fg_lat_t].reshape(-1)
                        token_vcos_mid[t] += float(F.cosine_similarity(vt1[None], vt0[None]).item())
                        token_wobble_mid[t] += float(dx[:, t][:, fg_lat_t].pow(2).mean().sqrt().item())

    if mid_cnt > 0:
        token_vcos_mid /= mid_cnt
        token_wobble_mid /= mid_cnt

    # Decode 8 key x0_pred steps to render the "Birth of Threading" 1:1 filmstrip!
    vae_dec = core_nodes.VAEDecode()
    decode_steps = [2, 5, 8, 11, 14, 17, 20, 24]
    decode_steps = [s for s in decode_steps if s < n_steps]
    x0_filmstrip_rows: list[tuple[str, list[Image.Image]]] = []
    # 2 rows: peak 4f compressed frame (f41) vs singleton 1f anchor right before it (f34)
    row_f41, row_f34 = [], []
    x0_f41_laps, x0_f34_laps = [], []
    col_lbls_s = []
    for s in decode_steps:
        rec = vae_dec.decode(vae=vvae, samples={"samples": x0_history[s].to(torch.float32)})[0]
        u8 = (rec.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)[:LENGTH]
        im41 = Image.fromarray(u8[41]).crop(bbox_px)
        im34 = Image.fromarray(u8[34]).crop(bbox_px)
        l41 = float(sharpness_metrics(im41)["lap_rms"])
        l34 = float(sharpness_metrics(im34)["lap_rms"])
        row_f41.append(im41)
        row_f34.append(im34)
        x0_f41_laps.append(round(l41, 2))
        x0_f34_laps.append(round(l34, 2))
        sv = sigma_history[s] if s < len(sigma_history) else 0.0
        col_lbls_s.append(f"s{s:02d} (σ={sv:.2f})\nf41:{l41:.1f} f34:{l34:.1f}")
        if s == decode_steps[-1]:
            final_u8 = u8
    x0_filmstrip_rows.append(("Peak Cartwheel f41 (4f Compressed)\nx0_pred 1:1 Evolution", row_f41))
    x0_filmstrip_rows.append(("Anchor Frame f34 (1f Singleton)\nx0_pred 1:1 Evolution", row_f34))
    e63.save_strip_sheet(
        x0_filmstrip_rows, col_lbls_s, out_dir / "exp70_probe2_x0_birth_strip.jpg",
        "Exp 70 Probe 2 · Birth of Threading: Step-by-Step x0_pred (4f Compressed f41 vs 1f Singleton f34)",
        tw=210, th=210,
    )

    # Probe 3 per-token summary
    z_norm_hf = latent_spatial_hf(z_normal_final)
    z_norm_l2 = z_normal_final[0].float().pow(2).mean(dim=(0, 2, 3)).sqrt().numpy()
    decoded_per_token_lap = []
    for t in range(T_lat):
        fls = t2f[t] if t < len(t2f) else [LENGTH - 1]
        decoded_per_token_lap.append(round(float(np.mean([sharpness_metrics(Image.fromarray(final_u8[fi]).crop(bbox_px))["lap_rms"] for fi in fls])), 2))

    probe2345 = {
        "wall_s": round(dt, 2),
        "v_shape": list(v_shape),
        "t_peak": t_peak,
        "t_anchor": t_anchor,
        "sigmas": sigma_history,
        "probe2_x0_birth": {
            "decode_steps": decode_steps,
            "f41_crop_lap_by_step": x0_f41_laps,
            "f34_crop_lap_by_step": x0_f34_laps,
            "step_fg_wobble": step_fg_wobble,
            "step_bg_wobble": step_bg_wobble,
            "step_fg_vcos": step_fg_vcos,
            "step_bg_vcos": step_bg_vcos,
            "step_fg_latent_hf": step_fg_hf,
            "step_bg_latent_hf": step_bg_hf,
        },
        "probe3_token_realness": {
            "slot_sizes": slot_sizes[:T_lat],
            "latent_hf": [round(float(x), 4) for x in z_norm_hf],
            "latent_l2": [round(float(x), 4) for x in z_norm_l2],
            "decoded_fg_crop_lap": decoded_per_token_lap,
            "mid_step_fg_vcos": [round(float(x), 4) for x in token_vcos_mid],
            "mid_step_fg_wobble": [round(float(x), 4) for x in token_wobble_mid],
            "pr_by_block_step": {f"B{b:02d}": {f"s{s:02d}": vals for s, vals in sd.items()} for b, sd in token_pr_logs.items()},
        },
        "probe4_attention_xray": attn_logs,
        "probe5_residual_attr": {f"s{s:02d}": {f"B{b:02d}": v for b, v in sorted(bd.items())} for s, bd in res_logs.items()},
    }
    return probe2345, z_normal_final, final_u8


@torch.no_grad()
def run_probe6_counterfactual_blocks(
    base_unshifted,
    cond,
    z_gold: torch.Tensor,
    z_normal: torch.Tensor,
    bbox_px: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Counterfactual Block-by-Block Divergence: h_DeRoPE_gold vs h_Normal across ALL 50 blocks at 3 sigmas!"""
    print("\n=== PROBE 6: Counterfactual Block-by-Block Divergence (h_DeRoPE_gold vs h_Normal, B00..B49) ===", flush=True)
    lat_init, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
    aud_zero = lat_init["samples"].tensors[1]
    T_lat, H_lat, W_lat = z_normal.shape[2], z_normal.shape[3], z_normal.shape[4]
    H_tok, W_tok = H_lat // 2, W_lat // 2
    fg_mask_2d, bg_mask_2d = build_bbox_token_mask(bbox_px, H_tok, W_tok)
    fg_idx_local = torch.from_numpy(np.flatnonzero(fg_mask_2d.reshape(-1)))
    bg_idx_local = torch.from_numpy(np.flatnonzero(bg_mask_2d.reshape(-1)))

    # Burst tokens t=11..14 (f35..50 covering full cartwheel!)
    burst_t = [11, 12, 13, 14]
    zg = z_gold.float()
    zn = z_normal.float()
    assert zg.shape == zn.shape, f"Shape mismatch z_gold {zg.shape} vs z_normal {zn.shape}"
    sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]

    def forward_capture_blocks(z_clean: torch.Tensor, sigma_val: float) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Run exact 1-step ComfyUI SamplerCustomAdvanced at sigma_val with fixed seed 999123, capturing all 50 blocks."""
        caps: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        mp = base_unshifted.clone()

        def make_cap(bi: int):
            def fn(args, extra):
                out = extra["original_block"](args)
                h = out["img"]
                va, vb, T, H, W = e63._find_video_seg(args["layout"])
                hv = h[va:vb].view(T, H * W, -1)
                fg_dev = fg_idx_local.to(hv.device)
                bg_dev = bg_idx_local.to(hv.device)
                h_fg = hv[burst_t][:, fg_dev].reshape(-1, hv.shape[-1]).detach().float().cpu()
                h_bg = hv[burst_t][:, bg_dev].reshape(-1, hv.shape[-1]).detach().float().cpu()
                caps[bi] = (h_fg, h_bg)
                return out
            return fn

        for bi in range(50):
            mp.set_model_patch_replace(make_cap(bi), "dit", "double_block", bi)

        lat_in = {"samples": comfy.nested_tensor.NestedTensor((z_clean.detach().cpu().to(torch.float32), aud_zero.detach().cpu().to(torch.float32)))}
        noise_obj = n_cs.RandomNoise.execute(noise_seed=999123).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sig_1step = torch.tensor([sigma_val, 0.0], dtype=torch.float32)
        _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sig_1step, latent_image=lat_in,
        ).result
        return caps

    out_p6: dict[str, Any] = {}
    for s_val in (0.85, 0.55, 0.25):
        t0 = time.perf_counter()
        cap_g = forward_capture_blocks(zg, s_val)
        cap_n = forward_capture_blocks(zn, s_val)
        dt = time.perf_counter() - t0

        fg_cos, bg_cos, fg_rel, bg_rel, fg_pr_g, fg_pr_n = [], [], [], [], [], []
        for bi in range(50):
            hg_f, hg_b = cap_g[bi]
            hn_f, hn_b = cap_n[bi]
            fg_cos.append(round(float(F.cosine_similarity(hg_f, hn_f, dim=-1).mean().item()), 4))
            bg_cos.append(round(float(F.cosine_similarity(hg_b, hn_b, dim=-1).mean().item()), 4))
            fg_rel.append(round(float((hg_f - hn_f).norm(dim=-1).mean().item() / max(1e-5, hg_f.norm(dim=-1).mean().item())), 4))
            bg_rel.append(round(float((hg_b - hn_b).norm(dim=-1).mean().item() / max(1e-5, hg_b.norm(dim=-1).mean().item())), 4))
            fg_pr_g.append(round(participation_ratio(hg_f), 2))
            fg_pr_n.append(round(participation_ratio(hn_f), 2))
        sk = f"sigma_{s_val:.2f}"
        out_p6[sk] = {
            "wall_s": round(dt, 2),
            "fg_cos": fg_cos,
            "bg_cos": bg_cos,
            "fg_rel_diff": fg_rel,
            "bg_rel_diff": bg_rel,
            "fg_pr_gold": fg_pr_g,
            "fg_pr_norm": fg_pr_n,
        }
        # Find where FG divergence spikes relative to BG!
        gap = [fg_rel[b] - bg_rel[b] for b in range(50)]
        peak_b = int(np.argmax(gap))
        print(
            f"  [Probe 6 σ={s_val:.2f}] ({dt:.1f}s) | FG rel_diff B00={fg_rel[0]:.3f}, B10={fg_rel[10]:.3f}, B20={fg_rel[20]:.3f}, "
            f"B30={fg_rel[30]:.3f}, B40={fg_rel[40]:.3f}, B49={fg_rel[49]:.3f} | Peak FG-BG gap @ B{peak_b:02d} ({gap[peak_b]:.3f})",
            flush=True,
        )
    return out_p6


def plot_xray_dashboard(metrics: dict[str, Any], out_png: Path) -> None:
    """Build a crisp 6-panel dark-theme scientific figure summarizing all 6 X-Ray probes."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(21, 11.5), dpi=135)
    fig.patch.set_facecolor("#0f1116")
    for ax in axes.flat:
        ax.set_facecolor("#161922")
        ax.grid(alpha=0.22, linestyle="--")

    # Panel 1: Probe 1 — VAE Compression Ceiling (Per-Frame PSNR & CropL Retention by 1f vs 4f Slot!)
    ax = axes[0, 0]
    p1 = metrics["probe1_vae_ceiling"]["sw_base25_derope"]
    xs = np.arange(LENGTH)
    f2t, _, slot_sizes = frame_to_token_map(LENGTH)
    is_1f = np.array([slot_sizes[f2t[i]] == 1 for i in range(LENGTH)])
    psnrs = np.array(p1["per_frame_psnr"])
    ax.plot(xs, psnrs, color="#56ccf2", lw=1.6, label="VAE Encode->Decode PSNR")
    ax.scatter(xs[is_1f], psnrs[is_1f], color="#f2c94c", s=45, zorder=5, label=f"1f Singleton Anchors ({p1['singleton_1f_psnr']:.1f} dB)")
    ax.axvspan(p1["burst_frames"][0], p1["burst_frames"][-1], color="#eb5757", alpha=0.18, label="Peak Cartwheel Burst")
    ax.set_title(f"Probe 1 · VAE Ceiling (Zero DiT!)\nBurst CropL Retention: {100*p1['burst_crop_vae_retention']:.1f}% ({p1['burst_crop_orig_lap']:.1f}→{p1['burst_crop_vae_rt_lap']:.1f})", fontsize=10.5, color="#f2c94c")
    ax.set_xlabel("Pixel Frame (0..72)")
    ax.set_ylabel("PSNR (dB)")
    ax.legend(fontsize=8, loc="lower left")

    # Panel 2: Probe 2 — Step-by-Step x0_pred Commitment & Sharpness Evolution
    ax = axes[0, 1]
    p2 = metrics["probe2345"]["probe2_x0_birth"]
    s_w = np.arange(1, len(p2["step_fg_wobble"]) + 1)
    ax.plot(s_w, p2["step_fg_wobble"], color="#eb5757", lw=2.0, label="FG Peak-Jerk ||Δx0|| Wobble")
    ax.plot(s_w, p2["step_bg_wobble"], color="#6fcf97", lw=1.8, linestyle="--", label="BG Static Torii ||Δx0||")
    ax2 = ax.twinx()
    ax2.plot(p2["decode_steps"], p2["f41_crop_lap_by_step"], "o-", color="#f2c94c", lw=2.0, label="f41 (4f) Decoded CropL")
    ax2.plot(p2["decode_steps"], p2["f34_crop_lap_by_step"], "s--", color="#bb6bd9", lw=1.8, label="f34 (1f) Decoded CropL")
    ax.set_title("Probe 2 · Birth of Threading (Base 25s)\nFG Wobble vs Decoded x0_pred Sharpness", fontsize=10.5, color="#f2c94c")
    ax.set_xlabel("Denoising Step (0=Pure Noise → 24=Final)")
    ax.set_ylabel("Latent ||Δx0|| Wobble")
    ax2.set_ylabel("Decoded 1:1 Crop LapRMS")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper left")

    # Panel 3: Probe 3 — (1,4,4,4,4) Token Realness & Phase Beat
    ax = axes[0, 2]
    p3 = metrics["probe2345"]["probe3_token_realness"]
    T_lat = len(p3["slot_sizes"])
    ts = np.arange(T_lat)
    is_anc = np.array([sz == 1 for sz in p3["slot_sizes"]])
    ax.bar(ts[~is_anc], np.array(p3["decoded_fg_crop_lap"])[~is_anc], color="#4f86c6", alpha=0.8, label="4f Compressed Token CropL")
    ax.bar(ts[is_anc], np.array(p3["decoded_fg_crop_lap"])[is_anc], color="#f2c94c", alpha=0.95, label="1f Singleton Anchor CropL (k%5==0)")
    ax3 = ax.twinx()
    ax3.plot(ts, p3["mid_step_fg_vcos"], "o-", color="#eb5757", lw=2.0, label="Mid-Step v_pred Cos Stability")
    ax.set_title("Probe 3 · (1,4,4,4,4) Token 'Realness' Scanner\n1f Anchors vs 4f Compressed + Velocity Commitment", fontsize=10.5, color="#f2c94c")
    ax.set_xlabel("Latent Token Index t (0..21)")
    ax.set_ylabel("Decoded FG Crop LapRMS")
    ax3.set_ylabel("Velocity Commitment cos(v_s, v_{s-1})")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.5, loc="lower left")

    # Panel 4: Probe 4 — 3D Self-Attention X-Ray (Entropy & Temporal Mass Split at s10 mid-commit!)
    ax = axes[1, 0]
    p4 = metrics["probe2345"]["probe4_attention_xray"]
    blks = [4, 12, 20, 28, 36, 44]
    for qk, col, lbl in (
        ("fg_peak_4f",   "#eb5757", "FG Peak 4f (Threading)"),
        ("fg_anchor_1f", "#f2c94c", "FG Anchor 1f (Crisp)"),
        ("bg_static",    "#6fcf97", "BG Static Torii"),
    ):
        ents = [p4.get(f"s10_B{b:02d}", {}).get(qk, {}).get("entropy", 0.0) for b in blks]
        ax.plot(blks, ents, "o-", color=col, lw=2.0, label=f"{lbl} Entropy")
    ax4 = ax.twinx()
    sp_fg = [p4.get(f"s10_B{b:02d}", {}).get("fg_peak_4f", {}).get("nb_spatial_std_tok", 0.0) for b in blks]
    sp_bg = [p4.get(f"s10_B{b:02d}", {}).get("bg_static", {}).get("nb_spatial_std_tok", 0.0) for b in blks]
    ax4.plot(blks, sp_fg, "s--", color="#ff9f43", lw=1.6, label="FG Neighbor Spatial Fan-Out (tok)")
    ax4.plot(blks, sp_bg, "s:", color="#56ccf2", lw=1.5, label="BG Neighbor Spatial Fan-Out (tok)")
    ax.set_title("Probe 4 · 3D Attention X-Ray @ Step 10 (Mid-Commit)\nAttention Entropy & Neighbor Spatial Fan-Out", fontsize=10.5, color="#f2c94c")
    ax.set_xlabel("DiT Block Index")
    ax.set_ylabel("Attention Entropy (nats)")
    ax4.set_ylabel("Neighbor Δt=±1 Spatial Spread (tokens)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax4.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="best")

    # Panel 5: Probe 5 — Residual Stream Attribution (||Δh_attn|| vs ||Δh_mlp|| @ s12)
    ax = axes[1, 1]
    p5 = metrics["probe2345"]["probe5_residual_attr"].get("s12", {})
    b50 = np.arange(50)
    fg_a = [p5.get(f"B{b:02d}", {}).get("fg_attn_norm", 0.0) for b in b50]
    fg_m = [p5.get(f"B{b:02d}", {}).get("fg_mlp_norm", 0.0) for b in b50]
    bg_a = [p5.get(f"B{b:02d}", {}).get("bg_attn_norm", 0.0) for b in b50]
    bg_m = [p5.get(f"B{b:02d}", {}).get("bg_mlp_norm", 0.0) for b in b50]
    ax.plot(b50, fg_a, color="#eb5757", lw=2.0, label="FG ||Δh_attn||")
    ax.plot(b50, fg_m, color="#f2c94c", lw=2.0, label="FG ||Δh_mlp||")
    ax.plot(b50, bg_a, color="#56ccf2", lw=1.5, linestyle="--", label="BG ||Δh_attn||")
    ax.plot(b50, bg_m, color="#6fcf97", lw=1.5, linestyle="--", label="BG ||Δh_mlp||")
    ax.set_title("Probe 5 · Residual Stream Attribution @ Step 12\nAttention vs MLP Update Norms (FG Threading vs BG)", fontsize=10.5, color="#f2c94c")
    ax.set_xlabel("DiT Block Index (0..49)")
    ax.set_ylabel("L2 Update Norm")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 6: Probe 6 — Counterfactual Block Divergence (h_DeRoPE_gold vs h_Normal, B00..B49!)
    ax = axes[1, 2]
    p6 = metrics["probe6_counterfactual_blocks"]
    for sk, col in (("sigma_0.85", "#f2c94c"), ("sigma_0.55", "#eb5757"), ("sigma_0.25", "#56ccf2")):
        d = p6[sk]
        ax.plot(b50, d["fg_rel_diff"], color=col, lw=2.1, label=f"{sk} FG ||h_DeRoPE−h_Norm||/||h||")
        ax.plot(b50, d["bg_rel_diff"], color=col, lw=1.2, linestyle=":", alpha=0.7, label=f"{sk} BG (ref)")
    ax.axvspan(38, 44, color="#bb6bd9", alpha=0.18, label="Exp 65 Guide Window (B38–B44)")
    ax.set_title("Probe 6 · Counterfactual Divergence (h_DeRoPE vs h_Normal)\nPinpointing Exact First Block b_commit Where Anatomy Splits!", fontsize=10.5, color="#f2c94c")
    ax.set_xlabel("DiT Block Index (0..49)")
    ax.set_ylabel("Relative Hidden Divergence")
    ax.legend(fontsize=7.2, loc="upper left")

    fig.suptitle("Exp 70 · MiniMax-H3 Inference-Time Motion X-Ray Microscope (Why Fast Motion Threads Out on 4× Compressed Tokens)", fontsize=14, color="#ffffff", fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp70_h3_motion_xray"
    out_dir.mkdir(parents=True, exist_ok=True)

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    print(f"[SYS] Start Exp 70 Motion X-Ray | MemAvailable = {e63.check_ram_gb():.1f} GiB", flush=True)
    render_mod, _ = e63.load_mainodes_dials_and_render(COMFY_ROOT)

    cond_path = turbo_out / "exp63_h3_1pass_antispaghetti/cond_cache/swordswoman_cartwheel.pt"
    assert cond_path.exists(), f"Missing cached cond: {cond_path}"
    cond = torch.load(cond_path, map_location="cpu", weights_only=False)

    unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))

    # --- PROBE 1 (VAE Ceiling, Zero DiT) ---
    p1_res, enc_latents, sw_bbox, sw_burst = run_probe1_vae_ceiling(vvae, out_dir, turbo_out)

    # Load MiniMax-H3 FL2VA (int8_convrot) strictly on GPU 1
    base_unshifted = comfy.sd.load_diffusion_model(unet_path)
    ms_base = base_unshifted.get_model_object("model_sampling")
    sig_base25 = render_mod.stage_sigmas(ms_base, "simple", "", 25)

    # --- PROBES 2–5 (Instrumented Base 25s Run) ---
    p2345_res, z_normal_final, _final_u8 = run_probes_2_3_4_5(
        base_unshifted, vvae, cond, sig_base25, sw_bbox, out_dir,
    )

    # --- PROBE 6 (Counterfactual Block Divergence: h_DeRoPE_gold vs h_Normal) ---
    p6_res = run_probe6_counterfactual_blocks(
        base_unshifted, cond, enc_latents["sw_base25_derope"], z_normal_final, sw_bbox,
    )

    metrics = {
        "exp": "exp70_h3_motion_xray",
        "elapsed_s": round(time.perf_counter() - t0_all, 1),
        "probe1_vae_ceiling": p1_res,
        "probe2345": p2345_res,
        "probe6_counterfactual_blocks": p6_res,
    }
    (out_dir / "exp70_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_xray_dashboard(metrics, out_dir / "exp70_xray_dashboard.png")

    print(f"\n=== EXP 70 COMPLETE in {metrics['elapsed_s']}s | MemAvailable = {e63.check_ram_gb():.1f} GiB ===", flush=True)
    print("Saved:", out_dir / "exp70_xray_dashboard.png", flush=True)


if __name__ == "__main__":
    main()
