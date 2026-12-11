#!/usr/bin/env python3
"""Exp 29 (Q28): MiniMax-H3 Anti-Distillation Geometry (`Training Adapter v1` vs 768p Turbo Suite MI)
+ Live Native HD 768p (`1280x720`, 39-Frame) MiniMax-H3 Video Benchmark!

Part A — Exact Signed Spectral MI Across 6 MiniMax-H3 Adapters (0 sampling, GPU thin-QR):
  1. `lx2v_480p_4s`      : `minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors` (reference)
  2. `lx2v_768p_v10_4s`  : `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors` (1,956 MB R128)
  3. `lx2v_768p_v11_adp` : `minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_resized_avg_rank_28_bf16.safetensors` (adaptive rank!)
  4. `lx2v_768p_sla_4s`  : `minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_comfyui_bf16.safetensors` (1,956 MB SLA)
  5. `comm_v4_step600`   : `minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors` (620 MB R64)
  6. `train_adapter_v1`  : `minimax_h3_training_adapter_v1.safetensors` (155 MB R16 Ostris De-Distill Training Adapter!)

  Measures per block (B00..B49):
    - Effective Rank `PR`, Rank-1 energy `E@r1`, stored rank per block (revealing adaptive rank allocation in v1.1!),
      Frobenius norm `||dW||_F`, AND exact **signed Frobenius alignment** `cos_F(dW_adapter, dW_480p_4s)` in [-1, +1]
      (directly testing whether an anti-distill training adapter opposes the B28-49 Turbo circuit with negative cosine!).

Part B — Live Native HD `1280x720` (720p/768p) 39-Frame MiniMax-H3 Video Benchmark (`clockmaker_vid`, `knight_vid`):
  4 arms x 3 seeds (`6001..6003`) x 2 prompts = 24 HD 39-frame clips:
    1. `hd_full_1956MB_4s`   : Full 1,956 MB `v1.0_768p` (4 NFEs)
    2. `hd_r1_3.9MB_M0_4s`   : 3.91 MB Rank-1 `B28-49` `M=0` (500x smaller, 4 NFEs, live shipped `MAIDialTurboUnclamp`)
    3. `hd_graft_5s_lx8s`    : 5s HD Quality Graft (`3.91 MB 768p R1 M=0` -> `21 MB LX2V 8s R4`, 5 NFEs)
    4. `hd_graft_5s_basin`   : 5s HD Quality Graft + Zero-Shot 480p-Compiled Basin Auto-Spread (`h3_b36_40_44`, `space="spatial"`)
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
from aiohttp import web
from PIL import Image, ImageDraw
from safetensors import safe_open

from metrics import (
    DinoScorer,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


VID_PROMPTS = [
    (
        "clockmaker_vid",
        "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit "
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers, warm dust motes drifting "
        "in afternoon sunbeams, 35mm documentary camera.",
    ),
    (
        "knight_vid",
        "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn as shafts of "
        "golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly.",
    ),
]
PROJS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
WIDTH, HEIGHT, LENGTH = 1280, 720, 39
SEEDS = [6001, 6002, 6003]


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


def _load_ba_gpu(f, pfx: str, dev: torch.device):
    ka = f"{pfx}.lora_A.weight"
    kb = f"{pfx}.lora_B.weight"
    if ka not in f.keys() or kb not in f.keys():
        return None
    A = f.get_tensor(ka).to(device=dev, dtype=torch.float32)  # [r, d_in]
    B = f.get_tensor(kb).to(device=dev, dtype=torch.float32)  # [d_out, r]
    r = int(A.shape[0])
    kal = f"{pfx}.alpha"
    scale = float(f.get_tensor(kal).item()) / max(r, 1) if kal in f.keys() else 1.0
    return B * scale, A, r


def _thin_qr_stats_and_top1(B: torch.Tensor, A: torch.Tensor):
    Qb, Rb = torch.linalg.qr(B, mode="reduced")
    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
    U, sv, Vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
    e = sv.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-20:
        return 0.0, 0.0, 0.0, 0.0, None, None
    pr = float((tot * tot) / (e.pow(2).sum().item() + 1e-30))
    er1 = float(e[0].item() / tot)
    er4 = float(e[: min(4, len(e))].sum().item() / tot)
    frob = math.sqrt(tot)
    u1 = Qb @ U[:, 0]
    v1 = Qa @ Vh[0]
    return pr, er1, er4, frob, u1, v1


def _signed_frob_cos(B1: torch.Tensor, A1: torch.Tensor, B2: torch.Tensor, A2: torch.Tensor) -> float:
    # Exact <B1 A1, B2 A2>_F / (||B1 A1||_F ||B2 A2||_F) in O(r^2 d), zero dense allocation!
    gb = B1.T @ B2          # [r1, r2]
    ga = A1 @ A2.T          # [r1, r2]
    ip = float((gb * ga).sum().item())
    n1 = float(((B1.T @ B1) * (A1 @ A1.T)).sum().clamp_min(1e-30).sqrt().item())
    n2 = float(((B2.T @ B2) * (A2 @ A2.T)).sum().clamp_min(1e-30).sqrt().item())
    return ip / max(n1 * n2, 1e-30)


def save_ws_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 340, th: int = 192):
    pad, lw, top = 8, 260, 44
    W = lw + len(col_labels) * (tw + pad) + pad
    H = top + len(rows) * (th + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 18, 20))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 8), title, fill=(240, 240, 245))
    for ci, lbl in enumerate(col_labels):
        dr.text((lw + ci * (tw + pad) + 4, top - 16), lbl, fill=(190, 195, 205))
    for ri, (rl, ims) in enumerate(zip(row_labels, rows)):
        y = top + ri * (th + pad)
        dr.text((8, y + th // 2 - 8), rl, fill=(235, 235, 240))
        for ci, im in enumerate(ims):
            canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (lw + ci * (tw + pad), y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp29_h3_anti_distill_768p"
    tiles_dir = out_root / "tiles"
    out_root.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda:0")

    # =========================================================================
    # PART A: Exact Signed Spectral MI Across 6 MiniMax-H3 Adapters
    # =========================================================================
    print("\n================ PART A: ANTI-DISTILLATION & 768p TURBO SUITE SIGNED MI ================")
    t_mi = time.time()
    adapters = [
        ("lx2v_480p_4s", "480p LightX2V 4s v0.1 (Ref)", models_root / "loras/minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"),
        ("lx2v_768p_v10_4s", "768p LightX2V 4s v1.0 (1.96 GB R128)", models_root / "loras/minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
        ("lx2v_768p_v11_adp", "768p LightX2V 4s v1.1 (Adaptive R28)", models_root / "loras/minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.1_768p_comfyui_resized_avg_rank_28_bf16.safetensors"),
        ("lx2v_768p_sla_4s", "768p LightX2V 4s v0.1 SLA (1.96 GB)", models_root / "loras/minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_comfyui_bf16.safetensors"),
        ("comm_v4_step600", "Community v4_step600 (620 MB R64)", models_root / "loras/minimax_h3-lightx2v/minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"),
        ("train_adapter_v1", "Training Adapter v1 (155 MB R16 De-Distill)", models_root / "loras/training_adapters/minimax_h3_training_adapter_v1.safetensors"),
    ]

    mi_blocks = {tag: {"pr": [], "er1": [], "frob": [], "rank": [], "cos_ref": [], "v1_cos": [], "u1_cos": []} for tag, _, _ in adapters}
    ref_path = adapters[0][2]

    with torch.no_grad():
        # Cache ref top-1 (u1, v1) on GPU for instant detector alignment checks
        ref_top1 = {}
        with safe_open(str(ref_path), framework="pt", device="cpu") as fref:
            for b in range(50):
                for prj in PROJS:
                    pfx = f"diffusion_model.blocks.{b}.{prj}"
                    ref = _load_ba_gpu(fref, pfx, dev)
                    if ref is not None:
                        _, _, _, _, u1r, v1r = _thin_qr_stats_and_top1(ref[0], ref[1])
                        ref_top1[(b, prj)] = (u1r, v1r)

        for tag, lbl, p in adapters:
            with safe_open(str(ref_path), framework="pt", device="cpu") as fref, \
                 safe_open(str(p), framework="pt", device="cpu") as fcur:
                for b in range(50):
                    prs, er1s, frobs, rks, coss, v1cs, u1cs = [], [], [], [], [], [], []
                    for prj in PROJS:
                        pfx = f"diffusion_model.blocks.{b}.{prj}"
                        cur = _load_ba_gpu(fcur, pfx, dev)
                        if cur is None:
                            continue
                        Bc, Ac, rc = cur
                        pr, er1, _, fr, u1c, v1c = _thin_qr_stats_and_top1(Bc, Ac)
                        prs.append(pr); er1s.append(er1); frobs.append(fr); rks.append(rc)
                        if tag == "lx2v_480p_4s":
                            coss.append(1.0); v1cs.append(1.0); u1cs.append(1.0)
                        else:
                            ref = _load_ba_gpu(fref, pfx, dev)
                            if ref is not None:
                                coss.append(_signed_frob_cos(Bc, Ac, ref[0], ref[1]))
                            if (b, prj) in ref_top1 and v1c is not None:
                                u1r, v1r = ref_top1[(b, prj)]
                                v1cs.append(abs(float((v1c @ v1r).item())))
                                u1cs.append(abs(float((u1c @ u1r).item())))
                    mi_blocks[tag]["pr"].append(round(float(np.mean(prs)), 3))
                    mi_blocks[tag]["er1"].append(round(float(np.mean(er1s)), 4))
                    mi_blocks[tag]["frob"].append(round(float(np.mean(frobs)), 4))
                    mi_blocks[tag]["rank"].append(round(float(np.mean(rks)), 2))
                    mi_blocks[tag]["cos_ref"].append(round(float(np.mean(coss)) if coss else 0.0, 4))
                    mi_blocks[tag]["v1_cos"].append(round(float(np.mean(v1cs)) if v1cs else 0.0, 4))
                    mi_blocks[tag]["u1_cos"].append(round(float(np.mean(u1cs)) if u1cs else 0.0, 4))

            ep = np.mean(mi_blocks[tag]["pr"][:25])
            lp = np.mean(mi_blocks[tag]["pr"][28:])
            le1 = np.mean(mi_blocks[tag]["er1"][28:]) * 100.0
            ec = np.mean(mi_blocks[tag]["cos_ref"][:25])
            lc = np.mean(mi_blocks[tag]["cos_ref"][28:])
            lv1 = np.mean(mi_blocks[tag]["v1_cos"][28:])
            lu1 = np.mean(mi_blocks[tag]["u1_cos"][28:])
            er = np.mean(mi_blocks[tag]["rank"][:25])
            lr = np.mean(mi_blocks[tag]["rank"][28:])
            ef = np.mean(mi_blocks[tag]["frob"][:25])
            lf = np.mean(mi_blocks[tag]["frob"][28:])
            print(
                f"  [{tag:18s}] PR: {ep:5.2f}->{lp:5.2f} (E@r1={le1:4.1f}%) | rk={er:5.1f}->{lr:5.1f} | "
                f"||dW||={ef:.2f}->{lf:.2f} | cos_F={ec:+.3f}->{lc:+.3f} | late |v1|={lv1:.3f} |u1|={lu1:.3f}"
            )
        del ref_top1
        torch.cuda.empty_cache()
    print(f"Completed 6-adapter 50-block signed MI in {time.time() - t_mi:.1f}s")

    # Plot 3-panel publication MI chart
    xs = np.arange(50)
    colors = {
        "lx2v_480p_4s": "#9aa3ad",
        "lx2v_768p_v10_4s": "#4ea8de",
        "lx2v_768p_v11_adp": "#52b788",
        "lx2v_768p_sla_4s": "#f4a261",
        "comm_v4_step600": "#c77dff",
        "train_adapter_v1": "#e63946",
    }
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#111318")
    for ax in axes:
        ax.set_facecolor("#181b22")
        ax.tick_params(colors="#d0d5dd")
        ax.grid(True, alpha=0.2, color="#6c757d")
        ax.axvline(28, color="#f2c94c", ls="--", lw=1.2, alpha=0.75)

    for tag, lbl, _ in adapters:
        lw = 2.5 if tag in ("train_adapter_v1", "lx2v_768p_v10_4s", "lx2v_768p_v11_adp") else 1.6
        axes[0].plot(xs, mi_blocks[tag]["pr"], label=lbl, color=colors[tag], lw=lw)
        axes[1].plot(xs, mi_blocks[tag]["v1_cos"], label=lbl, color=colors[tag], lw=lw)
        axes[2].plot(xs, mi_blocks[tag]["cos_ref"], label=lbl, color=colors[tag], lw=lw)

    axes[0].set_title("Effective Rank PR (B00–B49): 768p & Training Adapter", color="#f8f9fa", fontsize=10.5, weight="bold")
    axes[0].set_xlabel("MiniMax-H3 Block", color="#d0d5dd"); axes[0].set_ylabel("Mean Effective Rank (PR)", color="#d0d5dd")
    axes[0].set_yscale("log")

    axes[1].set_title("Input Detector Alignment |cos(v1, v1_480p)|", color="#f8f9fa", fontsize=10.5, weight="bold")
    axes[1].set_xlabel("MiniMax-H3 Block", color="#d0d5dd"); axes[1].set_ylabel("Mean |cos(v1, v1_ref)|", color="#d0d5dd")
    axes[1].set_ylim(-0.02, 1.05)

    axes[2].axhline(0.0, color="#ffffff", ls=":", lw=1.0, alpha=0.6)
    axes[2].set_title("Signed Matrix Alignment cos_F(dW, 480p LightX2V 4s)", color="#f8f9fa", fontsize=10.5, weight="bold")
    axes[2].set_xlabel("MiniMax-H3 Block", color="#d0d5dd"); axes[2].set_ylabel("Signed Frobenius Cosine [-1, +1]", color="#d0d5dd")
    axes[2].set_ylim(-0.35, 1.05)
    axes[0].legend(fontsize=7.3, facecolor="#111318", edgecolor="#2b2f36", labelcolor="#e8eaed", loc="lower left")

    fig.suptitle("Exp 29A · MiniMax-H3 Anti-Distillation Training Adapter v1 vs 768p HD Turbo Suite (50-Block Signed MI)", color="#f8f9fa", fontsize=12, weight="bold")
    fig.tight_layout()
    mi_plot = out_root / "exp29a_h3_anti_distill_and_768p_mi.png"
    fig.savefig(mi_plot, facecolor=fig.get_facecolor())
    plt.close(fig)

    # =========================================================================
    # PART B: Live Native HD 768p (`1280x720`, 39-Frame) MiniMax-H3 Video Benchmark
    # =========================================================================
    print("\n================ PART B: LIVE NATIVE HD 1280x720 (39-FRAME) MINIMAX-H3 VIDEO ================")
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    nodes = load_mainodes_dials(comfy_root)

    te_path = str(models_root / "text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        vid_conds = {}
        for k, v in VID_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=v, width=WIDTH, height=HEIGHT, length=LENGTH).result
            vid_conds[k] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=WIDTH, height=HEIGHT, length=LENGTH).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    unet_vid = str(models_root / "diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_vid = str(models_root / "vae/minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vid)
    base_vid = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    lora_768p = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
    lora_8s = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    basin_480p = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    m_full_768p, _ = comfy.sd.load_lora_for_models(
        base_vid, None, comfy.utils.load_torch_file(str(models_root / "loras" / lora_768p), safe_load=True), 1.0, 0.0
    )
    m_r1_768p = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_768p, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28
    ).result[0]
    m_r4_all50_768p = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_768p, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=0
    ).result[0]
    m_graft_768p = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_768p, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=0,
        graft_lora_name=lora_8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]

    @torch.no_grad()
    def sample_hd(mp, cond, seed: int, steps: int):
        lat_dict, _ = _empty_av_latent(WIDTH, HEIGHT, LENGTH)
        lat = lat_dict["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, vid_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else out_lat
        dec = vvae.decode(vid_lat)
        frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
        pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
        mot = float(np.mean([np.abs(frames[i + 1] - frames[i]).mean() * 255.0 for i in range(len(frames) - 1)]))
        return pils[len(pils) // 2], [pils[0], pils[len(pils) // 2], pils[-1]], mot, dt

    arms_spec = [
        ("hd_full_1956MB_4s", "1,956 MB Full 768p v1.0 (4s)", 1956.2, 4),
        ("hd_r1_3.9MB_M0_4s", "3.91 MB 768p R1 B28-49 M=0 (4s)", 3.91, 4),
        ("hd_r4_35MB_all50_M0", "35.6 MB 768p R4 All-50 M=0 (4s)", 35.6, 4),
        ("hd_graft_5s_lx8s", "5s HD Graft (R4 All-50 -> 21 MB LX8s R4)", 56.9, 5),
        ("hd_graft_5s_basin", "5s HD Graft + Zero-Shot 480p Basin (spatial)", 63.5, 5),
    ]

    mids = {a[0]: {} for a in arms_spec}
    trips = {a[0]: {} for a in arms_spec}
    mots = {a[0]: [] for a in arms_spec}
    dts = {a[0]: [] for a in arms_spec}

    # Warmup m_full_768p once so steady-state speed doesn't include 1-time int8_convrot LoRA bake
    _ = sample_hd(m_full_768p, vid_conds["clockmaker_vid"], 9999, 4)

    for aid, albl, mb, stp in arms_spec:
        for pname, _ in VID_PROMPTS:
            m_l, t_l = [], []
            for sd in SEEDS:
                if aid == "hd_full_1956MB_4s":
                    mp_r = m_full_768p
                elif aid == "hd_r1_3.9MB_M0_4s":
                    mp_r = m_r1_768p
                elif aid == "hd_r4_35MB_all50_M0":
                    mp_r = m_r4_all50_768p
                elif aid == "hd_graft_5s_lx8s":
                    mp_r = m_graft_768p
                else:
                    mp_r = nodes.BasinDialRack.execute(
                        model=m_graft_768p, basin_file=basin_480p, strength=2.5, space="spatial",
                        gate_steps=2, auto_spread_radius=1.0, auto_spread_seed=sd, auto_spread_dims=6,
                    ).result[0]
                mid, trip, mot, dt = sample_hd(mp_r, vid_conds[pname], sd, stp)
                mid.resize((640, 360), Image.LANCZOS).save(tiles_dir / f"hd_{aid}_{pname}_s{sd}.jpg", quality=92)
                m_l.append(mid); t_l.append(trip); mots[aid].append(mot); dts[aid].append(dt)
            mids[aid][pname] = m_l
            trips[aid][pname] = t_l
        print(f"  [HD 1280x720 {aid:20s}] 6 clips | steady {np.mean(dts[aid]):5.2f} s/clip | mot={np.mean(mots[aid]):5.2f}")

    for pname, _ in VID_PROMPTS:
        save_ws_grid(
            [mids[a[0]][pname] for a in arms_spec],
            [a[1] for a in arms_spec],
            [f"s{sd}" for sd in SEEDS],
            out_root / f"exp29b_hd768p_seeds_{pname}.jpg",
            f"Exp 29B Native HD 1280x720 (39-Frame) MiniMax-H3 Video: Full vs 3.9 MB R1 vs 5s Graft + Basin ({pname})",
            tw=384, th=216,
        )
        save_ws_grid(
            [trips[a[0]][pname][0] for a in arms_spec],
            [a[1] for a in arms_spec],
            ["f0 (start)", "f19 (mid)", "f38 (end)"],
            out_root / f"exp29b_hd768p_temporal_s6001_{pname}.jpg",
            f"Exp 29B Native HD 1280x720 Temporal Proof f0->f19->f38 ({pname}, s6001)",
            tw=384, th=216,
        )

    del base_raw, base_vid, vvae, m_full_768p, m_r1_768p, m_r4_all50_768p, m_graft_768p
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score HD clips with DINOv2 + Sharpness + Temporal Coherence
    scorer = DinoScorer(device="cuda:0")
    hd_metrics = {}
    for aid, albl, mb, stp in arms_spec:
        per_p = {}
        for pname, _ in VID_PROMPTS:
            ms = mids[aid][pname]
            emb, patches = scorer.embed_cls_and_patches(ms)
            lum, _ = structural_and_color_div(ms)
            lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ms]))
            tcos_l = []
            for trip in trips[aid][pname]:
                te, _ = scorer.embed_cls_and_patches(trip)
                tcos_l.append(float(0.5 * ((te[0] @ te[1]).item() + (te[1] @ te[2]).item())))
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum, 2),
                "lap_rms": round(lap, 2),
                "tcos": round(float(np.mean(tcos_l)), 3),
            }
        rec = {
            "label": albl, "size_mb": mb, "steps": stp,
            "s_per_clip": round(float(np.mean(dts[aid])), 2),
            "motion_l1": round(float(np.mean(mots[aid])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in per_p])), 2),
            "tcos": round(float(np.mean([per_p[p]["tcos"] for p in per_p])), 3),
            "per_prompt": per_p,
        }
        hd_metrics[aid] = rec
        print(
            f"  [HD Score {aid:20s}] {rec['s_per_clip']:5.2f}s | DINO={rec['dino_div']:5.2f} | "
            f"PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | lap={rec['lap_rms']:5.2f} | "
            f"mot={rec['motion_l1']:5.2f} | tCos={rec['tcos']:.3f}"
        )

    mi_summary = {}
    for tag, lbl, _ in adapters:
        d = mi_blocks[tag]
        mi_summary[tag] = {
            "label": lbl,
            "early_pr": round(float(np.mean(d["pr"][:25])), 2),
            "late_pr": round(float(np.mean(d["pr"][28:])), 2),
            "late_er1_pct": round(float(np.mean(d["er1"][28:]) * 100.0), 1),
            "early_rank": round(float(np.mean(d["rank"][:25])), 1),
            "late_rank": round(float(np.mean(d["rank"][28:])), 1),
            "early_frob": round(float(np.mean(d["frob"][:25])), 3),
            "late_frob": round(float(np.mean(d["frob"][28:])), 3),
            "early_cos_480p": round(float(np.mean(d["cos_ref"][:25])), 4),
            "late_cos_480p": round(float(np.mean(d["cos_ref"][28:])), 4),
            "late_v1_cos": round(float(np.mean(d["v1_cos"][28:])), 4),
            "late_u1_cos": round(float(np.mean(d["u1_cos"][28:])), 4),
            "per_block": d,
        }

    out_json = {"part_a_mi_summary": mi_summary, "part_b_hd768p_video": hd_metrics}
    (out_root / "exp29_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp29_metrics.json'}")


if __name__ == "__main__":
    main()
