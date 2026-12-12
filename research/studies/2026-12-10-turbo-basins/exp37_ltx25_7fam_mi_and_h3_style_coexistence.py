#!/usr/bin/env python3
"""Q36 / Exp 37: 7th-Family LTX-2.5 22B + H3 Style/Camera/AdaLN Spectral MI Atlas & Live H3 Video Style Coexistence.

Part A (Zero-Sample GPU Thin-QR MI — 7th DiT Family + Second Backbone Spectral Inversion!):
  1. 7th DiT Family: `ltx-2.5-22b-distilled-lora-450-bf16` (Rank 450!) & `ltx-2.3-22b-distilled-lora-384` (Rank 384!)
     across all 48 transformer blocks (Video vs Audio vs Cross-AV streams!)
  2. H3 50-Block Spectral Inversion: `LightX2V 4s` & `Pika 6s` (Turbo) vs `MysticX_MMH3-V2` (Style)
     vs `pablodawson_360orbit_flf2v_v1` (360 Camera) vs `adaln_ctl_r375` & `adaln_on_r375` (AdaLN study)!

Part B (Live MiniMax-H3 Video Style-LoRA Coexistence Showdown, 832x480 x 39f, 2 prompts x 4 seeds = 48 clips!):
  Stacks `MysticX_MMH3-V2 @ 0.80` onto:
    1. `base_25s_style`       : Base 25-step + MysticX Style Oracle (reference)
    2. `lx4s_full_style`      : 1,866 MB Full LightX2V 4s + MysticX
    3. `pika_full_style`      : 1,956 MB Full Pika 6s + MysticX
    4. `r1_3.9mb_M0_style`    : 3.91 MB R1 M=0 (477x smaller) + MysticX
    5. `graft5s_lx8r4_style`  : ★ 5s Quality Graft (3.91 MB R1 M=0 -> 21 MB LX8s R4) + MysticX
    6. `graft5s_style_basin`  : ★ H3 Triple-Stack: 5s Quality Graft + MysticX + Spatial Basin Auto-Spread!
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

import exp33_h3_temporal_derope as e33
from exp17_unseen20_clip_pareto import load_mainodes_dials
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


STYLE_PROMPTS = [
    (
        "sunset_beach_vid",
        "A candid 35mm cinematic video of a pretty young woman in her mid-twenties with windswept chestnut hair, "
        "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset as waves roll gently beside a weathered wooden fishing pier, golden hour lens flare.",
    ),
    (
        "clockmaker_vid",
        "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit "
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers, warm dust motes drifting "
        "in afternoon sunbeams, 35mm cinema camera.",
    ),
]
SEEDS = [6001, 6002, 6003, 6004]


def profile_lora_by_block(path: Path, block_re: str, device: torch.device, stream_fn=None) -> dict:
    """Fast GPU thin-QR SVD per block across any LoRA safetensors."""
    pat = re.compile(block_re)
    per_blk = defaultdict(lambda: {"pr": [], "e1": [], "e4": [], "norm": []})
    per_stream = defaultdict(lambda: defaultdict(list))

    with safe_open(str(path), framework="pt", device="cpu") as f:
        ks = set(f.keys())
        a_keys = sorted(k for k in ks if k.endswith(".lora_A.weight") or k.endswith(".lora_down.weight"))
        for ka in a_keys:
            kb = ka.replace(".lora_A.weight", ".lora_B.weight").replace(".lora_down.weight", ".lora_up.weight")
            if kb not in ks:
                continue
            m = pat.search(ka)
            if not m:
                continue
            blk = int(m.group(1))
            A = f.get_tensor(ka).to(device=device, dtype=torch.float32)
            B = f.get_tensor(kb).to(device=device, dtype=torch.float32)
            if A.ndim != 2 or B.ndim != 2:
                continue
            kalpha = ka.replace(".lora_A.weight", ".alpha").replace(".lora_down.weight", ".alpha")
            scale = 1.0
            if kalpha in ks:
                scale = float(f.get_tensor(kalpha).item()) / max(1, A.shape[0])
            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
            S = torch.linalg.svdvals(Rb @ Ra.T) * abs(scale)
            s2 = S ** 2
            tot = float(s2.sum().item()) + 1e-12
            pr = float((tot ** 2) / (float((s2 ** 2).sum().item()) + 1e-12))
            e1 = float(s2[0].item() / tot)
            e4 = float(s2[:4].sum().item() / tot)
            fnorm = float(np.sqrt(tot))
            per_blk[blk]["pr"].append(pr)
            per_blk[blk]["e1"].append(e1)
            per_blk[blk]["e4"].append(e4)
            per_blk[blk]["norm"].append(fnorm)
            if stream_fn is not None:
                st = stream_fn(ka)
                per_stream[st][blk].append((pr, fnorm))

    blocks = sorted(per_blk.keys())
    out = {
        "n_blocks": len(blocks),
        "blocks": blocks,
        "pr": [round(float(np.mean(per_blk[b]["pr"])), 3) for b in blocks],
        "e1": [round(float(np.mean(per_blk[b]["e1"])), 4) for b in blocks],
        "e4": [round(float(np.mean(per_blk[b]["e4"])), 4) for b in blocks],
        "norm": [round(float(np.mean(per_blk[b]["norm"])), 3) for b in blocks],
    }
    if blocks:
        mid = len(blocks) // 2
        out["early_pr"] = round(float(np.mean(out["pr"][:mid])), 2)
        out["late_pr"] = round(float(np.mean(out["pr"][mid:])), 2)
        out["late_e1"] = round(float(np.mean(out["e1"][mid:])), 3)
        out["peak_norm_block"] = int(blocks[int(np.argmax(out["norm"]))])
        out["peak_depth_pct"] = round(out["peak_norm_block"] / max(1, max(blocks)) * 100.0, 1)
    if stream_fn is not None:
        out["streams"] = {}
        for st, bmap in per_stream.items():
            sbs = sorted(bmap.keys())
            out["streams"][st] = {
                "blocks": sbs,
                "pr": [round(float(np.mean([x[0] for x in bmap[b]])), 3) for b in sbs],
                "norm": [round(float(np.mean([x[1] for x in bmap[b]])), 3) for b in sbs],
            }
    return out


def plot_mi_atlas(mi_ltx: dict, mi_h3: dict, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=160)
    fig.patch.set_facecolor("#111318")
    for ax in axes.flat:
        ax.set_facecolor("#171a21")
        ax.tick_params(colors="#cfd6e3", labelsize=9)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")

    # Top-left: LTX-2.5 22B & LTX-2.3 22B PR across 48 blocks
    for k, lbl, col in [("ltx25_r450", "LTX-2.5 22B Distilled (R450)", "#facc15"), ("ltx23_r384", "LTX-2.3 22B Distilled (R384)", "#38bdf8")]:
        d = mi_ltx[k]
        axes[0, 0].plot(d["blocks"], d["pr"], color=col, linewidth=2.2, label=f"{lbl} (early {d['early_pr']}→late {d['late_pr']})")
    axes[0, 0].set_title("7th DiT Family: LTX-2.5 & LTX-2.3 22B Distilled Effective Rank (PR)")
    axes[0, 0].set_xlabel("Transformer Block (0..47)")
    axes[0, 0].set_ylabel("Mean Effective Rank PR")
    axes[0, 0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    # Top-right: LTX-2.5 Video vs Audio vs Cross-AV Norm by block
    l25 = mi_ltx["ltx25_r450"].get("streams", {})
    for sk, col in [("video", "#34d399"), ("audio", "#fb7185"), ("cross_av", "#c084fc")]:
        if sk in l25:
            axes[0, 1].plot(l25[sk]["blocks"], l25[sk]["norm"], color=col, linewidth=2.0, label=f"LTX-2.5 {sk} ||dW||_F")
    axes[0, 1].set_title("LTX-2.5 22B Modality Split: Video vs Audio vs Cross-AV Delta Norm")
    axes[0, 1].set_xlabel("Transformer Block (0..47)")
    axes[0, 1].set_ylabel("Mean Frobenius Norm ||ΔW||_F")
    axes[0, 1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=8)

    # Bottom-left: H3 50-Block Spectral Inversion (Turbo vs Style vs 360-Orbit vs AdaLN)
    h3_styles = [
        ("lx4s_turbo", "LightX2V 4s Turbo", "#fb7185", "-"),
        ("pika_6s", "Pika H3 Flex 6s", "#facc15", "-"),
        ("mysticx_style", "MysticX_MMH3-V2 (Style)", "#34d399", "-"),
        ("orbit360", "pablodawson 360-Orbit (Camera)", "#38bdf8", "--"),
        ("adaln_ctl", "adaln_ctl_r375 (No AdaLN)", "#c084fc", ":"),
        ("adaln_on", "adaln_on_r375 (+AdaLN)", "#fb923c", "-."),
    ]
    for k, lbl, col, ls in h3_styles:
        if k in mi_h3:
            d = mi_h3[k]
            axes[1, 0].plot(d["blocks"], d["pr"], color=col, linestyle=ls, linewidth=2.0, label=f"{lbl} (late PR {d['late_pr']})")
    axes[1, 0].set_title("50-Block MiniMax-H3 Spectral Inversion: Turbo vs Style / Camera / AdaLN")
    axes[1, 0].set_xlabel("H3 Block (0..49)")
    axes[1, 0].set_ylabel("Effective Rank PR")
    axes[1, 0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.5)

    # Bottom-right: H3 Energy@R1 across blocks
    for k, lbl, col, ls in h3_styles:
        if k in mi_h3:
            d = mi_h3[k]
            axes[1, 1].plot(d["blocks"], [x * 100.0 for x in d["e1"]], color=col, linestyle=ls, linewidth=2.0, label=f"{lbl} (late {d['late_e1']*100:.0f}%)")
    axes[1, 1].set_title("50-Block MiniMax-H3 Top-1 Singular Value Energy E@r1 (%)")
    axes[1, 1].set_xlabel("H3 Block (0..49)")
    axes[1, 1].set_ylabel("E@r1 (%)")
    axes[1, 1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.5)

    fig.suptitle("Exp 37A: 7th-Family LTX-2.5 22B AV Distillation MI + Second-Backbone H3 Spectral Inversion", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp37_ltx25_mi_and_h3_style"
    vid_dir = out_root / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    dev = torch.device("cuda:0")

    # =========================================================================
    # PART A: 7th-Family LTX-2.5 22B & H3 Style/Camera/AdaLN Zero-Sample MI
    # =========================================================================
    print("=== Exp 37A: Zero-Sample GPU Thin-QR MI across LTX-2.5/2.3 22B & 6 H3 Adapters ===")
    t0 = time.time()

    def ltx_stream(k: str) -> str:
        if "video_to_audio" in k or "audio_to_video" in k:
            return "cross_av"
        if "audio_" in k:
            return "audio"
        return "video"

    mi_ltx = {
        "ltx25_r450": profile_lora_by_block(
            models_root / "loras/ltx25/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
            r"transformer_blocks\.(\d+)\.", dev, stream_fn=ltx_stream,
        ),
        "ltx23_r384": profile_lora_by_block(
            models_root / "loras/LTX2.3/ltx-2.3-22b-distilled-lora-384.safetensors",
            r"transformer_blocks\.(\d+)\.", dev, stream_fn=ltx_stream,
        ),
    }
    mi_h3 = {
        "lx4s_turbo": profile_lora_by_block(
            models_root / "loras/minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors",
            r"blocks\.(\d+)\.", dev,
        ),
        "pika_6s": profile_lora_by_block(
            models_root / "loras/pika_h3_flex_fl2va_v1_bf16.safetensors",
            r"blocks\.(\d+)\.", dev,
        ),
        "mysticx_style": profile_lora_by_block(
            models_root / "loras/minimax_h3-community/MysticX_MMH3-V2.safetensors",
            r"blocks\.(\d+)\.", dev,
        ),
        "orbit360": profile_lora_by_block(
            models_root / "loras/minimax_h3-community/pablodawson_360orbit_flf2v_v1.safetensors",
            r"blocks\.(\d+)\.", dev,
        ),
        "adaln_ctl": profile_lora_by_block(
            models_root / "loras/minimax_h3/adaln_ctl_r375.safetensors",
            r"blocks\.(\d+)\.", dev,
        ),
        "adaln_on": profile_lora_by_block(
            models_root / "loras/minimax_h3/adaln_on_r375.safetensors",
            r"blocks\.(\d+)\.", dev,
        ),
    }
    plot_mi_atlas(mi_ltx, mi_h3, out_root / "exp37a_ltx25_7fam_and_h3_inversion_mi.png")
    print(f"Exp 37A MI done in {time.time()-t0:.1f}s:")
    for k, d in {**mi_ltx, **mi_h3}.items():
        print(f"  {k:16s}: {d['n_blocks']:2d} blks | early PR {d.get('early_pr',0):5.2f} -> late PR {d.get('late_pr',0):5.2f} | late E@r1 {d.get('late_e1',0)*100:5.1f}% | peak blk {d.get('peak_norm_block',-1)} ({d.get('peak_depth_pct',0)}%)")

    # =========================================================================
    # PART B: Live H3 Video Style Coexistence (MysticX_MMH3-V2 @ 0.80, 39f 832x480)
    # =========================================================================
    print("\n=== Exp 37B: Live MiniMax-H3 Video Style Coexistence (MysticX_MMH3-V2 @ 0.80, 48 clips) ===")
    nodes = load_mainodes_dials(comfy_root)
    te_path = str(models_root / "text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pk, pt in STYLE_PROMPTS:
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=pt, width=832, height=480, length=39).result
            conds[pk] = c
        neg_c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    base_unshifted = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors"))
    base_s = MiniMaxH3SigmaShift.execute(model=base_unshifted, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors")))

    sd_style = comfy.utils.load_torch_file(str(models_root / "loras/minimax_h3-community/MysticX_MMH3-V2.safetensors"), safe_load=True)
    m_base_style, _ = comfy.sd.load_lora_for_models(base_unshifted, None, sd_style, 0.80, 0.0)
    m_shift_style, _ = comfy.sd.load_lora_for_models(base_s, None, sd_style, 0.80, 0.0)
    del sd_style

    lora_lx4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    lora_lx8s = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    lora_pika = "pika_h3_flex_fl2va_v1_bf16.safetensors"
    basin_rel = "dials/basins/h3_b36_40_44_cross_turbo_pca.basin.safetensors"

    sd_lx4 = comfy.utils.load_torch_file(str(models_root / "loras" / lora_lx4s), safe_load=True)
    m_lx4_style, _ = comfy.sd.load_lora_for_models(m_shift_style, None, sd_lx4, 1.0, 0.0)
    del sd_lx4

    sd_pk = comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika), safe_load=True)
    m_pika_style, _ = comfy.sd.load_lora_for_models(m_shift_style, None, sd_pk, 1.0, 0.0)
    del sd_pk

    m_r1_style = nodes.TurboUnclamp.execute(
        model=m_shift_style, lora_name=lora_lx4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
    ).result[0]
    m_graft_style = nodes.TurboUnclamp.execute(
        model=m_shift_style, lora_name=lora_lx4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
        graft_lora_name=lora_lx8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]

    @torch.no_grad()
    def sample_clip(mp, cond, seed: int, steps: int, sampler_name: str = "euler"):
        lat_d, _ = _empty_av_latent(832, 480, 39)
        lat = lat_d["samples"]
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, sampler_name, "simple", cond, neg_c, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else (out_lat[0] if isinstance(out_lat, (list, tuple)) else out_lat)
        dec = vvae.decode(vid_lat)
        frames = (dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        diffs = [float(np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean()) for i in range(len(frames) - 1)]
        return frames, float(np.mean(diffs)), dt

    # Warmup
    _ = sample_clip(m_r1_style, conds["clockmaker_vid"], 9999, 4)

    arm_specs = [
        ("base_25s_style", "25s Base + MysticX Oracle", 25, "res_multistep", lambda s: m_base_style),
        ("lx4s_full_style", "1,866MB Full LX4s + MysticX", 4, "euler", lambda s: m_lx4_style),
        ("pika_full_style", "1,956MB Full Pika 6s + MysticX", 6, "euler", lambda s: m_pika_style),
        ("r1_3.9mb_M0_style", "3.91MB R1 M=0 + MysticX", 4, "euler", lambda s: m_r1_style),
        ("graft5s_lx8r4_style", "5s Graft -> LX8s R4 + MysticX", 5, "euler", lambda s: m_graft_style),
        ("graft5s_style_basin", "H3 Triple-Stack: 5s Graft+MysticX+Spatial Basin", 5, "euler",
         lambda s: nodes.BasinDialRack.execute(model=m_graft_style, basin_file=basin_rel, strength=2.5, space="spatial", auto_spread_radius=1.0, auto_spread_seed=s, gate_steps=2).result[0]),
    ]

    mids = {ak: {} for ak, *_ in arm_specs}
    mots = {ak: [] for ak, *_ in arm_specs}
    times_b = {ak: [] for ak, *_ in arm_specs}
    tcos_raw = {ak: [] for ak, *_ in arm_specs}

    for pk, _ in STYLE_PROMPTS:
        for ak, albl, stp, smp, mk in arm_specs:
            pmids = []
            for si, sd in enumerate(SEEDS):
                frames, mot, dt = sample_clip(mk(sd), conds[pk], sd, stp, smp)
                if si == 0:
                    e33.write_mp4(frames, None, vid_dir / f"{pk}_{ak}_s{sd}.mp4", fps=24)
                pmids.append(Image.fromarray(frames[len(frames) // 2]))
                tcos_raw[ak].append([Image.fromarray(frames[i]) for i in (0, 12, 24, 38)])
                mots[ak].append(mot)
                times_b[ak].append(dt)
            mids[ak][pk] = pmids
            print(f"  [{pk:16s}] {ak:22s}: {np.mean(times_b[ak][-4:]):.2f}s | mot {np.mean(mots[ak][-4:]):.2f}")

    del base_unshifted, base_s, m_base_style, m_shift_style, m_lx4_style, m_pika_style, m_r1_style, m_graft_style, vvae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    dino = DinoScorer(device=str(dev))
    style_summary = {}
    oracle_embs = {pk: dino.embed(mids["base_25s_style"][pk]).detach().float().cpu() for pk, _ in STYLE_PROMPTS}

    for ak, albl, *_ in arm_specs:
        dinos, pats, lums, laps, vso = [], [], [], [], []
        for pk, _ in STYLE_PROMPTS:
            ims = mids[ak][pk]
            emb, pat = dino.embed_cls_and_patches(ims)
            dinos.append(pairwise_dino_diversity(emb)[0])
            pats.append(pairwise_patch_layout_div(pat))
            lum, _ = structural_and_color_div(ims)
            lums.append(lum)
            laps.append(float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims])))
            ec = emb.detach().float().cpu()
            vso.append(float((1.0 - (ec @ oracle_embs[pk].T).clamp(-1, 1)).mean().item() * 100.0))
        tcs = []
        for seq4 in tcos_raw[ak]:
            es = dino.embed(seq4).detach().float().cpu()
            tcs.append(float(np.mean([float((es[i] * es[i + 1]).sum().item()) for i in range(3)])))
        style_summary[ak] = {
            "label": albl,
            "sec_per_clip": round(float(np.mean(times_b[ak])), 2),
            "dino": round(float(np.mean(dinos)), 2),
            "patd": round(float(np.mean(pats)), 2),
            "lumd": round(float(np.mean(lums)), 2),
            "lap": round(float(np.mean(laps)), 2),
            "motion_L1": round(float(np.mean(mots[ak])), 2),
            "tCos": round(float(np.mean(tcs)), 4),
            "vs_style_oracle": round(float(np.mean(vso)), 2),
        }

    for pk, _ in STYLE_PROMPTS:
        rows = [mids[ak][pk] for ak, *_ in arm_specs]
        rlbls = [f"{style_summary[ak]['label']}\n({style_summary[ak]['sec_per_clip']:.1f}s | DINO {style_summary[ak]['dino']:.1f} | vsOrac {style_summary[ak]['vs_style_oracle']:.1f})" for ak, *_ in arm_specs]
        e33.save_burst_sheet(
            list(zip(rlbls, rows)), [f"s{s}" for s in SEEDS],
            out_root / f"exp37b_h3_style_coexistence_{pk}.jpg",
            f"Exp 37B ({pk}) - MiniMax-H3 Style Coexistence (MysticX_MMH3-V2 @ 0.80, 39f 832x480)",
        )

    (out_root / "exp37_summary.json").write_text(json.dumps({"mi_ltx": mi_ltx, "mi_h3": mi_h3, "style_coexistence": style_summary}, indent=2))
    print("\n================ EXP 37B: H3 STYLE COEXISTENCE SUMMARY ================")
    for ak, *_ in arm_specs:
        r = style_summary[ak]
        print(f"{ak:22s} | {r['sec_per_clip']:5.2f}s | DINO {r['dino']:5.2f} | PatD {r['patd']:5.2f} | LumD {r['lumd']:5.2f} | lap {r['lap']:5.2f} | mot {r['motion_L1']:5.2f} | tCos {r['tCos']:.3f} | vsOrac {r['vs_style_oracle']:5.2f}")


if __name__ == "__main__":
    main()
