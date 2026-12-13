#!/usr/bin/env python3
"""Phase 12 / Exp 57:
  Part A — `LTX-2.5 22B` Joint 2x HD (1280x768) DeRoPE Stage-2 Sigma Tradeoff Law (`sigma_start in {0.45, 0.65, 0.85}`):
           Directly resolves Exp 52's sigma catch! Maps the exact Pareto knee between 2x HD temporal shimmer
           removal (`tCos` & blade edge reconstruction) and live-action same-seed Basin Survival (`DINO` & `PatD`)
           across both `knight_sword_arc` (s6001) & `swordswoman_cartwheel` (s20260813) x `c0` vs `c7`!
  Part B — `FLUX.2-Klein-9B` 6-Adapter Hybrid Double-vs-Single MI Atlas (Style, Realism Slider, Consistency,
           Depth/Lineart/Pose RefControl) + Live Style Coexistence of Shipped `+2D Spatial (gate_steps=3)` &
           `481 KB` Zero-Hook DeTangle LoRAs over `dever_blueprint_wireframe` & `flux2-klein-9b-real-slider-v2`!
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import safetensors
import safetensors.torch as st
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import exp33_h3_temporal_derope as e33
from exp40_zimage_8th_family_factorial import CORNERS_8, PROMPTS as CAL_PROMPTS
from exp43_ltx25_22b_live_basins import LTX_DISTILLED_SIGMAS
from exp50_ltx25_derope_x_precliff_basins import load_mainodes_derope_and_dials
from exp52_ltx25_2x_hd_derope_basins import read_mp4_u8
from exp56_ltx25_ood6_2x_hd_derope_benchmark import trim_host_ram
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


W_S1, H_S1, LEN = 640, 384, 49
SIGMA_SCHEDULES = [
    ("sig045", "s2=0.45 [0.45,0.30,0.15,0]", [0.4500, 0.3000, 0.1500, 0.0000]),
    ("sig065", "s2=0.65 [0.65,0.45,0.25,0]", [0.6500, 0.4500, 0.2500, 0.0000]),
    ("sig085", "s2=0.85 [0.85,0.725,0.42,0]", [0.8500, 0.7250, 0.4219, 0.0000]),
]


def lora_factor_svd_stats(A: torch.Tensor, B: torch.Tensor):
    Ad = A.float()
    Bd = B.float()
    _, Ra = torch.linalg.qr(Ad.T, mode="reduced")
    _, Rb = torch.linalg.qr(Bd, mode="reduced")
    S = torch.linalg.svdvals(Rb @ Ra.T)
    e = S.pow(2)
    tot = float(e.sum().item())
    if tot <= 1e-18:
        return 0.0, 0.0, 0.0
    pr = float((e.sum().pow(2) / e.pow(2).sum().clamp_min(1e-18)).item())
    e1 = float((e[0] / e.sum()).item())
    frob = float(e.sum().sqrt().item())
    return pr, e1, frob


def analyze_flux2_community_mi(lora_dir: Path, out_plot: Path):
    specs = [
        ("dever_blueprint_wireframe_f2k_9b (dvr_wf_style).safetensors", "Style: Blueprint Wireframe", "#38bdf8"),
        ("flux2-klein-9b-real-slider-v2.safetensors", "Style: Real Slider v2", "#34d399"),
        ("Flux2-Klein-9B-consistency-V2.safetensors", "Identity: Consistency v2", "#facc15"),
        ("flux2_klein_9b_refcontrol_depth.safetensors", "Control: RefControl Depth", "#fb7185"),
        ("flux2_klein_9b_refcontrol_lineart.safetensors", "Control: RefControl Lineart", "#c084fc"),
        ("refcontrol_v2_poses.safetensors", "Control: RefControl Poses", "#fb923c"),
    ]
    pat_d = re.compile(r"double_blocks\.(\d+)\.")
    pat_s = re.compile(r"single_blocks\.(\d+)\.")
    mi_summary = {}

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160)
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

    for fname, lbl, col in specs:
        p = lora_dir / fname
        if not p.is_file():
            continue
        sd = st.load_file(str(p))
        by_blk_pr = {b: [] for b in range(32)}
        by_blk_fn = {b: [] for b in range(32)}
        for k in list(sd.keys()):
            if not k.endswith(".lora_A.weight"):
                continue
            kb = k.replace(".lora_A.weight", ".lora_B.weight")
            if kb not in sd:
                continue
            md = pat_d.search(k)
            ms = pat_s.search(k)
            if md:
                b = int(md.group(1))
            elif ms:
                b = 8 + int(ms.group(1))
            else:
                continue
            pr, _e1, frob = lora_factor_svd_stats(sd[k], sd[kb])
            by_blk_pr[b].append(pr)
            by_blk_fn[b].append(frob)
        bs = [b for b in range(32) if by_blk_pr[b]]
        prs = [float(np.mean(by_blk_pr[b])) for b in bs]
        fns = [float(np.sqrt(np.sum(np.square(by_blk_fn[b])))) for b in bs]
        dbl_pr = float(np.mean([prs[i] for i, b in enumerate(bs) if b < 8]))
        sgl_pr = float(np.mean([prs[i] for i, b in enumerate(bs) if b >= 8]))
        dbl_fn = float(np.mean([fns[i] for i, b in enumerate(bs) if b < 8]))
        sgl_fn = float(np.mean([fns[i] for i, b in enumerate(bs) if b >= 8]))
        mi_summary[lbl] = {
            "double_pr": round(dbl_pr, 2), "single_pr": round(sgl_pr, 2),
            "double_frob": round(dbl_fn, 3), "single_frob": round(sgl_fn, 3),
            "double_to_single_norm_ratio": round(dbl_fn / max(sgl_fn, 1e-6), 2),
        }
        axes[0].plot(bs, prs, color=col, lw=2.0, marker="o", ms=3.0, label=lbl)
        axes[1].plot(bs, fns, color=col, lw=2.0, marker="s", ms=3.0, label=lbl)

    axes[0].set_title("FLUX.2-Klein-9B 6 Community Adapters · Effective Rank (PR)")
    axes[0].set_xlabel("Unified Block Index (0..7 Double | 8..31 Single)")
    axes[0].set_ylabel("Mean Effective Rank (PR)")
    axes[0].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.8)

    axes[1].set_title("Block Frobenius Norm Across Double->Single Streams")
    axes[1].set_xlabel("Unified Block Index (0..7 Double | 8..31 Single)")
    axes[1].set_ylabel("Block ||dW||_F")
    axes[1].legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.8)

    fig.suptitle("Exp 57B-1: FLUX.2-Klein-9B Hybrid Double+Single Community Adapter Spectral MI (Style vs Slider vs Identity vs Control)", color="#f8fafc", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_plot, facecolor=fig.get_facecolor())
    plt.close(fig)
    return mi_summary


def main():
    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp57_ltx25_sigma_and_flux2_style"
    vid_dir = out_root / "videos"
    tile_dir = out_root / "tiles"
    for d in (out_root, vid_dir, tile_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    import comfy_extras.nodes_flux as n_flux
    import comfy_extras.nodes_hunyuan as n_hy
    import comfy_extras.nodes_lt as n_lt
    import comfy_extras.nodes_lt_audio as n_lta
    import comfy_extras.nodes_lt_upsampler as n_ltu
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras", "latent_upscale_models"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")

    # =========================================================================
    # PART B-1 (CPU, 2s): FLUX.2-Klein-9B 6-Adapter Hybrid MI Atlas!
    # =========================================================================
    print("=== Exp 57B-1: FLUX.2-Klein-9B 6 Community Adapters Hybrid Double+Single MI ===")
    comm_dir = models_root / "loras/flux2-klein-9b-community"
    flux2_mi = analyze_flux2_community_mi(comm_dir, out_root / "exp57b_flux2_6adapter_hybrid_mi.png")
    print(json.dumps(flux2_mi, indent=2))

    # =========================================================================
    # PART A: LTX-2.5 22B Joint 2x HD (1280x768) DeRoPE Stage-2 Sigma Tradeoff Law!
    # =========================================================================
    print("\n=== Exp 57A: LTX-2.5 22B Joint 2x HD (1280x768) Stage-2 Sigma Tradeoff Law (0.45 vs 0.65 vs 0.85) ===")
    motion_mod, derope_mod, dials_nodes = load_mainodes_derope_and_dials(comfy_root)

    te_ltx = str(models_root / "text_encoders/ltx25/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_ltx], clip_type=comfy.sd.CLIPType.LTXV)
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize("blurry, low quality, distorted, static, smear"))
        conds_24, conds_48 = {}, {}
        for pk in ("knight_sword_arc", "swordswoman_cartwheel"):
            pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(e33.PROMPTS[pk]["prompt"]))
            conds_24[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=24.0).result
            conds_48[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=48.0).result
    del clip
    mm.unload_all_models(); mm.soft_empty_cache(); torch.cuda.empty_cache(); trim_host_ram()

    m_ltx = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/ltx25/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"))
    sd_v, meta_v = comfy.utils.load_torch_file(str(models_root / "vae/ltx25/ltx-2.5-video-vae-bf16.safetensors"), return_metadata=True)
    vvae = comfy.sd.VAE(sd=sd_v, metadata=meta_v); del sd_v
    sd_a, meta_a = comfy.utils.load_torch_file(str(models_root / "vae/ltx25/ltx-2.5-audio-vae-bf16.safetensors"), return_metadata=True)
    avae = comfy.sd.VAE(sd=sd_a, metadata=meta_a); del sd_a
    up_model = n_hy.LatentUpscaleModelLoader.execute(
        model_name="ltx25/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    ).result[0]
    trim_host_ram()

    m_c0 = dials_nodes.BasinDialRack.execute(
        model=m_ltx, basin_file="dials/basins/ltx25_early_b10_16_22_spatial.basin.safetensors",
        strength=2.2, space="spatial", gate_steps=1, permute_corner=0, permute_scale=1.0,
    ).result[0]
    m_c7 = dials_nodes.BasinDialRack.execute(
        model=m_ltx, basin_file="dials/basins/ltx25_early_b10_16_22_spatial.basin.safetensors",
        strength=2.2, space="spatial", gate_steps=1, permute_corner=7, permute_scale=1.0,
    ).result[0]

    n_oracle = motion_mod.H3JerkOracle()
    n_remap = derope_mod.H3ClockRemap()
    n_smear = motion_mod.H3TimeSmear()
    n_recover = motion_mod.H3ExactRecover()
    vae_enc_tiled = core_nodes.VAEEncodeTiled()
    vae_dec_tiled = core_nodes.VAEDecodeTiled()
    sigmas_s1 = torch.tensor(LTX_DISTILLED_SIGMAS, dtype=torch.float32)

    @torch.inference_mode()
    def sample_ltx_av(mp, pos_c, neg_c, av_lat, seed: int, sigmas_t: torch.Tensor):
        noise = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_lt.LTXVDualCFGGuider.execute(model=mp, positive=pos_c, negative=neg_c, video_cfg=1.0, audio_cfg=1.0).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
        torch.cuda.synchronize()
        t0 = time.time()
        out_av, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise, guider=guider, sampler=sampler, sigmas=sigmas_t, latent_image=av_lat,
        ).result
        torch.cuda.synchronize()
        return out_av, time.time() - t0

    sigma_results = {}
    sigma_times = {}
    for pk in ("knight_sword_arc", "swordswoman_cartwheel"):
        pinfo = e33.PROMPTS[pk]
        sigma_results[pk] = {}
        sigma_times[pk] = {}
        # Generate Stage-1 once for c0 and c7, keeping only tiny latents; never store decoded HD frames in RAM!
        s1_cache = {}
        for ck, mp1 in [("c0", m_c0), ("c7", m_c7)]:
            with torch.inference_mode():
                v_lat = n_lt.EmptyLTXVLatentVideo.execute(width=W_S1, height=H_S1, length=LEN, batch_size=1).result[0]
                a_lat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                init_av = n_lt.LTXVConcatAVLatent.execute(video_latent=v_lat, audio_latent=a_lat).result[0]
                p1_av, t_s1 = sample_ltx_av(mp1, conds_24[pk][0], conds_24[pk][1], init_av, pinfo["seed_p1"], sigmas_s1)
                p1_vlat, p1_alat = n_lt.LTXVSeparateAVLatent.execute(av_latent=p1_av).result
                p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_alat, vae=avae).result[0]

                up_norm_v = n_ltu.LTXVLatentUpsampler.execute(samples=p1_vlat, upscale_model=up_model, vae=vvae).result[0]
                p1_s1_imgs = vae_dec_tiled.decode(vae=vvae, samples=p1_vlat, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                hold_raw, _, _, _, _, _ = n_oracle.read(
                    samples=p1_vlat, length=LEN, q=0.76, d_max=2, ramp=True, preset="custom",
                    bridge=4, model_profile="ltx-2.5", fps=24,
                )
                hold_ltx, _, _, _ = n_remap.remap(hold_map=hold_raw, model_profile="ltx-2.5")
                smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                    images=p1_s1_imgs, dilation=4, hold_map=hold_ltx, expand_to_end=False,
                )
                if dil_f > 449:
                    hold_raw, _, _, _, _, _ = n_oracle.read(
                        samples=p1_vlat, length=LEN, q=0.84, d_max=2, ramp=True, preset="custom",
                        bridge=4, model_profile="ltx-2.5", fps=24,
                    )
                    hold_ltx, _, _, _ = n_remap.remap(hold_map=hold_raw, model_profile="ltx-2.5")
                    smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                        images=p1_s1_imgs, dilation=4, hold_map=hold_ltx, expand_to_end=False,
                    )
                dil_vlat = vae_enc_tiled.encode(vae=vvae, pixels=smeared_imgs, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                up_dil_v = n_ltu.LTXVLatentUpsampler.execute(samples=dil_vlat, upscale_model=up_model, vae=vvae).result[0]
                s1_cache[ck] = (up_norm_v, up_dil_v, hold_used, int(dil_f), p1_aud, t_s1)
                del v_lat, a_lat, init_av, p1_av, p1_vlat, p1_alat, p1_s1_imgs, smeared_imgs, dil_vlat
                torch.cuda.empty_cache(); trim_host_ram()

        for sk, slbl, slist in SIGMA_SCHEDULES:
            sig_t = torch.tensor(slist, dtype=torch.float32)
            sigma_results[pk][sk] = {"label": slbl, "sigmas": slist}
            sigma_times[pk][sk] = {}
            for ck in ("c0", "c7"):
                up_norm_v, up_dil_v, hold_used, dil_f, p1_aud, t_s1 = s1_cache[ck]
                with torch.inference_mode():
                    na = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                    nav = n_lt.LTXVConcatAVLatent.execute(video_latent=up_norm_v, audio_latent=na).result[0]
                    nout, t_ns2 = sample_ltx_av(m_ltx, conds_24[pk][0], conds_24[pk][1], nav, pinfo["seed_p2"], sig_t)
                    nv, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=nout).result
                    n_imgs = vae_dec_tiled.decode(vae=vvae, samples=nv, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                    u8_n = (n_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    e33.write_mp4(u8_n, p1_aud, vid_dir / f"{pk}_{sk}_{ck}_normal.mp4", fps=24)
                    del na, nav, nout, nv, n_imgs, u8_n

                    da = n_lta.LTXVEmptyLatentAudio.execute(frames_number=dil_f, frame_rate=48.0, batch_size=1, audio_vae=avae).result[0]
                    dav = n_lt.LTXVConcatAVLatent.execute(video_latent=up_dil_v, audio_latent=da).result[0]
                    dout, t_ds2 = sample_ltx_av(m_ltx, conds_48[pk][0], conds_48[pk][1], dav, pinfo["seed_p2"], sig_t)
                    dv, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=dout).result
                    d_imgs = vae_dec_tiled.decode(vae=vvae, samples=dv, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                    rec = n_recover.recover(images=d_imgs, hold_map=hold_used)[0]
                    u8_d = (rec.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    e33.write_mp4(u8_d, p1_aud, vid_dir / f"{pk}_{sk}_{ck}_derope.mp4", fps=24)
                    sigma_times[pk][sk][ck] = round(t_s1 + t_ds2, 1)
                    del da, dav, dout, dv, d_imgs, rec, u8_d
                    torch.cuda.empty_cache(); trim_host_ram()
            print(f"  [{pk} {sk}] rendered c0 & c7 Normal+DeRoPE ({sigma_times[pk][sk]['c0']}s / {sigma_times[pk][sk]['c7']}s)")
        del s1_cache
        torch.cuda.empty_cache(); trim_host_ram()

    del m_ltx, m_c0, m_c7, vvae, avae, up_model
    mm.unload_all_models(); mm.soft_empty_cache(); torch.cuda.empty_cache(); trim_host_ram()

    # =========================================================================
    # PART B-2: FLUX.2-Klein-9B Live Style Coexistence (`dever_blueprint` & `real-slider-v2`)!
    # =========================================================================
    print("\n=== Exp 57B-2: FLUX.2-Klein-9B Live Style Coexistence (+2D Spatial & 481KB 0-Hook) ===")
    te_flx = str(models_root / "text_encoders/flux2-klein-9b/qwen_3_8b_fp8mixed.safetensors")
    with torch.inference_mode():
        clip_f = comfy.sd.load_clip(ckpt_paths=[te_flx], clip_type=comfy.sd.CLIPType.FLUX2)
        neg_f = clip_f.encode_from_tokens_scheduled(clip_f.tokenize(""))
        style_prompts = {
            "blueprint": [
                ("clockmaker", "dvr_wf_style, architectural technical blueprint wireframe illustration of an elderly Swiss watchmaker workshop with brass clockwork gears, desk lamp, and sleeping cat, cyanotype blueprint grid lines and fine white drafting ink."),
                ("cafe_sign", "dvr_wf_style, architectural technical blueprint wireframe drawing of a Parisian sidewalk cafe storefront with an A-frame chalkboard reading OPEN 24H and FLAT WHITE $4.50, cyan blueprint paper and fine white technical lines."),
            ],
            "real_slider": [
                ("beach", CAL_PROMPTS[0][1]),
                ("clockmaker", CAL_PROMPTS[1][1]),
            ],
        }
        f_conds = {
            st_k: {pk: (clip_f.encode_from_tokens_scheduled(clip_f.tokenize(ptxt)), neg_f) for pk, ptxt in plist}
            for st_k, plist in style_prompts.items()
        }
    del clip_f
    mm.unload_all_models(); mm.soft_empty_cache(); torch.cuda.empty_cache(); trim_host_ram()

    m_flx = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/flux-klein/flux-2-klein-base-9b.safetensors"))
    vae_flx = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae/flux2-vae.safetensors")))
    sig20 = n_flux.Flux2Scheduler.execute(steps=20, width=1024, height=1024).result[0]
    det_sds = [
        st.load_file(str(models_root / f"loras/flux2-klein-9b-basin-loras/flux2_klein_detangle_basin_{k}_r2_fp32.safetensors"))
        for k in (1, 2, 3)
    ]

    @torch.inference_mode()
    def sample_flux2(mp, cpair, seed: int):
        lat = torch.zeros([1, 128, 64, 64], dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        out = comfy.sample.sample_custom(
            mp, noise, 4.0, comfy.samplers.sampler_object("euler"), sig20,
            cpair[0], cpair[1], lat, disable_pbar=True, seed=seed,
        )
        dec = vae_flx.decode(out)
        arr = (dec[0, ..., :3].detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")

    style_imgs = {}
    for st_k, lora_fn, st_str in [
        ("blueprint", "dever_blueprint_wireframe_f2k_9b (dvr_wf_style).safetensors", 0.9),
        ("real_slider", "flux2-klein-9b-real-slider-v2.safetensors", 1.0),
    ]:
        sd_st = st.load_file(str(comm_dir / lora_fn))
        m_st, _ = comfy.sd.load_lora_for_models(m_flx.clone(), None, sd_st, st_str, 0.0)
        style_imgs[st_k] = {pk: {} for pk, _ in style_prompts[st_k]}
        for ak in ("style_base", "style_2d_c0", "style_2d_c7", "style_0h_c0", "style_0h_c7"):
            if ak == "style_base":
                mp = m_st
            elif ak.startswith("style_2d_"):
                ci = 0 if ak.endswith("c0") else 7
                m1 = dials_nodes.BasinDialRack.execute(
                    model=m_st, basin_file="dials/basins/flux2_klein_double_spatial.basin.safetensors",
                    strength=1.8, space="spatial", gate_steps=3, permute_corner=ci, permute_scale=1.0,
                ).result[0]
                mp = dials_nodes.BasinDialRack.execute(
                    model=m1, basin_file="dials/basins/flux2_klein_single_spatial.basin.safetensors",
                    strength=1.8, space="spatial", gate_steps=3, permute_corner=ci, permute_scale=1.0,
                ).result[0]
            else:
                ci = 0 if ak.endswith("c0") else 7
                mp = m_st.clone()
                for ki, sg in enumerate(CORNERS_8[ci]):
                    mp, _ = comfy.sd.load_lora_for_models(mp, None, det_sds[ki], float(sg * 1.5), 0.0)
            for pk, _ in style_prompts[st_k]:
                im = sample_flux2(mp, f_conds[st_k][pk], 5001)
                im.save(tile_dir / f"{st_k}_{pk}_{ak}.jpg", quality=92)
                style_imgs[st_k][pk][ak] = im
            if ak != "style_base":
                del mp
            mm.soft_empty_cache()
        del m_st, sd_st
        mm.soft_empty_cache()

    del m_flx, vae_flx
    mm.unload_all_models(); mm.soft_empty_cache(); gc.collect()

    # =========================================================================
    # SCORING BOTH PARTS + PLOTS & CONTACT SHEETS!
    # =========================================================================
    print("\n=== Scoring Exp 57A (LTX-2.5 Sigma Law, Streaming from Disk) & Exp 57B (FLUX.2 Style Coexistence) ===")
    dino = DinoScorer(device)
    for pk in ("knight_sword_arc", "swordswoman_cartwheel"):
        rows_s, rlbls_s = [], []
        for sk, slbl, _ in SIGMA_SCHEDULES:
            u0_n = read_mp4_u8(vid_dir / f"{pk}_{sk}_c0_normal.mp4")
            u0_d = read_mp4_u8(vid_dir / f"{pk}_{sk}_c0_derope.mp4")
            u7_n = read_mp4_u8(vid_dir / f"{pk}_{sk}_c7_normal.mp4")
            u7_d = read_mp4_u8(vid_dir / f"{pk}_{sk}_c7_derope.mp4")
            t0, t7 = sigma_times[pk][sk]["c0"], sigma_times[pk][sk]["c7"]
            b0, pf0, _ = e33.peak_motion_window(u0_n, count=6, step=2)
            b7, pf7, _ = e33.peak_motion_window(u7_n, count=6, step=2)
            m0n, m0d = e33.clip_metrics(u0_n, b0, dino), e33.clip_metrics(u0_d, b0, dino)
            m7n, m7d = e33.clip_metrics(u7_n, b7, dino), e33.clip_metrics(u7_d, b7, dino)
            k0 = float((dino.embed([Image.fromarray(u0_n[i]) for i in b0]) * dino.embed([Image.fromarray(u0_d[i]) for i in b0])).sum(dim=-1).mean().item())
            k7 = float((dino.embed([Image.fromarray(u7_n[i]) for i in b7]) * dino.embed([Image.fromarray(u7_d[i]) for i in b7])).sum(dim=-1).mean().item())
            fs = [0, 12, 24, 36, 48]
            cn0, pn0 = dino.embed_cls_and_patches([Image.fromarray(u0_n[i]) for i in fs])
            cn7, pn7 = dino.embed_cls_and_patches([Image.fromarray(u7_n[i]) for i in fs])
            cd0, pd0 = dino.embed_cls_and_patches([Image.fromarray(u0_d[i]) for i in fs])
            cd7, pd7 = dino.embed_cls_and_patches([Image.fromarray(u7_d[i]) for i in fs])
            dn = float(np.mean([pairwise_dino_diversity(torch.stack([cn0[i], cn7[i]]))[0] for i in range(len(fs))]))
            dd = float(np.mean([pairwise_dino_diversity(torch.stack([cd0[i], cd7[i]]))[0] for i in range(len(fs))]))
            pn = float(np.mean([pairwise_patch_layout_div(torch.stack([pn0[i], pn7[i]])) for i in range(len(fs))]))
            pd = float(np.mean([pairwise_patch_layout_div(torch.stack([pd0[i], pd7[i]])) for i in range(len(fs))]))
            sigma_results[pk][sk].update({
                "tcos_normal": round(0.5 * (m0n["tcos"] + m7n["tcos"]), 4),
                "tcos_derope": round(0.5 * (m0d["tcos"] + m7d["tcos"]), 4),
                "tcos_delta": round(0.5 * ((m0d["tcos"] - m0n["tcos"]) + (m7d["tcos"] - m7n["tcos"])), 4),
                "keep_cos": round(0.5 * (k0 + k7), 4),
                "burst_lap_normal": round(0.5 * (m0n["burst_lap"] + m7n["burst_lap"]), 2),
                "burst_lap_derope": round(0.5 * (m0d["burst_lap"] + m7d["burst_lap"]), 2),
                "basin_dino_normal": round(dn, 2), "basin_dino_derope": round(dd, 2), "dino_survival": round(dd / max(dn, 1e-6), 3),
                "basin_pat_normal": round(pn, 2), "basin_pat_derope": round(pd, 2), "pat_survival": round(pd / max(pn, 1e-6), 3),
                "mean_derope_s": round(0.5 * (t0 + t7), 1),
            })
            rows_s.append([Image.fromarray(u0_n[pf0]), Image.fromarray(u0_d[pf0]), Image.fromarray(u7_n[pf7]), Image.fromarray(u7_d[pf7])])
            del u0_n, u0_d, u7_n, u7_d
            trim_host_ram()
            sr = sigma_results[pk][sk]
            rlbls_s.append(f"{slbl}\ntCos {sr['tcos_normal']:.3f}->{sr['tcos_derope']:.3f} | Keep {sr['keep_cos']:.3f}\nDINO Surv {sr['dino_survival']:.2f}x | Pat Surv {sr['pat_survival']:.2f}x")
        make_contact_sheet(
            rows_s, rlbls_s,
            ["c0 Normal HD", "c0 Joint 2x HD DeRoPE", "c7 Normal HD", "c7 Joint 2x HD DeRoPE"],
            out_root / f"exp57a_ltx25_sigma_law_{pk}.jpg",
            tile_size=360,
            title=f"Exp 57A: LTX-2.5 22B Joint 2x HD (1280x768) Stage-2 Sigma Tradeoff Law (0.45 vs 0.65 vs 0.85) - {pk}",
        )

    style_summary = {}
    for st_k, st_lbl in [("blueprint", "Blueprint Wireframe Style"), ("real_slider", "Real Slider v2")]:
        style_summary[st_k] = {}
        rows_st, rlbls_st = [], []
        for pk, _ in style_prompts[st_k]:
            ims_d = style_imgs[st_k][pk]
            ce2, pe2 = dino.embed_cls_and_patches([ims_d["style_2d_c0"], ims_d["style_2d_c7"]])
            ce0, pe0 = dino.embed_cls_and_patches([ims_d["style_0h_c0"], ims_d["style_0h_c7"]])
            style_summary[st_k][pk] = {
                "2d_spatial": {
                    "dino_div": round(pairwise_dino_diversity(ce2)[0], 2),
                    "pat_div": round(pairwise_patch_layout_div(pe2), 2),
                    "lum_div": round(structural_and_color_div([ims_d["style_2d_c0"], ims_d["style_2d_c7"]])[0], 2),
                },
                "det0h": {
                    "dino_div": round(pairwise_dino_diversity(ce0)[0], 2),
                    "pat_div": round(pairwise_patch_layout_div(pe0), 2),
                    "lum_div": round(structural_and_color_div([ims_d["style_0h_c0"], ims_d["style_0h_c7"]])[0], 2),
                },
            }
            rows_st.append([ims_d[k] for k in ("style_base", "style_2d_c0", "style_2d_c7", "style_0h_c0", "style_0h_c7")])
            rlbls_st.append(f"{pk}\n2D DINO {style_summary[st_k][pk]['2d_spatial']['dino_div']:.1f} | 0-Hook {style_summary[st_k][pk]['det0h']['dino_div']:.1f}")
        make_contact_sheet(
            rows_st, rlbls_st,
            ["Style Base", "+2D Spatial c0", "+2D Spatial c7", "+481KB 0-Hook c0", "+481KB 0-Hook c7"],
            out_root / f"exp57b_flux2_style_coexist_{st_k}.jpg",
            tile_size=340,
            title=f"Exp 57B-2: FLUX.2-Klein-9B Style Coexistence ({st_lbl}) + 2D Spatial Basins & 481KB 0-Hook LoRAs",
        )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "part_a_ltx25_sigma_law": sigma_results,
        "part_b1_flux2_6adapter_mi": flux2_mi,
        "part_b2_flux2_style_coexistence": style_summary,
    }
    (out_root / "exp57_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXP 57 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
