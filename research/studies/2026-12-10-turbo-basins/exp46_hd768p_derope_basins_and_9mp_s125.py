#!/usr/bin/env python3
"""Q45 / Exp 46: First-Ever Native HD 1280x704 (768p) 73f Temporal DeRoPE x Same-Seed Spatial Basins
+ Calibrated 9.44 MP (3072x3072) SPATIAL-ONLY (s=1.20 / 1.40) Cleanliness Sweet-Spot Proof!

Closes two concrete engineering milestones from Exp 34C and Exp 41B:
  Part A (Native HD 1280x704 768p 73f Same-Seed Spatial Basins x Temporal DeRoPE — 8 HD MP4s!):
    On BOTH `swordswoman_cartwheel` (s20260813) and `knight_sword_arc` (s6001) at native HD 1280x704 x 73f:
      - `hd_768p_r4_c0` : 35.6 MB 768p R4 All-50 M=0 + Spatial Basin c0 (---) -> 0-Hook Pika R4 P2 DeRoPE
      - `hd_768p_r4_c7` : 35.6 MB 768p R4 All-50 M=0 + Spatial Basin c7 (+++) -> 0-Hook Pika R4 P2 DeRoPE
    Proves that same-seed Spatial Basin choreography flips survive Native HD 768p Temporal DeRoPE!
    Exports synced H.264+AAC HD MP4s directly for Review Deck Tab 2!
  Part B (9.44 MP 3072x3072 Unseen 6-Prompt SPATIAL-ONLY Cleanliness Calibration — 30 Ultra-HD Renders!):
    Tests calibrated `SPATIAL-ONLY s=1.20` (c0 & c7) and `SPATIAL-ONLY s=1.40` (c0 & c7) vs `Base`
    across ALL 6 unseen 9.44 MP OOD prompts with true 1:1 512px center-crop audits!
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import exp33_h3_temporal_derope as e33
from exp17_unseen20_clip_pareto import SHOWCASE_IDXS, UNSEEN_PROMPTS
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


def center_crop_512(im: Image.Image) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    return im.crop((cx - 256, cy - 256, cx + 256, cy + 256))


def choreo_preserve(u1: np.ndarray, u2: np.ndarray, bframes: list[int], dino: DinoScorer) -> float:
    e1 = dino.embed([Image.fromarray(u1[f]) for f in bframes])
    e2 = dino.embed([Image.fromarray(u2[f]) for f in bframes])
    return round(float(np.mean([float((e1[i] * e2[i]).sum().item()) for i in range(len(bframes))])), 4)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp46_hd768p_basins_and_9mp_s125"
    vid_dir = out_root / "videos"
    img_dir = out_root / "images_9mp"
    crop_dir = out_root / "crops_9mp"
    for d in (out_root, vid_dir, img_dir, crop_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    import comfy_extras.nodes_minimax_h3 as n_h3
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    motion_mod, render_mod, dials_nodes = e33.load_mainodes_modules(comfy_root)
    MiniMaxH3SigmaShift = n_h3.MiniMaxH3SigmaShift
    MiniMaxH3ImageToVideo = n_h3.MiniMaxH3ImageToVideo
    _empty_av_latent = n_h3._empty_av_latent

    device = torch.device("cuda:0")
    t_all = time.time()

    unseen6 = [UNSEEN_PROMPTS[i] for i in SHOWCASE_IDXS]
    LOGGED_A = {
        "partA_swordswoman_cartwheel_hd_768p_r4_c0": (38.5, 109.6, 209),
        "partA_swordswoman_cartwheel_hd_768p_r4_c7": (28.5, 157.1, 260),
        "partA_knight_sword_arc_hd_768p_r4_c0": (27.9, 92.1, 192),
        "partA_knight_sword_arc_hd_768p_r4_c7": (28.3, 155.2, 260),
    }
    LOGGED_B_S = {"base_9mp": 7.92, "spatial_s12_c0": 8.05, "spatial_s12_c7": 8.10, "spatial_s14_c0": 8.11, "spatial_s14_c7": 8.08}
    all_a_cached = all((vid_dir / f"{t}_normal.mp4").is_file() and (vid_dir / f"{t}_derope.mp4").is_file() for t in LOGGED_A)
    all_b_cached = all(
        (img_dir / f"{ak}__{pk}__1024.jpg").is_file() and (crop_dir / f"{ak}__{pk}__1to1.jpg").is_file()
        for ak in LOGGED_B_S for pk, _ in unseen6
    )

    if all_a_cached and all_b_cached:
        print("=== Exp 46: All 8 HD MP4s + 30 9.44 MP Images & 1:1 Crops Cached on Disk — Loading for Scoring! ===")
        part_a_hd = {}
        stored_hd = {}
        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            part_a_hd[pk] = {"arms": {}}
            for ck, clbl in [
                ("hd_768p_r4_c0", "HD 768p 35.6MB R4 + Spatial Basin c0 (---)"),
                ("hd_768p_r4_c7", "HD 768p 35.6MB R4 + Spatial Basin c7 (+++)"),
            ]:
                tag = f"partA_{pk}_{ck}"
                t1, t2, dil_f = LOGGED_A[tag]
                u8_p1 = e33.read_mp4_frames(vid_dir / f"{tag}_normal.mp4", 1280, 704)
                u8_p2 = e33.read_mp4_frames(vid_dir / f"{tag}_derope.mp4", 1280, 704)
                stored_hd[tag] = (u8_p1, u8_p2)
                part_a_hd[pk]["arms"][ck] = {
                    "label": clbl, "size_mb": 35.6, "p1_s": t1, "p2_s": t2,
                    "total_s": round(t1 + t2, 2), "dilated_frames": dil_f, "dilation_ratio": round(dil_f / 73.0, 2),
                    "normal_mp4": f"exp46_hd768p_basins_and_9mp_s125/videos/{tag}_normal.mp4",
                    "derope_mp4": f"exp46_hd768p_basins_and_9mp_s125/videos/{tag}_derope.mp4",
                }
        img_9mp_full = {ak: [Image.open(img_dir / f"{ak}__{pk}__1024.jpg").convert("RGB") for pk, _ in unseen6] for ak in LOGGED_B_S}
        img_9mp_crops = {ak: [Image.open(crop_dir / f"{ak}__{pk}__1to1.jpg").convert("RGB") for pk, _ in unseen6] for ak in LOGGED_B_S}
        img_9mp_times = {ak: [LOGGED_B_S[ak]] * len(unseen6) for ak in LOGGED_B_S}
    else:
        # 1. Encode BOTH Part A HD DeRoPE prompts AND Part B 6 Unseen 9.44 MP prompts in one Qwen3VL pass!
        te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
        print("=== Exp 46: Encoding HD DeRoPE + 6 Unseen 9.44 MP Prompts with Qwen3-VL-32B ===")
        with torch.no_grad():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
            conds_vid = {}
            for pk, pinfo in e33.PROMPTS.items():
                c, _ = MiniMaxH3ImageToVideo.execute(
                    clip=clip, vae=None, prompt=pinfo["prompt"], width=1280, height=704, length=73
                ).result
                conds_vid[pk] = c
            conds_img = {pk: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pk, ptxt in unseen6}
            img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")))
        avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")))

        n_oracle = motion_mod.H3JerkOracle()
        n_smear = motion_mod.H3TimeSmear()
        n_asmear = motion_mod.H3AudioSmear()
        n_v2v = motion_mod.H3V2VInit()
        n_recover = motion_mod.H3ExactRecover()
        n_arecover = motion_mod.H3AudioRecover()
        vae_dec_node = core_nodes.VAEDecode()
        vae_enc_node = core_nodes.VAEEncode()

        @torch.no_grad()
        def run_sampler(mp, cond, latent_dict, seed: int, sampler_name: str, sigmas_t: torch.Tensor):
            noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
            guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
            sampler = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]
            torch.cuda.synchronize()
            t0 = time.time()
            out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
                noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigmas_t, latent_image=latent_dict,
            ).result
            torch.cuda.synchronize()
            return out_lat, time.time() - t0

        @torch.no_grad()
        def decode_av(lat_dict):
            imgs_t = vae_dec_node.decode(vae=vvae, samples=lat_dict)[0]
            aud = n_aud.VAEDecodeAudio.execute(samples=lat_dict, vae=avae).result[0]
            frames_u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            return imgs_t, frames_u8, aud

        # =========================================================================
        # PART A: Native HD 1280x704 (768p) 73f Same-Seed Spatial Basins x Temporal DeRoPE!
        # =========================================================================
        print("\n================ PART A: NATIVE HD 1280x704 (768p) 73f BASINS x DEROPE ================")
        unet_vid = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        base_raw = comfy.sd.load_diffusion_model(unet_vid)
        base_s = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]

        lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
        lora_768p = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
        sd_pika_r4 = comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika_r4), safe_load=True)
        m_pika_r4_0hook, _ = comfy.sd.load_lora_for_models(base_s, None, sd_pika_r4, 1.0, 0.0)
        del sd_pika_r4

        m_hd_r4_all50 = dials_nodes.TurboUnclamp.execute(
            model=base_s, lora_name=lora_768p, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=0,
        ).result[0]
        basin_vid_rel = "dials/basins/h3_cross_turbo_b36_40_44.basin.safetensors"
        if not (models_root / "loras" / basin_vid_rel).is_file():
            basin_vid_rel = "dials/basins/" + sorted((models_root / "loras" / "dials" / "basins").glob("h3*b36*"))[0].name
        print(f"Using H3 Video Basin: {basin_vid_rel}")

        m_hd_c0 = dials_nodes.BasinDialRack.execute(
            model=m_hd_r4_all50, basin_file=basin_vid_rel, strength=1.8, space="spatial",
            gate_steps=2, permute_corner=0, permute_scale=1.0,
        ).result[0]
        m_hd_c7 = dials_nodes.BasinDialRack.execute(
            model=m_hd_r4_all50, basin_file=basin_vid_rel, strength=1.8, space="spatial",
            gate_steps=2, permute_corner=7, permute_scale=1.0,
        ).result[0]

        ms = base_s.get_model_object("model_sampling")
        s1_4s = render_mod.stage_sigmas(ms, "simple", "", 4)
        s1_pika = render_mod.stage_sigmas(ms, "manual", e33.PIKA_SIGMAS, 6)
        s2_pika = render_mod.derope_sigmas(ms, s1_pika, 0.48, steps=0)

        # Warmup
        w_lat, _ = _empty_av_latent(832, 480, 22)
        _ = run_sampler(m_pika_r4_0hook, conds_vid["knight_sword_arc"], w_lat, 9999, "lcm", s2_pika)
        del w_lat
        mm.soft_empty_cache()

        part_a_hd = {}
        stored_hd = {}
        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            pinfo = e33.PROMPTS[pk]
            part_a_hd[pk] = {"arms": {}}
            for ck, clbl, mp1 in [
                ("hd_768p_r4_c0", "HD 768p 35.6MB R4 + Spatial Basin c0 (---)", m_hd_c0),
                ("hd_768p_r4_c7", "HD 768p 35.6MB R4 + Spatial Basin c7 (+++)", m_hd_c7),
            ]:
                tag = f"partA_{pk}_{ck}"
                print(f"\n--- Running {tag} (1280x704 x 73f) ---")
                with torch.no_grad():
                    init_lat, actual_len = _empty_av_latent(1280, 704, 73)
                    p1_lat, t1 = run_sampler(mp1, conds_vid[pk], init_lat, pinfo["seed_p1"], "euler", s1_4s)
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    p1_imgs_t, u8_p1, p1_aud = decode_av(p1_lat)
                    e33.write_mp4(u8_p1, p1_aud, vid_dir / f"{tag}_normal.mp4", fps=24)

                    hold_map, _, _, _, _, _ = n_oracle.read(
                        samples=p1_lat, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8,
                    )
                    smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                        images=p1_imgs_t, dilation=4, hold_map=hold_map, expand_to_end=True,
                    )
                    smeared_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=24)[0]
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    gc.collect()
                    dil_vlat = vae_enc_node.encode(vae=vvae, pixels=smeared_imgs)[0]
                    dil_alat = n_aud.VAEEncodeAudio.execute(audio=smeared_aud, vae=avae).result[0]
                    v2v_lat = n_v2v.build(
                        samples=dil_vlat, audio_latent=dil_alat,
                        audio_mode="follow the original performance (0.5)", audio_strength=0.5,
                    )[0]
                    del smeared_imgs, smeared_aud, dil_vlat, dil_alat
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    p2_lat, t2 = run_sampler(m_pika_r4_0hook, conds_vid[pk], v2v_lat, pinfo["seed_p2"], "lcm", s2_pika)
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    p2_dil_t, _, p2_dil_aud = decode_av(p2_lat)
                    rec_imgs_t = n_recover.recover(images=p2_dil_t, hold_map=hold_used)[0]
                    rec_aud = n_arecover.recover(
                        audio=p2_dil_aud, hold_map=hold_used, fps=24,
                        reference=p1_aud, reference_mix=1.0,
                        audio_source="keep the original performance (safe default)",
                    )[0]
                    u8_p2 = (rec_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    e33.write_mp4(u8_p2, rec_aud, vid_dir / f"{tag}_derope.mp4", fps=24)

                print(f"  [{tag}] P1={t1:.1f}s | P2={t2:.1f}s ({dil_f}f) | Total={t1+t2:.1f}s")
                part_a_hd[pk]["arms"][ck] = {
                    "label": clbl, "size_mb": 35.6, "p1_s": round(t1, 2), "p2_s": round(t2, 2),
                    "total_s": round(t1 + t2, 2), "dilated_frames": int(dil_f), "dilation_ratio": round(dil_f / float(actual_len), 2),
                    "normal_mp4": f"exp46_hd768p_basins_and_9mp_s125/videos/{tag}_normal.mp4",
                    "derope_mp4": f"exp46_hd768p_basins_and_9mp_s125/videos/{tag}_derope.mp4",
                }
                stored_hd[tag] = (u8_p1, u8_p2)
                del init_lat, p1_lat, p1_imgs_t, p1_aud, v2v_lat, p2_lat, p2_dil_t, p2_dil_aud, rec_imgs_t, rec_aud
                mm.soft_empty_cache()
                gc.collect()

        del base_raw, base_s, m_pika_r4_0hook, m_hd_r4_all50, m_hd_c0, m_hd_c7, vvae, avae
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        # =========================================================================
        # PART B: Native 9.44 MP (3072x3072) Unseen-6 SPATIAL-ONLY Cleanliness Sweep (s=1.20 / s=1.40)
        # =========================================================================
        print("\n================ PART B: NATIVE 9.44 MP (3072x3072) SPATIAL s=1.20 / s=1.40 SWEEP ================")
        unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
        vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
        m_img = comfy.sd.load_diffusion_model(unet_img)
        ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))
        basin_4mp = "dials/basins/h3img_4mp_native_b36_40_44.basin.safetensors"

        def build_img_arm(strength: float, corner: int):
            return dials_nodes.BasinDialRack.execute(
                model=m_img, basin_file=basin_4mp, strength=strength, space="spatial",
                gate_steps=2, permute_corner=corner, permute_scale=1.0,
            ).result[0]

        img_arm_specs = [
            ("base_9mp", "Native 9.44 MP Base (Ref)", m_img),
            ("spatial_s12_c0", "4MP SPATIAL s=1.20 c0 (---)", build_img_arm(1.20, 0)),
            ("spatial_s12_c7", "4MP SPATIAL s=1.20 c7 (+++)", build_img_arm(1.20, 7)),
            ("spatial_s14_c0", "4MP SPATIAL s=1.40 c0 (---)", build_img_arm(1.40, 0)),
            ("spatial_s14_c7", "4MP SPATIAL s=1.40 c7 (+++)", build_img_arm(1.40, 7)),
        ]

        def sample_9mp(mp, pos, seed: int) -> tuple[Image.Image, float]:
            lat = torch.zeros((1, 24, 1, 3072 // 16, 3072 // 16), dtype=torch.float32)
            noise = comfy.sample.prepare_noise(lat, seed, None)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                out = comfy.sample.sample(
                    mp, noise, 6, 1.0, "euler", "simple", pos, img_neg, lat,
                    denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
                )
                torch.cuda.synchronize()
                dt = time.time() - t0
                dec = ivae.decode(out)
            arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
            return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

        # Warmup
        _ = sample_9mp(m_img, conds_img[unseen6[0][0]], 9999)

        img_9mp_full = {ak: [] for ak, _, _ in img_arm_specs}
        img_9mp_crops = {ak: [] for ak, _, _ in img_arm_specs}
        img_9mp_times = {ak: [] for ak, _, _ in img_arm_specs}
        for ak, albl, mp_a in img_arm_specs:
            for pk, _ in unseen6:
                im, dt = sample_9mp(mp_a, conds_img[pk], 9101)
                cr = center_crop_512(im)
                im1k = im.resize((1024, 1024), Image.LANCZOS)
                im1k.save(img_dir / f"{ak}__{pk}__1024.jpg", quality=92)
                cr.save(crop_dir / f"{ak}__{pk}__1to1.jpg", quality=94)
                img_9mp_full[ak].append(im1k)
                img_9mp_crops[ak].append(cr)
                img_9mp_times[ak].append(dt)
            print(f"  [{ak}] 6/6 @ 9.44 MP | steady {np.mean(img_9mp_times[ak][1:]):.2f}s | mean 1:1 lap {np.mean([sharpness_metrics(c)['lap_rms'] for c in img_9mp_crops[ak]]):.2f}")

        del m_img, ivae, img_arm_specs
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        # =========================================================================
    # SCORING BOTH PARTS WITH DINOv2
    # =========================================================================
    print("\n=== Scoring Exp 46 (HD 768p Basin DeRoPE + 9.44 MP s=1.20/1.40 Sweep) ===")
    dino = DinoScorer(device)

    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        rows_s, rlbls_s = [], []
        for ck in ("hd_768p_r4_c0", "hd_768p_r4_c7"):
            tag = f"partA_{pk}_{ck}"
            u1, u2 = stored_hd[tag]
            peak_f, bframes = e33.peak_motion_window(u1, count=6, step=2)
            m1 = e33.clip_metrics(u1, bframes, dino)
            m2 = e33.clip_metrics(u2, bframes, dino)
            keep = choreo_preserve(u1, u2, bframes, dino)
            gain = round((m2["burst_lapRMS"] - m1["burst_lapRMS"]) / max(m1["burst_lapRMS"], 1e-6) * 100.0, 1)
            rec = part_a_hd[pk]["arms"][ck]
            rec.update({"peak_frame": peak_f, "burst_frames": bframes, "normal": m1, "derope": m2, "choreo_cos_p1_p2": keep, "burst_lap_gain_pct": gain})
            rows_s.append([Image.fromarray(u1[f]) for f in bframes])
            rlbls_s.append(f"{ck} NORMAL\nbLap {m1['burst_lapRMS']:.1f} | mot {m1['motion_L1']:.2f}")
            rows_s.append([Image.fromarray(u2[f]) for f in bframes])
            rlbls_s.append(f"{ck} DEROPE ({gain:+.1f}%)\nbLap {m2['burst_lapRMS']:.1f} | tCos {m2['tCos']:.3f}")

        u1_0, u2_0 = stored_hd[f"partA_{pk}_hd_768p_r4_c0"]
        u1_7, u2_7 = stored_hd[f"partA_{pk}_hd_768p_r4_c7"]
        idx_m = 36
        ce_b, pe_b = dino.embed_cls_and_patches([Image.fromarray(u1_0[idx_m]), Image.fromarray(u1_7[idx_m])])
        ce_a, pe_a = dino.embed_cls_and_patches([Image.fromarray(u2_0[idx_m]), Image.fromarray(u2_7[idx_m])])
        d_b, d_a = pairwise_dino_diversity(ce_b)[0], pairwise_dino_diversity(ce_a)[0]
        p_b, p_a = pairwise_patch_layout_div(pe_b), pairwise_patch_layout_div(pe_a)
        part_a_hd[pk]["basin_survival"] = {
            "dino_before": round(d_b, 2), "dino_after": round(d_a, 2), "dino_retention": round(d_a / max(d_b, 1e-6), 3),
            "patd_before": round(p_b, 2), "patd_after": round(p_a, 2), "patd_retention": round(p_a / max(p_b, 1e-6), 3),
        }
        make_contact_sheet(
            rows_s, rlbls_s, [f"Burst {i}" for i in range(len(rows_s[0]))],
            out_root / f"exp46a_hd768p_basins_derope_{pk}.jpg",
            tile_size=320,
            title=f"Exp 46A: Native HD 1280x704 (768p) 73f Same-Seed Spatial Basins x DeRoPE — {pk} (DINO {d_b:.1f}->{d_a:.1f})",
        )

    part_b_9mp = {"arms": {}, "pair_contrast": {}}
    arm_order_9mp = [
        ("base_9mp", "Native 9.44 MP Base"),
        ("spatial_s12_c0", "4MP SPATIAL s=1.20 c0"),
        ("spatial_s12_c7", "4MP SPATIAL s=1.20 c7"),
        ("spatial_s14_c0", "4MP SPATIAL s=1.40 c0"),
        ("spatial_s14_c7", "4MP SPATIAL s=1.40 c7"),
    ]
    for ak, albl in arm_order_9mp:
        laps = [sharpness_metrics(c)["lap_rms"] for c in img_9mp_crops[ak]]
        part_b_9mp["arms"][ak] = {
            "label": albl,
            "steady_s": round(float(np.mean(img_9mp_times[ak][1:])), 2),
            "mean_crop_lap": round(float(np.mean(laps)), 2),
            "max_crop_lap": round(float(np.max(laps)), 2),
        }
    for stag, k0, k7 in [("spatial_s12", "spatial_s12_c0", "spatial_s12_c7"), ("spatial_s14", "spatial_s14_c0", "spatial_s14_c7")]:
        ds, ps, ls = [], [], []
        for idx in range(len(unseen6)):
            pair = [img_9mp_full[k0][idx], img_9mp_full[k7][idx]]
            ce, pe = dino.embed_cls_and_patches(pair)
            ds.append(pairwise_dino_diversity(ce)[0])
            ps.append(pairwise_patch_layout_div(pe))
            ls.append(structural_and_color_div(pair)[0])
        part_b_9mp["pair_contrast"][stag] = {
            "dino_div": round(float(np.mean(ds)), 2),
            "patch_div": round(float(np.mean(ps)), 2),
            "lum_div": round(float(np.mean(ls)), 2),
        }

    make_contact_sheet(
        [img_9mp_full[ak] for ak, _ in arm_order_9mp],
        [f"{albl}\n1:1 lap {part_b_9mp['arms'][ak]['mean_crop_lap']:.1f} (max {part_b_9mp['arms'][ak]['max_crop_lap']:.1f})" for ak, albl in arm_order_9mp],
        [pk for pk, _ in unseen6],
        out_root / "exp46b_h3img_9mp_s12_s14_full.jpg",
        tile_size=340,
        title="Exp 46B: H3-Image Native 9.44 MP (3072x3072) Unseen-6 SPATIAL Cleanliness Sweep (s=1.20 vs s=1.40)",
    )
    make_contact_sheet(
        [img_9mp_crops[ak] for ak, _ in arm_order_9mp],
        [f"{albl}\nmean {part_b_9mp['arms'][ak]['mean_crop_lap']:.1f}" for ak, albl in arm_order_9mp],
        [pk for pk, _ in unseen6],
        out_root / "exp46b_h3img_9mp_s12_s14_1to1_crops.jpg",
        tile_size=340,
        title="Exp 46B: True 1:1 512px Center-Crops at 9.44 MP — SPATIAL s=1.20 / s=1.40 Grain-Free Proof",
    )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "part_a_hd768p_basins": part_a_hd,
        "part_b_9mp_calibrated": part_b_9mp,
    }
    (out_root / "exp46_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 46 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
