#!/usr/bin/env python3
"""Phase 10 / Exp 52: First-Ever Joint 2x Spatial-Upscaled HD (640x384 -> 1280x768) `LTX-2.5 22B`
Oracle-Shaped Temporal DeRoPE (`LTXVLatentUpsampler` + Distilled Stage-2 `[0.85, 0.725, 0.4219, 0.0]`)
x Same-Seed Pre-Cliff Spatial Basins!

Directly tests the mechanistic hypothesis from Exp 50:
  In Exp 50, running LTX-2.5 Pass 2 at the *same* 768x512 resolution dropped burst_lapRMS (-8.3% to -17.2%)
  because LTX-2.5's 3-step distilled stage-2 was trained specifically to pair with `LTXVLatentUpsampler` (2x)!
  Here we compare apples-to-apples NATIVE HD 1280x768 (49f, 24fps):
    - Normal HD Baseline: Stage-1 (640x384) -> LTXVLatentUpsampler (1280x768) -> Stage-2 3-step @ 24fps
    - Joint 2x HD DeRoPE: Stage-1 (640x384) -> H3JerkOracle('ltx-2.5') -> H3ClockRemap -> H3TimeSmear
                          -> VAEEncode -> LTXVLatentUpsampler (1280x768 dilated) -> Stage-2 3-step @ 48fps
                          -> VAEDecode -> H3ExactRecover (1280x768 HD + Stage-1 Base Audio!)
  Across BOTH `swordswoman_cartwheel` (s20260813) and `knight_sword_arc` (s6001) x 3 arms:
    1. `ltx25_hd_base`
    2. `ltx25_hd_precliff_c0` (shipped MAIDialBasinRack Pre-Cliff B10/16/22 c0 ---)
    3. `ltx25_hd_precliff_c7` (shipped MAIDialBasinRack Pre-Cliff B10/16/22 c7 +++)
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
from exp43_ltx25_22b_live_basins import LTX_DISTILLED_SIGMAS
from exp50_ltx25_derope_x_precliff_basins import load_mainodes_derope_and_dials
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
)
from moss_turbo_pipe import env_path


W_S1, H_S1, LEN = 640, 384, 49        # Stage-1 half-res -> 2x LTXVLatentUpsampler = 1280x768 NATIVE HD!
STAGE2_SIGMAS = [0.8500, 0.7250, 0.4219, 0.0000]  # Canonical LTX-2.5 distilled stage-2 upscaled schedule

CACHED_TIMINGS = {
    "swordswoman_cartwheel_ltx25_hd_base": (11.9, 16.6, 20.6, 113),
    "swordswoman_cartwheel_ltx25_hd_precliff_c0": (6.1, 10.8, 14.8, 113),
    "swordswoman_cartwheel_ltx25_hd_precliff_c7": (6.1, 10.8, 14.8, 113),
    "knight_sword_arc_ltx25_hd_base": (5.2, 9.8, 17.5, 161),
    "knight_sword_arc_ltx25_hd_precliff_c0": (6.1, 10.8, 18.4, 161),
    "knight_sword_arc_ltx25_hd_precliff_c7": (6.4, 11.0, 18.6, 161),
}


def read_mp4_u8(path: Path) -> np.ndarray:
    import av
    frames = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return np.stack(frames, axis=0)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp52_ltx25_2x_hd_derope_basins"
    vid_dir = out_root / "videos"
    for d in (out_root, vid_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    import comfy_extras.nodes_hunyuan as n_hy
    import comfy_extras.nodes_lt as n_lt
    import comfy_extras.nodes_lt_audio as n_lta
    import comfy_extras.nodes_lt_upsampler as n_ltu
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras", "latent_upscale_models"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    device = torch.device("cuda:0")
    t_all = time.time()

    arm_specs = [
        ("ltx25_hd_base", "LTX-2.5 2x HD (1280x768) Base"),
        ("ltx25_hd_precliff_c0", "LTX-2.5 2x HD + Pre-Cliff c0 (---)"),
        ("ltx25_hd_precliff_c7", "LTX-2.5 2x HD + Pre-Cliff c7 (+++)"),
    ]
    all_cached = all(
        (vid_dir / f"{pk}_{ak}_normal.mp4").is_file() and (vid_dir / f"{pk}_{ak}_derope.mp4").is_file()
        for pk in ("swordswoman_cartwheel", "knight_sword_arc")
        for ak, _ in arm_specs
    )

    results = {}
    stored = {}
    if all_cached:
        print("=== Exp 52: All 12 Native HD 1280x768 AV MP4s Cached on Disk — Loading for Scoring ===")
        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            results[pk] = {"arms": {}}
            for ak, albl in arm_specs:
                tag = f"{pk}_{ak}"
                t_s1, t_norm_tot, t_dr_tot, dil_f = CACHED_TIMINGS[tag]
                u8_norm = read_mp4_u8(vid_dir / f"{tag}_normal.mp4")
                u8_dr = read_mp4_u8(vid_dir / f"{tag}_derope.mp4")
                results[pk]["arms"][ak] = {
                    "label": albl,
                    "size_mb": 0.0 if ak == "ltx25_hd_base" else 1.6,
                    "p1_s": round(t_norm_tot, 2),
                    "p2_s": round(t_dr_tot - t_s1, 2),
                    "total_s": round(t_dr_tot, 2),
                    "s1_s": round(t_s1, 2),
                    "dilated_frames": int(dil_f),
                    "dilation_ratio": round(dil_f / float(LEN), 2),
                    "normal_mp4": f"exp52_ltx25_2x_hd_derope_basins/videos/{tag}_normal.mp4",
                    "derope_mp4": f"exp52_ltx25_2x_hd_derope_basins/videos/{tag}_derope.mp4",
                }
                stored[tag] = (u8_norm, u8_dr)
    else:
        motion_mod, derope_mod, dials_nodes = load_mainodes_derope_and_dials(comfy_root)
        # 1. Encode action prompts with Gemma4-12B at 24fps (Pass 1 & Normal HD) and 48fps (Joint HD DeRoPE)
        te_path = str(models_root / "text_encoders/ltx25/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
        print("=== Exp 52: Encoding Action Prompts with Gemma4-12B (24fps & 48fps) ===")
        with torch.inference_mode():
            clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LTXV)
            neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize("blurry, low quality, distorted, static, smear"))
            conds_24, conds_48 = {}, {}
            for pk, pinfo in e33.PROMPTS.items():
                pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(pinfo["prompt"]))
                conds_24[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=24.0).result
                conds_48[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=48.0).result
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        # 2. Load LTX-2.5 22B Transformer + Video/Audio VAEs + x2 Spatial Latent Upsampler
        print("=== Loading LTX-2.5 22B Transformer + VAEs + x2 Spatial Latent Upsampler ===")
        unet_path = str(models_root / "diffusion_models/ltx25/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors")
        vvae_path = str(models_root / "vae/ltx25/ltx-2.5-video-vae-bf16.safetensors")
        avae_path = str(models_root / "vae/ltx25/ltx-2.5-audio-vae-bf16.safetensors")
        m_ltx = comfy.sd.load_diffusion_model(unet_path)
        sd_v, meta_v = comfy.utils.load_torch_file(vvae_path, return_metadata=True)
        vvae = comfy.sd.VAE(sd=sd_v, metadata=meta_v)
        sd_a, meta_a = comfy.utils.load_torch_file(avae_path, return_metadata=True)
        avae = comfy.sd.VAE(sd=sd_a, metadata=meta_a)
        up_model = n_hy.LatentUpscaleModelLoader.execute(
            model_name="ltx25/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
        ).result[0]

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
        sigmas_s2 = torch.tensor(STAGE2_SIGMAS, dtype=torch.float32)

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

        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            pinfo = e33.PROMPTS[pk]
            results[pk] = {"arms": {}}
            for ak, albl, mp1 in [
                ("ltx25_hd_base", "LTX-2.5 2x HD (1280x768) Base", m_ltx),
                ("ltx25_hd_precliff_c0", "LTX-2.5 2x HD + Pre-Cliff c0 (---)", m_c0),
                ("ltx25_hd_precliff_c7", "LTX-2.5 2x HD + Pre-Cliff c7 (+++)", m_c7),
            ]:
                tag = f"{pk}_{ak}"
                print(f"\n--- Exp 52 Running {tag} (S1 {W_S1}x{H_S1} -> x2 HD 1280x768 x {LEN}f) ---")
                with torch.inference_mode():
                    v_lat = n_lt.EmptyLTXVLatentVideo.execute(width=W_S1, height=H_S1, length=LEN, batch_size=1).result[0]
                    a_lat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                    init_av = n_lt.LTXVConcatAVLatent.execute(video_latent=v_lat, audio_latent=a_lat).result[0]
                    p1_av, t_s1 = sample_ltx_av(mp1, conds_24[pk][0], conds_24[pk][1], init_av, pinfo["seed_p1"], sigmas_s1)
                    p1_vlat, p1_alat = n_lt.LTXVSeparateAVLatent.execute(av_latent=p1_av).result
                    p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_alat, vae=avae).result[0]

                    up_norm_v = n_ltu.LTXVLatentUpsampler.execute(samples=p1_vlat, upscale_model=up_model, vae=vvae).result[0]
                    norm_a = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                    norm_av_in = n_lt.LTXVConcatAVLatent.execute(video_latent=up_norm_v, audio_latent=norm_a).result[0]
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    norm_av_out, t_norm_s2 = sample_ltx_av(m_ltx, conds_24[pk][0], conds_24[pk][1], norm_av_in, pinfo["seed_p2"], sigmas_s2)
                    norm_v_out, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=norm_av_out).result
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    norm_hd_imgs = vae_dec_tiled.decode(vae=vvae, samples=norm_v_out, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                    u8_norm = (norm_hd_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    e33.write_mp4(u8_norm, p1_aud, vid_dir / f"{tag}_normal.mp4", fps=24)
                    del up_norm_v, norm_a, norm_av_in, norm_av_out, norm_v_out, norm_hd_imgs
                    mm.soft_empty_cache()

                    p1_s1_imgs = vae_dec_tiled.decode(vae=vvae, samples=p1_vlat, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                    hold_raw, _, _, _, _, _ = n_oracle.read(
                        samples=p1_vlat, length=LEN, q=0.76, d_max=2, ramp=True, preset="custom",
                        bridge=4, model_profile="ltx-2.5", fps=24,
                    )
                    hold_ltx, est_len, remap_rep, _ = n_remap.remap(hold_map=hold_raw, model_profile="ltx-2.5")
                    smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                        images=p1_s1_imgs, dilation=4, hold_map=hold_ltx, expand_to_end=False,
                    )
                    if dil_f > 449:
                        hold_raw, _, _, _, _, _ = n_oracle.read(
                            samples=p1_vlat, length=LEN, q=0.84, d_max=2, ramp=True, preset="custom",
                            bridge=4, model_profile="ltx-2.5", fps=24,
                        )
                        hold_ltx, est_len, remap_rep, _ = n_remap.remap(hold_map=hold_raw, model_profile="ltx-2.5")
                        smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                            images=p1_s1_imgs, dilation=4, hold_map=hold_ltx, expand_to_end=False,
                        )
                    del p1_s1_imgs
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    gc.collect()

                    dil_vlat = vae_enc_tiled.encode(vae=vvae, pixels=smeared_imgs, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                    del smeared_imgs
                    up_dil_v = n_ltu.LTXVLatentUpsampler.execute(samples=dil_vlat, upscale_model=up_model, vae=vvae).result[0]
                    del dil_vlat
                    dil_alat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=int(dil_f), frame_rate=48.0, batch_size=1, audio_vae=avae).result[0]
                    dil_av = n_lt.LTXVConcatAVLatent.execute(video_latent=up_dil_v, audio_latent=dil_alat).result[0]
                    del up_dil_v, dil_alat
                    mm.unload_all_models()
                    mm.soft_empty_cache()

                    p2_av, t_dr_s2 = sample_ltx_av(m_ltx, conds_48[pk][0], conds_48[pk][1], dil_av, pinfo["seed_p2"], sigmas_s2)
                    p2_vlat, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=p2_av).result
                    del dil_av, p2_av
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    p2_dil_imgs = vae_dec_tiled.decode(vae=vvae, samples=p2_vlat, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                    rec_imgs = n_recover.recover(images=p2_dil_imgs, hold_map=hold_used)[0]
                    u8_dr = (rec_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                    e33.write_mp4(u8_dr, p1_aud, vid_dir / f"{tag}_derope.mp4", fps=24)

                t_norm_tot = t_s1 + t_norm_s2
                t_dr_tot = t_s1 + t_dr_s2
                print(f"  [{tag}] S1={t_s1:.1f}s | NormalHD={t_norm_tot:.1f}s | JointHD-DeRoPE={t_dr_tot:.1f}s ({dil_f}f @ 48fps, 1280x768!)")
                results[pk]["arms"][ak] = {
                    "label": albl,
                    "size_mb": 0.0 if ak == "ltx25_hd_base" else 1.6,
                    "p1_s": round(t_norm_tot, 2),
                    "p2_s": round(t_dr_s2, 2),
                    "total_s": round(t_dr_tot, 2),
                    "s1_s": round(t_s1, 2),
                    "dilated_frames": int(dil_f),
                    "dilation_ratio": round(dil_f / float(LEN), 2),
                    "normal_mp4": f"exp52_ltx25_2x_hd_derope_basins/videos/{tag}_normal.mp4",
                    "derope_mp4": f"exp52_ltx25_2x_hd_derope_basins/videos/{tag}_derope.mp4",
                }
                stored[tag] = (u8_norm, u8_dr)
                del v_lat, a_lat, init_av, p1_av, p1_vlat, p1_alat, p1_aud, p2_vlat, p2_dil_imgs, rec_imgs
                mm.soft_empty_cache()
                gc.collect()

        del m_ltx, m_c0, m_c7, vvae, avae, up_model
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

    # 3. Score with DINOv2 + Burst Sharpness + Temporal Coherence + Basin Survival + Sheets!
    print("\n=== Exp 52: Scoring 12 Native HD 1280x768 AV Clips & Stitching Contact Sheets ===")
    dino = DinoScorer(device)
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        rows, rlabels = [], []
        for ak in ("ltx25_hd_base", "ltx25_hd_precliff_c0", "ltx25_hd_precliff_c7"):
            u8_n, u8_d = stored[f"{pk}_{ak}"]
            pk_f, b_idx = e33.peak_motion_window(u8_n, count=6, step=2)
            m_n = e33.clip_metrics(u8_n, b_idx, dino)
            m_d = e33.clip_metrics(u8_d, b_idx, dino)
            e1 = dino.embed([Image.fromarray(u8_n[i]) for i in b_idx])
            e2 = dino.embed([Image.fromarray(u8_d[i]) for i in b_idx])
            choreo = float(np.mean([float((e1[i] * e2[i]).sum().item()) for i in range(len(b_idx))]))
            gain = round((m_d["burst_lapRMS"] - m_n["burst_lapRMS"]) / max(m_n["burst_lapRMS"], 1e-6) * 100.0, 1)
            results[pk]["arms"][ak].update({
                "peak_frame": int(pk_f), "burst_frames": [int(x) for x in b_idx],
                "normal": m_n, "derope": m_d,
                "choreo_cos_p1_p2": round(choreo, 4),
                "burst_lap_gain_pct": gain,
            })
            rows.append([Image.fromarray(u8_n[i]) for i in b_idx])
            rlabels.append(f"{ak} NORMAL HD\nbLap {m_n['burst_lapRMS']:.1f} | mot {m_n['motion_L1']:.2f}")
            rows.append([Image.fromarray(u8_d[i]) for i in b_idx])
            rlabels.append(f"{ak} 2x HD DeRoPE ({gain:+.1f}%)\nbLap {m_d['burst_lapRMS']:.1f} | tCos {m_d['tCos']:.3f}")

        u8_c0_n, u8_c0_d = stored[f"{pk}_ltx25_hd_precliff_c0"]
        u8_c7_n, u8_c7_d = stored[f"{pk}_ltx25_hd_precliff_c7"]
        mid = LEN // 2
        ce_b, pe_b = dino.embed_cls_and_patches([Image.fromarray(u8_c0_n[mid]), Image.fromarray(u8_c7_n[mid])])
        ce_a, pe_a = dino.embed_cls_and_patches([Image.fromarray(u8_c0_d[mid]), Image.fromarray(u8_c7_d[mid])])
        d_bef, d_aft = pairwise_dino_diversity(ce_b)[0], pairwise_dino_diversity(ce_a)[0]
        p_bef, p_aft = pairwise_patch_layout_div(pe_b), pairwise_patch_layout_div(pe_a)
        results[pk]["basin_survival"] = {
            "dino_before": round(d_bef, 2), "dino_after": round(d_aft, 2),
            "dino_retention": round(d_aft / max(d_bef, 1e-6), 3),
            "patd_before": round(p_bef, 2), "patd_after": round(p_aft, 2),
            "patd_retention": round(p_aft / max(p_bef, 1e-6), 3),
        }
        make_contact_sheet(
            rows, rlabels, [f"Burst {i}" for i in range(len(rows[0]))],
            out_root / f"exp52_ltx25_2x_hd_derope_{pk}.jpg",
            tile_size=320,
            title=f"Exp 52: LTX-2.5 22B Joint 2x HD (1280x768) DeRoPE x Pre-Cliff Basins - {pk} (DINO {d_bef:.1f}->{d_aft:.1f})",
        )

    summary = {"total_time_s": round(time.time() - t_all, 1), "resolution": "1280x768", "scenes": results}
    (out_root / "exp52_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Exp 52 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
