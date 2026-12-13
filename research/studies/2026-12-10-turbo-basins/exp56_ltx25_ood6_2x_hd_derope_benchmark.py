#!/usr/bin/env python3
"""Phase 11B / Exp 56: First-Ever Multi-Scene Unseen OOD-6 Joint 2x Spatial-Upscaled HD (1280x768)
`LTX-2.5 22B` Oracle Temporal DeRoPE x Pre-Cliff Spatial Basins Benchmark (24 Synced HD AV MP4s)!

Tests generalization of Exp 52's Joint 2x HD (`640x384 -> 1280x768`) Oracle DeRoPE (`H3JerkOracle('ltx-2.5')`
-> `H3ClockRemap` -> `H3TimeSmear` -> `LTXVLatentUpsampler` -> Stage-2 `[0.85, 0.725, 0.4219, 0.0]`) across
6 COMPLETELY UNSEEN dynamic action scenes (matching Exp 38 / Exp 44's 6 unseen video showcase domains):
  1. `blacksmith_forge`    (glowing steel hammer strike & flying sparks)
  2. `surfer_barrel`       (emerald curling ocean barrel wave & spray)
  3. `desert_rally`        (rally car sliding sideways through gravel dust)
  4. `ballerina_pirouette` (rapid sunlit studio pirouette spin)
  5. `steam_viaduct`       (vintage steam locomotive crossing Highland viaduct)
  6. `prague_violinist`    (rain-slicked cobblestone street violinist bowing fast)
Across same-seed Pre-Cliff Spatial Basins `c0 (---)` vs `c7 (+++)` (4 HD AV MP4s/scene = 24 HD MP4s)!
"""
from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def trim_host_ram():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def valid_mp4_49(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 100_000:
        return False
    try:
        arr = read_mp4_u8(path)
        return arr.shape[0] == LEN
    except Exception:
        return False

import exp33_h3_temporal_derope as e33
from exp43_ltx25_22b_live_basins import LTX_DISTILLED_SIGMAS
from exp50_ltx25_derope_x_precliff_basins import load_mainodes_derope_and_dials
from exp52_ltx25_2x_hd_derope_basins import STAGE2_SIGMAS, read_mp4_u8
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
)
from moss_turbo_pipe import env_path


W_S1, H_S1, LEN = 640, 384, 49

OOD6_SCENES = [
    ("blacksmith_forge", 9601, "Cinematic 35mm slow-motion footage of a burly blacksmith slamming a heavy steel hammer down onto a white-hot glowing iron blade on an anvil, bright orange sparks exploding outward across a dark smoky forge, crisp shallow depth of field."),
    ("surfer_barrel", 9602, "Dynamic ocean cinematography of a surfer carving deep inside a giant curling emerald-green barrel wave at sunset, glistening water spray and mist flying fast across the camera lens, golden light refracting through the crest."),
    ("desert_rally", 9603, "High-speed action tracking shot of a red vintage rally car drifting violently sideways around a dusty Utah red-rock canyon hairpin turn, gravel stones and sunlit ochre dust clouds erupting from spinning tires."),
    ("ballerina_pirouette", 9604, "Graceful 35mm cinema shot of a ballet dancer executing a fast continuous fouette pirouette across a sunlit hardwood dance studio floor, translucent white tulle skirt whipping outward through warm afternoon dust motes."),
    ("steam_viaduct", 9605, "Sweeping aerial tracking shot of a classic black steam locomotive thundering across a curved stone Highland viaduct, billowing thick white steam plumes into crisp misty mountain air above autumn hills."),
    ("prague_violinist", 9606, "Atmospheric 35mm tracking shot of a passionate street violinist rapidly bowing a gleaming wooden violin on rain-slicked Prague cobblestones at dusk, warm golden streetlamps reflecting on wet stone."),
]


def main():
    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp56_ltx25_ood6_2x_hd_derope"
    vid_dir = out_root / "videos"
    for d in (out_root, vid_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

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

    motion_mod, derope_mod, dials_nodes = load_mainodes_derope_and_dials(comfy_root)
    device = torch.device("cuda:0")

    # 1. Encode all 6 unseen action prompts at 24fps & 48fps
    te_path = str(models_root / "text_encoders/ltx25/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
    print("=== Exp 56: Encoding 6 Unseen Action Prompts with Gemma4-12B (24fps & 48fps) ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LTXV)
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize("blurry, low quality, distorted, static, smear"))
        conds_24, conds_48 = {}, {}
        for pk, _sd, ptxt in OOD6_SCENES:
            pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(ptxt))
            conds_24[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=24.0).result
            conds_48[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=48.0).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    # 2. Load LTX-2.5 22B Transformer + VAEs + x2 Upsampler (100% GPU-resident in 96 GiB VRAM!)
    print("=== Loading LTX-2.5 22B Transformer + VAEs + x2 Latent Upsampler (GPU-only VRAM resident) ===")
    m_ltx = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models/ltx25/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"))
    sd_v, meta_v = comfy.utils.load_torch_file(str(models_root / "vae/ltx25/ltx-2.5-video-vae-bf16.safetensors"), return_metadata=True)
    vvae = comfy.sd.VAE(sd=sd_v, metadata=meta_v)
    del sd_v
    sd_a, meta_a = comfy.utils.load_torch_file(str(models_root / "vae/ltx25/ltx-2.5-audio-vae-bf16.safetensors"), return_metadata=True)
    avae = comfy.sd.VAE(sd=sd_a, metadata=meta_a)
    del sd_a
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

    results = {}
    for pk, sd, _ptxt in OOD6_SCENES:
        results[pk] = {"arms": {}}
        for ak, albl, mp1 in [("precliff_c0", "Pre-Cliff c0 (---)", m_c0), ("precliff_c7", "Pre-Cliff c7 (+++)", m_c7)]:
            tag = f"{pk}_{ak}"
            p_norm = vid_dir / f"{tag}_normal.mp4"
            p_dr = vid_dir / f"{tag}_derope.mp4"
            if valid_mp4_49(p_norm) and valid_mp4_49(p_dr):
                print(f"  [SKIP CACHED] {tag} (both 49f HD MP4s valid on disk)")
                results[pk]["arms"][ak] = {
                    "label": albl,
                    "normal_s": 0.0,
                    "derope_s": 0.0,
                    "dilated_frames": 0,
                    "normal_mp4": f"exp56_ltx25_ood6_2x_hd_derope/videos/{tag}_normal.mp4",
                    "derope_mp4": f"exp56_ltx25_ood6_2x_hd_derope/videos/{tag}_derope.mp4",
                }
                continue
            print(f"\n--- Exp 56 Running {tag} (640x384 -> 2x HD 1280x768) ---")
            with torch.inference_mode():
                v_lat = n_lt.EmptyLTXVLatentVideo.execute(width=W_S1, height=H_S1, length=LEN, batch_size=1).result[0]
                a_lat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                init_av = n_lt.LTXVConcatAVLatent.execute(video_latent=v_lat, audio_latent=a_lat).result[0]
                p1_av, t_s1 = sample_ltx_av(mp1, conds_24[pk][0], conds_24[pk][1], init_av, sd, sigmas_s1)
                p1_vlat, p1_alat = n_lt.LTXVSeparateAVLatent.execute(av_latent=p1_av).result
                p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_alat, vae=avae).result[0]
                del v_lat, a_lat, init_av, p1_av, p1_alat

                up_norm_v = n_ltu.LTXVLatentUpsampler.execute(samples=p1_vlat, upscale_model=up_model, vae=vvae).result[0]
                norm_a = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                norm_av_in = n_lt.LTXVConcatAVLatent.execute(video_latent=up_norm_v, audio_latent=norm_a).result[0]
                norm_av_out, t_norm_s2 = sample_ltx_av(m_ltx, conds_24[pk][0], conds_24[pk][1], norm_av_in, sd + 100, sigmas_s2)
                norm_v_out, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=norm_av_out).result
                norm_hd_imgs = vae_dec_tiled.decode(vae=vvae, samples=norm_v_out, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                u8_norm = (norm_hd_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                e33.write_mp4(u8_norm, p1_aud, p_norm, fps=24)
                del up_norm_v, norm_a, norm_av_in, norm_av_out, norm_v_out, norm_hd_imgs, u8_norm
                torch.cuda.empty_cache()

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
                del p1_s1_imgs, p1_vlat
                torch.cuda.empty_cache()

                dil_vlat = vae_enc_tiled.encode(vae=vvae, pixels=smeared_imgs, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                del smeared_imgs
                up_dil_v = n_ltu.LTXVLatentUpsampler.execute(samples=dil_vlat, upscale_model=up_model, vae=vvae).result[0]
                del dil_vlat
                dil_alat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=int(dil_f), frame_rate=48.0, batch_size=1, audio_vae=avae).result[0]
                dil_av = n_lt.LTXVConcatAVLatent.execute(video_latent=up_dil_v, audio_latent=dil_alat).result[0]
                del up_dil_v, dil_alat

                p2_av, t_dr_s2 = sample_ltx_av(m_ltx, conds_48[pk][0], conds_48[pk][1], dil_av, sd + 100, sigmas_s2)
                p2_vlat, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=p2_av).result
                del dil_av, p2_av
                p2_dil_imgs = vae_dec_tiled.decode(vae=vvae, samples=p2_vlat, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                del p2_vlat
                rec_imgs = n_recover.recover(images=p2_dil_imgs, hold_map=hold_used)[0]
                del p2_dil_imgs
                u8_dr = (rec_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                e33.write_mp4(u8_dr, p1_aud, p_dr, fps=24)
                del rec_imgs, u8_dr, p1_aud
                torch.cuda.empty_cache()
                trim_host_ram()

            t_norm = t_s1 + t_norm_s2
            t_dr = t_s1 + t_dr_s2
            print(f"  [{tag}] NormalHD={t_norm:.1f}s | JointHD-DeRoPE={t_dr:.1f}s ({dil_f}f @ 48fps, 1280x768!)")
            results[pk]["arms"][ak] = {
                "label": albl,
                "normal_s": round(t_norm, 2),
                "derope_s": round(t_dr, 2),
                "dilated_frames": int(dil_f),
                "normal_mp4": f"exp56_ltx25_ood6_2x_hd_derope/videos/{tag}_normal.mp4",
                "derope_mp4": f"exp56_ltx25_ood6_2x_hd_derope/videos/{tag}_derope.mp4",
            }

    del m_ltx, m_c0, m_c7, vvae, avae, up_model
    mm.unload_all_models(); mm.soft_empty_cache(); torch.cuda.empty_cache(); trim_host_ram()

    # 3. Score ALL 24 Unseen HD AV MP4s streaming ONE scene at a time from disk (zero RAM bloat!)
    print("\n=== Exp 56: Scoring 24 Unseen OOD-6 Native HD 1280x768 AV Clips (Streaming from Disk) ===")
    dino = DinoScorer(device)
    rows_sheet, rlbls_sheet = [], []
    tcos_lifts, keeps, dino_ratios, pat_ratios, dr_times = [], [], [], [], []
    for pk, _sd, _ptxt in OOD6_SCENES:
        row_ims = []
        u8_c0_n = read_mp4_u8(vid_dir / f"{pk}_precliff_c0_normal.mp4")
        u8_c0_d = read_mp4_u8(vid_dir / f"{pk}_precliff_c0_derope.mp4")
        u8_c7_n = read_mp4_u8(vid_dir / f"{pk}_precliff_c7_normal.mp4")
        u8_c7_d = read_mp4_u8(vid_dir / f"{pk}_precliff_c7_derope.mp4")
        for ak, u8_n, u8_d in [("precliff_c0", u8_c0_n, u8_c0_d), ("precliff_c7", u8_c7_n, u8_c7_d)]:
            burst_idxs, peak_f, _ = e33.peak_motion_window(u8_n, count=6, step=2)
            m_n = e33.clip_metrics(u8_n, burst_idxs, dino)
            m_d = e33.clip_metrics(u8_d, burst_idxs, dino)
            en = dino.embed([Image.fromarray(u8_n[i]) for i in burst_idxs])
            ed = dino.embed([Image.fromarray(u8_d[i]) for i in burst_idxs])
            keep = float((en * ed).sum(dim=-1).mean().item())
            rec = results[pk]["arms"][ak]
            rec.update({
                "peak_frame": int(peak_f),
                "tcos_normal": round(m_n["tcos"], 4),
                "tcos_derope": round(m_d["tcos"], 4),
                "tcos_delta": round(m_d["tcos"] - m_n["tcos"], 4),
                "burst_lap_normal": round(m_n["burst_lap"], 2),
                "burst_lap_derope": round(m_d["burst_lap"], 2),
                "keep_cos": round(keep, 4),
            })
            tcos_lifts.append(m_d["tcos"] - m_n["tcos"])
            keeps.append(keep)
            if rec["derope_s"] > 0:
                dr_times.append(rec["derope_s"])
            row_ims.extend([Image.fromarray(u8_n[peak_f]), Image.fromarray(u8_d[peak_f])])

        # Same-seed c0 <-> c7 HD Basin Survival across Joint 2x HD DeRoPE!
        sample_fs = [0, 12, 24, 36, 48]
        cn0, pn0 = dino.embed_cls_and_patches([Image.fromarray(u8_c0_n[i]) for i in sample_fs])
        cn7, pn7 = dino.embed_cls_and_patches([Image.fromarray(u8_c7_n[i]) for i in sample_fs])
        cd0, pd0 = dino.embed_cls_and_patches([Image.fromarray(u8_c0_d[i]) for i in sample_fs])
        cd7, pd7 = dino.embed_cls_and_patches([Image.fromarray(u8_c7_d[i]) for i in sample_fs])
        del u8_c0_n, u8_c0_d, u8_c7_n, u8_c7_d
        trim_host_ram()
        d_n = float(np.mean([pairwise_dino_diversity(torch.stack([cn0[i], cn7[i]]))[0] for i in range(len(sample_fs))]))
        d_d = float(np.mean([pairwise_dino_diversity(torch.stack([cd0[i], cd7[i]]))[0] for i in range(len(sample_fs))]))
        p_n = float(np.mean([pairwise_patch_layout_div(torch.stack([pn0[i], pn7[i]])) for i in range(len(sample_fs))]))
        p_d = float(np.mean([pairwise_patch_layout_div(torch.stack([pd0[i], pd7[i]])) for i in range(len(sample_fs))]))
        results[pk]["basin_survival"] = {
            "dino_normal": round(d_n, 2), "dino_derope": round(d_d, 2), "dino_ratio": round(d_d / max(d_n, 1e-6), 3),
            "pat_normal": round(p_n, 2), "pat_derope": round(p_d, 2), "pat_ratio": round(p_d / max(p_n, 1e-6), 3),
        }
        dino_ratios.append(d_d / max(d_n, 1e-6))
        pat_ratios.append(p_d / max(p_n, 1e-6))
        rows_sheet.append(row_ims)
        r0 = results[pk]["arms"]["precliff_c0"]
        r7 = results[pk]["arms"]["precliff_c7"]
        rlbls_sheet.append(
            f"{pk}\nc0 tCos {r0['tcos_normal']:.3f}->{r0['tcos_derope']:.3f} | c7 {r7['tcos_normal']:.3f}->{r7['tcos_derope']:.3f}\n"
            f"Basin DINO {d_n:.1f}->{d_d:.1f} | PatD {p_n:.1f}->{p_d:.1f}"
        )

    make_contact_sheet(
        rows_sheet, rlbls_sheet,
        ["c0 Normal HD (1280x768)", "c0 Joint 2x HD DeRoPE", "c7 Normal HD (1280x768)", "c7 Joint 2x HD DeRoPE"],
        out_root / "exp56_ltx25_ood6_2x_hd_derope_overview.jpg",
        tile_size=360,
        title="Exp 56: Unseen OOD-6 Joint 2x HD (1280x768) LTX-2.5 22B DeRoPE x Pre-Cliff Basins (Peak-Burst Frames, 24 HD AV MP4s)",
    )

    agg = {
        "n_scenes": len(OOD6_SCENES),
        "n_mp4s": len(OOD6_SCENES) * 4,
        "mean_derope_s": round(float(np.mean(dr_times)), 2),
        "mean_tcos_delta": round(float(np.mean(tcos_lifts)), 4),
        "tcos_improved_count": f"{sum(1 for x in tcos_lifts if x > 0)}/{len(tcos_lifts)}",
        "mean_keep_cos": round(float(np.mean(keeps)), 4),
        "mean_basin_dino_ratio": round(float(np.mean(dino_ratios)), 3),
        "mean_basin_pat_ratio": round(float(np.mean(pat_ratios)), 3),
    }
    summary = {"total_time_s": round(time.time() - t_all, 1), "aggregate": agg, "scenes": results}
    (out_root / "exp56_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== EXP 56 COMPLETE (24 UNSEEN OOD-6 HD AV MP4s!) ===")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
