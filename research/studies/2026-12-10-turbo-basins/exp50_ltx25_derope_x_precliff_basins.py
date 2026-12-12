#!/usr/bin/env python3
"""Phase 9 / Exp 50: Second 22B AV DiT Family (`LTX-2.5 22B`) Oracle-Shaped Temporal DeRoPE x Pre-Cliff Spatial Basins!

Tests whether same-seed Pre-Cliff Spatial Basin choreography flips (`B10/16/22` via the real shipped `MAIDialBasinRack`)
survive full Motion Lab Temporal DeRoPE (`H3JerkOracle(model_profile='ltx-2.5') -> H3ClockRemap('ltx-2.5') ->
H3TimeSmear -> LTX-2.5 48fps V2V -> H3ExactRecover`) on a SECOND independent 22B AV Video DiT family!

On BOTH `swordswoman_cartwheel` (s20260813) and `knight_sword_arc` (s6001) at 768x512 x 49f (24fps):
  1. `ltx25_base`        : LTX-2.5 22B Distilled 8s Normal -> Oracle-Shaped LTX-2.5 Temporal DeRoPE
  2. `ltx25_precliff_c0` : LTX-2.5 + Shipped MAIDialBasinRack Pre-Cliff B10/16/22 c0 (---) -> LTX-2.5 DeRoPE
  3. `ltx25_precliff_c7` : LTX-2.5 + Shipped MAIDialBasinRack Pre-Cliff B10/16/22 c7 (+++) -> LTX-2.5 DeRoPE

Exports 12 synced H.264+AAC AV MP4s (6 Normal + 6 DeRoPE) for Review Deck Tab 2 + burst strips + Basin Survival metrics!
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image

import exp33_h3_temporal_derope as e33
from exp43_ltx25_22b_live_basins import LTX_DISTILLED_SIGMAS
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
)
from moss_turbo_pipe import env_path


W, H, LEN = 768, 512, 49
DEROPE_SIGMAS = [0.4500, 0.3412, 0.1986, 0.0000]


def load_mainodes_derope_and_dials(comfy_root: Path):
    import server
    server.PromptServer.instance = types.SimpleNamespace(routes=web.RouteTableDef())
    mn_dir = comfy_root / "custom_nodes" / "ComfyUI-MAINodes"
    if str(mn_dir) not in sys.path:
        sys.path.insert(0, str(mn_dir))

    motion_mod, render_mod, dials_nodes = e33.load_mainodes_modules(comfy_root)
    spec_dr = importlib.util.spec_from_file_location("mai_derope_any", str(mn_dir / "derope_any.py"))
    derope_mod = importlib.util.module_from_spec(spec_dr)
    spec_dr.loader.exec_module(derope_mod)
    return motion_mod, derope_mod, dials_nodes


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp50_ltx25_derope_x_basins"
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
    import comfy_extras.nodes_lt as n_lt
    import comfy_extras.nodes_lt_audio as n_lta
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    motion_mod, derope_mod, dials_nodes = load_mainodes_derope_and_dials(comfy_root)
    device = torch.device("cuda:0")
    t_all = time.time()

    # 1. Encode both action prompts with Gemma4-12B at BOTH 24fps (Pass 1) and 48fps (Pass 2 DeRoPE!)
    te_path = str(models_root / "text_encoders" / "ltx25" / "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors")
    print("=== Exp 50: Encoding Action Prompts with Gemma4-12B (24fps P1 & 48fps P2 DeRoPE) ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.LTXV)
        neg_raw = clip.encode_from_tokens_scheduled(clip.tokenize("blurry, low quality, distorted, static, smear"))
        conds_p1, conds_p2 = {}, {}
        for pk, pinfo in e33.PROMPTS.items():
            pos_raw = clip.encode_from_tokens_scheduled(clip.tokenize(pinfo["prompt"]))
            conds_p1[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=24.0).result
            conds_p2[pk] = n_lt.LTXVConditioning.execute(positive=pos_raw, negative=neg_raw, frame_rate=48.0).result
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

    # Build Pre-Cliff Basin arms directly via the real shipped MAIDialBasinRack!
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

    sigmas_p1 = torch.tensor(LTX_DISTILLED_SIGMAS, dtype=torch.float32)
    sigmas_p2 = torch.tensor(DEROPE_SIGMAS, dtype=torch.float32)

    @torch.inference_mode()
    def sample_ltx_av(mp, pos_c, neg_c, av_lat, seed: int, sampler_name: str, sigmas_t: torch.Tensor):
        noise = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_lt.LTXVDualCFGGuider.execute(model=mp, positive=pos_c, negative=neg_c, video_cfg=1.0, audio_cfg=1.0).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]
        torch.cuda.synchronize()
        t0 = time.time()
        out_av, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise, guider=guider, sampler=sampler, sigmas=sigmas_t, latent_image=av_lat,
        ).result
        torch.cuda.synchronize()
        return out_av, time.time() - t0

    results = {}
    stored = {}
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        pinfo = e33.PROMPTS[pk]
        results[pk] = {"arms": {}}
        for ak, albl, mp1 in [
            ("ltx25_base", "LTX-2.5 22B Base (8s)", m_ltx),
            ("ltx25_precliff_c0", "LTX-2.5 + Pre-Cliff B10/16/22 c0 (---)", m_c0),
            ("ltx25_precliff_c7", "LTX-2.5 + Pre-Cliff B10/16/22 c7 (+++)", m_c7),
        ]:
            tag = f"{pk}_{ak}"
            print(f"\n--- Exp 50 Running {tag} ({W}x{H} x {LEN}f) ---")
            with torch.inference_mode():
                v_lat = n_lt.EmptyLTXVLatentVideo.execute(width=W, height=H, length=LEN, batch_size=1).result[0]
                a_lat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=LEN, frame_rate=24.0, batch_size=1, audio_vae=avae).result[0]
                init_av = n_lt.LTXVConcatAVLatent.execute(video_latent=v_lat, audio_latent=a_lat).result[0]
                p1_av, t1 = sample_ltx_av(mp1, conds_p1[pk][0], conds_p1[pk][1], init_av, pinfo["seed_p1"], "euler", sigmas_p1)
                p1_vlat, p1_alat = n_lt.LTXVSeparateAVLatent.execute(av_latent=p1_av).result
                p1_imgs = vae_dec_tiled.decode(vae=vvae, samples=p1_vlat, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                p1_aud = n_aud.VAEDecodeAudio.execute(samples=p1_alat, vae=avae).result[0]
                u8_p1 = (p1_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                e33.write_mp4(u8_p1, p1_aud, vid_dir / f"{tag}_normal.mp4", fps=24)

                # Oracle on LTX-2.5's own 128ch latent -> ClockRemap('ltx-2.5') -> TimeSmear (8k+1 grid!)
                hold_raw, _, _, _, _, _ = n_oracle.read(
                    samples=p1_vlat, length=LEN, q=0.75, d_max=3, ramp=True, preset="custom",
                    bridge=8, model_profile="ltx-2.5", fps=24,
                )
                hold_ltx, est_len, remap_rep, _ = n_remap.remap(hold_map=hold_raw, model_profile="ltx-2.5")
                smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                    images=p1_imgs, dilation=4, hold_map=hold_ltx, expand_to_end=False,
                )
                # Keep safely within LTX-2.5's 960-frame (20s @ 48fps) positional cap
                if dil_f > 953:
                    print(f"  [cap guard] dil_f={dil_f} > 953, clamping d_max=2")
                    hold_raw, _, _, _, _, _ = n_oracle.read(
                        samples=p1_vlat, length=LEN, q=0.78, d_max=2, ramp=True, preset="custom",
                        bridge=4, model_profile="ltx-2.5", fps=24,
                    )
                    hold_ltx, est_len, remap_rep, _ = n_remap.remap(hold_map=hold_raw, model_profile="ltx-2.5")
                    smeared_imgs, hold_used, dil_f, _ = n_smear.smear(
                        images=p1_imgs, dilation=4, hold_map=hold_ltx, expand_to_end=False,
                    )

                mm.unload_all_models()
                mm.soft_empty_cache()
                gc.collect()

                dil_vlat = vae_enc_tiled.encode(vae=vvae, pixels=smeared_imgs, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                dil_alat = n_lta.LTXVEmptyLatentAudio.execute(frames_number=int(dil_f), frame_rate=48.0, batch_size=1, audio_vae=avae).result[0]
                dil_av = n_lt.LTXVConcatAVLatent.execute(video_latent=dil_vlat, audio_latent=dil_alat).result[0]
                del smeared_imgs, dil_vlat, dil_alat
                mm.unload_all_models()
                mm.soft_empty_cache()

                p2_av, t2 = sample_ltx_av(m_ltx, conds_p2[pk][0], conds_p2[pk][1], dil_av, pinfo["seed_p2"], "euler_ancestral", sigmas_p2)
                p2_vlat, _ = n_lt.LTXVSeparateAVLatent.execute(av_latent=p2_av).result
                mm.unload_all_models()
                mm.soft_empty_cache()
                p2_dil_imgs = vae_dec_tiled.decode(vae=vvae, samples=p2_vlat, tile_size=512, overlap=64, temporal_size=64, temporal_overlap=16)[0]
                rec_imgs = n_recover.recover(images=p2_dil_imgs, hold_map=hold_used)[0]
                u8_p2 = (rec_imgs.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                e33.write_mp4(u8_p2, p1_aud, vid_dir / f"{tag}_derope.mp4", fps=24)

            print(f"  [{tag}] P1={t1:.1f}s | P2={t2:.1f}s ({dil_f}f @ 48fps) | Total={t1+t2:.1f}s")
            results[pk]["arms"][ak] = {
                "label": albl, "p1_s": round(t1, 2), "p2_s": round(t2, 2), "total_s": round(t1 + t2, 2),
                "dilated_frames": int(dil_f), "dilation_ratio": round(dil_f / float(LEN), 2),
                "normal_mp4": f"exp50_ltx25_derope_x_basins/videos/{tag}_normal.mp4",
                "derope_mp4": f"exp50_ltx25_derope_x_basins/videos/{tag}_derope.mp4",
            }
            stored[tag] = (u8_p1, u8_p2)
            del v_lat, a_lat, init_av, p1_av, p1_vlat, p1_alat, p1_imgs, p1_aud, dil_av, p2_av, p2_vlat, p2_dil_imgs, rec_imgs
            mm.soft_empty_cache()
            gc.collect()

    del m_ltx, m_c0, m_c7, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score with DINOv2 & build burst contact sheets!
    print("\n=== Scoring Exp 50 (LTX-2.5 22B DeRoPE x Pre-Cliff Spatial Basins) ===")
    dino = DinoScorer(device)
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        rows_s, rlbls_s = [], []
        for ak in ("ltx25_base", "ltx25_precliff_c0", "ltx25_precliff_c7"):
            tag = f"{pk}_{ak}"
            u1, u2 = stored[tag]
            peak_f, bframes = e33.peak_motion_window(u1, count=6, step=2)
            m1 = e33.clip_metrics(u1, bframes, dino)
            m2 = e33.clip_metrics(u2, bframes, dino)
            e1 = dino.embed([Image.fromarray(u1[f]) for f in bframes])
            e2 = dino.embed([Image.fromarray(u2[f]) for f in bframes])
            keep = round(float(np.mean([float((e1[i] * e2[i]).sum().item()) for i in range(len(bframes))])), 4)
            gain = round((m2["burst_lapRMS"] - m1["burst_lapRMS"]) / max(m1["burst_lapRMS"], 1e-6) * 100.0, 1)
            rec = results[pk]["arms"][ak]
            rec.update({"peak_frame": peak_f, "burst_frames": bframes, "normal": m1, "derope": m2, "choreo_cos_p1_p2": keep, "burst_lap_gain_pct": gain})
            rows_s.append([Image.fromarray(u1[f]) for f in bframes])
            rlbls_s.append(f"{ak} NORMAL\nbLap {m1['burst_lapRMS']:.1f} | mot {m1['motion_L1']:.2f}")
            rows_s.append([Image.fromarray(u2[f]) for f in bframes])
            rlbls_s.append(f"{ak} DEROPE ({gain:+.1f}%)\nbLap {m2['burst_lapRMS']:.1f} | tCos {m2['tCos']:.3f}")

        u1_0, u2_0 = stored[f"{pk}_ltx25_precliff_c0"]
        u1_7, u2_7 = stored[f"{pk}_ltx25_precliff_c7"]
        mid = LEN // 2
        ce_b, pe_b = dino.embed_cls_and_patches([Image.fromarray(u1_0[mid]), Image.fromarray(u1_7[mid])])
        ce_a, pe_a = dino.embed_cls_and_patches([Image.fromarray(u2_0[mid]), Image.fromarray(u2_7[mid])])
        d_b, d_a = pairwise_dino_diversity(ce_b)[0], pairwise_dino_diversity(ce_a)[0]
        p_b, p_a = pairwise_patch_layout_div(pe_b), pairwise_patch_layout_div(pe_a)
        results[pk]["basin_survival"] = {
            "dino_before": round(d_b, 2), "dino_after": round(d_a, 2), "dino_retention": round(d_a / max(d_b, 1e-6), 3),
            "patd_before": round(p_b, 2), "patd_after": round(p_a, 2), "patd_retention": round(p_a / max(p_b, 1e-6), 3),
        }
        make_contact_sheet(
            rows_s, rlbls_s, [f"Burst {i}" for i in range(len(rows_s[0]))],
            out_root / f"exp50_ltx25_derope_basins_{pk}.jpg",
            tile_size=300,
            title=f"Exp 50: LTX-2.5 22B Oracle Temporal DeRoPE x Pre-Cliff Spatial Basins - {pk} (DINO {d_b:.1f}->{d_a:.1f})",
        )

    summary = {"total_time_s": round(time.time() - t_all, 1), "scenes": results}
    (out_root / "exp50_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 50 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
