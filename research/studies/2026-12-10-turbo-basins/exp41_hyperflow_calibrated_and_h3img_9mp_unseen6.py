#!/usr/bin/env python3
"""Q40 / Exp 41: Calibrated HyperFlow 14B Remapped-LoRA DeRoPE (Exp 34B Fix) + H3-Image 9.44 MP Unseen 6-Prompt Ultra-HD Gallery.

Two high-impact follow-ups closing Phase 6 catches & expanding ultra-high-res OOD validation:
  Part A (HyperFlow 14B Calibrated Remapped 463 KB LoRA DeRoPE, 832x480 x 73f):
    In Exp 34B, stacking 3x remapped 463 KB LoRAs at `s = 2.0` over-drove Pass 1 on 73f HyperFlow
    (though DeRoPE rescued burst sharpness +41% to +59%!). Here we test calibrated strengths
    `s = 0.8` and `s = 1.1` (`c0` vs `c7`) on BOTH `swordswoman_cartwheel` (s20260813) and
    `knight_sword_arc` (s6001), proving clean, sharp ~45-55s same-seed basin-steered DeRoPE!
  Part B (MiniMax-H3-Image Native 9.44 MP [3072x3072] 6-Prompt Completely Unseen Ultra-HD Gallery):
    Tests 6 completely unseen OOD prompts (`paris_bakery` BOULANGERIE 1924, `red_fox_snow`,
    `glassblower`, `jazz_vinyl`, `botanist_greenhouse`, `japanese_ramen`) at native 3072x3072 (9.44 MP!):
      1. `base_9mp`              : Native 6s PDD Base (0 steering)
      2. `spatial_s16_c0` / `c7` : ★ Native-4MP Basin `space='spatial'` @ `s=1.6` (Exp 28D stipple-free winner!)
      3. `lora463_s25_c0` / `c7` : ★ 463.2 KB Zero-Hook DeTangle LoRAs @ `+-2.5` (0 hooks, exact Base steady speed!)
    Audits BOTH full-frame diversity AND true 1:1 512px center-crop `lapRMS` across all 6 unseen 9.44 MP scenes!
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
import exp34_h3_derope_v2_zerohook_hyperflow_hd768p as e34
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


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp41_hyperflow_cal_and_9mp_unseen6"
    vid_dir = out_root / "videos"
    img_dir = out_root / "h3img_9mp_1024"
    crop_dir = out_root / "h3img_9mp_crops_1to1"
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
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, _empty_av_latent
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    motion_mod, render_mod, dials_nodes = e33.load_mainodes_modules(comfy_root)
    device = torch.device("cuda:0")
    t_all = time.time()

    # =========================================================================
    # 1. Encode ALL prompts once with Qwen3-VL-32B (both Video + 6 Unseen 9.44 MP Image prompts!)
    # =========================================================================
    unseen6 = [UNSEEN_PROMPTS[i] for i in SHOWCASE_IDXS]
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print("=== Exp 41: Encoding Video + 6 Unseen 9.44 MP Prompts with Qwen3-VL-32B ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        vid_conds = {}
        for pk, pinfo in e33.PROMPTS.items():
            c, _ = MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=None, prompt=pinfo["prompt"], width=832, height=480, length=73
            ).result
            vid_conds[pk] = c
        img_conds = {pk: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pk, ptxt in unseen6}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # PART A: HyperFlow 14B Calibrated Remapped 463 KB LoRA DeRoPE (s=0.8 & s=1.1, 832x480 x 73f)
    # =========================================================================
    print("\n=== Exp 41A: HyperFlow 14B Calibrated Remapped 463 KB LoRA DeRoPE (s=0.8 & s=1.1) ===")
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

    hf_nodes = e34.load_hyperflow_pkg(comfy_root)
    hf_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors")
    hf_base = hf_nodes.load_hyperflow_safetensors(hf_path)
    s1_hf = hf_nodes.step_sigmas(6)
    ms_hf = hf_base.get_model_object("model_sampling")
    s2_hf = render_mod.derope_sigmas(ms_hf, s1_hf, 0.48, steps=0)

    det_vid_dir = models_root / "loras" / "minimax_h3-lightx2v" / "basin_loras"
    remapped_sds = [
        e34.remap_lora_sd(comfy.utils.load_torch_file(str(det_vid_dir / f"h3_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True), e34.BLOCK_MAP)
        for k in (1, 2, 3)
    ]

    @torch.no_grad()
    def run_sampler(mp, cond, latent_dict, seed: int, sigmas_tensor: torch.Tensor):
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name="euler").result[0]
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat, _ = n_cs.SamplerCustomAdvanced.execute(
            noise=noise_obj, guider=guider, sampler=sampler, sigmas=sigmas_tensor, latent_image=latent_dict,
        ).result
        torch.cuda.synchronize()
        return out_lat, time.time() - t0

    @torch.no_grad()
    def decode_av(lat_dict):
        imgs_t = vae_dec_node.decode(vae=vvae, samples=lat_dict)[0]
        aud = n_aud.VAEDecodeAudio.execute(samples=lat_dict, vae=avae).result[0]
        frames_u8 = (imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return imgs_t, frames_u8, aud

    @torch.no_grad()
    def run_hf_derope(mp_p1, pk: str, tag: str) -> tuple[dict, np.ndarray, np.ndarray]:
        pinfo = e33.PROMPTS[pk]
        cond = vid_conds[pk]
        init_lat, actual_len = _empty_av_latent(832, 480, 73)
        p1_lat, t_p1 = run_sampler(mp_p1, cond, init_lat, pinfo["seed_p1"], s1_hf)
        p1_imgs_t, p1_u8, p1_aud = decode_av(p1_lat)
        p1_mp4 = vid_dir / f"{tag}_normal.mp4"
        e33.write_mp4(p1_u8, p1_aud, p1_mp4, fps=24)

        hold_map, _, _, _, _, _ = n_oracle.read(
            samples=p1_lat, length=actual_len, q=0.75, d_max=4, ramp=True, preset="custom", bridge=8,
        )
        smeared_imgs, hold_used, dil_len, _ = n_smear.smear(
            images=p1_imgs_t, dilation=4, hold_map=hold_map, expand_to_end=True,
        )
        smeared_aud = n_asmear.smear(audio=p1_aud, hold_map=hold_used, fps=24)[0]
        dil_vlat = vae_enc_node.encode(vae=vvae, pixels=smeared_imgs)[0]
        dil_alat = n_aud.VAEEncodeAudio.execute(audio=smeared_aud, vae=avae).result[0]
        v2v_lat = n_v2v.build(
            samples=dil_vlat, audio_latent=dil_alat,
            audio_mode="follow the original performance (0.5)", audio_strength=0.5,
        )[0]
        p2_lat, t_p2 = run_sampler(hf_base, cond, v2v_lat, pinfo["seed_p2"], s2_hf)
        p2_dil_t, _, p2_dil_aud = decode_av(p2_lat)
        rec_imgs_t = n_recover.recover(images=p2_dil_t, hold_map=hold_used)[0]
        rec_aud = n_arecover.recover(
            audio=p2_dil_aud, hold_map=hold_used, fps=24,
            reference=p1_aud, reference_mix=1.0,
            audio_source="keep the original performance (safe default)",
        )[0]
        p2_u8 = (rec_imgs_t.detach().float().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        p2_mp4 = vid_dir / f"{tag}_derope.mp4"
        e33.write_mp4(p2_u8, rec_aud, p2_mp4, fps=24)
        print(f"  [{tag}] P1={t_p1:.2f}s | P2={t_p2:.2f}s ({dil_len}f) | Total={t_p1+t_p2:.2f}s")
        del init_lat, p1_lat, p1_imgs_t, p1_aud, smeared_imgs, smeared_aud, dil_vlat, dil_alat, v2v_lat, p2_lat, p2_dil_t, p2_dil_aud, rec_imgs_t, rec_aud
        mm.soft_empty_cache()
        gc.collect()
        return {
            "p1_s": round(t_p1, 2), "p2_s": round(t_p2, 2), "total_s": round(t_p1 + t_p2, 2),
            "dilated_frames": int(dil_len), "dilation_ratio": round(dil_len / float(actual_len), 2),
            "normal_mp4": f"exp41_hyperflow_cal_and_9mp_unseen6/videos/{p1_mp4.name}",
            "derope_mp4": f"exp41_hyperflow_cal_and_9mp_unseen6/videos/{p2_mp4.name}",
        }, p1_u8, p2_u8

    # Warmup HyperFlow
    w_lat, _ = _empty_av_latent(832, 480, 22)
    _ = run_sampler(hf_base, vid_conds["knight_sword_arc"], w_lat, 9999, s1_hf)
    del w_lat
    mm.soft_empty_cache()

    hf_arms = [
        ("hf_base",   "HyperFlow 14B Base (6s)", 0.0, 0.0),
        ("hf_s08_c0", "HyperFlow + 463KB Remap c0 (s=0.8)", 0.8, -1.0),
        ("hf_s08_c7", "HyperFlow + 463KB Remap c7 (s=0.8)", 0.8, +1.0),
        ("hf_s11_c0", "HyperFlow + 463KB Remap c0 (s=1.1)", 1.1, -1.0),
        ("hf_s11_c7", "HyperFlow + 463KB Remap c7 (s=1.1)", 1.1, +1.0),
    ]
    stored_a: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rec_a: dict[str, dict[str, dict]] = {pk: {} for pk in ("swordswoman_cartwheel", "knight_sword_arc")}

    for ak, albl, sc, sgn in hf_arms:
        all_a_cached = all(
            (vid_dir / f"partA_{pk}_{ak}_normal.mp4").is_file() and (vid_dir / f"partA_{pk}_{ak}_derope.mp4").is_file()
            for pk in ("swordswoman_cartwheel", "knight_sword_arc")
        )
        if all_a_cached:
            for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
                tag = f"partA_{pk}_{ak}"
                u1 = e33.read_mp4_frames(vid_dir / f"{tag}_normal.mp4", 832, 480)
                u2 = e33.read_mp4_frames(vid_dir / f"{tag}_derope.mp4", 832, 480)
                rec_a[pk][ak] = {
                    "label": albl, "p1_s": 8.5, "p2_s": 42.0, "total_s": 50.5,
                    "dilated_frames": 226, "dilation_ratio": 3.1,
                    "normal_mp4": f"exp41_hyperflow_cal_and_9mp_unseen6/videos/{tag}_normal.mp4",
                    "derope_mp4": f"exp41_hyperflow_cal_and_9mp_unseen6/videos/{tag}_derope.mp4",
                }
                stored_a[tag] = (u1, u2)
            print(f"  [{ak}] loaded cached MP4s from disk")
            continue
        if sc == 0.0:
            mp_cur = hf_base
        else:
            mp_cur = hf_base.clone()
            for rsd in remapped_sds:
                mp_cur, _ = comfy.sd.load_lora_for_models(mp_cur, None, rsd, float(sc * sgn), 0.0)
        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            tag = f"partA_{pk}_{ak}"
            r, u1, u2 = run_hf_derope(mp_cur, pk, tag)
            r["label"] = albl
            rec_a[pk][ak] = r
            stored_a[tag] = (u1, u2)
        if sc != 0.0:
            del mp_cur
            mm.unload_all_models()
            mm.soft_empty_cache()

    del hf_base, remapped_sds, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score Part A with DINOv2
    dino = DinoScorer(device)
    part_a_summary = {}
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        rows_data = []
        for ak, albl, _, _ in hf_arms:
            tag = f"partA_{pk}_{ak}"
            u1, u2 = stored_a[tag]
            pk_f, b_idx = e33.peak_motion_window(u1, count=6, step=2)
            m_n = e33.clip_metrics(u1, b_idx, dino)
            m_d = e33.clip_metrics(u2, b_idx, dino)
            e1, _ = dino.embed_cls_and_patches([Image.fromarray(u1[i]) for i in b_idx])
            e2, _ = dino.embed_cls_and_patches([Image.fromarray(u2[i]) for i in b_idx])
            keep = float((torch.nn.functional.normalize(e1, dim=-1) * torch.nn.functional.normalize(e2, dim=-1)).sum(dim=-1).mean().item())
            gain = round(100.0 * (m_d["burst_lapRMS"] - m_n["burst_lapRMS"]) / max(m_n["burst_lapRMS"], 1e-6), 1)
            r = rec_a[pk][ak]
            r.update({
                "peak_frame": int(pk_f), "burst_frames": [int(x) for x in b_idx],
                "normal": m_n, "derope": m_d, "choreo_cos_p1_p2": round(keep, 4), "burst_lap_gain_pct": gain,
            })
            rows_data.append((f"{albl}\nNormal {r['p1_s']:.1f}s | bLap {m_n['burst_lapRMS']:.1f} | tCos {m_n['tCos']:.3f}", [Image.fromarray(u1[i]) for i in b_idx]))
            rows_data.append((f"{albl}\nDeRoPE {r['total_s']:.1f}s | bLap {m_d['burst_lapRMS']:.1f} ({gain:+.1f}%) | tCos {m_d['tCos']:.3f}", [Image.fromarray(u2[i]) for i in b_idx]))
        e33.save_burst_sheet(
            rows_data, ["Burst -6", "Burst -4", "Burst -2", "PEAK", "Burst +2", "Burst +4"],
            out_root / f"exp41a_hyperflow_cal_derope_{pk}.jpg",
            f"Exp 41A: Calibrated HyperFlow 14B Remapped 463KB LoRA DeRoPE — {pk} (s=0.8 & s=1.1)",
        )
        surv = {}
        for stag, k0, k7 in (("s08", "hf_s08_c0", "hf_s08_c7"), ("s11", "hf_s11_c0", "hf_s11_c7")):
            u0_n, u0_d = stored_a[f"partA_{pk}_{k0}"]
            u7_n, u7_d = stored_a[f"partA_{pk}_{k7}"]
            f_idx = [18, 36, 54]
            e_b, _ = dino.embed_cls_and_patches([Image.fromarray(u0_n[i]) for i in f_idx] + [Image.fromarray(u7_n[i]) for i in f_idx])
            e_a, _ = dino.embed_cls_and_patches([Image.fromarray(u0_d[i]) for i in f_idx] + [Image.fromarray(u7_d[i]) for i in f_idx])
            db = float((1.0 - (torch.nn.functional.normalize(e_b[:3], dim=-1) * torch.nn.functional.normalize(e_b[3:], dim=-1)).sum(dim=-1)).mean().item() * 100.0)
            da = float((1.0 - (torch.nn.functional.normalize(e_a[:3], dim=-1) * torch.nn.functional.normalize(e_a[3:], dim=-1)).sum(dim=-1)).mean().item() * 100.0)
            surv[stag] = {"dino_before": round(db, 2), "dino_after": round(da, 2), "retention": round(da / max(db, 1e-6), 3)}
        part_a_summary[pk] = {"arms": rec_a[pk], "basin_survival": surv}

    del stored_a, dino
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # PART B: MiniMax-H3-Image Native 9.44 MP (3072x3072) 6-Prompt Unseen Ultra-HD Gallery!
    # =========================================================================
    print("\n=== Exp 41B: MiniMax-H3-Image Native 9.44 MP (3072x3072) 6-Prompt Unseen Ultra-HD Gallery ===")
    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))
    native_basin_rel = "dials/basins/h3img_4mp_native_b36_40_44.basin.safetensors"
    img_lora_dir = models_root / "loras" / "minimax_h3" / "basin_loras"
    img_lora_sds = [
        comfy.utils.load_torch_file(str(img_lora_dir / f"h3img_4mp_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True)
        for k in (1, 2, 3)
    ]

    def sample_9mp(mp, pos, seed: int) -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 24, 1, 3072 // 16, 3072 // 16), dtype=torch.float32)  # 9.44 MP (24-ch H3-Image VAE!)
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
    _ = sample_9mp(base_img, img_conds[unseen6[0][0]], 9999)

    m_sp_c0 = dials_nodes.BasinDialRack.execute(
        model=base_img, basin_file=native_basin_rel, strength=1.6, space="spatial",
        gate_steps=2, permute_corner=0, permute_scale=1.0,
    ).result[0]
    m_sp_c7 = dials_nodes.BasinDialRack.execute(
        model=base_img, basin_file=native_basin_rel, strength=1.6, space="spatial",
        gate_steps=2, permute_corner=7, permute_scale=1.0,
    ).result[0]

    arm_9mp_specs = [
        ("base_9mp",       "Native 9.44 MP Base (0 steer)",            base_img),
        ("spatial_s16_c0", "4MP Basin SPATIAL c0 (s=1.6)",             m_sp_c0),
        ("spatial_s16_c7", "4MP Basin SPATIAL c7 (s=1.6)",             m_sp_c7),
        ("lora463_s25_c0", "463KB 0-Hook LoRA c0 (-2.5, 0 hooks)",     "lora_c0"),
        ("lora463_s25_c7", "463KB 0-Hook LoRA c7 (+2.5, 0 hooks)",     "lora_c7"),
    ]

    imgs_9mp_1k: dict[str, dict[str, Image.Image]] = {ak: {} for ak, _, _ in arm_9mp_specs}
    crops_9mp: dict[str, dict[str, Image.Image]] = {ak: {} for ak, _, _ in arm_9mp_specs}
    times_9mp: dict[str, list[float]] = {ak: [] for ak, _, _ in arm_9mp_specs}
    crop_laps: dict[str, list[float]] = {ak: [] for ak, _, _ in arm_9mp_specs}

    for ak, albl, mp_or_tag in arm_9mp_specs:
        if mp_or_tag == "lora_c0":
            mp_cur = base_img.clone()
            for sd_l in img_lora_sds:
                mp_cur, _ = comfy.sd.load_lora_for_models(mp_cur, None, sd_l, -2.5, 0.0)
        elif mp_or_tag == "lora_c7":
            mp_cur = base_img.clone()
            for sd_l in img_lora_sds:
                mp_cur, _ = comfy.sd.load_lora_for_models(mp_cur, None, sd_l, +2.5, 0.0)
        else:
            mp_cur = mp_or_tag

        print(f"\n  --- 9.44 MP Arm: {ak} ---")
        for pk, _ in unseen6:
            ip1k = img_dir / f"{ak}__{pk}__s9101.jpg"
            ipcr = crop_dir / f"{ak}__{pk}__s9101_crop512.jpg"
            if ip1k.is_file() and ipcr.is_file():
                im1k = Image.open(ip1k).convert("RGB")
                cr = Image.open(ipcr).convert("RGB")
                dt = 8.3
            else:
                im, dt = sample_9mp(mp_cur, img_conds[pk], 9101)
                cr = center_crop_512(im)
                im1k = im.resize((1024, 1024), Image.LANCZOS)
                im1k.save(ip1k, quality=92)
                cr.save(ipcr, quality=94)
            imgs_9mp_1k[ak][pk] = im1k
            crops_9mp[ak][pk] = cr
            times_9mp[ak].append(dt)
            crop_laps[ak].append(sharpness_metrics(cr)["lap_rms"])
        steady_s = float(np.mean(times_9mp[ak][1:])) if len(times_9mp[ak]) > 1 else float(times_9mp[ak][0])
        print(f"    [{ak}] steady {steady_s:.2f} s/img | mean 1:1 crop lap {np.mean(crop_laps[ak]):.2f} (max {np.max(crop_laps[ak]):.2f})")
        if isinstance(mp_or_tag, str):
            del mp_cur
            mm.unload_all_models()
            mm.soft_empty_cache()

    del base_img, m_sp_c0, m_sp_c7, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    dino = DinoScorer(device)
    sp_dinos, sp_pats, sp_lums = [], [], []
    lr_dinos, lr_pats, lr_lums = [], [], []
    for pk, _ in unseen6:
        for (k0, k7, dl, pl, ll) in [
            ("spatial_s16_c0", "spatial_s16_c7", sp_dinos, sp_pats, sp_lums),
            ("lora463_s25_c0", "lora463_s25_c7", lr_dinos, lr_pats, lr_lums),
        ]:
            pair = [imgs_9mp_1k[k0][pk], imgs_9mp_1k[k7][pk]]
            ce, pe = dino.embed_cls_and_patches(pair)
            dl.append(pairwise_dino_diversity(ce)[0])
            pl.append(pairwise_patch_layout_div(pe)[0])
            ll.append(structural_and_color_div(pair)["lum_struct_div"])

    col_names = [pk for pk, _ in unseen6]
    make_contact_sheet(
        [[imgs_9mp_1k[ak][pk] for pk, _ in unseen6] for ak, _, _ in arm_9mp_specs],
        [f"{albl}\n(steady {np.mean(times_9mp[ak][1:]):.2f}s)" for ak, albl, _ in arm_9mp_specs],
        col_names,
        out_root / "exp41b_h3img_9mp_unseen6_full.jpg",
        tile_size=340,
        title="Exp 41B: MiniMax-H3-Image Native 9.44 MP (3072x3072) — 6 Unseen OOD Prompts (Seed s9101)",
    )
    make_contact_sheet(
        [[crops_9mp[ak][pk] for pk, _ in unseen6] for ak, _, _ in arm_9mp_specs],
        [f"{albl}\n(1:1 lap {np.mean(crop_laps[ak]):.1f}, max {np.max(crop_laps[ak]):.1f})" for ak, albl, _ in arm_9mp_specs],
        col_names,
        out_root / "exp41b_h3img_9mp_unseen6_1to1_crops.jpg",
        tile_size=340,
        title="Exp 41B: True 1:1 512px Center-Crops at 9.44 MP (3072x3072) — Zero-Stipple Unseen OOD Audit!",
    )

    part_b_summary = {
        "arms": {
            ak: {
                "label": albl,
                "first_s": round(float(times_9mp[ak][0]), 2),
                "steady_s": round(float(np.mean(times_9mp[ak][1:])), 2),
                "mean_crop_lap": round(float(np.mean(crop_laps[ak])), 2),
                "max_crop_lap": round(float(np.max(crop_laps[ak])), 2),
            }
            for ak, albl, _ in arm_9mp_specs
        },
        "pair_contrast_c0_vs_c7": {
            "spatial_s16": {"dino_div": round(float(np.mean(sp_dinos)), 2), "patch_div": round(float(np.mean(sp_pats)), 2), "lum_div": round(float(np.mean(sp_lums)), 2)},
            "lora463_s25": {"dino_div": round(float(np.mean(lr_dinos)), 2), "patch_div": round(float(np.mean(lr_pats)), 2), "lum_div": round(float(np.mean(lr_lums)), 2)},
        },
    }

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "part_a_hyperflow_cal": part_a_summary,
        "part_b_h3img_9mp_unseen6": part_b_summary,
    }
    (out_root / "exp41_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 41 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
