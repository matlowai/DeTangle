#!/usr/bin/env python3
"""Q33 / Exp 34: Temporal DeRoPE v2 — Zero-Hook Pass-2 Speedup, Ultra-Fast HyperFlow 14B DeRoPE & Native HD 1280x704 DeRoPE.

Three high-value follow-ups directly extending Exp 33's Temporal DeRoPE breakthrough:
  Part A (Zero-Hook Pass-2 Speed Proof, 832x480 x 73f):
    Tests our Exp 33 engineering discovery: running Pass 1 with MAIDialTurboUnclamp(M=0, g=2)
    and Pass 2 (where M=1.0!) via vanilla `comfy.sd.load_lora_for_models` (ZERO runtime hooks!)
    on pre-pruned `21.4 MB` Pika R4 B20-49 vs dynamic-hook Pass 2 vs `1,956 MB` Full Pika!
  Part B (Ultra-Fast 47-Block Pruned HyperFlow Flash 14B DeRoPE + Remapped 463 KB Zero-Hook LoRAs, 832x480 x 73f):
    Runs full Motion Lab Temporal DeRoPE on structurally pruned 47-block HyperFlow Flash 14B
    (normal vs DeRoPE vs Physically Remapped B33+37+41 463 KB zero-hook Basin c0 & c7 -> DeRoPE!).
  Part C (First-Ever Native HD 1280x704 768p Temporal DeRoPE Showdown, 73f):
    Runs `swordswoman_cartwheel` (s20260813) at TRUE HD 1280x704 comparing:
      1. Normal 1,956 MB Full Pika HD (P1 + DeRoPE)
      2. NEW: 21.4 MB Pika R4 M=0 HD P1 -> Zero-Hook 21.4 MB Pika R4 HD DeRoPE
      3. NEW: 5s HD Graft (3.91 MB 768p R1 M=0 -> 35.6 MB 768p R4) P1 -> 768p R4 HD DeRoPE

All H.264+AAC MP4s, peak-burst strips, and JSON summary saved under `$DETANGLE_TURBO_OUT/exp34_h3_derope_v2/`.
"""
from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

import exp33_h3_temporal_derope as e33
from metrics import DinoScorer, pairwise_dino_diversity, pairwise_patch_layout_div
from moss_turbo_pipe import env_path


BLOCK_MAP = {36: 33, 40: 37, 44: 41}


def load_hyperflow_pkg(comfy_root: Path):
    candidates = [
        comfy_root / "custom_nodes" / "ComfyUI-HyperFlow-Flash",
        comfy_root.parent / "ComfyUI-lab-t1" / "custom_nodes" / "ComfyUI-HyperFlow-Flash",
    ]
    pkg_dir = next((p for p in candidates if (p / "__init__.py").is_file()), None)
    if pkg_dir is None:
        raise FileNotFoundError(f"ComfyUI-HyperFlow-Flash not found in {candidates}")
    spec = importlib.util.spec_from_file_location(
        "hf_flash_pkg", str(pkg_dir / "__init__.py"), submodule_search_locations=[str(pkg_dir)]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["hf_flash_pkg"] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module("hf_flash_pkg.loader_nodes")


def remap_lora_sd(sd: dict[str, torch.Tensor], bmap: dict[int, int]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        nk = k
        for ob, nb in bmap.items():
            tok = f".blocks.{ob}."
            if tok in k:
                nk = k.replace(tok, f".blocks.{nb}.")
                break
        out[nk] = v
    return out


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp34_h3_derope_v2"
    vid_dir = out_root / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_audio as n_aud
    import comfy_extras.nodes_custom_sampler as n_cs
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3SigmaShift, _empty_av_latent
    import folder_paths
    import nodes as core_nodes

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    motion_mod, render_mod, dials_nodes = e33.load_mainodes_modules(comfy_root)
    device = torch.device("cuda:0")

    # 1. Encode prompts once and unload 32B text encoder
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    print("=== Exp 34: Encoding prompts with Qwen3-VL-32B ===")
    with torch.no_grad():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        conds = {}
        for pk, pinfo in e33.PROMPTS.items():
            c, _ = MiniMaxH3ImageToVideo.execute(
                clip=clip, vae=None, prompt=pinfo["prompt"], width=832, height=480, length=73
            ).result
            conds[pk] = c
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    vvae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_video_vae_fp16.safetensors")
    avae_path = str(models_root / "vae" / "minimax_h3" / "minimax_h3_audio_vae_fp32.safetensors")
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vvae_path))
    avae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(avae_path))

    n_oracle = motion_mod.H3JerkOracle()
    n_smear = motion_mod.H3TimeSmear()
    n_asmear = motion_mod.H3AudioSmear()
    n_v2v = motion_mod.H3V2VInit()
    n_recover = motion_mod.H3ExactRecover()
    n_arecover = motion_mod.H3AudioRecover()
    vae_dec_node = core_nodes.VAEDecode()
    vae_enc_node = core_nodes.VAEEncode()

    @torch.no_grad()
    def run_sampler(mp, cond, latent_dict, seed: int, sampler_name: str, sigmas_tensor: torch.Tensor):
        noise_obj = n_cs.RandomNoise.execute(noise_seed=seed).result[0]
        guider = n_cs.BasicGuider.execute(model=mp, conditioning=cond).result[0]
        sampler = n_cs.KSamplerSelect.execute(sampler_name=sampler_name).result[0]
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

    def make_p1_p2_sigmas(mp, sched_kind: str, steps: int, inject: float, manual_str: str = ""):
        ms = mp.get_model_object("model_sampling")
        s1 = render_mod.stage_sigmas(ms, sched_kind, manual_str, steps)
        s2 = render_mod.derope_sigmas(ms, s1, inject, steps=0)
        return s1, s2

    @torch.no_grad()
    def run_derope_pair(tag: str, pk: str, w: int, h: int, length: int, m_p1, m_p2, sampler_name: str, s1, s2):
        pinfo = e33.PROMPTS[pk]
        cond = conds[pk]
        init_lat, actual_len = _empty_av_latent(w, h, length)
        p1_lat, t_p1 = run_sampler(m_p1, cond, init_lat, pinfo["seed_p1"], sampler_name, s1)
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
        p2_lat, t_p2 = run_sampler(m_p2, cond, v2v_lat, pinfo["seed_p2"], sampler_name, s2)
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

        print(f"  [{tag}] ({w}x{h}x{length}f) P1={t_p1:.2f}s | P2={t_p2:.2f}s ({len(s2)-1}s @ {dil_len}f) | Total={t_p1+t_p2:.2f}s")
        del init_lat, p1_lat, p1_imgs_t, p1_aud, smeared_imgs, smeared_aud, dil_vlat, dil_alat, v2v_lat, p2_lat, p2_dil_t, p2_dil_aud, rec_imgs_t, rec_aud
        mm.soft_empty_cache()
        gc.collect()
        return {
            "w": w, "h": h, "length": actual_len,
            "p1_s": round(t_p1, 2), "p2_s": round(t_p2, 2), "total_s": round(t_p1 + t_p2, 2),
            "dilated_frames": int(dil_len), "dilation_ratio": round(dil_len / float(actual_len), 2),
            "p2_steps": int(len(s2) - 1),
            "normal_mp4": f"exp34_h3_derope_v2/videos/{p1_mp4.name}",
            "derope_mp4": f"exp34_h3_derope_v2/videos/{p2_mp4.name}",
        }, p1_u8, p2_u8

    summary = {"part_a_zerohook": {}, "part_b_hyperflow": {}, "part_c_hd768p": {}}
    stored: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # =========================================================================
    # PART A & C: Standard 50-block H3 FL2VA (Resume-Safe: skip if MP4s already exist!)
    # =========================================================================
    LOGGED_AC = {
        "partA_swordswoman_cartwheel_pika_r4_0hook_p2": (832, 480, 73, 27.56, 57.87, 260, 4),
        "partA_knight_sword_arc_pika_r4_0hook_p2": (832, 480, 73, 20.76, 55.05, 260, 4),
        "partC_hd_pika_full": (1280, 704, 73, 38.98, 133.63, 226, 4),
        "partC_hd_pika_r4_0hook": (1280, 704, 73, 39.55, 182.21, 260, 4),
        "partC_hd_graft5s_pika0h": (1280, 704, 73, 37.82, 140.47, 226, 4),
        "partC_hd_768p_r4_all50": (1280, 704, 73, 35.34, 173.96, 260, 4),
    }
    hd_meta = [
        ("hd_pika_full", "HD 1280x704 Full Pika (1,956 MB)", 1956.0),
        ("hd_pika_r4_0hook", "NEW HD: 21MB Pika R4 M=0 -> 0-Hook P2 (91x)", 21.4),
        ("hd_graft5s_pika0h", "NEW HD: 5s 768p Graft -> 0-Hook Pika R4 P2", 25.3),
        ("hd_768p_r4_all50", "NEW HD: 35.6MB 768p R4 All-50 M=0 -> 0-Hook Pika P2", 35.6),
    ]
    ac_tags = [f"partA_{pk}_pika_r4_0hook_p2" for pk in ("swordswoman_cartwheel", "knight_sword_arc")] + [f"partC_{hk}" for hk, _, _ in hd_meta]
    ac_all_cached = all((vid_dir / f"{t}_normal.mp4").is_file() and (vid_dir / f"{t}_derope.mp4").is_file() for t in ac_tags)

    if ac_all_cached:
        print("\n=== Skipping Part A & C: all 12 MP4s already exist on disk (loading frames for scoring) ===")
        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            tag = f"partA_{pk}_pika_r4_0hook_p2"
            w, h, ln, t1, t2, dil, p2s = LOGGED_AC[tag]
            summary["part_a_zerohook"][pk] = {
                "w": w, "h": h, "length": ln, "p1_s": t1, "p2_s": t2, "total_s": round(t1 + t2, 2),
                "dilated_frames": dil, "dilation_ratio": round(dil / float(ln), 2), "p2_steps": p2s,
                "normal_mp4": f"exp34_h3_derope_v2/videos/{tag}_normal.mp4",
                "derope_mp4": f"exp34_h3_derope_v2/videos/{tag}_derope.mp4",
            }
            stored[tag] = (e33.read_mp4_frames(vid_dir / f"{tag}_normal.mp4", w, h), e33.read_mp4_frames(vid_dir / f"{tag}_derope.mp4", w, h))
        for hk, hlbl, mb in hd_meta:
            tag = f"partC_{hk}"
            w, h, ln, t1, t2, dil, p2s = LOGGED_AC[tag]
            summary["part_c_hd768p"][hk] = {
                "w": w, "h": h, "length": ln, "p1_s": t1, "p2_s": t2, "total_s": round(t1 + t2, 2),
                "dilated_frames": dil, "dilation_ratio": round(dil / float(ln), 2), "p2_steps": p2s,
                "normal_mp4": f"exp34_h3_derope_v2/videos/{tag}_normal.mp4",
                "derope_mp4": f"exp34_h3_derope_v2/videos/{tag}_derope.mp4",
                "label": hlbl, "size_mb": mb,
            }
            stored[tag] = (e33.read_mp4_frames(vid_dir / f"{tag}_normal.mp4", w, h), e33.read_mp4_frames(vid_dir / f"{tag}_derope.mp4", w, h))
        hd_specs = [(hk, hlbl, None, None, "", None, None, mb) for hk, hlbl, mb in hd_meta]
    else:
        print("\n================ PART A & C: 50-BLOCK H3 ZERO-HOOK PASS-2 & NATIVE HD 1280x704 DEROPE ================")
        unet_path = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        base_raw = comfy.sd.load_diffusion_model(unet_path)
        base_s = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]

        lora_pika_full = "pika_h3_flex_fl2va_v1_bf16.safetensors"
        lora_pika_r4 = "minimax_h3-lightx2v/minimal_r1/pika_h3_flex_fl2va_r4_B20_49_bf16.safetensors"
        lora_768p = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"
        lora_lx8s = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"

        sd_pika_full = comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika_full), safe_load=True)
        m_pika_full, _ = comfy.sd.load_lora_for_models(base_s, None, sd_pika_full, 1.0, 0.0)
        del sd_pika_full

        sd_pika_r4 = comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika_r4), safe_load=True)
        m_pika_r4_0hook, _ = comfy.sd.load_lora_for_models(base_s, None, sd_pika_r4, 1.0, 0.0)
        del sd_pika_r4

        m_pika_r4_m0 = dials_nodes.TurboUnclamp.execute(
            model=base_s, lora_name=lora_pika_r4, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=20,
        ).result[0]
        m_hd_graft_p1 = dials_nodes.TurboUnclamp.execute(
            model=base_s, lora_name=lora_768p, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
            graft_lora_name=lora_lx8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
        ).result[0]
        m_hd_r4_all50 = dials_nodes.TurboUnclamp.execute(
            model=base_s, lora_name=lora_768p, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=4, min_block=0,
        ).result[0]

        w_lat, _ = _empty_av_latent(832, 480, 22)
        s1_pika, s2_pika = make_p1_p2_sigmas(base_s, "manual", 6, 0.48, e33.PIKA_SIGMAS)
        _ = run_sampler(m_pika_r4_0hook, conds["knight_sword_arc"], w_lat, 9999, "lcm", s2_pika)
        del w_lat
        mm.soft_empty_cache()

        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            tag = f"partA_{pk}_pika_r4_0hook_p2"
            rec, u1, u2 = run_derope_pair(tag, pk, 832, 480, 73, m_pika_r4_m0, m_pika_r4_0hook, "lcm", s1_pika, s2_pika)
            summary["part_a_zerohook"][pk] = rec
            stored[tag] = (u1, u2)

        print("\n--- Part C: Native HD 1280x704 (768p) 73f Temporal DeRoPE (swordswoman_cartwheel) ---")
        s1_5s, _ = make_p1_p2_sigmas(base_s, "simple", 5, 0.55)
        s1_4s, _ = make_p1_p2_sigmas(base_s, "simple", 4, 0.55)

        hd_specs = [
            ("hd_pika_full", "HD 1280x704 Full Pika (1,956 MB)", m_pika_full, m_pika_full, "lcm", s1_pika, s2_pika, 1956.0),
            ("hd_pika_r4_0hook", "NEW HD: 21MB Pika R4 M=0 -> 0-Hook P2 (91x)", m_pika_r4_m0, m_pika_r4_0hook, "lcm", s1_pika, s2_pika, 21.4),
            ("hd_graft5s_pika0h", "NEW HD: 5s 768p Graft -> 0-Hook Pika R4 P2", m_hd_graft_p1, m_pika_r4_0hook, "euler", s1_5s, s2_pika, 25.3),
            ("hd_768p_r4_all50", "NEW HD: 35.6MB 768p R4 All-50 M=0 -> 0-Hook Pika P2", m_hd_r4_all50, m_pika_r4_0hook, "euler", s1_4s, s2_pika, 35.6),
        ]
        for hk, hlbl, mp1, mp2, smp, s1, s2, mb in hd_specs:
            tag = f"partC_{hk}"
            rec, u1, u2 = run_derope_pair(tag, "swordswoman_cartwheel", 1280, 704, 73, mp1, mp2, smp, s1, s2)
            rec["label"] = hlbl
            rec["size_mb"] = mb
            summary["part_c_hd768p"][hk] = rec
            stored[tag] = (u1, u2)

        del base_raw, base_s, m_pika_full, m_pika_r4_0hook, m_pika_r4_m0, m_hd_graft_p1, m_hd_r4_all50
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

    # =========================================================================
    # PART B: Ultra-Fast 47-Block Structurally Pruned HyperFlow Flash 14B DeRoPE + Remapped 463 KB LoRAs!
    # =========================================================================
    print("\n================ PART B: 47-BLOCK PRUNED HYPERFLOW 14B ULTRA-FAST DEROPE + REMAPPED 463 KB LORAS ================")
    hf_nodes = load_hyperflow_pkg(comfy_root)
    hf_path = str(models_root / "diffusion_models/minimax_h3/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors")
    hf_base = hf_nodes.load_hyperflow_safetensors(hf_path)
    s1_hf = hf_nodes.step_sigmas(6)
    ms_hf = hf_base.get_model_object("model_sampling")
    s2_hf = render_mod.derope_sigmas(ms_hf, s1_hf, 0.48, steps=0)

    # Load LightX2V 463 KB DeTangle Basin LoRAs and physically remap B36,40,44 -> B33,37,41!
    det_dir = models_root / "loras" / "minimax_h3-lightx2v" / "basin_loras"
    remapped_sds = [
        remap_lora_sd(comfy.utils.load_torch_file(str(det_dir / f"h3_detangle_basin_{k}_r2_fp32.safetensors"), safe_load=True), BLOCK_MAP)
        for k in (1, 2, 3)
    ]
    def apply_corner(mp_in, signs: tuple[float, float, float], scale: float = 2.0):
        m = mp_in
        for sd, sg in zip(remapped_sds, signs):
            m, _ = comfy.sd.load_lora_for_models(m, None, sd, sg * scale, 0.0)
        return m

    hf_c0 = apply_corner(hf_base, (-1.0, -1.0, -1.0), 2.0)
    hf_c7 = apply_corner(hf_base, (+1.0, +1.0, +1.0), 2.0)

    # Warmup HyperFlow
    w_lat, _ = _empty_av_latent(832, 480, 22)
    _ = run_sampler(hf_base, conds["knight_sword_arc"], w_lat, 9999, "euler", s1_hf)
    del w_lat
    mm.soft_empty_cache()

    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        summary["part_b_hyperflow"][pk] = {}
        for bk, blbl, mp1, mp2 in [
            ("hf_base", "HyperFlow 14B 47-Blk Base (6s)", hf_base, hf_base),
            ("hf_remap_c0", "HyperFlow 14B + Remapped 463KB LoRA c0 (---) -> DeRoPE", hf_c0, hf_base),
            ("hf_remap_c7", "HyperFlow 14B + Remapped 463KB LoRA c7 (+++) -> DeRoPE", hf_c7, hf_base),
        ]:
            tag = f"partB_{pk}_{bk}"
            rec, u1, u2 = run_derope_pair(tag, pk, 832, 480, 73, mp1, mp2, "euler", s1_hf, s2_hf)
            rec["label"] = blbl
            summary["part_b_hyperflow"][pk][bk] = rec
            stored[tag] = (u1, u2)

    del hf_base, hf_c0, hf_c7, remapped_sds, vvae, avae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING & CONTACT SHEETS (DINOv2 + Burst Sharpness + Basin Survival)
    # =========================================================================
    print("\n=== Scoring Exp 34 outputs with DINOv2 & building burst comparison sheets ===")
    dino = DinoScorer(device=device)

    def score_pair(tag: str, rec: dict):
        u1, u2 = stored[tag]
        peak_f, b_idxs = e33.peak_motion_window(u1, count=6, step=2)
        m1 = e33.clip_metrics(u1, b_idxs, dino)
        m2 = e33.clip_metrics(u2, b_idxs, dino)
        p1_pils = [Image.fromarray(u1[i]) for i in b_idxs]
        p2_pils = [Image.fromarray(u2[i]) for i in b_idxs]
        e1 = dino.embed(p1_pils).detach().float().cpu()
        e2 = dino.embed(p2_pils).detach().float().cpu()
        keep = float(np.mean([float((e1[i] * e2[i]).sum().item()) for i in range(len(b_idxs))]))
        gain = (m2["burst_lapRMS"] - m1["burst_lapRMS"]) / max(1e-6, m1["burst_lapRMS"]) * 100.0
        rec["peak_frame"] = int(peak_f)
        rec["burst_frames"] = b_idxs
        rec["normal"] = m1
        rec["derope"] = m2
        rec["choreo_cos_p1_p2"] = round(keep, 4)
        rec["burst_lap_gain_pct"] = round(gain, 1)
        return p1_pils, p2_pils

    # Score Part A
    rows_a = []
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        tag = f"partA_{pk}_pika_r4_0hook_p2"
        rec = summary["part_a_zerohook"][pk]
        p1_p, p2_p = score_pair(tag, rec)
        rows_a.append((f"{pk} · 21MB Pika R4 M=0\nNormal P1 ({rec['p1_s']}s | bLap {rec['normal']['burst_lapRMS']:.1f})", p1_p))
        rows_a.append((f"{pk} · 0-Hook Pika R4 P2!\nDeRoPE ({rec['total_s']}s {rec['dilated_frames']}f | bLap {rec['derope']['burst_lapRMS']:.1f} {rec['burst_lap_gain_pct']:+.0f}%)", p2_p))
    e33.save_burst_sheet(
        rows_a, ["Burst -4", "Burst -2", "Peak f", "Burst +2", "Burst +4", "Burst +6"],
        out_root / "exp34a_zerohook_p2_speedup.jpg",
        "Exp 34A - Zero-Hook Pass-2 Pika R4 DeRoPE Speedup (M=0 P1 -> Vanilla 0-Hook 21.4 MB R4 P2)",
    )

    # Score Part B (HyperFlow 14B) + Basin Survival
    for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
        rows_b = []
        for bk in ("hf_base", "hf_remap_c0", "hf_remap_c7"):
            tag = f"partB_{pk}_{bk}"
            rec = summary["part_b_hyperflow"][pk][bk]
            p1_p, p2_p = score_pair(tag, rec)
            rows_b.append((f"{rec['label']}\nNormal ({rec['p1_s']}s | bLap {rec['normal']['burst_lapRMS']:.1f})", p1_p))
            rows_b.append((f"{rec['label']}\nDeRoPE ({rec['total_s']}s {rec['dilated_frames']}f | bLap {rec['derope']['burst_lapRMS']:.1f} {rec['burst_lap_gain_pct']:+.0f}%)", p2_p))
        # Basin survival c0 vs c7
        s6 = np.linspace(4, 68, 6).round().astype(int).tolist()
        c0n, c0d = stored[f"partB_{pk}_hf_remap_c0"]
        c7n, c7d = stored[f"partB_{pk}_hf_remap_c7"]
        db = float(np.mean([pairwise_dino_diversity(dino.embed([Image.fromarray(c0n[i]), Image.fromarray(c7n[i])]))[0] for i in s6]))
        da = float(np.mean([pairwise_dino_diversity(dino.embed([Image.fromarray(c0d[i]), Image.fromarray(c7d[i])]))[0] for i in s6]))
        summary["part_b_hyperflow"][pk]["basin_survival"] = {
            "c0_vs_c7_dino_before": round(db, 2), "c0_vs_c7_dino_after": round(da, 2),
            "retention_ratio": round(da / max(1e-6, db), 3),
        }
        e33.save_burst_sheet(
            rows_b, ["Burst -4", "Burst -2", "Peak f", "Burst +2", "Burst +4", "Burst +6"],
            out_root / f"exp34b_hyperflow_derope_{pk}.jpg",
            f"Exp 34B ({pk}) - 47-Blk Pruned HyperFlow 14B Ultra-Fast DeRoPE + Remapped 463KB LoRAs (c0 vs c7 DINO: {db:.1f}->{da:.1f})",
        )

    # Score Part C (Native HD 1280x704!)
    rows_c = []
    for hk, _, _, _, _, _, _, _ in hd_specs:
        tag = f"partC_{hk}"
        rec = summary["part_c_hd768p"][hk]
        p1_p, p2_p = score_pair(tag, rec)
        rows_c.append((f"{rec['label']}\nHD Normal ({rec['p1_s']}s | bLap {rec['normal']['burst_lapRMS']:.1f})", p1_p))
        rows_c.append((f"{rec['label']}\nHD DeRoPE ({rec['total_s']}s {rec['dilated_frames']}f | bLap {rec['derope']['burst_lapRMS']:.1f} {rec['burst_lap_gain_pct']:+.0f}%)", p2_p))
    e33.save_burst_sheet(
        rows_c, ["Burst -4", "Burst -2", "Peak f", "Burst +2", "Burst +4", "Burst +6"],
        out_root / "exp34c_hd768p_derope_swordswoman.jpg",
        "Exp 34C - Native HD 1280x704 (768p) 73f Temporal DeRoPE Showdown (Full Pika vs 21MB Zero-Hook vs 5s HD Graft)",
    )

    (out_root / "exp34_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n================ EXP 34 COMPLETE ================")
    print(json.dumps({
        "part_a_zerohook": {k: {m: v[m] for m in ("p1_s", "p2_s", "total_s", "dilated_frames", "burst_lap_gain_pct")} for k, v in summary["part_a_zerohook"].items()},
        "part_c_hd768p": {k: {m: v[m] for m in ("p1_s", "p2_s", "total_s", "dilated_frames", "burst_lap_gain_pct")} for k, v in summary["part_c_hd768p"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
