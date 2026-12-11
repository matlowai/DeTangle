#!/usr/bin/env python3
"""Q20 / Exp 21: MiniMax-H3 39-Frame Video 5-Step Quality Graft Showdown + Official Acc8 / 8s MI.

Tests whether our shipped `MAIDialTurboUnclamp` cross-adapter Quality Graft
(3.91 MB 4s LightX2V R1 + M=0 on Steps 1-2 -> 21 MB R4 late refiner on Steps 3-5)
delivers Pika/8s cinematic sharpness, higher motion, and wider diversity while STILL running
FASTER than 4-step 1,866 MB Full LightX2V (5.88 s/clip) and nearly 2x faster than 6-step Full Pika (9.04 s/clip)!

Compares 6 arms on 832x480 x 39-frame H3 FL2VA video (clockmaker_vid + knight_vid x 4 seeds):
  1. Full 1,866 MB LightX2V 4s (baseline)
  2. Pruned 3.91 MB LightX2V R1 B28-49 + M=0 g=2 (4s fastest)
  3. Full 1,956 MB Pika H3 Flex 6s (flagship quality reference)
  4. 5s Graft: 3.91 MB LightX2V R1 (M=0) -> 21.4 MB Pika R4 B20-49 (Steps 3-5)
  5. 5s Graft: 3.91 MB LightX2V R1 (M=0) -> 21.4 MB LightX2V 8s R4 B20-49 (Steps 3-5)
  6. 5s Graft: 3.91 MB LightX2V R1 (M=0) -> Official MiniMax Acc8 R4 B20-49 (Steps 3-5)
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


VID_PROMPTS = {
    "clockmaker_vid": (
        "An elderly female clockmaker with silver spectacles leaning over a cluttered mahogany workbench in a sunlit "
        "Swiss workshop, carefully lifting a tiny brass escapement wheel with steel tweezers while antique pocket "
        "watches and ticking wall clocks surround her, warm dust motes drifting in afternoon sunbeams, shallow depth of field."
    ),
    "knight_vid": (
        "A lone weathered knight in dented plate armor slowly walks through a misty pine forest at dawn "
        "as shafts of golden sunlight filter through the trees, cinematic 35mm handheld camera tracking smoothly."
    ),
}
VID_SEEDS = [6001, 6002, 6003, 6004]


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


def save_widescreen_grid(rows, row_labels, col_labels, out_path: Path, title: str, tw: int = 320, th: int = 186):
    pad = 8
    lw = 240
    top = 42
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
    canvas.save(out_path, quality=90)


def quick_lora_mi(lora_path: Path, device: torch.device) -> dict:
    """Fast GPU thin-QR PR / E@r1 / E@r4 summary across 50 H3 blocks."""
    early_pr, late_pr, late_e1, late_e4 = [], [], [], []
    with safe_open(str(lora_path), framework="pt", device="cpu") as f:
        ks = set(f.keys())
        for b in range(50):
            for proj in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                ka = f"diffusion_model.blocks.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.blocks.{b}.{proj}.lora_B.weight"
                if ka not in ks or kb not in ks:
                    continue
                A = f.get_tensor(ka).to(device=device, dtype=torch.float32)
                B = f.get_tensor(kb).to(device=device, dtype=torch.float32)
                Qb, Rb = torch.linalg.qr(B, mode="reduced")
                Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
                S = torch.linalg.svdvals(Rb @ Ra.T)
                s2 = S ** 2
                tot = float(s2.sum().item()) + 1e-12
                pr = float((tot ** 2) / (float((s2 ** 2).sum().item()) + 1e-12))
                if b < 25:
                    early_pr.append(pr)
                else:
                    late_pr.append(pr)
                    late_e1.append(float(s2[:1].sum().item() / tot))
                    late_e4.append(float(s2[:4].sum().item() / tot))
    torch.cuda.empty_cache()
    return {
        "file_mb": round(lora_path.stat().st_size / 1e6, 1),
        "early_B0_24_pr": round(float(np.mean(early_pr)), 2) if early_pr else 0.0,
        "late_B25_49_pr": round(float(np.mean(late_pr)), 2) if late_pr else 0.0,
        "late_e_r1": round(float(np.mean(late_e1)), 3) if late_e1 else 0.0,
        "late_e_r4": round(float(np.mean(late_e4)), 3) if late_e4 else 0.0,
    }


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp21_h3_video_quality_graft"
    out_root.mkdir(parents=True, exist_ok=True)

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

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes = load_mainodes_dials(comfy_root)
    dev = mm.get_torch_device()

    lora_4s = "minimax_h3-lightx2v/minimax_h3_fl2v_lightx2v_turbo_4step_v0.1_comfy.safetensors"
    lora_8s = "minimax_h3-lightx2v/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
    lora_pika = "pika_h3_flex_fl2va_comfy_bf16.safetensors"
    lora_acc8 = "minimax_h3/h3_acc8_fl2va.safetensors"

    # Part A: Quick MI comparison of all 4 H3 video adapters (incl. Official Acc8!)
    print("================ PART A: H3 VIDEO ADAPTERS WEIGHT-SPACE MI ================")
    mi_map = {}
    for tag, rel in [("lightx2v_4s", lora_4s), ("lightx2v_8s", lora_8s), ("pika_6s", lora_pika), ("official_acc8", lora_acc8)]:
        mi_map[tag] = quick_lora_mi(models_root / "loras" / rel, dev)
        print(f"  {tag:14s}: {mi_map[tag]}")

    # Encode video prompts with 32B TE and unload
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        vid_conds = {}
        for k, v in VID_PROMPTS.items():
            c, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt=v, width=832, height=480, length=39).result
            vid_conds[k] = c
        vid_neg, _ = MiniMaxH3ImageToVideo.execute(clip=clip, vae=None, prompt="", width=832, height=480, length=39).result
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Load H3 FL2VA + Video VAE
    print("\n================ PART B: LIVE 39-FRAME H3 VIDEO QUALITY GRAFT ================")
    unet_vid = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    vae_vid = str(models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors")
    base_raw = comfy.sd.load_diffusion_model(unet_vid)
    base_vid = MiniMaxH3SigmaShift.execute(model=base_raw, shift_video=12.0, shift_audio=3.0).result[0]
    vvae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_vid))

    m_full_4s, _ = comfy.sd.load_lora_for_models(base_vid, None, comfy.utils.load_torch_file(str(models_root / "loras" / lora_4s), safe_load=True), 1.0, 0.0)
    m_r1_4s_M0 = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28
    ).result[0]
    m_full_pika, _ = comfy.sd.load_lora_for_models(base_vid, None, comfy.utils.load_torch_file(str(models_root / "loras" / lora_pika), safe_load=True), 1.0, 0.0)
    m_graft_pika = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
        graft_lora_name=lora_pika, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]
    m_graft_8s = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
        graft_lora_name=lora_8s, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]
    m_graft_acc8 = nodes.TurboUnclamp.execute(
        model=base_vid, lora_name=lora_4s, strength=1.0, mean_clamp=0.0, gate_steps=2, max_rank=1, min_block=28,
        graft_lora_name=lora_acc8, graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=20,
    ).result[0]

    arms = [
        ("h3_full_lx2v_4s", "1,866 MB Full LightX2V (4s)", m_full_4s, 4, 1865.6),
        ("h3_r1_lx2v_4s_M0", "3.91 MB R1 B28-49 M=0 (4s)", m_r1_4s_M0, 4, 3.91),
        ("h3_full_pika_6s", "1,956 MB Full Pika Flex (6s)", m_full_pika, 6, 1956.0),
        ("h3_graft_5s_pika", "5s Graft: R1 M=0 -> 21 MB Pika R4", m_graft_pika, 5, 25.3),
        ("h3_graft_5s_lx8s", "5s Graft: R1 M=0 -> 21 MB LX2V 8s R4", m_graft_8s, 5, 25.3),
        ("h3_graft_5s_acc8", "5s Graft: R1 M=0 -> Official Acc8 R4", m_graft_acc8, 5, 25.3),
    ]

    @torch.inference_mode()
    def sample_vid(mp, cond, seed: int, steps: int):
        lat_dict, _ = _empty_av_latent(832, 480, 39)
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
        vid_lat = out_lat.unbind()[0] if hasattr(out_lat, "unbind") else (out_lat[0] if isinstance(out_lat, (list, tuple)) else out_lat)
        dec = vvae.decode(vid_lat)
        frames = dec.reshape(-1, *dec.shape[-3:]).detach().float().cpu().numpy()
        pils = [Image.fromarray((f * 255.0).round().clip(0, 255).astype(np.uint8)) for f in frames]
        diffs = [float(np.abs(frames[i + 1] - frames[i]).mean() * 255.0) for i in range(len(frames) - 1)]
        return pils[len(pils) // 2], [pils[0], pils[len(pils) // 2], pils[-1]], float(np.mean(diffs)), dt

    # Warmup
    _ = sample_vid(m_r1_4s_M0, vid_conds["knight_vid"], 9999, 4)

    mids = {a[0]: {} for a in arms}
    strips = {a[0]: {} for a in arms}
    times = {a[0]: [] for a in arms}
    mots = {a[0]: [] for a in arms}

    for pname, cond in vid_conds.items():
        for ak, albl, mp, steps, _mb in arms:
            pmids = []
            for sd in VID_SEEDS:
                mid, st3, mot, dt = sample_vid(mp, cond, sd, steps)
                pmids.append(mid)
                if sd == VID_SEEDS[0]:
                    strips[ak][pname] = st3
                times[ak].append(dt)
                mots[ak].append(mot)
            mids[ak][pname] = pmids
            print(f"  [{ak:18s}] {pname:14s} | {np.mean(times[ak][-len(VID_SEEDS):]):5.2f} s/clip | mot={np.mean(mots[ak][-len(VID_SEEDS):]):5.2f}")

        save_widescreen_grid(
            [mids[a[0]][pname] for a in arms],
            [a[1] for a in arms],
            [f"s{s}" for s in VID_SEEDS],
            out_root / f"exp21_h3_graft_{pname}_seeds.jpg",
            title=f"Exp 21 MiniMax-H3 39f Video 5-Step Quality Graft Showdown ({pname})",
        )
        save_widescreen_grid(
            [strips[a[0]][pname] for a in arms],
            [a[1] for a in arms],
            ["frame 0", "frame 19", "frame 38"],
            out_root / f"exp21_h3_graft_{pname}_temporal_s6001.jpg",
            title=f"Exp 21 H3 Video Quality Graft Temporal Flow s6001 ({pname}, 39f)",
        )

    del base_raw, base_vid, vvae, m_full_4s, m_r1_4s_M0, m_full_pika, m_graft_pika, m_graft_8s, m_graft_acc8
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    scorer = DinoScorer(device=str(dev))
    arms_metrics = {}
    for ak, albl, _mp, steps, mb in arms:
        per_p = {}
        for pname in VID_PROMPTS:
            ims = mids[ak][pname]
            emb, patches = scorer.embed_cls_and_patches(ims)
            lum_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            e3 = scorer.embed(strips[ak][pname])
            tcos = float(((e3[0] * e3[1]).sum() + (e3[1] * e3[2]).sum()).item() / 2.0)
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_rms": round(lap, 2),
                "tcos": round(tcos, 3),
            }
        arms_metrics[ak] = {
            "label": albl, "steps": steps, "size_mb": mb,
            "s_per_clip": round(float(np.mean(times[ak])), 2),
            "motion_l1": round(float(np.mean(mots[ak])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in VID_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in VID_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in VID_PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in VID_PROMPTS])), 2),
            "tcos": round(float(np.mean([per_p[p]["tcos"] for p in VID_PROMPTS])), 3),
            "per_prompt": per_p,
        }
        m = arms_metrics[ak]
        print(f"  {ak:18s} | {m['size_mb']:6.1f} MB | {m['s_per_clip']:4.2f}s | DINO={m['dino_div']:5.2f} | PatD={m['patch_div']:5.2f} | LumD={m['lum_div']:5.2f} | lap={m['lap_rms']:5.2f} | mot={m['motion_l1']:5.2f} | tCos={m['tcos']:.3f}")

    (out_root / "exp21_metrics.json").write_text(json.dumps({"part_a_mi": mi_map, "part_b_graft": arms_metrics}, indent=2))
    print(f"\nSaved {out_root / 'exp21_metrics.json'}")


if __name__ == "__main__":
    main()
