#!/usr/bin/env python3
"""Exp 66C — Ideogram 4.6 2-Step (0.76s) Fine-Block AdaLN Pinpoint & Fixed .lora_B Scaling Sweep!

Exp 64 proved that dropping B00-B25 AdaLN while keeping B26-B33 AdaLN yields a SINGLE 5.69 MB, 0.76 s/img
2-step file with 0% beach/cafe cloning, letter-perfect 'BOULANGERIE 1924', and exact 12s sharpness (18.99 vs 18.97)!
This 3-minute pinpoint sweep fixes the `.lora_B.weight` scaling filter and maps B24/B25/B26/B27/B28 AdaLN cutoffs
and scales (0.5 / 0.75 / 1.0) to check if B27-33 or B26-33 @ 0.70 also cleans snow_fox to 100% spotless 1-file 0.76s!
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file, save_file

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer, pairwise_dino_diversity, sharpness_metrics  # noqa: E402
from exp64_ig46_2s_loop_and_late_adaln import (  # noqa: E402
    CORE_PROMPTS,
    CORE_SEEDS,
    IG46_MODEL,
    IG46_VAE,
    OOD_PROMPTS,
    OOD_SEEDS,
    R1_ALL_PATH,
    block_of,
    make_sheet,
    make_sigmas_2s,
    sample_custom,
)

sys.path.insert(0, str(env_path("DETANGLE_COMFYUI")))
from comfy.cli_args import args as comfy_args  # noqa: E402
comfy_args.gpu_only = True
comfy_args.disable_pinned_memory = True

import comfy.model_management as mm  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402


def scale_adaln_sd_fixed(sd: dict[str, torch.Tensor], min_block: int, adaln_scale: float) -> dict[str, torch.Tensor]:
    """Keep all non-AdaLN keys at 1.0, drop AdaLN below min_block, scale AdaLN >= min_block via .lora_B."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if "adaln" not in k:
            out[k] = v
        else:
            b = block_of(k)
            if b >= min_block and adaln_scale > 0.0:
                if ".lora_B." in k or ".lora_up." in k:
                    out[k] = (v.float() * adaln_scale).to(v.dtype)
                else:
                    out[k] = v
    return out


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp66c_ig46_2s_fine_adaln"
    tiles_dir = out_dir / "tiles"
    loras_dir = out_dir / "pruned_loras"
    for d in (out_dir, tiles_dir, loras_dir):
        d.mkdir(parents=True, exist_ok=True)

    e61_dir = turbo_out / "exp61_ig46_path2_secant_lora"
    e62_dir = turbo_out / "exp62_ig46_2s_dedup_surgery"
    conds_dir = e61_dir / "cache" / "conds"
    neg = torch.load(conds_dir / "neg_empty.pt", map_location="cpu", weights_only=False)["sched"]
    conds = {pid: torch.load(conds_dir / f"ev_{pid}.pt", map_location="cpu", weights_only=False)["sched"] for pid in CORE_PROMPTS}
    for pid in OOD_PROMPTS:
        conds[pid] = torch.load(conds_dir / f"ood_{pid}.pt", map_location="cpu", weights_only=False)["sched"]

    r1_sd = load_file(str(models_root / "loras" / R1_ALL_PATH))
    specs = [
        ("b24_10", "Unified 0.76s: B24-33 AdaLN @ 1.0", 24, 1.0),
        ("b25_10", "Unified 0.76s: B25-33 AdaLN @ 1.0", 25, 1.0),
        ("b26_10", "Unified 0.76s: B26-33 AdaLN @ 1.0 (Exp64 Ref)", 26, 1.0),
        ("b26_07", "Unified 0.76s: B26-33 AdaLN @ 0.70 (Fixed!)", 26, 0.70),
        ("b26_05", "Unified 0.76s: B26-33 AdaLN @ 0.50 (Fixed!)", 26, 0.50),
        ("b27_10", "Unified 0.76s: B27-33 AdaLN @ 1.0", 27, 1.0),
        ("b27_07", "Unified 0.76s: B27-33 AdaLN @ 0.70", 27, 0.70),
        ("b28_10", "Unified 0.76s: B28-33 AdaLN @ 1.0", 28, 1.0),
        ("b29_10", "Unified 0.76s: B29-33 AdaLN @ 1.0", 29, 1.0),
        ("all_035", "Unified 0.76s: All-34 AdaLN @ 0.35 (Fixed!)", 0, 0.35),
        ("all_050", "Unified 0.76s: All-34 AdaLN @ 0.50 (Fixed!)", 0, 0.50),
    ]

    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models" / IG46_MODEL))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / IG46_VAE)))
    mm.load_models_gpu([base_mp])
    sig_2s = make_sigmas_2s()

    all_prompts = [(pid, CORE_SEEDS) for pid in CORE_PROMPTS] + [(pid, OOD_SEEDS) for pid in OOD_PROMPTS]
    timings: dict[str, list[float]] = {}
    kb_map: dict[str, float] = {}

    for ak, albl, mb, sc in specs:
        vsd = scale_adaln_sd_fixed(r1_sd, mb, sc)
        vp = loras_dir / f"ig46_2s_{ak}_bf16.safetensors"
        save_file(vsd, str(vp))
        kb_map[ak] = vp.stat().st_size / 1000.0
        mp, _ = comfy.sd.load_lora_for_models(base_mp.clone(), None, vsd, 1.0, 0.0)
        timings[ak] = []
        for pid, seeds in all_prompts:
            for sd in seeds:
                dst = tiles_dir / f"{ak}__{pid}__s{sd}.jpg"
                if dst.exists():
                    continue
                im, dt = sample_custom(mp, mp, conds[pid], neg, sd, sig_2s, vae)
                im.save(dst, quality=94)
                timings[ak].append(dt)
        del mp
        print(f"  [66C] {ak:10s} | {kb_map[ak]:6.1f} KB | avg {np.mean(timings[ak]) if timings[ak] else 0:.2f}s | {albl}", flush=True)

    del base_mp, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    dino = DinoScorer(device="cuda:0")
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda:0").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.inference_mode()
    def clip_score_batch(ims: list[Image.Image], txt: str) -> float:
        inp = clip_proc(text=[txt], images=ims, return_tensors="pt", padding=True, truncation=True).to("cuda:0")
        return float(clip_model(**inp).logits_per_image.mean().item())

    all_texts = {**CORE_PROMPTS, **OOD_PROMPTS}
    tea_embs = {pid: dino.embed([Image.open(e61_dir / "tiles" / f"native_12s__{pid}__s{sd}.jpg").convert("RGB") for sd in seeds]).float().cpu()
                for pid, seeds in all_prompts}

    eval_list = [
        ("native_12s", "Ref: Native 12s Teacher (4.52s)", e61_dir / "tiles", 12, 0.0, 4.52),
        ("base_r1_all", "Ref: 6.69 MB R1 All (0.78s, Clones)", e62_dir / "tiles", 2, 6686.9, 0.78),
        ("no_adaln_all", "Ref: 5.39 MB No-AdaLN (0.80s, 0 Clones)", e62_dir / "tiles", 2, 5386.6, 0.80),
    ] + [(ak, albl, tiles_dir, 2, kb_map[ak], float(np.mean(timings[ak])) if timings[ak] else 0.76) for ak, albl, _, _ in specs]

    metrics_out: dict[str, Any] = {"arms": {}}
    for ak, albl, tdir, st, kb, sp in eval_list:
        clips, vts, laps, dcore = [], [], [], []
        for pid, seeds in all_prompts:
            ims = [Image.open(tdir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in seeds]
            embs = dino.embed(ims).float().cpu()
            clips.append(clip_score_batch(ims, all_texts[pid]))
            vts.append(float((1.0 - (embs * tea_embs[pid]).sum(dim=-1)).mean().item() * 100.0))
            laps.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
            if pid in CORE_PROMPTS:
                dcore.append(float(pairwise_dino_diversity(embs)[0]))
        rec = {
            "label": albl, "steps": st, "size_kb": round(kb, 1), "s_per_img": round(sp, 2),
            "clip_all6": round(float(np.mean(clips)), 2),
            "vs_tea_all6": round(float(np.mean(vts)), 2),
            "lap_all6": round(float(np.mean(laps)), 2),
            "dino_core": round(float(np.mean(dcore)), 2),
        }
        metrics_out["arms"][ak] = rec
        print(f"  {ak:12s} | {sp:4.2f}s | CLIP6={rec['clip_all6']:5.2f} | vsTea6={rec['vs_tea_all6']:5.2f} | lap={rec['lap_all6']:5.2f}", flush=True)

    (out_dir / "exp66c_metrics.json").write_text(json.dumps(metrics_out, indent=2))

    for pid, tp in [("beach", "Beach Sunset"), ("cafe_sign", "Cafe Sign")]:
        rows = [(f"{albl} | C={metrics_out['arms'][ak]['clip_all6']} T={metrics_out['arms'][ak]['vs_tea_all6']} L={metrics_out['arms'][ak]['lap_all6']}",
                 [Image.open(tdir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in CORE_SEEDS])
                for ak, albl, tdir, *_ in eval_list]
        make_sheet(rows, [f"s{sd}" for sd in CORE_SEEDS], f"Exp 66C · IG 4.6 2s Fine AdaLN Pinpoint | {tp}", out_dir / f"exp66c_{pid}.jpg")

    ood_cols = [f"{pid}_s{sd}" for pid in OOD_PROMPTS for sd in OOD_SEEDS]
    ood_rows = [(f"{albl} | C={metrics_out['arms'][ak]['clip_all6']} T={metrics_out['arms'][ak]['vs_tea_all6']} L={metrics_out['arms'][ak]['lap_all6']}",
                 [Image.open(tdir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for pid in OOD_PROMPTS for sd in OOD_SEEDS])
                for ak, albl, tdir, *_ in eval_list]
    make_sheet(ood_rows, ood_cols, "Exp 66C · IG 4.6 2s Fine AdaLN Pinpoint | Unseen OOD-3 (BOULANGERIE 1924 / Jazz Sax / Snow Fox)", out_dir / "exp66c_unseen_ood3.jpg", tile=300)
    print(f"\n[DONE] Exp 66C finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
