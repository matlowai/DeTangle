#!/usr/bin/env python3
"""Exp 62 — Ideogram 4.6 2-Step (0.82s) Duplication & Warping Causal Surgery (ZERO Retraining!).

Target: `6.69 MB R1 @ [0.9999, 0.8880, 0.0]` (`0.82 s/img` in 2 NFEs!) already hits razor-sharp
photography on `BOULANGERIE 1924`, `clockmaker`, and `street_sax`, but spawns multi-subject cloning
& warping on `beach` (2-3 women) and `snow_fox` (2-headed fox).

This 17-arm causal ablation (~4.5 min on GPU 1, 100% VRAM-resident) isolates the EXACT circuit
causing 2s cloning/warping vs 2s sharpening, and tests Step-1/Step-2 Split Surgeries — including
pairing `Exp 61`'s zero-clone Native 12s-Teacher Step-1 LoRA (`nat_2s_split_s1`, loss=0.44) with
DMD-derived `6.69 MB R1` / `No-AdaLN R1` / `26.5 MB R4` on Step 2!
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors.torch import load_file, save_file

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402
from metrics import DinoScorer, pairwise_dino_diversity, sharpness_metrics  # noqa: E402

sys.path.insert(0, str(env_path("DETANGLE_COMFYUI")))
from comfy.cli_args import args as comfy_args  # noqa: E402
comfy_args.gpu_only = True
comfy_args.disable_pinned_memory = True


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)


def laplacian_rms(im: Image.Image) -> float:
    return float(sharpness_metrics(im)["lap_rms"])

import comfy.model_management as mm  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from comfy_extras.nodes_ideogram4 import ideogram4_sigmas  # noqa: E402


IG46_MODEL = "ig4/ideogram_4.6_bf16.safetensors"
IG46_VAE = "flux2-vae.safetensors"
R1_ALL_PATH = "ig4/minimal_r1/ideogram_4_6_turbotime_transfer_r1_all_bf16.safetensors"
R4_ALL_PATH = "ig4/minimal_r1/ideogram_4_6_turbotime_transfer_r4_all_bf16.safetensors"
W1W3_820KB_PATH = "ig4/minimal_r1/ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors"

CORE_PROMPTS: dict[str, str] = {
    "beach": (
        "Candid 35mm film photograph of a pretty young woman in her mid-twenties with windblown chestnut hair "
        "wearing a flowing white linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset, distant weathered wooden pier and sea stacks in hazy orange light, gentle foam waves "
        "curling over dark sand, scattered driftwood, silhouettes of seabirds gliding across pastel clouds, "
        "tiny lighthouse on a rocky headland far behind, warm rim lighting, natural motion, Kodak Portra 400"
    ),
    "clockmaker": (
        "Close-up editorial photograph of an elderly Swiss clockmaker with silver hair, brass spectacles, and a "
        "worn dark waistcoat sitting at a cluttered mahogany workbench under a warm green-shaded banker's lamp, "
        "assembling a golden pocket watch with fine tweezers, dozens of tiny brass gears and screwdrivers "
        "scattered across the wood, antique wooden cuckoo clocks lining the shadowed workshop wall, a curled "
        "tabby cat sleeping beside a porcelain teacup, shallow depth of field, rich warm tungsten glow"
    ),
    "cafe_sign": (
        "Street-level morning photograph of a vintage dark-green wooden sidewalk chalkboard sign outside a cozy "
        "Parisian bakery cafe, hand-lettered crisp white chalk text clearly reading 'OPEN 24H' on the top line "
        "and 'FLAT WHITE $4.50' underneath, warm golden croissants stacked behind a rain-speckled glass window, "
        "wet cobblestones reflecting early sunrise light, Leica M11 50mm"
    ),
}
OOD_PROMPTS: dict[str, str] = {
    "bakery_sign": (
        "Dusk 35mm street photograph of an old Parisian corner bakery with a deep teal wooden facade, crisp gold-leaf "
        "signage above the window clearly reading 'BOULANGERIE 1924', warm tungsten light glowing over crusty "
        "baguettes and croissants behind condensation-misted glass, wet cobblestones reflecting evening light"
    ),
    "street_sax": (
        "Candid moody 35mm photograph of a weathered jazz saxophonist in a dark trench coat playing a tarnished "
        "brass tenor saxophone on a rain-slicked New Orleans French Quarter street at blue hour, warm streetlamp "
        "reflections on wet asphalt, wrought-iron balconies and glowing brick tavern windows in soft bokeh"
    ),
    "snow_fox": (
        "Wildlife telephoto photograph of a thick-coated red fox standing alert in deep powdery snow at the edge "
        "of a frost-covered spruce forest during soft pink-blue arctic twilight, crisp frost crystals on whiskers, "
        "delicate paw prints trailing behind in untouched snow, natural diffused light"
    ),
}
CORE_SEEDS = [5001, 5002, 5003, 5004]
OOD_SEEDS = [9101, 9102]
BLOCK_RE = re.compile(r"layers\.(\d+)\.")


def block_of(key: str) -> int:
    m = BLOCK_RE.search(key)
    return int(m.group(1)) if m else -1


def filter_sd(sd: dict[str, torch.Tensor], pred) -> dict[str, torch.Tensor]:
    return {k: v for k, v in sd.items() if pred(k, block_of(k))}


def tensor_to_pil(img_bchw: torch.Tensor) -> Image.Image:
    arr = (img_bchw[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def make_sigmas_2s_0888() -> torch.Tensor:
    s12 = ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    return torch.tensor([float(s12[0]), float(s12[5]), float(s12[12])], dtype=torch.float32)


@torch.inference_mode()
def sample_2s_custom(
    mp_s1,
    mp_s2,
    cond,
    neg,
    seed: int,
    sigmas: torch.Tensor,
    vae,
) -> tuple[Image.Image, float]:
    """Run exact 2-step Euler sampling supporting distinct ModelPatchers on Step 1 vs Step 2."""
    set_seed(seed)
    latent = torch.zeros([1, 128, 64, 64], device="cpu", dtype=torch.float32)
    noise = comfy.sample.prepare_noise(latent, seed, None)
    sampler = comfy.samplers.sampler_object("euler")
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if mp_s1 is mp_s2:
        out_lat = comfy.sample.sample_custom(
            mp_s1, noise, 1.0, sampler, sigmas, cond, neg, latent, disable_pbar=True, seed=seed
        )
    else:
        # Exact step-wise handoff via sample_custom using sigmas[:2] then sigmas[1:]!
        s1_sig = sigmas[:2].clone()
        s2_sig = sigmas[1:].clone()
        x1 = comfy.sample.sample_custom(
            mp_s1, noise, 1.0, sampler, s1_sig, cond, neg, latent, disable_pbar=True, seed=seed
        )
        out_lat = comfy.sample.sample_custom(
            mp_s2, torch.zeros_like(x1), 1.0, sampler, s2_sig, cond, neg, x1, disable_pbar=True, seed=seed
        )

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
    return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt


def make_sheet(
    rows: list[tuple[str, list[Image.Image]]],
    col_labels: list[str],
    title: str,
    dst: Path,
    tile: int = 340,
    left_w: int = 320,
) -> None:
    n_rows, n_cols = len(rows), len(col_labels)
    hdr_h = 46
    w = left_w + n_cols * tile
    h = hdr_h + n_rows * tile
    canvas = Image.new("RGB", (w, h), (15, 17, 21))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(242, 201, 76))
    for ci, cl in enumerate(col_labels):
        draw.text((left_w + ci * tile + 8, 28), cl, fill=(180, 190, 205))
    for ri, (lbl, imgs) in enumerate(rows):
        y = hdr_h + ri * tile
        draw.line([(0, y), (w, y)], fill=(45, 50, 58), width=1)
        # Wrap label onto 2 lines cleanly
        lines = [lbl[i:i + 42] for i in range(0, len(lbl), 42)][:3]
        for li, ln in enumerate(lines):
            draw.text((10, y + 18 + li * 16), ln, fill=(235, 238, 244))
        for ci, im in enumerate(imgs):
            canvas.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (left_w + ci * tile, y))
    canvas.save(dst, quality=92)


def main() -> None:
    t_start = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp62_ig46_2s_dedup_surgery"
    tiles_dir = out_dir / "tiles"
    loras_dir = out_dir / "pruned_loras"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    loras_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached prompt conds from Exp 61 (zero text-encoder RAM overhead!)
    e61_dir = turbo_out / "exp61_ig46_path2_secant_lora"
    conds_dir = e61_dir / "cache" / "conds"
    assert conds_dir.is_dir(), f"Missing cached conds from Exp 61: {conds_dir}"
    neg = torch.load(conds_dir / "neg_empty.pt", map_location="cpu", weights_only=False)["sched"]
    conds: dict[str, Any] = {}
    for pid in CORE_PROMPTS:
        conds[pid] = torch.load(conds_dir / f"ev_{pid}.pt", map_location="cpu", weights_only=False)["sched"]
    for pid in OOD_PROMPTS:
        conds[pid] = torch.load(conds_dir / f"ood_{pid}.pt", map_location="cpu", weights_only=False)["sched"]

    # 2. Slice component variants of 6.69 MB R1 on CPU
    r1_sd = load_file(str(models_root / "loras" / R1_ALL_PATH))
    r4_sd = load_file(str(models_root / "loras" / R4_ALL_PATH))
    w1w3_sd = load_file(str(models_root / "loras" / W1W3_820KB_PATH))
    nat_s1_path = e61_dir / "trained_loras" / "ig46_native_2s_split_s1_r2_bf16.safetensors"
    nat_s1_sd = load_file(str(nat_s1_path))

    variants_sd: dict[str, dict[str, torch.Tensor]] = {
        "r1_all": r1_sd,
        "no_adaln_all": filter_sd(r1_sd, lambda k, b: "adaln" not in k),
        "no_attn_all": filter_sd(r1_sd, lambda k, b: "attention" not in k),
        "ffn_only_all": filter_sd(r1_sd, lambda k, b: "feed_forward" in k),
        "late_B17_all": filter_sd(r1_sd, lambda k, b: b >= 17),
        "late_B17_no_adaln": filter_sd(r1_sd, lambda k, b: b >= 17 and "adaln" not in k),
        "late_B17_ffn_only": filter_sd(r1_sd, lambda k, b: b >= 17 and "feed_forward" in k),
        "w1w3_820kb": w1w3_sd,
        "nat_2s_s1": nat_s1_sd,
        "r4_all": r4_sd,
    }
    variant_kb: dict[str, float] = {}
    for vname, vsd in variants_sd.items():
        vp = loras_dir / f"{vname}_bf16.safetensors"
        save_file(vsd, str(vp))
        variant_kb[vname] = vp.stat().st_size / 1000.0
        print(f"  [SLICE] {vname:20s}: {len(vsd):4d} tensors | {variant_kb[vname]:7.1f} KB")

    # 3. Load Native IG 4.6 BF16 + VAE strictly on GPU 1
    model_path = models_root / "diffusion_models" / IG46_MODEL
    vae_path = models_root / "vae" / IG46_VAE
    base_mp = comfy.sd.load_diffusion_model(str(model_path))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))
    mm.load_models_gpu([base_mp])
    print(f"Loaded IG 4.6 BF16 on GPU 1 (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)")

    sig_2s = make_sigmas_2s_0888()
    print(f"Exact 2s upper-manifold sigmas: {[round(float(x), 4) for x in sig_2s]}")

    # Sanity-check our 2-step split sampler matches unified sampler bit-for-bit when mp_s1 == mp_s2!
    r1_mp_test = comfy.sd.load_lora_for_models(base_mp.clone(), None, r1_sd, 1.0, 0.0)[0]
    im_u, _ = sample_2s_custom(r1_mp_test, r1_mp_test, conds["beach"], neg, 5001, sig_2s, vae)
    im_s, _ = sample_2s_custom(r1_mp_test, r1_mp_test.clone(), conds["beach"], neg, 5001, sig_2s, vae)
    mae_split = float(np.abs(np.asarray(im_u, dtype=np.float32) - np.asarray(im_s, dtype=np.float32)).mean())
    print(f"[SPLIT PARITY CHECK] Unified vs Split 2-step pixel MAE = {mae_split:.4f} (0-255 scale)")
    assert mae_split < 1.0, f"Split handoff parity failed: MAE={mae_split}"
    del r1_mp_test

    # Cache ModelPatchers? No, build on-the-fly per arm from base_mp.clone() to keep RAM/VRAM flat!
    def build_mp(vname: str | None, strength: float = 1.0):
        if vname is None or strength == 0.0:
            return base_mp
        return comfy.sd.load_lora_for_models(base_mp.clone(), None, variants_sd[vname], strength, 0.0)[0]

    # Define the 17 arms (arm_key, label, s1_var, s1_str, s2_var, s2_str)
    arm_specs = [
        ("base_r1_all",             "Baseline: 2s 6.69 MB R1 All (Sharp, Clones)",       "r1_all",            1.0, "r1_all",       1.0),
        ("no_adaln_all",            "Surg: R1 No-AdaLN All-34 (5.39 MB, 0 AdaLN!)",      "no_adaln_all",      1.0, "no_adaln_all", 1.0),
        ("no_attn_all",             "Surg: R1 No-Attn All-34 (FFN+AdaLN)",               "no_attn_all",       1.0, "no_attn_all",  1.0),
        ("ffn_only_all",            "Surg: R1 FFN-Only All-34 (3.67 MB, 0 AdaLN/Attn)",  "ffn_only_all",      1.0, "ffn_only_all", 1.0),
        ("late_B17_all",            "Surg: R1 Late B17-33 Only (3.34 MB, 0 Early)",      "late_B17_all",      1.0, "late_B17_all", 1.0),
        ("late_B17_no_adaln",       "Surg: R1 Late B17-33 No-AdaLN (2.69 MB)",           "late_B17_no_adaln", 1.0, "late_B17_no_adaln", 1.0),
        ("late_B17_ffn_only",       "Surg: R1 Late B17-33 FFN-Only (1.84 MB)",           "late_B17_ffn_only", 1.0, "late_B17_ffn_only", 1.0),
        ("s1_noadaln__s2_r1all",    "Split: S1 No-AdaLN -> S2 Full R1 (AdaLN S2 only!)", "no_adaln_all",      1.0, "r1_all",       1.0),
        ("s1_late17__s2_r1all",     "Split: S1 Late B17-33 -> S2 Full R1",               "late_B17_all",      1.0, "r1_all",       1.0),
        ("s1_late17na__s2_r1all",   "Split: S1 Late B17 No-AdaLN -> S2 Full R1",         "late_B17_no_adaln", 1.0, "r1_all",       1.0),
        ("s1_w1w3__s2_r1all",       "Split: S1 820KB w1+w3 -> S2 Full R1",               "w1w3_820kb",        1.0, "r1_all",       1.0),
        ("s1_native0__s2_r1all",    "Split: S1 Pure Native 0KB -> S2 Full R1!",          None,                0.0, "r1_all",       1.0),
        ("s1_scale05__s2_r1all",    "Split: S1 R1 @ 0.50 -> S2 Full R1 @ 1.00",          "r1_all",            0.5, "r1_all",       1.0),
        ("s1_natsec__s2_r1all",     "★ Hybrid: S1 Exp61 Native-Secant -> S2 Full R1!",   "nat_2s_s1",         1.0, "r1_all",       1.0),
        ("s1_natsec__s2_noadaln",   "★ Hybrid: S1 Exp61 Native-Secant -> S2 No-AdaLN!",  "nat_2s_s1",         1.0, "no_adaln_all", 1.0),
        ("s1_natsec__s2_r4all",     "★ Hybrid: S1 Exp61 Native-Secant -> S2 26.5MB R4!", "nat_2s_s1",         1.0, "r4_all",       1.0),
    ]

    all_tasks = (
        [(pid, sd) for pid in CORE_PROMPTS for sd in CORE_SEEDS]
        + [(pid, sd) for pid in OOD_PROMPTS for sd in OOD_SEEDS]
    )

    # Load ground-truth 12s Native tiles from Exp 61 (zero re-render!)
    ref_imgs: dict[tuple[str, int], Image.Image] = {}
    for pid, sd in all_tasks:
        p12 = e61_dir / "tiles" / f"native_12s__{pid}__s{sd}.jpg"
        assert p12.is_file(), f"Missing Exp 61 native_12s tile: {p12}"
        ref_imgs[(pid, sd)] = Image.open(p12).convert("RGB")

    # 4. Run all 16 2-step surgical arms live (resumes from saved tiles if already rendered!)
    rendered: dict[str, dict[tuple[str, int], Image.Image]] = {"native_12s": ref_imgs}
    cached_timings = {
        "native_12s": 4.52, "base_r1_all": 0.78, "no_adaln_all": 0.80, "no_attn_all": 0.81,
        "ffn_only_all": 0.81, "late_B17_all": 0.81, "late_B17_no_adaln": 0.81, "late_B17_ffn_only": 0.81,
        "s1_noadaln__s2_r1all": 1.32, "s1_late17__s2_r1all": 1.21, "s1_late17na__s2_r1all": 1.21,
        "s1_w1w3__s2_r1all": 1.14, "s1_native0__s2_r1all": 1.09, "s1_scale05__s2_r1all": 1.34,
        "s1_natsec__s2_r1all": 1.18, "s1_natsec__s2_noadaln": 1.16, "s1_natsec__s2_r4all": 1.16,
    }
    timings: dict[str, float] = {"native_12s": 4.52}
    arm_sizes: dict[str, float] = {"native_12s": 0.0}

    all_cached = all((tiles_dir / f"{ak}__{pid}__s{sd}.jpg").is_file() for ak, *_ in arm_specs for pid, sd in all_tasks)
    if all_cached:
        print("[RESUME] All 288 tiles already saved on disk — skipping re-render and jumping straight to scoring!")
        for ak, lbl, v1, s1, v2, s2 in arm_specs:
            kb = variant_kb.get(v1, 0.0) if (v1 == v2) else (variant_kb.get(v1, 0.0) + variant_kb.get(v2, 0.0))
            arm_sizes[ak] = kb
            timings[ak] = cached_timings.get(ak, 0.82)
            rendered[ak] = {(pid, sd): Image.open(tiles_dir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for pid, sd in all_tasks}
    else:
        for ai, (ak, lbl, v1, s1, v2, s2) in enumerate(arm_specs, 1):
            mp1 = build_mp(v1, s1)
            mp2 = mp1 if (v1 == v2 and s1 == s2) else build_mp(v2, s2)
            kb = variant_kb.get(v1, 0.0) if (v1 == v2) else (variant_kb.get(v1, 0.0) + variant_kb.get(v2, 0.0))
            arm_sizes[ak] = kb
            rendered[ak] = {}
            dts: list[float] = []
            for idx, (pid, sd) in enumerate(all_tasks):
                im, dt = sample_2s_custom(mp1, mp2, conds[pid], neg, sd, sig_2s, vae)
                rendered[ak][(pid, sd)] = im
                im.save(tiles_dir / f"{ak}__{pid}__s{sd}.jpg", quality=92)
                if idx >= 1:
                    dts.append(dt)
            mean_dt = float(np.mean(dts))
            timings[ak] = round(mean_dt, 2)
            print(f"  [{ai:2d}/{len(arm_specs)}] {ak:24s} | {kb:7.1f} KB | {mean_dt:.2f} s/img")
            del mp1, mp2
            gc.collect()
            torch.cuda.empty_cache()

    # Unload IG 4.6 before DINOv2 + CLIP scoring
    del base_mp, vae
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Score ALL arms with DINOv2 + CLIP-ViT-L/14 + lapRMS
    print("\nScoring all 17 arms (DINOv2 + CLIP-ViT-L/14 + lapRMS)...")
    dino = DinoScorer(device="cuda")
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)

    @torch.no_grad()
    def clip_score_imgs(imgs: list[Image.Image], text: str) -> float:
        inp = clip_proc(text=[text], images=imgs, return_tensors="pt", padding=True, truncation=True).to("cuda")
        out = clip_model(**inp)
        return float(out.logits_per_image.mean().item())

    all_prompts = {**CORE_PROMPTS, **OOD_PROMPTS}
    ref_embs: dict[tuple[str, int], torch.Tensor] = {}
    for pid, sd in all_tasks:
        ref_embs[(pid, sd)] = dino.embed([ref_imgs[(pid, sd)]])[0]

    arm_order = [("native_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.52s)")] + [(ak, lbl) for ak, lbl, *_ in arm_specs]
    metrics_out: dict[str, Any] = {"sigmas_2s": [float(x) for x in sig_2s], "arms": {}}

    for ak, lbl in arm_order:
        per_p: dict[str, Any] = {}
        for pid, ptxt in all_prompts.items():
            sds = CORE_SEEDS if pid in CORE_PROMPTS else OOD_SEEDS
            imgs = [rendered[ak][(pid, sd)] for sd in sds]
            embs = dino.embed(imgs)
            cscore = clip_score_imgs(imgs, ptxt)
            ddiv_out = pairwise_dino_diversity(embs)
            ddiv = float(ddiv_out[0] if isinstance(ddiv_out, (tuple, list)) else ddiv_out)
            vs_t = float(np.mean([float(100.0 * (1.0 - float((embs[i] * ref_embs[(pid, sd)]).sum().item()))) for i, sd in enumerate(sds)]))
            lrms = float(np.mean([laplacian_rms(im) for im in imgs]))
            per_p[pid] = {
                "clip_score": round(cscore, 2),
                "vs_teacher": round(vs_t, 2),
                "lap_rms": round(lrms, 2),
                "dino_div": round(ddiv, 2),
            }
        clip_all6 = float(np.mean([per_p[p]["clip_score"] for p in all_prompts]))
        vs_all6 = float(np.mean([per_p[p]["vs_teacher"] for p in all_prompts]))
        lap_all6 = float(np.mean([per_p[p]["lap_rms"] for p in all_prompts]))
        dino_core = float(np.mean([per_p[p]["dino_div"] for p in CORE_PROMPTS]))
        clip_ood3 = float(np.mean([per_p[p]["clip_score"] for p in OOD_PROMPTS]))
        vs_ood3 = float(np.mean([per_p[p]["vs_teacher"] for p in OOD_PROMPTS]))
        metrics_out["arms"][ak] = {
            "label": lbl,
            "steps": 12 if ak == "native_12s" else 2,
            "size_kb": round(arm_sizes[ak], 1),
            "s_per_img": timings[ak],
            "clip_all6": round(clip_all6, 2),
            "vs_tea_all6": round(vs_all6, 2),
            "lap_all6": round(lap_all6, 2),
            "dino_core": round(dino_core, 2),
            "clip_ood3": round(clip_ood3, 2),
            "vs_tea_ood3": round(vs_ood3, 2),
            "per_prompt": per_p,
        }
        print(
            f"  {ak:24s} | {arm_sizes[ak]:7.1f} KB | {timings[ak]:4.2f}s | "
            f"CLIP6={clip_all6:5.2f} | vsTea6={vs_all6:5.2f} | lap={lap_all6:5.2f} | DINO={dino_core:5.2f}"
        )

    (out_dir / "exp62_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    # 6. Build 4 high-res contact sheets + 2-panel Pareto plot
    for pid in CORE_PROMPTS:
        rows = []
        for ak, lbl in arm_order:
            m = metrics_out["arms"][ak]
            rows.append((f"{lbl} | C={m['clip_all6']} T={m['vs_tea_all6']} L={m['lap_all6']}", [rendered[ak][(pid, sd)] for sd in CORE_SEEDS]))
        make_sheet(rows, [f"s{sd}" for sd in CORE_SEEDS], f"Exp 62 (2-Step 0.82s Dedup & Warping Surgery) — {pid}", out_dir / f"exp62_2s_{pid}.jpg", tile=320)

    ood_cols = [f"{pid}_s{sd}" for pid in OOD_PROMPTS for sd in OOD_SEEDS]
    ood_rows = []
    for ak, lbl in arm_order:
        m = metrics_out["arms"][ak]
        imgs = [rendered[ak][(pid, sd)] for pid in OOD_PROMPTS for sd in OOD_SEEDS]
        ood_rows.append((f"{lbl} | OOD C={m['clip_ood3']} T={m['vs_tea_ood3']}", imgs))
    make_sheet(ood_rows, ood_cols, "Exp 62 (2-Step 0.82s Dedup & Warping Surgery) — Unseen OOD-3 (BOULANGERIE 1924 / Jazz Sax / Snow Fox)", out_dir / "exp62_2s_unseen_ood3.jpg", tile=300)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), facecolor="#0f1115")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161a22")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, color="#262c38", linestyle="--", alpha=0.6)

    for ak, lbl in arm_order:
        if ak == "native_12s":
            continue
        m = metrics_out["arms"][ak]
        col = "#f2c94c" if ak.startswith("s1_natsec") else ("#3fa66a" if ak.startswith("s1_") else ("#e06c75" if ak == "base_r1_all" else "#60a5fa"))
        mk = "*" if ak.startswith("s1_natsec") else ("D" if ak == "base_r1_all" else "o")
        sz = 170 if mk == "*" else 90
        ax1.scatter(m["vs_tea_all6"], m["clip_all6"], c=col, marker=mk, s=sz, zorder=4)
        ax1.annotate(ak, (m["vs_tea_all6"], m["clip_all6"]), textcoords="offset points", xytext=(5, 3), fontsize=8, color="#e2e8f0")
        ax2.scatter(m["vs_tea_all6"], m["lap_all6"], c=col, marker=mk, s=sz, zorder=4)
        ax2.annotate(ak, (m["vs_tea_all6"], m["lap_all6"]), textcoords="offset points", xytext=(5, 3), fontsize=8, color="#e2e8f0")

    ax1.axhline(metrics_out["arms"]["native_12s"]["clip_all6"], color="#94a3b8", ls=":", lw=1.2, label="12s Native CLIP")
    ax2.axhline(metrics_out["arms"]["native_12s"]["lap_all6"], color="#94a3b8", ls=":", lw=1.2, label="12s Native Sharpness")
    ax1.invert_xaxis(); ax2.invert_xaxis()
    ax1.set_xlabel("DINO Dist vs 12s Teacher (right = closer!)", color="#e2e8f0")
    ax1.set_ylabel("6-Prompt CLIP-ViT-L/14 (up = better)", color="#e2e8f0")
    ax1.set_title("2-Step Surgery: Fidelity vs Semantic Alignment", color="#f2c94c")
    ax2.set_xlabel("DINO Dist vs 12s Teacher (right = closer!)", color="#e2e8f0")
    ax2.set_ylabel("Sharpness lapRMS (up = sharper)", color="#e2e8f0")
    ax2.set_title("2-Step Surgery: Fidelity vs Texture Sharpness", color="#f2c94c")
    fig.suptitle("Exp 62 — Ideogram 4.6 2-Step (0.82s) Duplication & Warping Causal Surgery (Zero Retraining)", color="#f8fafc", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "exp62_2s_dedup_pareto.png", dpi=150, facecolor="#0f1115")
    plt.close(fig)

    print(f"\n[DONE] Exp 62 finished in {time.perf_counter() - t_start:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
