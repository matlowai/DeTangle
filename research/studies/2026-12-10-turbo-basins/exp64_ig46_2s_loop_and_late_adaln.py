#!/usr/bin/env python3
"""Exp 64 — Ideogram 4.6 2-Step & 3-Step Late-AdaLN Surgery + Yan et al. (Aug 2026) Training-Free Block Looping!

Follow-up to Exp 62's causal discovery (AdaLN at Step 1 is 100% the 2-step cloning bomb, while AdaLN at Step 2
is the photoreal micro-texture sharpener — except full-34 AdaLN at Step 2 slightly bends BOULANGERIE typography):
  A. Partial / Late-Block-Only AdaLN (Unified 0.80s single files AND Step-2 splits: B22-33 / B26-33 AdaLN @ 0.5-1.0)
     to hit BOTH letter-perfect BOULANGERIE 1924 AND razor-sharp lap ~19.5 beach/fox with ZERO clones!
  B. First live validation of Yan et al. (Aug 2026) Training-Free Hidden-State Block Looping & Loop Guidance:
     z^(k) = z^(k-1) + (lam / K) * (block(z^(k-1)) - z^(k-1)) on B20-31 inside Step 2 (and on 3-step 820 KB w1+w3),
     testing whether inner block refinement kills 2s checkerboard & boosts 3s sharpness with ZERO extra outer NFEs!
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

import comfy.model_management as mm  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from comfy_extras.nodes_ideogram4 import ideogram4_sigmas  # noqa: E402


IG46_MODEL = "ig4/ideogram_4.6_bf16.safetensors"
IG46_VAE = "flux2-vae.safetensors"
R1_ALL_PATH = "ig4/minimal_r1/ideogram_4_6_turbotime_transfer_r1_all_bf16.safetensors"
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


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)


def block_of(key: str) -> int:
    m = BLOCK_RE.search(key)
    return int(m.group(1)) if m else -1


def scale_adaln_sd(sd: dict[str, torch.Tensor], min_block: int, adaln_scale: float) -> dict[str, torch.Tensor]:
    """Keep all non-AdaLN keys at 1.0, drop AdaLN below min_block, scale AdaLN >= min_block by adaln_scale."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if "adaln" not in k:
            out[k] = v
        else:
            b = block_of(k)
            if b >= min_block and adaln_scale > 0.0:
                if ".lora_up." in k:
                    out[k] = (v.float() * adaln_scale).to(v.dtype)
                else:
                    out[k] = v
    return out


def make_sigmas_2s() -> torch.Tensor:
    s12 = ideogram4_sigmas(12, 1024, 1024, 1.25, 2.25, 0.25)
    return torch.tensor([float(s12[0]), float(s12[5]), float(s12[12])], dtype=torch.float32)


def make_sigmas_3s() -> torch.Tensor:
    return ideogram4_sigmas(3, 1024, 1024, 1.25, 2.25, 0.25).float()


def attach_block_loop(
    mp,
    block_start: int,
    block_end: int,
    k_loops: int = 2,
    lam: float = 1.0,
    loop_guidance: float = 0.0,
    sigma_max: float = 0.95,
):
    """Attach Yan et al. (Aug 2026) Training-Free Hidden-State Block Looping via add_object_patch (0 core edits!)."""
    cloned = mp.clone()
    dm = cloned.model.diffusion_model
    for bi in range(block_start, block_end + 1):
        layer = dm.layers[bi]
        orig_fwd = layer.forward

        def make_wrapped(fn):
            def wrapped(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                sig = transformer_options.get("sigmas", None)
                sval = float(sig.flatten()[0].item()) if isinstance(sig, torch.Tensor) and sig.numel() > 0 else 0.0
                if sval > sigma_max:
                    return fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                z1 = fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                # Residual-budget normalized loop: z^(k) = z^(k-1) + (lam / K) * (block(z^(k-1)) - z^(k-1))
                h = x + (lam / k_loops) * (z1 - x)
                for _ in range(1, k_loops):
                    h_next = fn(h, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                    h = h + (lam / k_loops) * (h_next - h)
                if loop_guidance > 0.0:
                    return z1 + loop_guidance * (h - z1)
                return h
            return wrapped

        cloned.add_object_patch(f"diffusion_model.layers.{bi}.forward", make_wrapped(orig_fwd))
    return cloned


@torch.inference_mode()
def sample_custom(mp_s1, mp_s2, cond, neg, seed: int, sigmas: torch.Tensor, vae) -> tuple[Image.Image, float]:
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


def make_sheet(rows: list[tuple[str, list[Image.Image]]], col_labels: list[str], title: str, dst: Path, tile: int = 340, left_w: int = 340):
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
        lines = [lbl[i:i + 44] for i in range(0, len(lbl), 44)][:3]
        for li, ln in enumerate(lines):
            draw.text((10, y + 18 + li * 16), ln, fill=(235, 238, 244))
        for ci, im in enumerate(imgs):
            canvas.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (left_w + ci * tile, y))
    canvas.save(dst, quality=92)


def main() -> None:
    t0_all = time.perf_counter()
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_dir = turbo_out / "exp64_ig46_2s_loop_and_late_adaln"
    tiles_dir = out_dir / "tiles"
    loras_dir = out_dir / "pruned_loras"
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    loras_dir.mkdir(parents=True, exist_ok=True)

    e61_dir = turbo_out / "exp61_ig46_path2_secant_lora"
    e62_dir = turbo_out / "exp62_ig46_2s_dedup_surgery"
    conds_dir = e61_dir / "cache" / "conds"
    neg = torch.load(conds_dir / "neg_empty.pt", map_location="cpu", weights_only=False)["sched"]
    conds = {pid: torch.load(conds_dir / f"ev_{pid}.pt", map_location="cpu", weights_only=False)["sched"] for pid in CORE_PROMPTS}
    for pid in OOD_PROMPTS:
        conds[pid] = torch.load(conds_dir / f"ood_{pid}.pt", map_location="cpu", weights_only=False)["sched"]

    r1_sd = load_file(str(models_root / "loras" / R1_ALL_PATH))
    w1w3_sd = load_file(str(models_root / "loras" / W1W3_820KB_PATH))

    variants_sd = {
        "no_adaln": scale_adaln_sd(r1_sd, 99, 0.0),
        "late22_adaln_10": scale_adaln_sd(r1_sd, 22, 1.0),
        "late22_adaln_06": scale_adaln_sd(r1_sd, 22, 0.6),
        "late22_adaln_04": scale_adaln_sd(r1_sd, 22, 0.4),
        "late26_adaln_10": scale_adaln_sd(r1_sd, 26, 1.0),
        "late26_adaln_07": scale_adaln_sd(r1_sd, 26, 0.7),
        "all_adaln_05": scale_adaln_sd(r1_sd, 0, 0.5),
        "w1w3_820kb": w1w3_sd,
    }
    variant_kb: dict[str, float] = {}
    for vn, vsd in variants_sd.items():
        vp = loras_dir / f"{vn}_bf16.safetensors"
        save_file(vsd, str(vp))
        variant_kb[vn] = vp.stat().st_size / 1000.0
        print(f"  [SLICE] {vn:18s}: {len(vsd):4d} tensors | {variant_kb[vn]:7.1f} KB")

    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models" / IG46_MODEL))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / IG46_VAE)))
    mm.load_models_gpu([base_mp])
    print(f"Loaded IG 4.6 BF16 on GPU 1 (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)")

    sig_2s = make_sigmas_2s()
    sig_3s = make_sigmas_3s()

    def patch_mp(vn: str):
        mp, _ = comfy.sd.load_lora_for_models(base_mp.clone(), None, variants_sd[vn], 1.0, 0.0)
        return mp

    mp_noadaln = patch_mp("no_adaln")
    mp_l22_10 = patch_mp("late22_adaln_10")
    mp_l22_06 = patch_mp("late22_adaln_06")
    mp_l22_04 = patch_mp("late22_adaln_04")
    mp_l26_10 = patch_mp("late26_adaln_10")
    mp_l26_07 = patch_mp("late26_adaln_07")
    mp_all_05 = patch_mp("all_adaln_05")
    mp_w1w3 = patch_mp("w1w3_820kb")

    # Yan et al. (Aug 2026) Training-Free Hidden-State Block Looping & Loop Guidance variants
    mp_noadaln_loopk2 = attach_block_loop(mp_noadaln, 20, 31, k_loops=2, lam=1.0, loop_guidance=0.0, sigma_max=0.95)
    mp_noadaln_loopg = attach_block_loop(mp_noadaln, 20, 31, k_loops=2, lam=1.0, loop_guidance=0.75, sigma_max=0.95)
    mp_l22_06_loopk2 = attach_block_loop(mp_l22_06, 22, 31, k_loops=2, lam=1.0, loop_guidance=0.0, sigma_max=0.95)
    mp_w1w3_3s_loopg = attach_block_loop(mp_w1w3, 22, 31, k_loops=2, lam=1.0, loop_guidance=0.65, sigma_max=0.95)

    arms = [
        # (key, label, mp_s1, mp_s2, sigmas, steps, kb)
        ("uni_l22_04", "Unified 0.80s: B22-33 AdaLN @ 0.4 (1 File!)", mp_l22_04, mp_l22_04, sig_2s, 2, variant_kb["late22_adaln_04"]),
        ("uni_l22_06", "Unified 0.80s: B22-33 AdaLN @ 0.6 (1 File!)", mp_l22_06, mp_l22_06, sig_2s, 2, variant_kb["late22_adaln_06"]),
        ("uni_l26_07", "Unified 0.80s: B26-33 AdaLN @ 0.7 (1 File!)", mp_l26_07, mp_l26_07, sig_2s, 2, variant_kb["late26_adaln_07"]),
        ("uni_l26_10", "Unified 0.80s: B26-33 AdaLN @ 1.0 (1 File!)", mp_l26_10, mp_l26_10, sig_2s, 2, variant_kb["late26_adaln_10"]),
        ("s1_na__s2_l22_10", "Split 2s: S1 No-AdaLN -> S2 B22-33 AdaLN 1.0", mp_noadaln, mp_l22_10, sig_2s, 2, variant_kb["no_adaln"] + variant_kb["late22_adaln_10"]),
        ("s1_na__s2_l22_06", "Split 2s: S1 No-AdaLN -> S2 B22-33 AdaLN 0.6", mp_noadaln, mp_l22_06, sig_2s, 2, variant_kb["no_adaln"] + variant_kb["late22_adaln_06"]),
        ("s1_na__s2_l26_10", "Split 2s: S1 No-AdaLN -> S2 B26-33 AdaLN 1.0", mp_noadaln, mp_l26_10, sig_2s, 2, variant_kb["no_adaln"] + variant_kb["late26_adaln_10"]),
        ("s1_na__s2_all_05", "Split 2s: S1 No-AdaLN -> S2 All AdaLN 0.5", mp_noadaln, mp_all_05, sig_2s, 2, variant_kb["no_adaln"] + variant_kb["all_adaln_05"]),
        ("loop_k2_noadaln", "Yan2026 Loop K=2 (B20-31, S2) on No-AdaLN", mp_noadaln_loopk2, mp_noadaln_loopk2, sig_2s, 2, variant_kb["no_adaln"]),
        ("loop_g075_noadaln", "Yan2026 Loop-Guid g=0.75 (B20-31, S2) No-AdaLN", mp_noadaln_loopg, mp_noadaln_loopg, sig_2s, 2, variant_kb["no_adaln"]),
        ("synergy_l22_loop", "Synergy: S1 No-AdaLN -> S2 B22-33 0.6 + Loop K=2", mp_noadaln, mp_l22_06_loopk2, sig_2s, 2, variant_kb["no_adaln"] + variant_kb["late22_adaln_06"]),
        ("s3_w1w3_loopg", "3-Step 820 KB w1+w3 + Yan2026 Loop-Guid g=0.65", mp_w1w3_3s_loopg, mp_w1w3_3s_loopg, sig_3s, 3, variant_kb["w1w3_820kb"]),
    ]

    all_prompts = [(pid, CORE_SEEDS) for pid in CORE_PROMPTS] + [(pid, OOD_SEEDS) for pid in OOD_PROMPTS]
    timings: dict[str, list[float]] = {a[0]: [] for a in arms}
    total_renders = len(arms) * sum(len(s) for _, s in all_prompts)
    done = 0

    for akey, albl, ms1, ms2, sigs, _st, _kb in arms:
        for pid, seeds in all_prompts:
            for sd in seeds:
                dst = tiles_dir / f"{akey}__{pid}__s{sd}.jpg"
                if dst.exists():
                    done += 1
                    continue
                im, dt = sample_custom(ms1, ms2, conds[pid], neg, sd, sigs, vae)
                im.save(dst, quality=94)
                timings[akey].append(dt)
                done += 1
        avg_dt = float(np.mean(timings[akey])) if timings[akey] else 0.0
        print(f"  [{done:3d}/{total_renders}] {akey:20s} | avg {avg_dt:.2f}s/img | {albl}", flush=True)

    # Unload IG 4.6 before scoring
    del base_mp, vae, mp_noadaln, mp_l22_10, mp_l22_06, mp_l22_04, mp_l26_10, mp_l26_07, mp_all_05, mp_w1w3
    del mp_noadaln_loopk2, mp_noadaln_loopg, mp_l22_06_loopk2, mp_w1w3_3s_loopg
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    print("\nScoring Exp 64 (DINOv2 + CLIP-ViT-L/14 + lapRMS)...", flush=True)
    dino = DinoScorer(device="cuda:0")
    from transformers import CLIPModel, CLIPProcessor
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda:0").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.inference_mode()
    def clip_score_batch(ims: list[Image.Image], prompt_txt: str) -> float:
        inp = clip_proc(text=[prompt_txt], images=ims, return_tensors="pt", padding=True, truncation=True).to("cuda:0")
        out = clip_model(**inp)
        return float(out.logits_per_image.mean().item())

    # Load references from Exp 61 & Exp 62
    ref_arms = [
        ("native_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.52s)", e61_dir / "tiles", 12, 0.0, 4.52),
        ("e58_3s_820kb", "Ref: Exp 58 3s 820 KB w1+w3 (1.21s)", e61_dir / "tiles", 3, 819.5, 1.21),
        ("base_r1_all", "Ref: Exp 62 2s 6.69 MB R1 All (0.78s, Clones)", e62_dir / "tiles", 2, 6686.9, 0.78),
        ("no_adaln_all", "Ref: Exp 62 2s 5.39 MB No-AdaLN (0.80s, 0 Clones)", e62_dir / "tiles", 2, 5386.6, 0.80),
        ("s1_late17na__s2_r1all", "Ref: Exp 62 S1 2.69 MB Late-NA -> S2 R1 (1.21s)", e62_dir / "tiles", 2, 9380.2, 1.21),
    ]
    all_prompt_texts = {**CORE_PROMPTS, **OOD_PROMPTS}

    tea_embs: dict[str, torch.Tensor] = {}
    for pid, seeds in all_prompts:
        t_ims = [Image.open(e61_dir / "tiles" / f"native_12s__{pid}__s{sd}.jpg").convert("RGB") for sd in seeds]
        tea_embs[pid] = dino.embed(t_ims).float().cpu()

    metrics_out: dict[str, Any] = {"arms": {}}
    eval_list = [(k, lbl, d, st, kb, sp) for k, lbl, d, st, kb, sp in ref_arms] + [
        (a[0], a[1], tiles_dir, a[5], a[6], float(np.mean(timings[a[0]])) if timings[a[0]] else 0.0) for a in arms
    ]

    for ak, albl, tdir, st, kb, sp in eval_list:
        per_p: dict[str, dict[str, float]] = {}
        clips, vts, laps, dcore = [], [], [], []
        for pid, seeds in all_prompts:
            ims = [Image.open(tdir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in seeds]
            embs = dino.embed(ims).float().cpu()
            cs = clip_score_batch(ims, all_prompt_texts[pid])
            vt = float((1.0 - (embs * tea_embs[pid]).sum(dim=-1)).mean().item() * 100.0)
            lp = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            dd = float(pairwise_dino_diversity(embs)[0]) if len(ims) > 1 else 0.0
            per_p[pid] = {"clip_score": round(cs, 2), "vs_teacher": round(vt, 2), "lap_rms": round(lp, 2), "dino_div": round(dd, 2)}
            clips.append(cs); vts.append(vt); laps.append(lp)
            if pid in CORE_PROMPTS:
                dcore.append(dd)
        rec = {
            "label": albl, "steps": st, "size_kb": round(kb, 1), "s_per_img": round(sp, 2),
            "clip_all6": round(float(np.mean(clips)), 2),
            "vs_tea_all6": round(float(np.mean(vts)), 2),
            "lap_all6": round(float(np.mean(laps)), 2),
            "dino_core": round(float(np.mean(dcore)), 2),
            "per_prompt": per_p,
        }
        metrics_out["arms"][ak] = rec
        print(f"  {ak:22s} | {st}s | {sp:4.2f}s | CLIP6={rec['clip_all6']:5.2f} | vsTea6={rec['vs_tea_all6']:5.2f} | lap={rec['lap_all6']:5.2f}", flush=True)

    (out_dir / "exp64_metrics.json").write_text(json.dumps(metrics_out, indent=2))

    # Build contact sheets
    for pid, title_p in [("beach", "Beach Sunset"), ("cafe_sign", "Cafe Sign"), ("clockmaker", "Clockmaker")]:
        rows = []
        for ak, albl, tdir, *_ in eval_list:
            m = metrics_out["arms"][ak]
            ims = [Image.open(tdir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in CORE_SEEDS]
            rows.append((f"{albl} | C={m['clip_all6']} T={m['vs_tea_all6']} L={m['lap_all6']}", ims))
        make_sheet(rows, [f"s{sd}" for sd in CORE_SEEDS], f"Exp 64 · IG 4.6 2s Late-AdaLN + Yan2026 Block Looping | {title_p}", out_dir / f"exp64_{pid}.jpg")

    ood_rows = []
    ood_cols = [f"{pid}_s{sd}" for pid in OOD_PROMPTS for sd in OOD_SEEDS]
    for ak, albl, tdir, *_ in eval_list:
        m = metrics_out["arms"][ak]
        ims = [Image.open(tdir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for pid in OOD_PROMPTS for sd in OOD_SEEDS]
        ood_rows.append((f"{albl} | C={m['clip_all6']} T={m['vs_tea_all6']} L={m['lap_all6']}", ims))
    make_sheet(ood_rows, ood_cols, "Exp 64 · IG 4.6 2s Late-AdaLN + Yan2026 Looping | Unseen OOD-3 (BOULANGERIE 1924 / Jazz Sax / Snow Fox)", out_dir / "exp64_unseen_ood3.jpg", tile=300)

    print(f"\n[DONE] Exp 64 finished in {time.perf_counter() - t0_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
