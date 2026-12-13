#!/usr/bin/env python3
"""Exp 60 (Path 1): Zero-Training Deliberate 2-Step (~0.77s) & 3-Step (~1.24s) Ideogram 4.6 Engineering!

Tests three mechanistic levers derived from Exp 4A / 18A / 51A / 58 / 59 with ZERO retraining:
  1. Valid Upper-Manifold Sigma Tuning (`sigma_mid in {0.78, 0.83, 0.88}` for 2s; `[1.0, 0.91, 0.58, 0.0]` for 3s)
  2. Free 1-NFE 2nd-Order Curvature Solvers (`dpmpp_2m`, `uni_pc`, `deis`, plus explicit Flow-Matching
     Adams-Bashforth final-step velocity extrapolation `v_eff = v_k + alpha * (v_k - v_{k-1})`)
  3. Per-Step Plato's-Key Decoupled Circuit:
       - Step 1 (`sigma=1.0`): Boosted late SwiGLU FFN (`1.5x B17-33 w1+w2+w3`) + damped ultra-late AdaLN
         (`0.3x` for 3s / `0.5x` for 2s on `B24-33`) to give the Exp 4A step-reduction kick WITHOUT cloning.
       - Steps 2..N: Drops `adaln` completely to `0.0` and finishes with clean SwiGLU `w1+w3` (or FFN) so
         shadows and fine chalk typography land clean.

Memory Discipline (Blackforge Standing Orders):
  - `args.gpu_only = True, args.disable_pinned_memory = True` BEFORE importing `comfy.model_management`.
"""
from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


PROMPTS = {
    "beach": (
        "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, "
        "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic "
        "sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn "
        "with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange "
        "horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, "
        "shallow depth of field."
    ),
    "clockmaker": (
        "An elderly female clockmaker wearing brass-rimmed magnifying loupes, leaning over a cluttered oak workbench "
        "with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along "
        "the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow "
        "depth of field, 35mm film photograph."
    ),
    "cafe_sign": (
        "A sunlit Parisian corner cafe window at golden hour with an ornate dark green wooden chalkboard sign in the "
        "foreground reading 'OPEN 24H' in crisp chalk lettering above 'FLAT WHITE $4.50', warm pastries on brass trays "
        "visible inside, cobblestone reflections outside, 35mm film photograph."
    ),
}
SEEDS = [5001, 5002, 5003, 5004]
PROJS = ["adaln_modulation", "attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]


def trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_r1_subcircuit(r1_path: Path, blocks: range, projs: tuple[str, ...]) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    with safe_open(str(r1_path), framework="pt", device="cpu") as f:
        for b in blocks:
            for p in projs:
                ka = f"diffusion_model.layers.{b}.{p}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{p}.lora_B.weight"
                kal = f"diffusion_model.layers.{b}.{p}.alpha"
                if ka in f.keys() and kb in f.keys():
                    sd[ka] = f.get_tensor(ka)
                    sd[kb] = f.get_tensor(kb)
                    sd[kal] = f.get_tensor(kal) if kal in f.keys() else torch.tensor(1.0, dtype=torch.float32)
    return sd


def attach_per_step_circuit(
    base_mp,
    s1_sd: dict[str, torch.Tensor],
    s1_scales: dict[str, float],
    late_sd: dict[str, torch.Tensor],
    late_scales: dict[str, float],
    device: torch.device,
):
    """Apply `s1_sd` (with per-proj scales) on Step 1 and `late_sd` (with per-proj scales) on Steps 2..N."""
    import comfy.patcher_extension as pe

    mp = base_mp.clone()
    dm = mp.model.diffusion_model

    def prep_map(sd: dict[str, torch.Tensor], pscales: dict[str, float]):
        out: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        for b in range(34):
            for proj in PROJS:
                sc_p = float(pscales.get(proj, 0.0))
                if abs(sc_p) < 1e-6:
                    continue
                ka = f"diffusion_model.layers.{b}.{proj}.lora_A.weight"
                kb = f"diffusion_model.layers.{b}.{proj}.lora_B.weight"
                if ka in sd and kb in sd:
                    kal = f"diffusion_model.layers.{b}.{proj}.alpha"
                    A = sd[ka].to(device=device, dtype=torch.float32)
                    B = sd[kb].to(device=device, dtype=torch.float32)
                    r = max(1, A.shape[0])
                    al = float(sd[kal].item()) if kal in sd else float(r)
                    sc = (al / float(r)) * sc_p
                    if abs(sc - 1.0) > 1e-6:
                        B = B * sc
                    out.setdefault(b, {})[proj] = (A, B)
        return out

    s1_map = prep_map(s1_sd, s1_scales)
    lt_map = prep_map(late_sd, late_scales)
    active_blks = sorted(set(s1_map.keys()) | set(lt_map.keys()))

    state = {"is_s1": True}

    def unet_wrap(executor, x, timesteps, context=None, attention_mask=None, transformer_options={}, **kwargs):
        sig = float(timesteps[0].item()) if torch.is_tensor(timesteps) else float(timesteps)
        s_all = transformer_options.get("sample_sigmas", None)
        if s_all is not None and len(s_all) > 1:
            thr = float(s_all[1].item()) + 1e-4
            state["is_s1"] = sig >= thr
        else:
            state["is_s1"] = sig >= 0.96
        return executor(x, timesteps, context, attention_mask, transformer_options, **kwargs)

    mp.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "exp60_step_split", unet_wrap)

    for b in active_blks:
        layer_ref = dm.layers[b]
        orig_fwd = layer_ref.forward
        m_s1 = s1_map.get(b, {})
        m_lt = lt_map.get(b, {})

        def make_blk_fwd(lyr, map1, map2, orig_fn):
            sub_map = {
                "adaln_modulation": lyr.adaln_modulation,
                "attention.qkv": lyr.attention.qkv,
                "attention.o": lyr.attention.o,
                "feed_forward.w1": lyr.feed_forward.w1,
                "feed_forward.w2": lyr.feed_forward.w2,
                "feed_forward.w3": lyr.feed_forward.w3,
            }

            def _fwd(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
                cur = map1 if state["is_s1"] else map2
                if not cur:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                handles = []
                for pname, (A_g, B_g) in cur.items():
                    def make_h(A_t, B_t):
                        def _h(_m, inp, out):
                            h = inp[0].float()
                            d = F.linear(F.linear(h, A_t), B_t).to(out.dtype)
                            return out + d
                        return _h
                    handles.append(sub_map[pname].register_forward_hook(make_h(A_g, B_g)))
                try:
                    return orig_fn(x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)
                finally:
                    for hd in handles:
                        hd.remove()
            return _fwd

        mp.add_object_patch(f"diffusion_model.layers.{b}.forward", make_blk_fwd(layer_ref, m_s1, m_lt, orig_fwd))

    return mp


def make_ab_extrap_sampler(alpha: float):
    """Custom 1-NFE Flow-Matching Adams-Bashforth sampler: extrapolates curvature on final step using v_{k-1}."""
    import comfy.samplers

    def _ab_fn(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        s_in = x.new_ones([x.shape[0]])
        prev_v = None
        n_steps = len(sigmas) - 1
        for i in range(n_steps):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            denoised = model(x, sigma * s_in, **extra_args)
            v = (x - denoised) / sigma
            if i == n_steps - 1 and prev_v is not None and abs(alpha) > 1e-6:
                v_eff = v + alpha * (v - prev_v)
            else:
                v_eff = v
            x = x + (sigma_next - sigma) * v_eff
            prev_v = v
        return x

    return comfy.samplers.KSAMPLER(_ab_fn)


class LocalClipScorer:
    def __init__(self, model_dir: Path, device: str):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.proc = CLIPProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = CLIPModel.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def score_batch(self, images: list[Image.Image], prompt: str) -> float:
        inp = self.proc(
            text=[prompt], images=images, return_tensors="pt", padding=True, truncation=True, max_length=77
        ).to(self.device)
        out = self.model(**inp)
        return float(out.logits_per_image.squeeze(-1).mean().item())


def plot_exp60_summary(metrics: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)
    fig.patch.set_facecolor("#0f131b")
    colors = {"ref": "#fbbf24", "2s_sig": "#94a3b8", "2s_solv": "#38bdf8", "2s_pk": "#f472b6", "3s_solv": "#4ade80", "3s_pk": "#c084fc"}
    markers = {"ref": "D", "2s_sig": "o", "2s_solv": "^", "2s_pk": "*", "3s_solv": "s", "3s_pk": "*"}

    for ax, (yf, ylabel) in zip(axes, [
        ("clip_score", "CLIP-ViT-L/14 Alignment (higher = better)"),
        ("vs_teacher", "DINO Distance vs 12s Native Teacher (lower = closer)"),
    ]):
        ax.set_facecolor("#151b26")
        for ak, m in metrics.items():
            g = m["group"]
            sz = 165 if markers[g] == "*" else 80
            ax.scatter([m["s_per_img"]], [m[yf]], color=colors[g], marker=markers[g], s=sz, edgecolors="#0b0f17", zorder=5)
            ax.annotate(m["short"], (m["s_per_img"], m[yf]), textcoords="offset points", xytext=(5, 3), fontsize=7.0, color="#e2e8f0")
        ax.set_xlabel("Latency (s/img at 1024×1024)", color="#e2e8f0", fontsize=9.5)
        ax.set_ylabel(ylabel, color="#e2e8f0", fontsize=9.5)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.grid(True, color="#334155", alpha=0.35, lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    fig.suptitle("Exp 60 (Path 1) — Zero-Training Deliberate 2s & 3s IG 4.6: 1-NFE Curvature Solvers × Per-Step Plato's-Key Splits",
                 color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t_all = time.time()
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    out_root = turbo_out / "exp60_ig46_path1_deliberate_2s_3s"
    tile_dir = out_root / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    e58_tiles = turbo_out / "exp58_ig46_sub1mb_turbo" / "tiles"
    e58_metrics = json.loads((turbo_out / "exp58_ig46_sub1mb_turbo" / "exp58_metrics.json").read_text())["arms"]

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True
    args.gpu_only = True
    args.disable_pinned_memory = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

    dev = torch.device("cuda:0")

    # 1. Encode prompts with Qwen3-VL-8B and unload TE
    te_path = str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")
    clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.IDEOGRAM4)
    conds = {pid: clip.encode_from_tokens_scheduled(clip.tokenize(ptxt)) for pid, ptxt in PROMPTS.items()}
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    # 2. Load IG 4.6 BF16 + Flux2 VAE (100% GPU-resident)
    base_path = str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_mp = comfy.sd.load_diffusion_model(base_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    r1_all_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_turbotime_r1_all_bf16.safetensors"
    w1w3_path = models_root / "loras" / "ig4" / "minimal_r1" / "ideogram_4_6_turbo_sub1mb_B22_33_w1w3_r1_820kb_bf16.safetensors"

    sd_r1_all = comfy.utils.load_torch_file(str(r1_all_path), safe_load=True)
    sd_w1w3 = comfy.utils.load_torch_file(str(w1w3_path), safe_load=True)
    sd_b17_ffn = load_r1_subcircuit(r1_all_path, range(17, 34), ("feed_forward.w1", "feed_forward.w2", "feed_forward.w3"))
    sd_b24_adaln = load_r1_subcircuit(r1_all_path, range(24, 34), ("adaln_modulation",))
    sd_s1_hybrid = {**sd_b17_ffn, **sd_b24_adaln}

    sig_2_def = ideogram4_sigmas(2, 1024, 1024, 1.25, 2.25, 0.25)  # [0.9999, 0.8315, 0.0]
    sig_2_078 = torch.tensor([0.9999, 0.7800, 0.0], dtype=torch.float32)
    sig_2_088 = torch.tensor([0.9999, 0.8800, 0.0], dtype=torch.float32)
    sig_3_def = ideogram4_sigmas(3, 1024, 1024, 1.25, 2.25, 0.25)  # [0.9999, 0.9286, 0.6519, 0.0]
    sig_3_091_058 = torch.tensor([0.9999, 0.9100, 0.5800, 0.0], dtype=torch.float32)

    samplers = {
        "euler": comfy.samplers.sampler_object("euler"),
        "dpmpp_2m": comfy.samplers.sampler_object("dpmpp_2m"),
        "uni_pc": comfy.samplers.sampler_object("uni_pc"),
        "deis": comfy.samplers.sampler_object("deis"),
        "ab_025": make_ab_extrap_sampler(0.25),
        "ab_045": make_ab_extrap_sampler(0.45),
    }

    @torch.inference_mode()
    def sample_ig46(mp, cond, seed: int, sigmas: torch.Tensor, sname: str) -> tuple[Image.Image, float]:
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(
            mp, noise, 1.0, samplers[sname], sigmas, cond, neg_cond, lat, disable_pbar=True, seed=seed
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    _ = sample_ig46(base_mp, conds["beach"], 9999, sig_2_def, "euler")

    # Build reusable patchers cleanly
    mp_r1_all, _ = comfy.sd.load_lora_for_models(base_mp, None, sd_r1_all, 1.0, 0.0)
    mp_w1w3, _ = comfy.sd.load_lora_for_models(base_mp, None, sd_w1w3, 1.0, 0.0)
    mp_b17_ffn, _ = comfy.sd.load_lora_for_models(base_mp, None, sd_b17_ffn, 1.0, 0.0)
    mp_pk_2s = attach_per_step_circuit(
        base_mp,
        sd_s1_hybrid, {"feed_forward.w1": 1.5, "feed_forward.w2": 1.5, "feed_forward.w3": 1.5, "adaln_modulation": 0.5},
        sd_b17_ffn, {"feed_forward.w1": 1.0, "feed_forward.w2": 1.0, "feed_forward.w3": 1.0},
        dev,
    )
    mp_pk_3s = attach_per_step_circuit(
        base_mp,
        sd_s1_hybrid, {"feed_forward.w1": 1.5, "feed_forward.w2": 1.5, "feed_forward.w3": 1.5, "adaln_modulation": 0.3},
        sd_w1w3, {"feed_forward.w1": 1.0, "feed_forward.w3": 1.0},
        dev,
    )

    arms = [
        # ---- 2-Step Upper-Manifold Sigma & 1-NFE Curvature Solvers ----
        ("r1_2s_078", "2s R1 [0.78]", "2s_sig", 2, "2s 6.69MB R1 [0.78] Euler", mp_r1_all, sig_2_078, "euler"),
        ("r1_2s_088", "2s R1 [0.88]", "2s_sig", 2, "2s 6.69MB R1 [0.88] Euler", mp_r1_all, sig_2_088, "euler"),
        ("nat_2s_dpm2m", "2s Nat DPM2M", "2s_solv", 2, "2s 0KB Native [0.83] dpmpp_2m", base_mp, sig_2_def, "dpmpp_2m"),
        ("r1_2s_dpm2m", "2s R1 DPM2M", "2s_solv", 2, "2s 6.69MB R1 [0.83] dpmpp_2m", mp_r1_all, sig_2_def, "dpmpp_2m"),
        ("r1_2s_unipc", "2s R1 UniPC", "2s_solv", 2, "2s 6.69MB R1 [0.83] uni_pc", mp_r1_all, sig_2_def, "uni_pc"),
        ("r1_2s_deis", "2s R1 DEIS", "2s_solv", 2, "2s 6.69MB R1 [0.83] deis", mp_r1_all, sig_2_def, "deis"),
        ("r1_2s_ab025", "2s R1 AB0.25", "2s_solv", 2, "2s 6.69MB R1 [0.83] AB-Extrap 0.25", mp_r1_all, sig_2_def, "ab_025"),
        ("w1w3_2s_dpm2m", "2s 820KB DPM2M", "2s_solv", 2, "2s 820KB w1+w3 [0.83] dpmpp_2m", mp_w1w3, sig_2_def, "dpmpp_2m"),
        ("pk_2s_euler", "2s PKey Euler", "2s_pk", 2, "2s PlatoKey Split (S1 FFN1.5+Ada0.5 -> S2 FFN)", mp_pk_2s, sig_2_def, "euler"),
        ("pk_2s_dpm2m", "2s PKey DPM2M", "2s_pk", 2, "2s PlatoKey Split + dpmpp_2m [0.83]", mp_pk_2s, sig_2_def, "dpmpp_2m"),
        ("pk_2s_ab025", "2s PKey AB0.25", "2s_pk", 2, "2s PlatoKey Split + AB-Extrap 0.25 [0.83]", mp_pk_2s, sig_2_def, "ab_025"),
        # ---- 3-Step 1-NFE Curvature Solvers & Per-Step Plato's-Key Split ----
        ("nat_3s_dpm2m", "3s Nat DPM2M", "3s_solv", 3, "3s 0KB Native dpmpp_2m", base_mp, sig_3_def, "dpmpp_2m"),
        ("w1w3_3s_dpm2m", "3s 820KB DPM2M", "3s_solv", 3, "3s 820KB w1+w3 dpmpp_2m", mp_w1w3, sig_3_def, "dpmpp_2m"),
        ("w1w3_3s_unipc", "3s 820KB UniPC", "3s_solv", 3, "3s 820KB w1+w3 uni_pc", mp_w1w3, sig_3_def, "uni_pc"),
        ("w1w3_3s_deis", "3s 820KB DEIS", "3s_solv", 3, "3s 820KB w1+w3 deis", mp_w1w3, sig_3_def, "deis"),
        ("w1w3_3s_ab025", "3s 820KB AB0.25", "3s_solv", 3, "3s 820KB w1+w3 AB-Extrap 0.25", mp_w1w3, sig_3_def, "ab_025"),
        ("b17ffn_3s_dpm2m", "3s B17FFN DPM2M", "3s_solv", 3, "3s 1.75MB B17-33 FFN(NoAda) dpmpp_2m", mp_b17_ffn, sig_3_def, "dpmpp_2m"),
        ("w1w3_3s_091_dpm2m", "3s 820KB [0.91/0.58]", "3s_solv", 3, "3s 820KB w1+w3 [0.91, 0.58] dpmpp_2m", mp_w1w3, sig_3_091_058, "dpmpp_2m"),
        ("pk_3s_euler", "3s PKey Euler", "3s_pk", 3, "3s PlatoKey Split (S1 FFN1.5+Ada0.3 -> S2-3 820KB) Euler", mp_pk_3s, sig_3_def, "euler"),
        ("pk_3s_dpm2m", "3s PKey DPM2M", "3s_pk", 3, "3s PlatoKey Split + dpmpp_2m", mp_pk_3s, sig_3_def, "dpmpp_2m"),
    ]

    times_map: dict[str, list[float]] = {}
    for idx, (ak, _sh, _gr, stp, _lbl, mp_a, sig_a, sn) in enumerate(arms, 1):
        dts = []
        for pid in PROMPTS:
            for sd in SEEDS:
                im, dt = sample_ig46(mp_a, conds[pid], sd, sig_a, sn)
                im.save(tile_dir / f"{ak}__{pid}__s{sd}.jpg", quality=92)
                dts.append(round(dt, 3))
        times_map[ak] = dts
        print(f"  [{idx:2d}/{len(arms)}] {ak:18s} | {stp}s | {np.mean(dts):4.2f} s/img")

    del base_mp, vae, conds, neg_cond, mp_r1_all, mp_w1w3, mp_b17_ffn, mp_pk_2s, mp_pk_3s
    mm.unload_all_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()
    trim_host_ram()

    print("\nComputing DINOv2 + CLIP-ViT-L/14 + Sharpness Metrics...")
    dino = DinoScorer(device=str(dev))
    clip_sc = LocalClipScorer(models_root / "text_encoders" / "clip-vit-large-patch14", device=str(dev))

    def load_ref(src_ak: str, pid: str) -> list[Image.Image]:
        return [Image.open(e58_tiles / f"{src_ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in SEEDS]

    def load_cur(ak: str, pid: str) -> list[Image.Image]:
        return [Image.open(tile_dir / f"{ak}__{pid}__s{sd}.jpg").convert("RGB") for sd in SEEDS]

    ref_tea = {pid: dino.embed(load_ref("native_12s", pid)) for pid in PROMPTS}
    metrics: dict[str, Any] = {
        "ref_12s": {
            "label": "Ref 12s Native Teacher", "short": "12s Teacher", "group": "ref", "steps": 12,
            "s_per_img": e58_metrics["native_12s"]["s_per_img"], "clip_score": e58_metrics["native_12s"]["clip_score"],
            "lap_rms": e58_metrics["native_12s"]["lap_rms"], "vs_teacher": 0.0, "dino_div": e58_metrics["native_12s"]["dino_div"],
        },
        "ref_4s_820kb": {
            "label": "Ref 4s 820KB w1+w3", "short": "4s 820KB", "group": "ref", "steps": 4,
            "s_per_img": e58_metrics["r1_B22_33_w1w3__4s"]["s_per_img"], "clip_score": e58_metrics["r1_B22_33_w1w3__4s"]["clip_score"],
            "lap_rms": e58_metrics["r1_B22_33_w1w3__4s"]["lap_rms"], "vs_teacher": e58_metrics["r1_B22_33_w1w3__4s"]["vs_teacher"],
            "dino_div": e58_metrics["r1_B22_33_w1w3__4s"]["dino_div"],
        },
    }

    for ak, sh, gr, stp, lbl, _mp, _sg, _sn in arms:
        per_p = {}
        for pid in PROMPTS:
            ims = load_cur(ak, pid)
            emb, patches = dino.embed_cls_and_patches(ims)
            lum_div, _ = structural_and_color_div(ims)
            lap_mean = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
            vs_tea = float((1.0 - (emb * ref_tea[pid]).sum(dim=-1)).mean().item() * 100.0)
            per_p[pid] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum_div, 2),
                "lap_rms": round(lap_mean, 2),
                "clip_score": round(clip_sc.score_batch(ims, PROMPTS[pid]), 2),
                "vs_teacher": round(vs_tea, 2),
            }
        metrics[ak] = {
            "label": lbl, "short": sh, "group": gr, "steps": stp,
            "s_per_img": round(float(np.mean(times_map[ak])), 2),
            "clip_score": round(float(np.mean([per_p[p]["clip_score"] for p in PROMPTS])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "vs_teacher": round(float(np.mean([per_p[p]["vs_teacher"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        m = metrics[ak]
        print(
            f"  {ak:18s} | {stp}s | {m['s_per_img']:4.2f}s | CLIP={m['clip_score']:5.2f} "
            f"| lap={m['lap_rms']:5.2f} | vsTea={m['vs_teacher']:5.2f} | DINO={m['dino_div']:5.2f}"
        )

    arms_2s = [a for a in arms if a[3] == 2]
    arms_3s = [a for a in arms if a[3] == 3]
    for pid in PROMPTS:
        for tag, sub in [("2s", arms_2s), ("3s", arms_3s)]:
            r_imgs = [load_ref("native_12s", pid), load_ref("r1_B22_33_w1w3__4s", pid)] + [load_cur(a[0], pid) for a in sub]
            r_lbls = [
                f"Ref 12s Teacher (4.72s) | C={metrics['ref_12s']['clip_score']:.1f}",
                f"Ref 4s 820KB (1.59s) | C={metrics['ref_4s_820kb']['clip_score']:.1f}",
            ] + [f"{a[4]} ({metrics[a[0]]['s_per_img']:.2f}s) | C={metrics[a[0]]['clip_score']:.1f} T={metrics[a[0]]['vs_teacher']:.1f}" for a in sub]
            make_contact_sheet(
                r_imgs, r_lbls, [f"s{s}" for s in SEEDS],
                out_root / f"exp60_ig46_{tag}_{pid}.jpg",
                tile_size=268,
                title=f"Exp 60 (Path 1 Zero-Train) IG 4.6 {tag.upper()} Solvers & PlatoKey Splits — {pid}",
            )

    plot_exp60_summary(metrics, out_root / "exp60_ig46_path1_pareto.png")
    (out_root / "exp60_metrics.json").write_text(json.dumps({
        "experiment": "exp60_ig46_path1_deliberate_2s_3s",
        "elapsed_s": round(time.time() - t_all, 1),
        "arms": metrics,
    }, indent=2))
    print(f"\n[DONE] Exp 60 finished in {time.time()-t_all:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
