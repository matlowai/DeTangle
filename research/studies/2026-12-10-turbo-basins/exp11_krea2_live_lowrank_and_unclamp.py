#!/usr/bin/env python3
"""Q8 / Exp 11: Live Full-Weight -> Low-Rank SVD Turbo Extraction & Single-Scalar `M` Unclamp on Krea 2 (13B).

Tests the live causal consequence of Exp 9 on a THIRD independent DiT architecture (28-block 13B Krea 2):
  1. Streams `krea-2-raw-plus-distill-s71 - krea-2-raw` (exact BF16 - BF16, zero retraining!) on GPU
     using `torch.svd_lowrank` to extract Rank-1, Rank-4, and Rank-16 factored Turbo updates + small
     modulation/norm deltas (~3 MB).
  2. Applies the extracted low-rank factors dynamically in FP32 onto `krea-2-raw-int8-convrot` and
     compares 4-step CFG=1.0 `1024x1024` renders on Sunset Beach Woman & 65-word Clockmaker against:
       - `krea2_full_turbo`     : Full 13 GB `krea2_turbo_int8_convrot` baseline (4 steps)
       - `krea2_raw_nolora`     : Unmodified `krea-2-raw` at 4 steps CFG=1 (proves base fails alone)
       - `krea2_ext_r1`         : Zero-retraining extracted Rank-1 (~9 MB BF16 eq + mod deltas)
       - `krea2_ext_r4`         : Zero-retraining extracted Rank-4 (~29 MB BF16 eq + mod deltas)
       - `krea2_ext_r16`        : Zero-retraining extracted Rank-16 (~105 MB BF16 eq + mod deltas)
       - `krea2_ext_r4_M025`    : Extracted Rank-4 + Step-1 single-scalar `mean_clamp = 0.25` (B14-27)
       - `krea2_ext_r4_M000`    : Extracted Rank-4 + Step-1 single-scalar `mean_clamp = 0.00` (B14-27)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from metrics import (
    DinoScorer,
    banding_local_score,
    make_contact_sheet,
    mean_cosine_drift,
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
}
SEEDS = [5001, 5002, 5003, 5004]
STEPS = 4
N_BLOCKS = 28
BLOCK_LINEARS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.up", "mlp.gate", "mlp.down")
ADALN_SLOT = {"attn.wq": 1, "attn.wk": 1, "attn.wv": 1, "attn.gate": 1, "mlp.up": 4, "mlp.gate": 4}


@torch.inference_mode()
def extract_krea2_lowrank_diff(p_raw: Path, p_distill: Path, max_rank: int, device: torch.device):
    """Stream BF16 diff `s71 - raw` on GPU -> low-rank (B, A) factors for 2D block linears + small param deltas."""
    t0 = time.time()
    factors: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
    small_deltas: dict[str, torch.Tensor] = {}
    txt_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    with safe_open(str(p_raw), framework="pt", device="cpu") as fr, safe_open(str(p_distill), framework="pt", device="cpu") as fd:
        for k in sorted(fr.keys()):
            if k not in fd.keys():
                continue
            wr = fr.get_tensor(k).to(device=device, dtype=torch.float32)
            wd = fd.get_tensor(k).to(device=device, dtype=torch.float32)
            dw = wd - wr
            if float(dw.abs().max().item()) < 1e-7:
                del wr, wd, dw
                continue

            if k.startswith("blocks.") and k.endswith(".weight") and dw.ndim == 2:
                parts = k.split(".")
                b = int(parts[1])
                proj = ".".join(parts[2:-1])  # e.g. attn.wq, mlp.up
                # Randomized SVD on GPU: ~8ms per matrix!
                q = min(max_rank + 16, min(dw.shape))
                U, S, V = torch.svd_lowrank(dw, q=q, niter=4)
                r = min(max_rank, S.shape[0])
                B = (U[:, :r] * S[:r].unsqueeze(0)).contiguous().cpu()   # [out, r]
                A = V[:, :r].T.contiguous().cpu()                        # [r, in]
                factors[(b, proj)] = (B, A)
            elif dw.ndim == 2 and min(dw.shape) > 128 and k.endswith(".weight") and (k.startswith("txtfusion.") or k.startswith("txtmlp.") or k.startswith("tmlp.") or k.startswith("tproj.")):
                q = min(max_rank + 16, min(dw.shape))
                U, S, V = torch.svd_lowrank(dw, q=q, niter=4)
                r = min(max_rank, S.shape[0])
                txt_factors[k[:-7]] = ((U[:, :r] * S[:r].unsqueeze(0)).contiguous().cpu(), V[:, :r].T.contiguous().cpu())
            else:
                small_deltas[k] = dw.contiguous().cpu()
            del wr, wd, dw
    torch.cuda.synchronize()
    print(f"Extracted Krea 2 low-rank diff (max_rank={max_rank}) in {time.time() - t0:.1f}s: "
          f"{len(factors)} block linears, {len(txt_factors)} aux linears, {len(small_deltas)} small deltas")
    return factors, txt_factors, small_deltas


def count_bf16_mb(factors, txt_factors, small_deltas, rank: int) -> float:
    elems = 0
    for B, A in factors.values():
        r = min(rank, A.shape[0])
        elems += B.shape[0] * r + r * A.shape[1]
    for B, A in txt_factors.values():
        r = min(rank, A.shape[0])
        elems += B.shape[0] * r + r * A.shape[1]
    for t in small_deltas.values():
        elems += t.numel()
    return (elems * 2) / 1e6


def attach_krea2_extracted_turbo(
    model_patcher,
    factors: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]],
    txt_factors: dict[str, tuple[torch.Tensor, torch.Tensor]],
    small_deltas: dict[str, torch.Tensor],
    rank: int,
    mean_clamp: float = 1.0,
    unclamp_min_block: int = 14,
):
    """Apply extracted low-rank Krea 2 Turbo factors dynamically in FP32 with optional Step-1 scalar-M unclamp."""
    from comfy.patcher_extension import WrappersMP

    sub_factors = {k: (B[:, :rank].contiguous(), A[:rank, :].contiguous()) for k, (B, A) in factors.items()}
    sub_txt = {k: (B[:, :rank].contiguous(), A[:rank, :].contiguous()) for k, (B, A) in txt_factors.items()}

    class _Krea2TurboFwd:
        def __init__(self):
            self._dev_cache = {}
            self._sigmas = None

        def to(self, d):
            if isinstance(d, torch.device) and d.type == "cpu":
                self._dev_cache.clear()
            return self

        def _get_dev(self, dev):
            k = str(dev)
            if k not in self._dev_cache:
                self._dev_cache[k] = (
                    {kk: (B.to(dev), A.to(dev)) for kk, (B, A) in sub_factors.items()},
                    {kk: (B.to(dev), A.to(dev)) for kk, (B, A) in sub_txt.items()},
                    {kk: t.to(dev) for kk, t in small_deltas.items()},
                )
            return self._dev_cache[k]

        def __call__(self, executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options={}, **kwargs):
            dm = executor.class_obj
            dev = x.device
            dfac, dtxt, dsmall = self._get_dev(dev)

            # Determine if we are on Step 1 via sigmas schedule
            sigmas = transformer_options.get("sample_sigmas")
            cur_s = float(timesteps.flatten()[0].item())
            is_step1 = False
            if sigmas is not None and len(sigmas) >= 2:
                # Krea 2 multiplier = 1.0, so timesteps == sigma
                is_step1 = abs(cur_s - float(sigmas[0].item())) <= 1e-3 or cur_s > float(sigmas[1].item()) + 1e-4
            else:
                is_step1 = cur_s >= 0.95

            do_unclamp = is_step1 and (mean_clamp < 0.999)
            txtlen = int(context.shape[1])
            smd_hits = [0]
            live_shifts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            handles = []
            restore_force = []
            restore_params = []
            prev_graphs = getattr(dm, "diffusion_graphs", False)
            dm.diffusion_graphs = False
            try:
                # Temporarily apply tiny 1D/bias/mod deltas (e.g. mod.lin, prenorm/postnorm, first/last)
                for pname, delta in dsmall.items():
                    parts = pname.split(".")
                    mod = dm
                    ok = True
                    for seg in parts[:-1]:
                        if hasattr(mod, seg):
                            mod = getattr(mod, seg)
                        elif seg.isdigit():
                            mod = mod[int(seg)]
                        else:
                            ok = False
                            break
                    if not ok:
                        continue
                    attr = parts[-1]
                    param = getattr(mod, attr, None)
                    if isinstance(param, torch.Tensor) and param.shape == delta.shape:
                        orig = param.data
                        param.data = (orig.float() + delta.to(device=orig.device, dtype=torch.float32)).to(dtype=orig.dtype)
                        restore_params.append((param, orig))

                # Aux 2D linears (txtfusion, txtmlp, tmlp, tproj)
                for mpath, (B, A) in dtxt.items():
                    mod = dm.get_submodule(mpath)
                    had = hasattr(mod, "comfy_force_forward")
                    prev = getattr(mod, "comfy_force_forward", None)
                    mod.comfy_force_forward = True
                    restore_force.append((mod, had, prev))

                    def _mk_aux(Bt, At):
                        def _hk(_m, inp, out):
                            xf = inp[0].float()
                            d = (xf @ At.T) @ Bt.T
                            return out + d.to(dtype=out.dtype)
                        return _hk
                    handles.append(mod.register_forward_hook(_mk_aux(B, A)))

                # 28 transformer blocks
                for b in range(N_BLOCKS):
                    blk = dm.blocks[b]
                    if do_unclamp and b >= unclamp_min_block:
                        def _mk_mod(bi):
                            def _hk(_m, _inp, out):
                                # (prescale, preshift, pregate, postscale, postshift, postgate)
                                live_shifts[bi] = (out[1].detach().float(), out[4].detach().float())
                            return _hk
                        handles.append(blk.mod.register_forward_hook(_mk_mod(b)))

                    for proj in BLOCK_LINEARS:
                        pair = dfac.get((b, proj))
                        if pair is None:
                            continue
                        B, A = pair
                        mod = blk.get_submodule(proj)
                        had = hasattr(mod, "comfy_force_forward")
                        prev = getattr(mod, "comfy_force_forward", None)
                        mod.comfy_force_forward = True
                        restore_force.append((mod, had, prev))

                        slot = ADALN_SLOT.get(proj)
                        use_smd = do_unclamp and (b >= unclamp_min_block) and (slot is not None)

                        def _mk_blk(bi, Bt, At, sl, smd_flag):
                            def _hk(_m, inp, out):
                                xf = inp[0].float()  # [B, seq, D]
                                if not smd_flag:
                                    return out + ((xf @ At.T) @ Bt.T).to(dtype=out.dtype)
                                sh_pair = live_shifts.get(bi)
                                if sh_pair is None or xf.shape[1] <= txtlen:
                                    return out + ((xf @ At.T) @ Bt.T).to(dtype=out.dtype)
                                va, vb = txtlen, xf.shape[1]
                                shift = sh_pair[0] if sl == 1 else sh_pair[1]  # [B, 1, D]
                                # Exact h_img = S + M + D split on image tokens ONLY (text tokens untouched!)
                                x_mod = xf.clone()
                                h_img = xf[:, va:vb, :]
                                h_nos = h_img - shift
                                m_vec = h_nos.mean(dim=1, keepdim=True)
                                d_vec = h_nos - m_vec
                                x_mod[:, va:vb, :] = shift + float(mean_clamp) * m_vec + d_vec
                                smd_hits[0] += 1
                                return out + ((x_mod @ At.T) @ Bt.T).to(dtype=out.dtype)
                            return _hk

                        handles.append(mod.register_forward_hook(_mk_blk(b, B, A, slot, use_smd)))

                return executor(x, timesteps, context, attention_mask=attention_mask, ref_latents=ref_latents, transformer_options=transformer_options, **kwargs)
            finally:
                dm.diffusion_graphs = prev_graphs
                for h in handles:
                    h.remove()
                for mod, had, prev in restore_force:
                    if had:
                        mod.comfy_force_forward = prev
                    elif hasattr(mod, "comfy_force_forward"):
                        delattr(mod, "comfy_force_forward")
                for param, orig in restore_params:
                    param.data = orig

    m = model_patcher.clone()
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp11_krea2_turbo", _Krea2TurboFwd())
    return m


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp11_krea2_live"
    out_root.mkdir(parents=True, exist_ok=True)
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils

    dev = mm.get_torch_device()
    print(f"Exp 11 Krea 2 Live Low-Rank Extraction & M-Unclamp on {dev}")

    # 1. Extract low-rank factors (max_rank=16) from exact BF16 s71 - raw diff on GPU (~25s)
    krea_dir = models_root / "diffusion_models" / "krea2"
    factors, txt_factors, small_deltas = extract_krea2_lowrank_diff(
        krea_dir / "krea-2-raw.safetensors",
        krea_dir / "krea-2-raw-plus-distill-s71.safetensors",
        max_rank=16,
        device=dev,
    )
    mb_r1 = count_bf16_mb(factors, txt_factors, small_deltas, 1)
    mb_r4 = count_bf16_mb(factors, txt_factors, small_deltas, 4)
    mb_r16 = count_bf16_mb(factors, txt_factors, small_deltas, 16)
    print(f"Extracted BF16 eq sizes (vs 26,280 MB full BF16): R1={mb_r1:.1f} MB ({26280/mb_r1:.0f}x) | R4={mb_r4:.1f} MB ({26280/mb_r4:.0f}x) | R16={mb_r16:.1f} MB ({26280/mb_r16:.0f}x)")

    # 2. Encode prompts with Qwen3-VL-4B (CLIPType.KREA2), then unload CLIP
    te_path = str(models_root / "text_encoders" / "krea2" / "qwen3vl_4b_fp8_scaled.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    vae_path = str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    @torch.inference_mode()
    def sample_one(mp, cond, seed: int, steps: int = STEPS):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    rendered: dict[str, dict[str, list[Image.Image]]] = {}
    timings: dict[str, list[float]] = {}

    # 3. Render official full-weight Krea 2 Turbo baseline (`krea2_turbo_int8_convrot`)
    print("\n=== Rendering Full-Weight Krea 2 Turbo Baseline (4s, CFG=1.0) ===")
    m_tur = comfy.sd.load_diffusion_model(str(krea_dir / "krea2_turbo_int8_convrot.safetensors"))
    _ = sample_one(m_tur, conds["beach"], 9999)
    rendered["krea2_full_turbo"] = {}
    timings["krea2_full_turbo"] = []
    for pname, cond in conds.items():
        ims = []
        for s in SEEDS:
            im, dt = sample_one(m_tur, cond, s)
            ims.append(im)
            timings["krea2_full_turbo"].append(dt)
        rendered["krea2_full_turbo"][pname] = ims
        print(f"  [krea2_full_turbo] {pname}: {np.mean(timings['krea2_full_turbo'][-4:]):.2f} s/img")
    del m_tur
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 4. Load exact BF16 base `krea-2-raw.safetensors` (26.28 GB, fits easily in 96 GiB VRAM) and test extracted Turbo + M unclamp!
    print("\n=== Loading Exact BF16 Base krea-2-raw & Testing Extracted Low-Rank Turbo + M Unclamp ===")
    m_raw = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    arm_specs = [
        ("krea2_raw_nolora", "Base krea-2-raw alone (4s, CFG=1)", m_raw),
        ("krea2_ext_r1", f"Extracted R1 ({mb_r1:.1f} MB, 0 retraining)", attach_krea2_extracted_turbo(m_raw, factors, txt_factors, small_deltas, rank=1, mean_clamp=1.0)),
        ("krea2_ext_r4", f"Extracted R4 ({mb_r4:.1f} MB, 0 retraining)", attach_krea2_extracted_turbo(m_raw, factors, txt_factors, small_deltas, rank=4, mean_clamp=1.0)),
        ("krea2_ext_r16", f"Extracted R16 ({mb_r16:.1f} MB, 0 retraining)", attach_krea2_extracted_turbo(m_raw, factors, txt_factors, small_deltas, rank=16, mean_clamp=1.0)),
        ("krea2_ext_r4_M025", "Extracted R4 + Step-1 M=0.25 (B14-27)", attach_krea2_extracted_turbo(m_raw, factors, txt_factors, small_deltas, rank=4, mean_clamp=0.25)),
        ("krea2_ext_r4_M000", "Extracted R4 + Step-1 M=0.00 (B14-27)", attach_krea2_extracted_turbo(m_raw, factors, txt_factors, small_deltas, rank=4, mean_clamp=0.0)),
        ("krea2_ext_r16_M000", "Extracted R16 + Step-1 M=0.00 (B14-27)", attach_krea2_extracted_turbo(m_raw, factors, txt_factors, small_deltas, rank=16, mean_clamp=0.0)),
    ]
    _ = sample_one(arm_specs[2][2], conds["beach"], 9999)

    for akey, albl, mp in arm_specs:
        rendered[akey] = {}
        timings[akey] = []
        for pname, cond in conds.items():
            ims = []
            for s in SEEDS:
                im, dt = sample_one(mp, cond, s)
                ims.append(im)
                timings[akey].append(dt)
            rendered[akey][pname] = ims
            print(f"  [{akey:20s}] {pname:11s}: {np.mean(timings[akey][-4:]):.2f} s/img")

    all_arms = [("krea2_full_turbo", "Full 26 GB Krea 2 Turbo (4s)")] + [(k, l) for k, l, _ in arm_specs]
    for pname in PROMPTS:
        make_contact_sheet(
            [rendered[k][pname] for k, _ in all_arms],
            [lbl for _, lbl in all_arms],
            [f"s{s}" for s in SEEDS],
            out_root / f"exp11_krea2_{pname}_compare.jpg",
            tile_size=320,
            title=f"Exp 11 Krea 2 (13B) Zero-Retraining Low-Rank Turbo Extraction & M-Unclamp ({pname}, 4 NFEs)",
        )

    del m_raw, vae, arm_specs
    mm.unload_all_models()
    mm.soft_empty_cache()

    print("\nComputing Metrics...")
    scorer = DinoScorer(device=str(dev))
    ref_cls = {p: scorer.embed(rendered["krea2_full_turbo"][p]) for p in PROMPTS}
    summary = {"sizes_bf16_mb": {"r1": round(mb_r1, 2), "r4": round(mb_r4, 2), "r16": round(mb_r16, 2)}, "arms": {}}
    for akey, albl in all_arms:
        per_p = {}
        for p in PROMPTS:
            ims = rendered[akey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, vendi = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            vs_tur = mean_cosine_drift(cls_e, ref_cls[p])
            per_p[p] = {
                "dino_div": round(d_div, 2), "patch_div": round(p_div, 2),
                "lum_div": round(l_div, 2), "lap_rms": round(lap, 2), "vs_full_turbo": round(vs_tur, 2),
            }
        summary["arms"][akey] = {
            "label": albl,
            "s_per_img": round(float(np.mean(timings[akey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in PROMPTS])), 2),
            "vs_full_turbo": round(float(np.mean([per_p[p]["vs_full_turbo"] for p in PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = summary["arms"][akey]
        print(
            f"  {akey:20s} | {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} "
            f"LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f} vsFull={r['vs_full_turbo']:5.2f}"
        )

    with open(out_root / "exp11_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEXP 11 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
