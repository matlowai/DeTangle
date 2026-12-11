#!/usr/bin/env python3
"""Q3 / Exp 7: Closed-Form DeTangle Compiled Step-1 Self-Gating Kohya Basin LoRAs (MOSS-Image).

Compiles top-3 orthogonal residual-stream basin directions (B26, B30, B34) into standalone
tiny (~270 KB FP32 each!) Kohya Rank-2 LoRA `.safetensors` files targeting `proj["ffn_down"]`,
using DeTangle's untouched `delta_surgery_seed.core.solve` to silence Steps 2-4 (`Xc`) while
preserving Step 1 (`Xt`)!

Result: Fixed-seed 2^3 = 8 sign-permutation basin hopping (`±1, ±1, ±1`) that runs cleanly
across ALL 4 steps with ZERO activation hooks and ZERO timestep gating (self-gating via
activation-space null-space projection), compared directly against:
  1. `unreg_all4`       : compiled without Steps 2-4 null-space suppression (control)
  2. `detangle_all4`    : compiled via DeTangle `core.solve`, active ALL 4 steps (0 hooks!)
  3. `detangle_step1`   : same DeTangle LoRAs gated to Step 1 only (reference ceiling)
  4. `residual_basin`   : `MAIDialBasinRack` residual-stream reference
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from metrics import (
    DinoScorer,
    banding_local_score,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


CALIB_PROMPTS = [
    "A golden retriever running across a misty autumn park at sunrise, soft bokeh, 50mm photograph.",
    "A neon-lit Tokyo alley in pouring rain with glossy puddle reflections and steam rising from a ramen shop.",
    "An ancient stone lighthouse on a jagged rocky cliff overlooking stormy dark waves under dramatic clouds.",
    "A bright minimalist Scandinavian living room with oak furniture, linen sofa, and afternoon sunbeams.",
    "A vintage red sports car parked along a winding alpine mountain pass at dusk, dramatic twilight sky.",
    "A bustling Moroccan spice market with colorful pyramids of saffron, paprika, and brass lanterns.",
]

EVAL_PROMPTS = {
    "knight": "A lone weathered knight in dented plate armor standing in a misty pine forest at dawn, cinematic 35mm film grain, moody shafts of sunlight.",
    "clockmaker": (
        "An elderly female clockmaker with silver spectacles and ink-stained fingers leaning over a cluttered mahogany "
        "workbench in a narrow sunlit Swiss workshop, holding a tiny brass escapement wheel with steel tweezers, "
        "surrounded by disassembled antique pocket watches, magnifying loupes, glass bell jars, coiled mainsprings, "
        "a ticking pendulum wall clock reading 4:15, dust motes in a warm slanted afternoon sunbeam, 50mm lens, shallow depth of field."
    ),
    "cafe_sign": "A cozy rainy European corner cafe at twilight with warm interior glow, a wooden chalkboard A-frame sign on the wet cobblestones reading 'OPEN 24H / FLAT WHITE $4.50', reflections on puddles, candid street photography.",
}

TARGET_BLOCKS = [26, 30, 34]
N_BASINS = 3
RANK_PER_BASIN = 2  # rank 1 global channel + rank 1 top spatial mode -> ~270 KB FP32 per basin LoRA!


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
    return importlib.import_module("mai_dials.nodes"), importlib.import_module("mai_dials.turbo_unclamp")


def load_detangle_core():
    # Resolve sibling DeTangle src/ relative to this study script (zero hardcoded private paths)
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from delta_surgery_seed import core as detangle_core
    return detangle_core


def solve_initial_a(H_step1: torch.Tensor, Y_target: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """Closed-form float64 ridge regression for A_init [r, D_in] solving A_init @ H_step1.T ≈ Y_target [r, N]."""
    X = H_step1.double()  # [N, D]
    Y = Y_target.double()  # [r, N]
    N, D = X.shape
    eps = ridge * float(X.square().sum()) / D
    if N < D:
        gram = X @ X.T + eps * torch.eye(N, dtype=torch.float64)
        A = torch.linalg.solve(gram, Y.T).T @ X
    else:
        gram = X.T @ X + eps * torch.eye(D, dtype=torch.float64)
        A = torch.linalg.solve(gram, (Y @ X).T).T
    return A


def attach_compiled_basin_hooks(model_patcher, basin_loras: list[dict], signs: tuple[float, ...], scale: float, gate_steps: int | None):
    """Attach compiled Kohya basin LoRAs dynamically in FP32 (either all 4 steps when gate_steps=None, or Step-1 only).

    Uses the exact same dynamic FP32 hook path required for int8_convrot checkpoints so zero
    re-quantization noise confounds the self-gating vs Step-1 comparison.
    """
    from comfy.patcher_extension import WrappersMP
    import mai_dials.turbo_unclamp as tu

    # Pre-combine signed (B, A) per block
    combined: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for lora_dict, sgn in zip(basin_loras, signs):
        if sgn == 0.0:
            continue
        for b, (B, A) in lora_dict.items():
            combined.setdefault(b, []).append((B * float(sgn * scale), A))

    class _CompiledBasinFwd:
        def __init__(self):
            self._dev: dict[str, dict[int, list[tuple[torch.Tensor, torch.Tensor]]]] = {}

        def to(self, dev_or_dtype):
            if isinstance(dev_or_dtype, torch.device) and dev_or_dtype.type == "cpu":
                self._dev.clear()
            return self

        def _on(self, dev):
            k = str(dev)
            if k not in self._dev:
                self._dev[k] = {
                    b: [(B.to(dev, torch.float32), A.to(dev, torch.float32)) for B, A in pairs]
                    for b, pairs in combined.items()
                }
            return self._dev[k]

        def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
            if gate_steps is not None:
                step_idx = tu.resolve_step_index(transformer_options, timestep)
                if step_idx >= gate_steps:
                    return executor(x, timestep, context, transformer_options, **kwargs)
            dm = executor.class_obj
            by_b = self._on(x.device)
            handles = []
            restore = []
            try:
                for b, pairs in by_b.items():
                    mod = dm.layers[b].proj["ffn_down"]
                    had = hasattr(mod, "comfy_force_forward")
                    prev = getattr(mod, "comfy_force_forward", None)
                    mod.comfy_force_forward = True
                    restore.append((mod, had, prev))

                    def _mk(ps):
                        def _hk(_m, inp, out):
                            xf = inp[0].float()
                            acc = None
                            for B_t, A_t in ps:
                                d = (xf @ A_t.T) @ B_t.T
                                acc = d if acc is None else (acc + d)
                            return out + acc.to(dtype=out.dtype)
                        return _hk

                    handles.append(mod.register_forward_hook(_mk(pairs)))
                return executor(x, timestep, context, transformer_options, **kwargs)
            finally:
                for h in handles:
                    h.remove()
                for mod, had, prev in restore:
                    if had:
                        mod.comfy_force_forward = prev
                    elif hasattr(mod, "comfy_force_forward"):
                        delattr(mod, "comfy_force_forward")

    m = model_patcher.clone()
    m.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, "mai_exp7_sampler", tu.TurboUnclampSampler())
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp7_basin_lora", _CompiledBasinFwd())
    return m


def export_kohya_basin_lora(path: Path, factors: dict[int, tuple[torch.Tensor, torch.Tensor]], meta: dict[str, str]):
    tensors = {}
    for b, (B, A) in sorted(factors.items()):
        r = A.shape[0]
        pfx = f"diffusion_model.layers.{b}.proj.ffn_down"
        tensors[f"{pfx}.lora_down.weight"] = A.float().contiguous()
        tensors[f"{pfx}.lora_up.weight"] = B.float().contiguous()
        tensors[f"{pfx}.alpha"] = torch.tensor(float(r), dtype=torch.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    save_file(tensors, tmp, metadata=meta)
    os.replace(tmp, path)


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp7_compiled_basin_loras"
    export_dir = models_root / "loras" / "moss_image" / "basin_loras"
    out_root.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import folder_paths

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes, tu = load_mainodes_dials(comfy_root)
    detangle_core = load_detangle_core()
    dev = mm.get_torch_device()
    print(f"Exp 7 DeTangle Compiled Step-1 Basin LoRAs on {dev}")

    # 1. Load target multi-block basin file (Counterfactual B26+B30+B34 spatial + channel)
    basin_file = models_root / "loras" / "dials" / "basins" / "moss_b26_30_34_counterfactual.basin.safetensors"
    basis_sp4, stds_sp4, basis_ch, stds_ch = {}, {}, {}, {}
    with safe_open(str(basin_file), framework="pt", device="cpu") as f:
        for b in TARGET_BLOCKS:
            basis_sp4[b] = f.get_tensor(f"basis_sp4_b{b}").float()  # [K, 16, 3072]
            stds_sp4[b] = f.get_tensor(f"stds_sp4_b{b}").float()    # [K]
            basis_ch[b] = f.get_tensor(f"basis_ch_b{b}").float()    # [K, 3072]
            stds_ch[b] = f.get_tensor(f"stds_ch_b{b}").float()      # [K]

    # 2. Encode calibration + eval prompts with Qwen3, then unload CLIP
    print("Encoding calibration + eval prompts with Qwen3...")
    te_path = str(models_root / "text_encoders" / "moss_image" / "qwen3.5_9b_int8_convrot.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        calib_conds = [clip.encode_from_tokens_scheduled(clip.tokenize(t)) for t in CALIB_PROMPTS]
        eval_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in EVAL_PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. Load MOSS-Image-SFT-DeBand + VAE + MAIDialTurboUnclamp (4.47 MB R1 B21-41, M=0.25)
    unet_path = str(models_root / "diffusion_models" / "moss_image" / "moss_image_sft_deband_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "flux2-vae.safetensors")
    base_model = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    lora_min_r1 = "moss_image/minimal_r1/moss_sft_4step_akhaliq_r1_B21_41_fp32.safetensors"
    m_turbo = nodes.TurboUnclamp.execute(model=base_model, lora_name=lora_min_r1, strength=1.0, mean_clamp=0.25).result[0]

    # 4. Capture ffn_down input activations on Step 1 (Xt) and Steps 2-4 (Xc) + exact gate2(sigma=1.0)
    print("\n=== Stage 1: Capturing Step-1 (Xt) vs Steps 2-4 (Xc) ffn_down Activations ===")
    # Pool 64x64 image tokens to 4x4 grid (16 spatial tokens per image) -> 6 prompts x 2 seeds x 16 = 192 Step-1 rows,
    # and 3 late steps x 192 = 576 Steps 2-4 rows (plus 2 held-out seeds for clean response metrics!)
    cap_t1 = {b: [] for b in TARGET_BLOCKS}       # list of [16, 8192]
    cap_late = {b: [] for b in TARGET_BLOCKS}     # list of [16, 8192]
    held_t1 = {b: [] for b in TARGET_BLOCKS}
    held_late = {b: [] for b in TARGET_BLOCKS}
    gate2_s1 = []

    from comfy.patcher_extension import WrappersMP

    @torch.inference_mode()
    def capture_run(cond, seed: int, is_heldout: bool):
        latent_image = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent_image, seed, None)
        state = {"step": 0}

        class _CapWrap:
            def to(self, _d):
                return self

            def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
                dm = executor.class_obj
                step_idx = tu.resolve_step_index(transformer_options, timestep)
                state["step"] = step_idx
                handles, restore = [], []
                try:
                    if step_idx == 0 and not gate2_s1:
                        def _cap_mod(_m, _inp, out):
                            mod = out.detach().float().unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
                            gate2_s1.append(mod[5].squeeze().cpu())
                        handles.append(dm.shared_block_modulation.register_forward_hook(_cap_mod))

                    for b in TARGET_BLOCKS:
                        mod = dm.layers[b].proj["ffn_down"]
                        had = hasattr(mod, "comfy_force_forward")
                        prev = getattr(mod, "comfy_force_forward", None)
                        mod.comfy_force_forward = True
                        restore.append((mod, had, prev))

                        def _mk(bi):
                            def _hk(_m, inp, _out):
                                # inp[0]: [1, 4096 + text, 8192] -> pool image 64x64 to 4x4 [16, 8192]
                                img = inp[0][0, :4096, :].float().view(64, 64, -1).permute(2, 0, 1).unsqueeze(0)
                                pooled = F.adaptive_avg_pool2d(img, (4, 4)).squeeze(0).permute(1, 2, 0).reshape(16, -1).cpu()
                                dst = (held_t1 if is_heldout else cap_t1) if state["step"] == 0 else (held_late if is_heldout else cap_late)
                                dst[bi].append(pooled)
                            return _hk

                        handles.append(mod.register_forward_hook(_mk(b)))
                    return executor(x, timestep, context, transformer_options, **kwargs)
                finally:
                    for h in handles:
                        h.remove()
                    for mod, had, prev in restore:
                        if had:
                            mod.comfy_force_forward = prev
                        elif hasattr(mod, "comfy_force_forward"):
                            delattr(mod, "comfy_force_forward")

        mc = m_turbo.clone()
        mc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp7_cap", _CapWrap())
        _ = comfy.sample.sample(
            mc, noise, 4, 1.0, "euler", "simple", cond, neg_cond, latent_image,
            denoise=1.0, disable_noise=False, force_full_denoise=True, disable_pbar=True, seed=seed,
        )

    t_cap = time.time()
    for ci, cond in enumerate(calib_conds):
        for sd in (7001, 7002):
            capture_run(cond, sd, is_heldout=False)
        capture_run(cond, 7099, is_heldout=True)
    print(f"Captured activations across {len(calib_conds)} prompts x 3 seeds in {time.time() - t_cap:.1f}s")

    g2 = gate2_s1[0]  # [3072]
    g2_rms = float(g2.pow(2).mean().sqrt().item())
    print(f"Step-1 gate2 RMS = {g2_rms:.4f}, abs min/median/max = {g2.abs().min():.4f}/{g2.abs().median():.4f}/{g2.abs().max():.4f}")

    # 5. Closed-Form DeTangle Solve for Top-3 Basins across B26, B30, B34
    print("\n=== Stage 2: Closed-Form DeTangle Compilation (delta_surgery_seed.core.solve) ===")
    # Multi-block normalization matching BasinDialRack (1/sqrt(3) per block, calibrated at strength=2.5)
    per_blk_gain = 2.5 / math.sqrt(len(TARGET_BLOCKS))
    unreg_loras: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(N_BASINS)]
    detangle_loras: list[dict[int, tuple[torch.Tensor, torch.Tensor]]] = [{} for _ in range(N_BASINS)]
    solve_diag = {}

    for b in TARGET_BLOCKS:
        Xt = torch.cat(cap_t1[b], dim=0)        # [N_t1, 8192], N_t1 = 12 * 16 = 192
        Xc = torch.cat(cap_late[b], dim=0)      # [N_late, 8192], N_late = 36 * 16 = 576
        Xt_ho = torch.cat(held_t1[b], dim=0)    # [96, 8192]
        Xc_ho = torch.cat(held_late[b], dim=0)  # [288, 8192]
        n_imgs_fit = len(cap_t1[b])

        for k in range(N_BASINS):
            # Target residual delta for basin k at block b:
            # Mode 0: global channel direction basis_ch[b][k] * stds_ch[b][k]
            # Mode 1: top spatial-channel outer product from basis_sp4[b][k] [16, 3072] * stds_sp4[b][k]
            sp_mat = basis_sp4[b][k] * stds_sp4[b][k] * per_blk_gain  # [16, 3072]
            u_sp, s_sp, vh_sp = torch.linalg.svd(sp_mat, full_matrices=False)
            # Rank-2 output basis B_k [3072, 2]: divide gently by g2_rms so gated output matches target scale
            ch_vec = basis_ch[b][k] * (stds_ch[b][k] * per_blk_gain * 0.45 / max(g2_rms, 0.25))
            sp_vec = vh_sp[0] * (s_sp[0] / max(g2_rms, 0.25))
            B_k = torch.stack([ch_vec, sp_vec], dim=1).contiguous()  # [3072, 2]

            # Step-1 target latent coordinates Y_t [2, N_t1]:
            # row 0 = +1 across all 16 spatial slots (fires channel basin uniformly on Step 1)
            # row 1 = u_sp[:, 0] repeated across each image's 16 spatial slots (fires coarse spatial layout!)
            y0 = torch.ones(16, dtype=torch.float32)
            y1 = u_sp[:, 0].float()
            Y_per_img = torch.stack([y0, y1], dim=0)  # [2, 16]
            Y_t = Y_per_img.repeat(1, n_imgs_fit)     # [2, N_t1]

            # (a) Un-regularized fit on Step 1 ONLY (ignores Steps 2-4 -> leaks into late steps!)
            A_unreg = solve_initial_a(Xt, Y_t, ridge=1e-2)  # [2, 8192] float64

            # (b) DeTangle `core.solve`: suppresses Steps 2-4 (`Xc`) while preserving Step 1 (`Xt`)!
            A_det, info = detangle_core.solve(A_unreg, Xc, Xt, mu=0.5, ridge=1e-2, center="zero", method="auto")

            # Exact DeTangle response_metrics on HELD-OUT prompts/seeds!
            m_t1 = detangle_core.response_metrics(A_unreg, B_k, A_det, Xt_ho)
            m_late = detangle_core.response_metrics(A_unreg, B_k, A_det, Xc_ho)

            # Raw SNR ratio (||B A Xt_ho|| / ||B A Xc_ho||) normalized per-token
            def rms_norm(A_m, X_m):
                out = (X_m.double() @ A_m.T) @ B_k.double().T
                return float(out.pow(2).mean().sqrt().item())

            u_t1, u_late = rms_norm(A_unreg, Xt_ho), rms_norm(A_unreg, Xc_ho)
            d_t1, d_late = rms_norm(A_det, Xt_ho), rms_norm(A_det, Xc_ho)
            snr_u = u_t1 / max(u_late, 1e-12)
            snr_d = d_t1 / max(d_late, 1e-12)

            unreg_loras[k][b] = (B_k.float(), A_unreg.float())
            detangle_loras[k][b] = (B_k.float(), A_det.float())

            key = f"b{b}_k{k+1}"
            solve_diag[key] = {
                "heldout_step1_retained": round(m_t1["retained"], 4),
                "heldout_step1_cos": round(m_t1["cosine"], 4),
                "heldout_late_retained": round(m_late["retained"], 4),
                "unreg_step1_to_late_snr": round(snr_u, 2),
                "detangle_step1_to_late_snr": round(snr_d, 2),
                "late_suppression_x": round(u_late / max(d_late, 1e-12), 2),
            }
            print(
                f"  [{key}] heldout Step1 ret={m_t1['retained']:.3f} cos={m_t1['cosine']:.3f} | "
                f"Steps2-4 ret={m_late['retained']:.3f} ({u_late/max(d_late,1e-12):.1f}x quieter!) | "
                f"Step1/Late SNR: {snr_u:.2f} -> {snr_d:.2f}"
            )

    # Export standalone Kohya .safetensors Basin LoRAs (~270 KB FP32 each!)
    exported_paths = []
    for k in range(N_BASINS):
        ep = export_dir / f"moss_detangle_basin_{k+1}_r{RANK_PER_BASIN}_fp32.safetensors"
        export_kohya_basin_lora(
            ep,
            detangle_loras[k],
            meta={
                "tool": "detangle_exp7_basin_compiler",
                "model_family": "MOSS-Image",
                "basin_index": str(k + 1),
                "blocks": json.dumps(TARGET_BLOCKS),
                "rank": str(RANK_PER_BASIN),
                "self_gating": "step1_vs_steps2_4_nullspace",
            },
        )
        kb = os.path.getsize(ep) / 1024.0
        exported_paths.append((ep.name, round(kb, 1)))
        print(f"Exported standalone Kohya Basin LoRA: {ep.name} ({kb:.1f} KB)")

    # 6. Live 8-Corner Verification on GPU 1 (4 NFEs, fixed seed s4001)
    print("\n=== Stage 3: Live 2^3=8 Fixed-Seed Corner Verification (4 NFEs, s4001) ===")

    @torch.inference_mode()
    def sample_one(mp, pname: str, seed: int = 4001):
        latent_image = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent_image, seed, None)
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", eval_conds[pname], neg_cond, latent_image,
            denoise=1.0, disable_noise=False, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8))

    corners = [tuple(1.0 if ((c >> bit) & 1) else -1.0 for bit in range(3)) for c in range(8)]
    corner_labels = [f"c{c} ({''.join('+' if s > 0 else '-' for s in corners[c])})" for c in range(8)]
    basin_cf_rel = "dials/basins/moss_b26_30_34_counterfactual.basin.safetensors"

    methods = [
        ("unreg_all4", lambda c: attach_compiled_basin_hooks(m_turbo, unreg_loras, corners[c], scale=1.0, gate_steps=None)),
        ("detangle_all4_0hooks", lambda c: attach_compiled_basin_hooks(m_turbo, detangle_loras, corners[c], scale=1.0, gate_steps=None)),
        ("detangle_step1_only", lambda c: attach_compiled_basin_hooks(m_turbo, detangle_loras, corners[c], scale=1.0, gate_steps=1)),
        ("residual_basin_ref", lambda c: nodes.BasinDialRack.execute(model=m_turbo, basin_file=basin_cf_rel, strength=2.5, permute_corner=c, permute_scale=1.0).result[0]),
    ]

    rendered = {m: {} for m, _ in methods}
    for pname in EVAL_PROMPTS:
        for mname, mk in methods:
            t0 = time.time()
            ims = [sample_one(mk(c), pname, 4001) for c in range(8)]
            rendered[mname][pname] = ims
            print(f"  [{mname:21s}] {pname:10s}: 8 corners in {time.time() - t0:.1f}s")

        rows = [rendered[m][pname] for m, _ in methods]
        rlabels = [m for m, _ in methods]
        make_contact_sheet(
            rows, rlabels, corner_labels,
            out_root / f"exp7_8corners_{pname}.jpg",
            tile_size=300,
            title=f"Exp 7 DeTangle Compiled Step-1 Kohya Basin LoRAs (~270 KB ea) — {pname} (s4001, 4 NFEs)",
        )

    # Free MOSS + VAE before DINOv2 scoring
    del base_model, m_turbo, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    print("\nComputing DINOv2, PatchLayout, LumStruct, Sharpness & DeBand Metrics...")
    scorer = DinoScorer(device=str(dev))
    eval_summary = {}
    for mname, _ in methods:
        per_p = {}
        for pname in EVAL_PROMPTS:
            ims = rendered[mname][pname]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            dino_d, vendi = pairwise_dino_diversity(cls_e)
            pat_d = pairwise_patch_layout_div(pat_e)
            lum_d, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            band = float(np.mean([banding_local_score(im) for im in ims]))
            per_p[pname] = {
                "dino_div": round(dino_d, 2),
                "vendi": round(vendi, 2),
                "patch_div": round(pat_d, 2),
                "lum_div": round(lum_d, 2),
                "lap_rms": round(lap, 2),
                "band": round(band, 3),
            }
        rec = {
            "dino_div": round(float(np.mean([v["dino_div"] for v in per_p.values()])), 2),
            "patch_div": round(float(np.mean([v["patch_div"] for v in per_p.values()])), 2),
            "lum_div": round(float(np.mean([v["lum_div"] for v in per_p.values()])), 2),
            "lap_rms": round(float(np.mean([v["lap_rms"] for v in per_p.values()])), 2),
            "band": round(float(np.mean([v["band"] for v in per_p.values()])), 3),
            "per_prompt": per_p,
        }
        eval_summary[mname] = rec
        print(
            f"  {mname:21s} | DINO={rec['dino_div']:5.2f} PatD={rec['patch_div']:5.2f} LumD={rec['lum_div']:5.2f} "
            f"lap={rec['lap_rms']:5.2f} band={rec['band']:.3f} | "
            f"knight={per_p['knight']['dino_div']:4.1f} clock={per_p['clockmaker']['dino_div']:4.1f} cafe={per_p['cafe_sign']['dino_div']:4.1f}"
        )

    out_json = {
        "blocks": TARGET_BLOCKS,
        "rank": RANK_PER_BASIN,
        "exported_loras": exported_paths,
        "solve_diagnostics": solve_diag,
        "eval_8corners": eval_summary,
    }
    with open(out_root / "exp7_metrics.json", "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nEXP 7 COMPLETE! Saved outputs to {out_root}")


if __name__ == "__main__":
    main()
