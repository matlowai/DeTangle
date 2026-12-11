#!/usr/bin/env python3
"""Q12 / Exp 14: Closed-Form DeTangle Compiled Zero-Hook Self-Gating Kohya Basin LoRAs for 13B Krea 2.

Completes the 100% symmetrical 3-architecture DeTangle proof matrix (MOSS-Image 265 KB, MiniMax-H3 463 KB,
and 13B Krea 2 ~541 KB):
  1. Captures Krea 2 `blocks.{17,20,23}.mlp.down` (16,384 -> 6,144) activations across Step 1 (Xt) vs
     Steps 2-4 (Xc) + Step-1 `postgate` RMS on 4 calibration prompts x 3 seeds (2 train, 1 held-out).
  2. Calls DeTangle's untouched `delta_surgery_seed.core.solve(A_unreg, Xc=Steps2_4, Xt=Step1)` to
     compile 3 standalone Rank-2 Kohya `.safetensors` Basin LoRAs (~541 KB FP32 each) exported to
     `$DETANGLE_MODELS_ROOT/loras/krea2/basin_loras/krea2_detangle_basin_{1,2,3}_r2_fp32.safetensors`.
  3. Evaluates live on exact BF16 `krea-2-raw` + `9.1 MB` R1 (1024x1024, 4 NFEs, s5001 2^3=8 corners)
     comparing:
       - `unreg_all4`          : vanilla `comfy.sd.load_lora_for_models`, no Steps 2-4 silencing (control)
       - `detangle_all4_0hooks`: vanilla `comfy.sd.load_lora_for_models`, ALL 4 steps active, 0 hooks!
       - `detangle_step1_only` : same DeTangle LoRAs explicitly gated to Step 1 (reference ceiling)
       - `residual_ref`        : `MAIDialBasinRack` residual-stream steering ceiling
"""
from __future__ import annotations

import importlib.util
import json
import math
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
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


CALIB_PROMPTS = [
    "A lone weathered knight in dented plate armor standing in a misty pine forest at dawn, cinematic 35mm film grain.",
    "An elderly female clockmaker wearing brass-rimmed magnifying loupes, leaning over a cluttered oak workbench with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow depth of field, 35mm film photograph.",
    "A cozy rainy European corner cafe at twilight with warm interior glow, reflections on wet cobblestones, candid photography.",
    "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, shallow depth of field.",
]
EVAL_PROMPTS = {
    "clockmaker": CALIB_PROMPTS[1],
    "beach": CALIB_PROMPTS[3],
}
TARGET_BLOCKS = [17, 20, 23]
N_BASINS = 3
RANK_PER_BASIN = 2
BASIN_STRENGTH = 2.5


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
    repo_root = Path(__file__).resolve().parents[3]
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from delta_surgery_seed import core as detangle_core
    return detangle_core


def solve_initial_a(H_target: torch.Tensor, Y_target: torch.Tensor, ridge: float = 1e-2) -> torch.Tensor:
    """Closed-form float64 ridge regression for A_init [r, D_in] solving A_init @ H_target.T ~= Y_target [r, N]."""
    X = H_target.double()
    Y = Y_target.double()
    N, D = X.shape
    eps = ridge * float(X.square().sum()) / D
    if N < D:
        gram = X @ X.T + eps * torch.eye(N, dtype=torch.float64)
        A = torch.linalg.solve(gram, Y.T).T @ X
    else:
        gram = X.T @ X + eps * torch.eye(D, dtype=torch.float64)
        A = torch.linalg.solve(gram, (Y @ X).T).T
    return A


def build_krea2_kohya_sd(per_block_ba: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for b, (B, A) in sorted(per_block_ba.items()):
        pfx = f"diffusion_model.blocks.{b}.mlp.down"
        r = int(A.shape[0])
        tensors[f"{pfx}.lora_A.weight"] = A.float().contiguous()
        tensors[f"{pfx}.lora_B.weight"] = B.float().contiguous()
        tensors[f"{pfx}.alpha"] = torch.tensor(float(r), dtype=torch.float32)
    return tensors


def apply_vanilla_comfy_loras(model_patcher, lora_sds: list[dict[str, torch.Tensor]], signs: tuple[float, ...], scale: float = 1.0):
    """Apply standalone Kohya .safetensors dicts through ComfyUI's native load_lora_for_models (ZERO custom hooks!)."""
    import comfy.sd
    mp = model_patcher
    for sd, sgn in zip(lora_sds, signs):
        if sgn == 0.0:
            continue
        mp, _ = comfy.sd.load_lora_for_models(mp, None, sd, strength_model=float(sgn * scale), strength_clip=0.0)
    return mp


def attach_krea2_step1_gated_basins(model_patcher, basin_loras: list[dict], signs: tuple[float, ...], scale: float = 1.0):
    """Explicit Step-1 gated reference ceiling for Krea 2 compiled Basin LoRAs."""
    from comfy.patcher_extension import WrappersMP
    import mai_dials.turbo_unclamp as tu

    combined: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for ld, sgn in zip(basin_loras, signs):
        if sgn == 0.0:
            continue
        for b, (B, A) in ld.items():
            combined.setdefault(b, []).append((B * float(sgn * scale), A))

    class _K2Step1BasinFwd:
        def __init__(self):
            self._dev = {}

        def to(self, d):
            if isinstance(d, torch.device) and d.type == "cpu":
                self._dev.clear()
            return self

        def _on(self, dev):
            k = str(dev)
            if k not in self._dev:
                self._dev[k] = {b: [(B.to(dev, torch.float32), A.to(dev, torch.float32)) for B, A in ps] for b, ps in combined.items()}
            return self._dev[k]

        def __call__(self, executor, x, timestep, context, *pargs, **kwargs):
            transformer_options = pargs[2] if len(pargs) >= 3 and pargs[2] is not None else kwargs.get("transformer_options") or {}
            step_idx = tu.resolve_step_index(transformer_options, timestep)
            if step_idx >= 1:
                return executor(x, timestep, context, *pargs, **kwargs)
            dm = executor.class_obj
            by_b = self._on(x.device)
            handles, restore = [], []
            prev_graphs = getattr(dm, "diffusion_graphs", False)
            if hasattr(dm, "diffusion_graphs"):
                dm.diffusion_graphs = False
            try:
                for b, ps in by_b.items():
                    mod = dm.blocks[b].mlp.down
                    had = hasattr(mod, "comfy_force_forward")
                    prev = getattr(mod, "comfy_force_forward", None)
                    mod.comfy_force_forward = True
                    restore.append((mod, had, prev))

                    def _mk(pairs):
                        def _hk(_m, inp, out):
                            xf = inp[0].float()
                            acc = None
                            for Bt, At in pairs:
                                d = (xf @ At.T) @ Bt.T
                                acc = d if acc is None else (acc + d)
                            return out + acc.to(dtype=out.dtype)
                        return _hk

                    handles.append(mod.register_forward_hook(_mk(ps)))
                return executor(x, timestep, context, *pargs, **kwargs)
            finally:
                if hasattr(dm, "diffusion_graphs"):
                    dm.diffusion_graphs = prev_graphs
                for h in handles:
                    h.remove()
                for mod, had, prev in restore:
                    if had:
                        mod.comfy_force_forward = prev
                    elif hasattr(mod, "comfy_force_forward"):
                        delattr(mod, "comfy_force_forward")

    m = model_patcher.clone()
    m.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp14_k2_basin_step1", _K2Step1BasinFwd())
    return m


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp14_krea2_compiled_basin_loras"
    export_dir = models_root / "loras" / "krea2" / "basin_loras"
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
    from comfy.patcher_extension import WrappersMP

    folder_paths.add_model_folder_path("loras", str(models_root / "loras"))
    nodes, tu = load_mainodes_dials(comfy_root)
    detangle_core = load_detangle_core()
    dev = mm.get_torch_device()
    print(f"Exp 14 DeTangle Compiled Zero-Hook 13B Krea 2 Basin LoRAs on {dev}")

    # 1. Load target Exp 12 Krea 2 Counterfactual multi-block basin (B17, B20, B23)
    basin_rel = "dials/basins/krea2_b17_20_23_counterfactual.basin.safetensors"
    basin_path = models_root / "loras" / basin_rel
    basis_sp4, stds_sp4, basis_ch, stds_ch = {}, {}, {}, {}
    with safe_open(str(basin_path), framework="pt", device="cpu") as f:
        for b in TARGET_BLOCKS:
            basis_sp4[b] = f.get_tensor(f"basis_sp4_b{b}").float()  # [6, 16, 6144]
            stds_sp4[b] = f.get_tensor(f"stds_sp4_b{b}").float()
            basis_ch[b] = f.get_tensor(f"basis_ch_b{b}").float()    # [6, 6144]
            stds_ch[b] = f.get_tensor(f"stds_ch_b{b}").float()

    # 2. Encode prompts with Qwen3-VL-4B (CLIPType.KREA2), then unload CLIP
    te_path = str(models_root / "text_encoders" / "krea2" / "qwen3vl_4b_fp8_scaled.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.KREA2)
        calib_conds = [clip.encode_from_tokens_scheduled(clip.tokenize(t)) for t in CALIB_PROMPTS]
        eval_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for k, t in EVAL_PROMPTS.items()}
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

    # 3. Load exact BF16 krea-2-raw + VAE + shipped 9.1 MB R1 Micro-Turbo
    krea_dir = models_root / "diffusion_models" / "krea2"
    base_model = comfy.sd.load_diffusion_model(str(krea_dir / "krea-2-raw.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "krea2" / "qwen_image_vae.safetensors")))
    r1_rel = "krea2/minimal_r1/krea2_turbo_s71_r1_bf16.safetensors"
    m_turbo = nodes.TurboUnclamp.execute(model=base_model, lora_name=r1_rel, strength=1.0, mean_clamp=1.0).result[0]

    # 4. Stage 1: Capture Step 1 (Xt) vs Steps 2-4 (Xc) Krea 2 mlp.down activations + Step-1 postgate RMS
    print("\n=== Stage 1: Capturing Step 1 (Xt) vs Steps 2-4 (Xc) Krea 2 mlp.down Activations ===")
    cap_s1 = {b: [] for b in TARGET_BLOCKS}
    cap_late = {b: [] for b in TARGET_BLOCKS}
    held_s1 = {b: [] for b in TARGET_BLOCKS}
    held_late = {b: [] for b in TARGET_BLOCKS}
    postgate_rms: dict[int, list[float]] = {b: [] for b in TARGET_BLOCKS}

    @torch.inference_mode()
    def capture_run(cond, seed: int, is_heldout: bool):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        state = {"step": 0, "txtlen": 0, "hp": 64, "wp": 64}

        class _CapWrap:
            def to(self, _d):
                return self

            def __call__(self, executor, x, timestep, context, *pargs, **kwargs):
                dm = executor.class_obj
                transformer_options = pargs[2] if len(pargs) >= 3 and pargs[2] is not None else kwargs.get("transformer_options") or {}
                step_idx = tu.resolve_step_index(transformer_options, timestep)
                patch = int(getattr(dm, "patch", 2))
                state["step"] = step_idx
                state["txtlen"] = int(context.shape[1])
                state["hp"] = int(x.shape[-2]) // patch
                state["wp"] = int(x.shape[-1]) // patch
                handles, restore = [], []
                prev_graphs = getattr(dm, "diffusion_graphs", False)
                if hasattr(dm, "diffusion_graphs"):
                    dm.diffusion_graphs = False
                try:
                    for b in TARGET_BLOCKS:
                        if step_idx == 0 and not postgate_rms[b]:
                            def _mk_mod(bi):
                                def _hk_mod(_m, _inp, out):
                                    # Krea 2 mod(vec) -> (prescale, preshift, pregate, postscale, postshift, postgate)
                                    postgate_rms[bi].append(float(out[5].detach().float().pow(2).mean().sqrt().item()))
                                return _hk_mod
                            handles.append(dm.blocks[b].mod.register_forward_hook(_mk_mod(b)))

                        mod = dm.blocks[b].mlp.down
                        had = hasattr(mod, "comfy_force_forward")
                        prev = getattr(mod, "comfy_force_forward", None)
                        mod.comfy_force_forward = True
                        restore.append((mod, had, prev))

                        def _mk(bi):
                            def _hk(_m, inp, _out):
                                tl = state["txtlen"]
                                hp, wp = state["hp"], state["wp"]
                                hw = hp * wp
                                img = inp[0][0, tl:tl + hw, :].float().view(hp, wp, -1)  # [64, 64, 16384]
                                sp4 = F.adaptive_avg_pool2d(img.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]  # [16384, 4, 4]
                                pooled = sp4.flatten(1).transpose(0, 1).contiguous().cpu()  # [16, 16384]
                                is_s1 = (state["step"] == 0)
                                if is_heldout:
                                    (held_s1 if is_s1 else held_late)[bi].append(pooled)
                                else:
                                    (cap_s1 if is_s1 else cap_late)[bi].append(pooled)
                            return _hk

                        handles.append(mod.register_forward_hook(_mk(b)))
                    return executor(x, timestep, context, *pargs, **kwargs)
                finally:
                    if hasattr(dm, "diffusion_graphs"):
                        dm.diffusion_graphs = prev_graphs
                    for h in handles:
                        h.remove()
                    for mod, had, prev in restore:
                        if had:
                            mod.comfy_force_forward = prev
                        elif hasattr(mod, "comfy_force_forward"):
                            delattr(mod, "comfy_force_forward")

        mc = m_turbo.clone()
        mc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp14_cap", _CapWrap())
        _ = comfy.sample.sample(
            mc, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )

    t0 = time.time()
    for cond in calib_conds:
        for sd in (7301, 7302):
            capture_run(cond, sd, is_heldout=False)
        capture_run(cond, 7399, is_heldout=True)
    cap_sec = time.time() - t0
    print(f"Captured Krea 2 mlp.down activations across 4 prompts x 3 seeds in {cap_sec:.1f}s")

    # 5. Stage 2: Closed-Form DeTangle Solve (`delta_surgery_seed.core.solve`)
    print("\n=== Stage 2: Closed-Form DeTangle Compile (Step 1 Xt vs Steps 2-4 Xc) ===")
    per_blk_gain = BASIN_STRENGTH / math.sqrt(len(TARGET_BLOCKS))
    unreg_loras = [{} for _ in range(N_BASINS)]
    detangle_loras = [{} for _ in range(N_BASINS)]
    solve_diag = {}

    for b in TARGET_BLOCKS:
        pg_rms = float(np.mean(postgate_rms[b])) if postgate_rms[b] else 1.0
        Xt = torch.cat(cap_s1[b], dim=0)        # [128, 16384]
        Xc = torch.cat(cap_late[b], dim=0)      # [384, 16384]
        Xt_ho = torch.cat(held_s1[b], dim=0)    # [64, 16384]
        Xc_ho = torch.cat(held_late[b], dim=0)  # [192, 16384]
        n_s1 = len(cap_s1[b])

        for k in range(N_BASINS):
            sp_mat = basis_sp4[b][k] * stds_sp4[b][k] * per_blk_gain  # [16, 6144]
            u_sp, s_sp, vh_sp = torch.linalg.svd(sp_mat, full_matrices=False)
            ch_vec = basis_ch[b][k] * (stds_ch[b][k] * per_blk_gain / max(pg_rms, 0.25))
            sp_vec = vh_sp[0] * (s_sp[0] / max(pg_rms, 0.25))
            B_k = torch.stack([ch_vec, sp_vec], dim=1).contiguous()  # [6144, 2]

            y0 = torch.ones(16, dtype=torch.float32)
            y1 = u_sp[:, 0].float()
            Y_t = torch.stack([y0, y1], dim=0).repeat(1, n_s1)  # [2, 128]

            A_unreg = solve_initial_a(Xt, Y_t, ridge=1e-2)
            A_det, _info = detangle_core.solve(A_unreg, Xc, Xt, mu=0.5, ridge=1e-2, center="zero", method="auto")

            m_e = detangle_core.response_metrics(A_unreg, B_k, A_det, Xt_ho)
            m_l = detangle_core.response_metrics(A_unreg, B_k, A_det, Xc_ho)

            def rms_norm(Am, Xm):
                out = (Xm.double() @ Am.T) @ B_k.double().T
                return float(out.pow(2).mean().sqrt().item())

            u_e, u_l = rms_norm(A_unreg, Xt_ho), rms_norm(A_unreg, Xc_ho)
            d_e, d_l = rms_norm(A_det, Xt_ho), rms_norm(A_det, Xc_ho)
            snr_u = u_e / max(u_l, 1e-12)
            snr_d = d_e / max(d_l, 1e-12)

            unreg_loras[k][b] = (B_k.float(), A_unreg.float())
            detangle_loras[k][b] = (B_k.float(), A_det.float())

            key = f"b{b}_k{k+1}"
            solve_diag[key] = {
                "postgate_rms": round(pg_rms, 4),
                "heldout_step1_retained": round(m_e["retained"], 4),
                "heldout_step1_cos": round(m_e["cosine"], 4),
                "heldout_late_retained": round(m_l["retained"], 4),
                "late_suppression_x": round(u_l / max(d_l, 1e-12), 2),
                "unreg_snr": round(snr_u, 2),
                "detangle_snr": round(snr_d, 2),
            }
            print(
                f"  [{key}] heldout Step1 ret={m_e['retained']:.3f} cos={m_e['cosine']:.3f} | "
                f"Steps2-4 ret={m_l['retained']:.3f} ({u_l/max(d_l,1e-12):.1f}x quieter!) | "
                f"SNR: {snr_u:.2f} -> {snr_d:.2f}"
            )

    # Export 3 standalone Krea 2 Kohya .safetensors Basin LoRAs (~541 KB FP32 each!)
    unreg_sds = [build_krea2_kohya_sd(unreg_loras[k]) for k in range(N_BASINS)]
    detangle_sds = [build_krea2_kohya_sd(detangle_loras[k]) for k in range(N_BASINS)]
    exported = []
    for k in range(N_BASINS):
        ep = export_dir / f"krea2_detangle_basin_{k+1}_r{RANK_PER_BASIN}_fp32.safetensors"
        save_file(
            detangle_sds[k],
            str(ep),
            metadata={
                "tool": "detangle_exp14_krea2_basin_compiler",
                "model_family": "Krea 2",
                "basin_index": str(k + 1),
                "blocks": json.dumps(TARGET_BLOCKS),
                "rank": str(RANK_PER_BASIN),
                "self_gating": "step1_vs_steps2_4_nullspace",
            },
        )
        kb = round(ep.stat().st_size / 1024.0, 1)
        exported.append((ep.name, kb))
        print(f"Exported {ep.name}: {kb:.1f} KB")

    # Verify 100% key coverage through ComfyUI's native load_lora_for_models!
    mp_check = apply_vanilla_comfy_loras(m_turbo, [detangle_sds[0]], (1.0,))
    patched_keys = [k for k in mp_check.patches.keys() if "mlp.down" in k]
    print(f"Vanilla comfy.sd.load_lora_for_models patched {len(patched_keys)}/{len(TARGET_BLOCKS)} target keys: {patched_keys}")
    assert len(patched_keys) == len(TARGET_BLOCKS), f"Expected {len(TARGET_BLOCKS)} patched keys, got {patched_keys}"
    del mp_check

    # 6. Stage 3: Live Fixed-Seed s5001 2^3=8 Corner Verification (1024x1024, 4 NFEs)
    @torch.inference_mode()
    def sample_one(mp, cond, seed: int):
        lat = torch.zeros((1, 16, 1, 128, 128), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        t0_s = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, 4, 1.0, "euler", "simple", cond, neg_cond, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        dt = time.time() - t0_s
        img = vae.decode(out_lat)
        arr = img.reshape(-1, *img.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    corner_signs = [tuple(1.0 if ((c >> bit) & 1) else -1.0 for bit in range(3)) for c in range(8)]
    corner_labels = [f"c{c} ({''.join('+' if s > 0 else '-' for s in corner_signs[c])})" for c in range(8)]
    row_specs = [
        ("unreg_all4", "Unreg Kohya LoRAs (all 4s, no suppress)", lambda c: apply_vanilla_comfy_loras(m_turbo, unreg_sds, corner_signs[c])),
        ("detangle_all4_0hooks", "DeTangle 541 KB LoRAs (ALL 4s, 0 HOOKS!)", lambda c: apply_vanilla_comfy_loras(m_turbo, detangle_sds, corner_signs[c])),
        ("detangle_step1_only", "DeTangle 541 KB LoRAs (explicit Step-1)", lambda c: attach_krea2_step1_gated_basins(m_turbo, detangle_loras, corner_signs[c])),
        ("residual_ref", "MAIDialBasinRack Residual Ceiling (s=2.5)", lambda c: nodes.BasinDialRack.execute(model=m_turbo, basin_file=basin_rel, strength=BASIN_STRENGTH, space="both", permute_corner=c, permute_scale=1.0).result[0]),
    ]

    rendered = {k: {} for k, _, _ in row_specs}
    timings = {k: [] for k, _, _ in row_specs}
    for pname, cond in eval_conds.items():
        for rkey, rlbl, mk in row_specs:
            ims = []
            for c in range(8):
                im, dt = sample_one(mk(c), cond, 5001)
                ims.append(im)
                timings[rkey].append(dt)
            rendered[rkey][pname] = ims
            print(f"  [{rkey:22s}] {pname:11s}: {np.mean(timings[rkey][-8:]):.2f} s/img")

        make_contact_sheet(
            [rendered[k][pname] for k, _, _ in row_specs],
            [lbl for _, lbl, _ in row_specs],
            corner_labels,
            out_root / f"exp14_krea2_detangle_8corners_{pname}.jpg",
            tile_size=280,
            title=f"Exp 14 DeTangle 541 KB Zero-Hook Kohya Basin LoRAs on 13B Krea 2 ({pname}, s5001, 4 NFEs)",
        )

    del base_model, m_turbo, vae
    mm.unload_all_models()
    mm.soft_empty_cache()

    scorer = DinoScorer(device=str(dev))
    live_metrics = {}
    for rkey, _, _ in row_specs:
        per_p = {}
        for p in EVAL_PROMPTS:
            ims = rendered[rkey][p]
            cls_e, pat_e = scorer.embed_cls_and_patches(ims)
            d_div, _ = pairwise_dino_diversity(cls_e)
            p_div = pairwise_patch_layout_div(pat_e)
            l_div, _ = structural_and_color_div(ims)
            lap = float(np.mean([sharpness_metrics(im)["laplacian_rms"] for im in ims]))
            per_p[p] = {"dino_div": round(d_div, 2), "patch_div": round(p_div, 2), "lum_div": round(l_div, 2), "lap_rms": round(lap, 2)}
        live_metrics[rkey] = {
            "s_per_img": round(float(np.mean(timings[rkey])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in EVAL_PROMPTS])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in EVAL_PROMPTS])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in EVAL_PROMPTS])), 2),
            "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p in EVAL_PROMPTS])), 2),
            "per_prompt": per_p,
        }
        r = live_metrics[rkey]
        print(f"  [METRICS {rkey:22s}] {r['s_per_img']:5.2f}s | DINO={r['dino_div']:5.2f} PatD={r['patch_div']:5.2f} LumD={r['lum_div']:5.2f} lap={r['lap_rms']:5.2f}")

    # Pixel-level MAE between detangle_all4_0hooks and detangle_step1_only vs unreg_all4
    drift_diag = {}
    for p in EVAL_PROMPTS:
        mae_det = float(np.mean([
            np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean()
            for a, b in zip(rendered["detangle_all4_0hooks"][p], rendered["detangle_step1_only"][p])
        ]))
        mae_unr = float(np.mean([
            np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean()
            for a, b in zip(rendered["unreg_all4"][p], rendered["detangle_step1_only"][p])
        ]))
        drift_diag[p] = {"mae_detangle_vs_step1": round(mae_det, 2), "mae_unreg_vs_step1": round(mae_unr, 2)}
        print(f"  [DRIFT vs Step-1 ceiling {p:11s}] DeTangle 0-hook MAE={mae_det:.2f} vs Unreg MAE={mae_unr:.2f}")

    with open(out_root / "exp14_metrics.json", "w") as f:
        json.dump({
            "capture_seconds": round(cap_sec, 1),
            "exported_loras": exported,
            "solve_diag": solve_diag,
            "live_metrics": live_metrics,
            "drift_vs_step1_mae": drift_diag,
        }, f, indent=2)
    print(f"\nEXP 14 COMPLETE! Saved to {out_root}")


if __name__ == "__main__":
    main()
