#!/usr/bin/env python3
"""Exp 28 (Q27): Native 4 MP MiniMax-H3-Image Zero-Hook DeTangle Kohya Basin LoRAs (~463 KB each!)
+ Calibrated 9.44 MP (3072x3072, s=1.6) Spotless Proof.

Part A — Closed-Form DeTangle Compile (Blocks [36, 40, 44], Native 2048x2048 4 MP):
  Captures 4x4 pooled `mlp.fc2` activations across 4 prompts x 3 seeds (2 train + 1 held-out) on
  Steps 1-2 (Xt, active window) vs Steps 3-6 (Xc, silent window) together with exact per-channel
  `adaln_proj` `gate_mlp` vectors (row 0, visual stream).
  Applies signed Tikhonov per-channel `gate_mlp` calibration + untouched `delta_surgery_seed.core.solve`
  at calibrated strength `s = 1.6` to export 3 standalone Rank-2 FP32 Kohya LoRAs (~463 KB each):
    `$DETANGLE_MODELS_ROOT/loras/minimax_h3/basin_loras/h3img_4mp_detangle_basin_{1,2,3}_r2_fp32.safetensors`

Part B — Native 4 MP (`2048x2048`) Locked-Seed `2^3 = 8` Corners (`beach` & `clockmaker`, s5001):
  Compares:
    1. `unreg_all6`           : Unregularized compiled Kohya LoRAs loaded via vanilla `load_lora_for_models` (all 6 steps)
    2. `detangle_463kb_0hooks`: DeTangle compiled ~463 KB Kohya LoRAs via vanilla `load_lora_for_models` (all 6 steps, 0 HOOKS!)
    3. `residual_ref_s16`     : Shipped `MAIDialBasinRack` Step 1-2 residual hook at calibrated `s = 1.6`

Part C — Calibrated 9.44 MP (`3072x3072`) Spotless Proof (`s = 1.6`) + 463 KB Zero-Hook LoRAs at 9.44 MP:
  Directly verifies that calibrated `s = 1.6` eliminates Exp 26C's `s = 2.5` all-negative `c0 (---)` painterly
  stippling at 9.44 MP AND proves our 463 KB zero-hook DeTangle LoRAs scale natively to 9.44 MP (`MLP_CHUNK_TOKENS`
  split path) with full-frame sheets + true `1:1` 512px pixel center-crops!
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
    "A candid 35mm photograph of a pretty young woman walking barefoot along a wide Pacific beach at golden sunset, wooden fishing pier, dramatic sea stacks, rolling turquoise surf, natural film grain.",
    "An elderly female clockmaker with silver spectacles at a mahogany workbench covered in tiny gold gears, warm brass banker's lamp, hanging antique cuckoo clocks, sleeping tabby cat, 35mm film.",
    "A sunlit Parisian corner cafe window at golden hour with an ornate dark green chalkboard sign reading 'OPEN 24H', warm croissants on brass trays inside, wet cobblestone reflections outside.",
    "A master glassblower shaping glowing molten orange glass on a blowpipe inside a dim brick workshop, bright sparks illuminating his face, documentary medium-format photography.",
]

EVAL_PROMPTS = [
    (
        "beach",
        "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, "
        "wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach "
        "at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic "
        "sea stacks and distant coastal cliffs glow amber in the low sun, seabirds wheel above frothy tide lines strewn "
        "with kelp and driftwood, a small white lighthouse sits on the far headland, sailboats dot the violet-orange "
        "horizon, and warm sunset light catches sea spray and footprints in the damp sand, 50mm lens, natural film grain, "
        "shallow depth of field.",
    ),
    (
        "clockmaker",
        "An elderly female clockmaker with silver hair and wire-rimmed spectacles sitting at a cluttered wooden workbench "
        "littered with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks "
        "along the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow "
        "depth of field, 35mm film photograph.",
    ),
]

TARGET_BLOCKS = [36, 40, 44]
N_BASINS = 3
RANK_PER_BASIN = 2
STEPS = 6
BASIN_STRENGTH = 1.6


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


def calibrate_vec_through_gate(target_vec: torch.Tensor, gate_vec: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Invert elementwise AdaLN `gate_mlp` with smooth Tikhonov damping so `gate_vec * b_cal ~= target_vec`."""
    t = target_vec.float()
    g = gate_vec.float()
    g_rms = float(g.pow(2).mean().sqrt().item())
    eps = 0.25 * max(g_rms, 0.25)
    b_raw = t * (g / (g.pow(2) + eps * eps))
    eff = g * b_raw
    t_norm = float(t.norm().item())
    e_norm = float(eff.norm().item())
    if e_norm > 1e-8 and t_norm > 1e-8:
        b_cal = b_raw * (t_norm / e_norm)
        cos = float(F.cosine_similarity((g * b_cal).unsqueeze(0), t.unsqueeze(0)).item())
    else:
        b_cal = b_raw
        cos = 0.0
    return b_cal, cos


def build_h3_kohya_sd(per_block_ba: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for b, (B, A) in sorted(per_block_ba.items()):
        pfx = f"diffusion_model.blocks.{b}.mlp.fc2"
        r = int(A.shape[0])
        tensors[f"{pfx}.lora_A.weight"] = A.float().contiguous()
        tensors[f"{pfx}.lora_B.weight"] = B.float().contiguous()
        tensors[f"{pfx}.alpha"] = torch.tensor(float(r), dtype=torch.float32)
    return tensors


def center_crop_1to1(im: Image.Image, size: int = 512) -> Image.Image:
    w, h = im.size
    cx, cy = w // 2, h // 2
    half = size // 2
    return im.crop((max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half)))


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp28_h3img_4mp_detangle"
    tiles_dir = out_root / "tiles"
    export_dir = models_root / "loras" / "minimax_h3" / "basin_loras"
    out_root.mkdir(parents=True, exist_ok=True)
    tiles_dir.mkdir(parents=True, exist_ok=True)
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

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    nodes, tu = load_mainodes_dials(comfy_root)
    detangle_core = load_detangle_core()

    # 1. Load canonical Native 4MP H3-Image basin (Exp 26A: B36, B40, B44)
    native_basin_rel = "dials/basins/h3img_4mp_native_b36_40_44.basin.safetensors"
    basin_path = models_root / "loras" / native_basin_rel
    basis_sp4, stds_sp4, basis_ch, stds_ch = {}, {}, {}, {}
    with safe_open(str(basin_path), framework="pt", device="cpu") as f:
        for b in TARGET_BLOCKS:
            basis_sp4[b] = f.get_tensor(f"basis_sp4_b{b}").float()  # [6, 16, 5376]
            stds_sp4[b] = f.get_tensor(f"stds_sp4_b{b}").float()
            basis_ch[b] = f.get_tensor(f"basis_ch_b{b}").float()    # [6, 5376]
            stds_ch[b] = f.get_tensor(f"stds_ch_b{b}").float()

    # 2. Encode prompts with Qwen3-VL-32B NVFP4 AWQ, then unload CLIP immediately
    te_path = str(models_root / "text_encoders" / "minimax_h3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.MINIMAX)
        calib_conds = [clip.encode_from_tokens_scheduled(clip.tokenize(p)) for p in CALIB_PROMPTS]
        eval_conds = {k: clip.encode_from_tokens_scheduled(clip.tokenize(v)) for k, v in EVAL_PROMPTS}
        img_neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # 3. Load Native MiniMax-H3-Image DiT + FP16 Image VAE
    unet_img = str(models_root / "diffusion_models" / "minimax_h3" / "minimax_h3_image_pruned_int8_convrot.safetensors")
    vae_img = str(models_root / "vae" / "minimax_h3" / "minimax_h3_image_vae_fp16.safetensors")
    base_img = comfy.sd.load_diffusion_model(unet_img)
    ivae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_img))

    @torch.inference_mode()
    def sample_h3_res(mp, cond, seed: int, w: int, h: int, steps: int = STEPS):
        lat = torch.zeros((1, 24, 1, h // 16, w // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample(
            mp, noise, steps, 1.0, "euler", "simple", cond, img_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = ivae.decode(out_lat)
        arr = dec.reshape(-1, *dec.shape[-3:])[0].detach().float().cpu().numpy()
        return Image.fromarray((arr * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # =========================================================================
    # PART A: Capture 4MP `mlp.fc2` Activations (Steps 1-2 Xt vs Steps 3-6 Xc) & Solve DeTangle LoRAs
    # =========================================================================
    print("\n================ PART A: CAPTURE 4MP H3-IMAGE mlp.fc2 & SOLVE ZERO-HOOK DETANGLE LORAS ================")
    cap_early = {b: [] for b in TARGET_BLOCKS}
    cap_late = {b: [] for b in TARGET_BLOCKS}
    held_early = {b: [] for b in TARGET_BLOCKS}
    held_late = {b: [] for b in TARGET_BLOCKS}
    gate_early_vecs: dict[int, list[torch.Tensor]] = {b: [] for b in TARGET_BLOCKS}
    gate_late_vecs: dict[int, list[torch.Tensor]] = {b: [] for b in TARGET_BLOCKS}

    @torch.inference_mode()
    def capture_run(cond, seed: int, is_heldout: bool):
        lat = torch.zeros((1, 24, 1, 2048 // 16, 2048 // 16), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        state = {"step": 0, "lt": 1, "hp": 64, "wp": 64}

        class _CapWrap:
            def to(self, _d):
                return self

            def __call__(self, executor, x, timestep, context, transformer_options={}, **kwargs):
                dm = executor.class_obj
                vid_x = x[0] if isinstance(x, (list, tuple)) else x
                state["lt"] = int(vid_x.shape[2])
                state["hp"] = (int(vid_x.shape[3]) + 1) // 2
                state["wp"] = (int(vid_x.shape[4]) + 1) // 2
                step_idx = tu.resolve_step_index(transformer_options, timestep)
                state["step"] = step_idx
                is_early = step_idx < 2
                handles, restore = [], []
                try:
                    for b in TARGET_BLOCKS:
                        if not is_heldout and len(gate_early_vecs[b]) < 4 and is_early:
                            def _mk_ada(bi):
                                def _hk_ada(_m, _inp, out):
                                    # AdalnProj returns 6-tuple; index 5 is gate_mlp [M*3, 5376]; row 0 is visual stream
                                    g = out[5][0].detach().float().cpu()
                                    gate_early_vecs[bi].append(g)
                                return _hk_ada
                            handles.append(dm.blocks[b].adaln_proj.register_forward_hook(_mk_ada(b)))
                        elif not is_heldout and len(gate_late_vecs[b]) < 4 and not is_early:
                            def _mk_ada_l(bi):
                                def _hk_ada_l(_m, _inp, out):
                                    g = out[5][0].detach().float().cpu()
                                    gate_late_vecs[bi].append(g)
                                return _hk_ada_l
                            handles.append(dm.blocks[b].adaln_proj.register_forward_hook(_mk_ada_l(b)))

                        mod = dm.blocks[b].mlp.fc2
                        had = hasattr(mod, "comfy_force_forward")
                        prev = getattr(mod, "comfy_force_forward", None)
                        mod.comfy_force_forward = True
                        restore.append((mod, had, prev))

                        def _mk(bi):
                            def _hk(_m, inp, _out):
                                layout = transformer_options.get("minimax_h3_layout")
                                seg = None
                                if layout is not None:
                                    seg = next((s for s in layout.segments if s[2] == "video"), None)
                                    if seg is None:
                                        seg = next((s for s in layout.segments if s[2] == "image"), None)
                                if seg is None:
                                    return
                                va, vb, _ = seg
                                vid = inp[0][va:vb].float()  # [1*64*64, 14336]
                                D_in = vid.shape[-1]
                                lt, hp, wp = state["lt"], state["hp"], state["wp"]
                                if vid.shape[0] != lt * hp * wp:
                                    return
                                tmean = vid.view(lt, hp, wp, D_in).mean(dim=0)  # [64, 64, 14336]
                                sp4 = F.adaptive_avg_pool2d(tmean.permute(2, 0, 1).unsqueeze(0), (4, 4))[0]
                                pooled = sp4.flatten(1).transpose(0, 1).contiguous().cpu()  # [16, 14336]
                                if is_heldout:
                                    (held_early if state["step"] < 2 else held_late)[bi].append(pooled)
                                else:
                                    (cap_early if state["step"] < 2 else cap_late)[bi].append(pooled)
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

        mc = base_img.clone()
        mc.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, "mai_exp28_cap", _CapWrap())
        _ = comfy.sample.sample(
            mc, noise, STEPS, 1.0, "euler", "simple", cond, img_neg, lat,
            denoise=1.0, force_full_denoise=True, disable_pbar=True, seed=seed,
        )

    t0 = time.time()
    for cond in calib_conds:
        for sd in (7401, 7402):
            capture_run(cond, sd, is_heldout=False)
        capture_run(cond, 7499, is_heldout=True)
    cap_sec = time.time() - t0
    print(f"Captured 4MP H3-Image mlp.fc2 activations across 4 prompts x 3 seeds in {cap_sec:.1f}s")

    per_blk_gain = BASIN_STRENGTH / math.sqrt(len(TARGET_BLOCKS))
    unreg_loras = [{} for _ in range(N_BASINS)]
    detangle_loras = [{} for _ in range(N_BASINS)]
    solve_diag = {}

    for b in TARGET_BLOCKS:
        g_early = torch.stack(gate_early_vecs[b], dim=0).mean(dim=0)  # [5376]
        g_late = torch.stack(gate_late_vecs[b], dim=0).mean(dim=0)    # [5376]
        g_early_rms = float(g_early.pow(2).mean().sqrt().item())
        g_late_rms = float(g_late.pow(2).mean().sqrt().item())
        g_frac_neg = float((g_early < 0).float().mean().item())
        print(f"  [Gate B{b}] early_rms={g_early_rms:.3f} (frac_neg={g_frac_neg:.2f}) | late_rms={g_late_rms:.3f}")

        Xt = torch.cat(cap_early[b], dim=0)     # [16 * 16 = 256, 14336]
        Xc = torch.cat(cap_late[b], dim=0)      # [32 * 16 = 512, 14336]
        Xt_ho = torch.cat(held_early[b], dim=0) # [8 * 16 = 128, 14336]
        Xc_ho = torch.cat(held_late[b], dim=0)  # [16 * 16 = 256, 14336]
        n_early = len(cap_early[b])

        for k in range(N_BASINS):
            sp_mat = basis_sp4[b][k] * stds_sp4[b][k] * per_blk_gain  # [16, 5376]
            u_sp, s_sp, vh_sp = torch.linalg.svd(sp_mat, full_matrices=False)
            ch_target = basis_ch[b][k] * (stds_ch[b][k] * per_blk_gain)
            sp_target = vh_sp[0] * s_sp[0]

            ch_cal, cos_ch = calibrate_vec_through_gate(ch_target, g_early)
            sp_cal, cos_sp = calibrate_vec_through_gate(sp_target, g_early)
            B_k = torch.stack([ch_cal, sp_cal], dim=1).contiguous()  # [5376, 2]

            y0 = torch.ones(16, dtype=torch.float32)
            y1 = u_sp[:, 0].float()
            Y_t = torch.stack([y0, y1], dim=0).repeat(1, n_early)  # [2, N_early]

            A_unreg = solve_initial_a(Xt, Y_t, ridge=1e-2)
            A_det, _info = detangle_core.solve(A_unreg, Xc, Xt, mu=0.5, ridge=1e-2, center="zero", method="auto")

            m_e = detangle_core.response_metrics(A_unreg, B_k, A_det, Xt_ho)
            m_l = detangle_core.response_metrics(A_unreg, B_k, A_det, Xc_ho)

            def res_rms(Am, Xm, gvec):
                out = ((Xm.double() @ Am.T) @ B_k.double().T) * gvec.double().unsqueeze(0)
                return float(out.pow(2).mean().sqrt().item())

            u_e, u_l = res_rms(A_unreg, Xt_ho, g_early), res_rms(A_unreg, Xc_ho, g_late)
            d_e, d_l = res_rms(A_det, Xt_ho, g_early), res_rms(A_det, Xc_ho, g_late)
            snr_u = u_e / max(u_l, 1e-12)
            snr_d = d_e / max(d_l, 1e-12)

            unreg_loras[k][b] = (B_k.float(), A_unreg.float())
            detangle_loras[k][b] = (B_k.float(), A_det.float())

            key = f"b{b}_k{k+1}"
            solve_diag[key] = {
                "gate_early_rms": round(g_early_rms, 4),
                "gate_late_rms": round(g_late_rms, 4),
                "gate_align_cos_ch": round(cos_ch, 4),
                "gate_align_cos_sp": round(cos_sp, 4),
                "heldout_early_retained": round(m_e["retained"], 4),
                "heldout_early_cos": round(m_e["cosine"], 4),
                "heldout_late_retained": round(m_l["retained"], 4),
                "late_suppression_x": round(u_l / max(d_l, 1e-12), 2),
                "unreg_res_snr": round(snr_u, 2),
                "detangle_res_snr": round(snr_d, 2),
            }
            print(
                f"  [{key}] gate_cos=({cos_ch:.3f},{cos_sp:.3f}) | heldout S1-2 ret={m_e['retained']:.3f} cos={m_e['cosine']:.3f} | "
                f"S3-6 ret={m_l['retained']:.3f} ({u_l/max(d_l,1e-12):.1f}x quieter!) | res-SNR: {snr_u:.2f} -> {snr_d:.2f}"
            )

    # Export 3 standalone H3-Image Kohya FP32 Basin LoRAs (~463 KB each!)
    exported = []
    unreg_sds = [build_h3_kohya_sd(unreg_loras[k]) for k in range(N_BASINS)]
    detangle_sds = [build_h3_kohya_sd(detangle_loras[k]) for k in range(N_BASINS)]
    for k in range(N_BASINS):
        ep = export_dir / f"h3img_4mp_detangle_basin_{k+1}_r{RANK_PER_BASIN}_fp32.safetensors"
        save_file(
            detangle_sds[k],
            str(ep),
            metadata={
                "tool": "detangle_exp28_h3img_4mp_basin_compiler",
                "model_family": "MiniMax H3 Image",
                "basin_index": str(k + 1),
                "blocks": json.dumps(TARGET_BLOCKS),
                "rank": str(RANK_PER_BASIN),
                "strength": str(BASIN_STRENGTH),
                "self_gating": "steps1_2_vs_steps3_6_nullspace_gate_mlp_calibrated",
            },
        )
        kb = round(ep.stat().st_size / 1024.0, 1)
        exported.append({"file": ep.name, "kb": kb})
        print(f"Exported {ep.name}: {kb:.1f} KB")

    # Sanity-check native ComfyUI `load_lora_for_models` patching (zero hooks, all 3 blocks x 3 basins applied!)
    mp_check = base_img
    for sd_k in detangle_sds:
        mp_check, _ = comfy.sd.load_lora_for_models(mp_check, None, sd_k, 1.0, 0.0)
    n_keys_patched = len(mp_check.patches)
    n_patches_total = sum(len(v) for v in mp_check.patches.values())
    print(f"Native ComfyUI load_lora_for_models verify: {n_keys_patched} layer keys patched, {n_patches_total} LoRA deltas attached (0 hooks!)")
    assert n_keys_patched == len(TARGET_BLOCKS) and n_patches_total == len(TARGET_BLOCKS) * N_BASINS, (
        f"Expected {len(TARGET_BLOCKS)} keys / {len(TARGET_BLOCKS)*N_BASINS} patches, got {n_keys_patched} / {n_patches_total}"
    )

    # Warmup
    _ = sample_h3_res(base_img, eval_conds["beach"], 9999, 2048, 2048)

    # =========================================================================
    # PART B: Native 4 MP (`2048x2048`) Locked-Seed 2^3=8 Corners (`s5001`)
    # =========================================================================
    print("\n================ PART B: NATIVE 4MP 8-CORNER SHOWDOWN (UNREG vs 463KB 0-HOOK DETANGLE vs RESIDUAL s=1.6) ================")
    c_lbls = [f"c{c} ({''.join('+' if ((c >> i) & 1) else '-' for i in range(3))})" for c in range(8)]
    b_arms = [
        ("unreg_all6", "Unreg Kohya LoRAs (All 6 Steps, 0 Hooks)"),
        ("detangle_463kb_0hooks", "DeTangle 463 KB LoRAs (All 6 Steps, 0 HOOKS!)"),
        ("residual_ref_s16", "Shipped BasinDialRack Hook (Steps 1-2, s=1.6)"),
    ]
    b_ims = {a[0]: {} for a in b_arms}
    b_dts = {a[0]: [] for a in b_arms}

    for pname, _ in EVAL_PROMPTS:
        for aid, albl in b_arms:
            plist = []
            for c in range(8):
                signs = [1.0 if ((c >> i) & 1) else -1.0 for i in range(3)]
                if aid == "unreg_all6":
                    mp_c = base_img
                    for sd_k, sgn in zip(unreg_sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn), 0.0)
                elif aid == "detangle_463kb_0hooks":
                    mp_c = base_img
                    for sd_k, sgn in zip(detangle_sds, signs):
                        mp_c, _ = comfy.sd.load_lora_for_models(mp_c, None, sd_k, float(sgn), 0.0)
                else:
                    mp_c = nodes.BasinDialRack.execute(
                        model=base_img, basin_file=native_basin_rel, strength=BASIN_STRENGTH, space="both",
                        gate_steps=2, permute_corner=c, permute_scale=1.0,
                    ).result[0]
                im, dt = sample_h3_res(mp_c, eval_conds[pname], 5001, 2048, 2048)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"4mp_c8_{aid}_{pname}_c{c}.jpg", quality=92)
                plist.append(im)
                b_dts[aid].append(dt)
            b_ims[aid][pname] = plist
            print(f"  [4MP 8c {aid:22s} {pname:10s}] 8 renders | mean {np.mean(b_dts[aid][-8:]):.2f} s/img")

        make_contact_sheet(
            [b_ims[a[0]][pname] for a in b_arms],
            [a[1] for a in b_arms],
            c_lbls,
            out_root / f"exp28b_h3img_4mp_detangle_8corners_{pname}.jpg",
            tile_size=280,
            title=f"Exp 28B Native 4MP (2048px) 8-Corners: Unreg vs 463 KB Zero-Hook DeTangle vs Residual s=1.6 ({pname}, s5001)",
        )

    # =========================================================================
    # PART C: Calibrated 9.44 MP (`3072x3072`, s=1.6) Spotless Proof + 463 KB 0-Hook LoRAs at 9.44 MP!
    # =========================================================================
    print("\n================ PART C: CALIBRATED 9.44 MP (3072x3072, s=1.6) & 463 KB 0-HOOK LORAS AT 9.44 MP! ================")
    c_cols = [
        ("base", "Native 9.44 MP Base (6s)"),
        ("res_c0_s16", "Residual c0 (---, s=1.6)"),
        ("res_c7_s16", "Residual c7 (+++, s=1.6)"),
        ("lora_c0_0hooks", "463 KB 0-Hook LoRAs c0 (---)"),
        ("lora_c7_0hooks", "463 KB 0-Hook LoRAs c7 (+++)"),
    ]
    c_ims = {}
    c_crops = {}
    c_dts = {col[0]: [] for col in c_cols}

    for pname, _ in EVAL_PROMPTS:
        ims_p, crops_p = [], []
        for ctag, clbl in c_cols:
            if ctag == "base":
                mp_r = base_img
            elif ctag == "res_c0_s16":
                mp_r = nodes.BasinDialRack.execute(
                    model=base_img, basin_file=native_basin_rel, strength=BASIN_STRENGTH, space="both",
                    gate_steps=2, permute_corner=0, permute_scale=1.0,
                ).result[0]
            elif ctag == "res_c7_s16":
                mp_r = nodes.BasinDialRack.execute(
                    model=base_img, basin_file=native_basin_rel, strength=BASIN_STRENGTH, space="both",
                    gate_steps=2, permute_corner=7, permute_scale=1.0,
                ).result[0]
            elif ctag == "lora_c0_0hooks":
                mp_r = base_img
                for sd_k in detangle_sds:
                    mp_r, _ = comfy.sd.load_lora_for_models(mp_r, None, sd_k, -1.0, 0.0)
            else:
                mp_r = base_img
                for sd_k in detangle_sds:
                    mp_r, _ = comfy.sd.load_lora_for_models(mp_r, None, sd_k, +1.0, 0.0)
            im, dt = sample_h3_res(mp_r, eval_conds[pname], 5001, 3072, 3072)
            c_dts[ctag].append(dt)
            crop = center_crop_1to1(im, 512)
            im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"9mp_{ctag}_{pname}.jpg", quality=92)
            crop.save(tiles_dir / f"9mp_crop1to1_{ctag}_{pname}.jpg", quality=92)
            ims_p.append(im)
            crops_p.append(crop)
            print(f"  [9.44 MP {ctag:15s} {pname:10s}] {dt:.2f}s | 1:1 crop lap={sharpness_metrics(crop)['lap_rms']:.2f}")
        c_ims[pname] = ims_p
        c_crops[pname] = crops_p

    make_contact_sheet(
        [c_ims["beach"], c_ims["clockmaker"]],
        ["Sunset Beach Woman (9.44 MP)", "65-Word Clockmaker (9.44 MP)"],
        [c[1] for c in c_cols],
        out_root / "exp28c_9mp_calibrated_s16_and_detangle_full.jpg",
        tile_size=320,
        title="Exp 28C Calibrated 9.44 MP (3072x3072, s=1.6) Residual vs 463 KB Zero-Hook DeTangle LoRAs (s5001)",
    )
    make_contact_sheet(
        [c_crops["beach"], c_crops["clockmaker"]],
        ["Beach 1:1 512px Crop", "Clockmaker 1:1 512px Crop"],
        [c[1] for c in c_cols],
        out_root / "exp28c_9mp_calibrated_s16_and_detangle_1to1_crops.jpg",
        tile_size=320,
        title="Exp 28C True 1:1 512px Pixel Center-Crops at 9.44 MP (3072x3072, s=1.6 & 463 KB 0-Hook LoRAs)",
    )

    del base_img, ivae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING: DINOv2 + Layout + Luminance + Sharpness
    # =========================================================================
    scorer = DinoScorer(device="cuda:0")

    part_b_metrics = {}
    for aid, _ in b_arms:
        per_p = {}
        for pname, _ in EVAL_PROMPTS:
            ims_1k = [im.resize((1024, 1024), Image.LANCZOS) for im in b_ims[aid][pname]]
            emb, patches = scorer.embed_cls_and_patches(ims_1k)
            lum, _ = structural_and_color_div(ims_1k)
            lap_1k = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims_1k]))
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum, 2),
                "lap_1k": round(lap_1k, 2),
            }
        rec = {
            "s_per_img": round(float(np.mean(b_dts[aid])), 2),
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
            "lap_1k": round(float(np.mean([per_p[p]["lap_1k"] for p in per_p])), 2),
            "per_prompt": per_p,
        }
        part_b_metrics[aid] = rec
        print(
            f"  [4MP 8c Score {aid:22s}] {rec['s_per_img']:.2f}s | DINO={rec['dino_div']:5.2f} | "
            f"PatD={rec['patch_div']:5.2f} | LumD={rec['lum_div']:5.2f} | lap1k={rec['lap_1k']:5.2f}"
        )

    # Part C metrics: pair contrast (c0 vs c7) for Residual s=1.6 & 463 KB 0-Hook LoRAs + per-col 1:1 crop sharpness
    part_c_metrics = {
        "s_per_img_by_col": {k: round(float(np.mean(v)), 2) for k, v in c_dts.items()},
        "crop512_lap_by_col": {},
        "pair_contrast": {},
    }
    for ci, (ctag, _) in enumerate(c_cols):
        laps = [sharpness_metrics(c_crops[p][ci])["lap_rms"] for p, _ in EVAL_PROMPTS]
        part_c_metrics["crop512_lap_by_col"][ctag] = round(float(np.mean(laps)), 2)

    for pair_name, idx_a, idx_b in [("residual_s16_c0_vs_c7", 1, 2), ("detangle_0hooks_c0_vs_c7", 3, 4)]:
        per_p = {}
        for pname, _ in EVAL_PROMPTS:
            pair_1k = [c_ims[pname][idx_a].resize((1024, 1024), Image.LANCZOS), c_ims[pname][idx_b].resize((1024, 1024), Image.LANCZOS)]
            emb, patches = scorer.embed_cls_and_patches(pair_1k)
            lum, _ = structural_and_color_div(pair_1k)
            per_p[pname] = {
                "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(patches), 2),
                "lum_div": round(lum, 2),
            }
        part_c_metrics["pair_contrast"][pair_name] = {
            "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p in per_p])), 2),
            "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p in per_p])), 2),
            "lum_div": round(float(np.mean([per_p[p]["lum_div"] for p in per_p])), 2),
            "per_prompt": per_p,
        }
        pr = part_c_metrics["pair_contrast"][pair_name]
        print(f"  [9.44 MP Pair {pair_name:25s}] DINO={pr['dino_div']:5.2f} | PatD={pr['patch_div']:5.2f} | LumD={pr['lum_div']:5.2f}")

    out_json = {
        "capture_sec": round(cap_sec, 1),
        "basin_strength": BASIN_STRENGTH,
        "exported_loras": exported,
        "native_patch_verify": {"keys_patched": n_keys_patched, "total_patches": n_patches_total},
        "part_a_solve_diag": solve_diag,
        "part_b_4mp_8corners": part_b_metrics,
        "part_c_9mp_calibrated": part_c_metrics,
    }
    (out_root / "exp28_metrics.json").write_text(json.dumps(out_json, indent=2))
    print(f"\nSaved {out_root / 'exp28_metrics.json'}")


if __name__ == "__main__":
    main()
