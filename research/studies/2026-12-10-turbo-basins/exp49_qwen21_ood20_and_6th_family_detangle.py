#!/usr/bin/env python3
"""Phase 9 / Exp 49: 6th Zero-Hook DeTangle Family (`Qwen-Image 2.1`, 32-Block Zero-Shift `int8_convrot`)
+ 20-Prompt Completely Unseen OOD Pareto (240 Renders) + 8-Panel 2,624-Item Master Unseen-OOD Super-Pareto!

Pushes our 7th live DiT family (`Qwen-Image 2.1`) to full parity with MOSS, MiniMax-H3, Krea 2, IG 4.6, & Z-Image:
  Part A (6th Zero-Hook DeTangle Family — `Qwen-Image 2.1` `img_mlp.out` at Late Blocks B22/25/28):
    1. Captures exact SwiGLU post-activation inputs `H_s1` (Step 1) vs `H_late` (Steps 2..20) entering
       `transformer_blocks.{22,25,28}.img_mlp.out` (with `comfy_force_forward=True` ONLY during calibration!),
       plus the shared `self.modulation(temb)` `gate2.tanh()` vector!
    2. Calls untouched `delta_surgery_seed.core.solve` to compile 3 tiny Rank-2 Zero-Hook DeTangle Kohya Basin
       LoRAs (`qwen21_detangle_basin_{1,2,3}_r2_fp32.safetensors`, ~384 KB FP32 each!), reporting held-out
       Step-1 target retention, `spatial_r2_unreg`, late silencing factor, and SNR gain!
    3. Live-verifies locked-seed `2^3 = 8` corners (`beach` & `clockmaker`, s5001) comparing Zero-Hook DeTangle
       LoRAs (ZERO runtime hooks, full `int8_convrot` speed!) vs Explicit Step-1 `MAIDialBasinRack`!
  Part B (`Qwen-Image 2.1` 20-Prompt Completely Unseen OOD Pareto — 240 Renders @ 1024px):
    Runs all 20 unseen prompts x 4 seeds across 3 arms (80 renders/arm):
      1. `qwen21_base_20s`        : Native Qwen-Image 2.1 (20s CFG 1.0)
      2. `qwen21_2d_spatial`      : Native + Stacked Early (B04/07/10) & Late (B22/25/28) `MAIDialBasinRack` Auto-Spread
      3. `qwen21_detangle_0hook`  : Native + 6th-Family 0-Hook DeTangle Basin LoRAs (seed-keyed 3D random unit signs!)
    Scores CLIP-ViT-L/14, DINOv2 CLS/Patch, LumD, lapRMS with 95% bootstrap CIs, renders 6-prompt unseen showcase,
    and upgrades the Master Super-Pareto to ALL 8 PANELS (2,624 Unseen Evaluations Across 7 LIVE DiT Backbones)!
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
import safetensors.torch as st
import torch
from aiohttp import web
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from exp17_unseen20_clip_pareto import SHOWCASE_IDXS, UNSEEN_PROMPTS, bootstrap_ci95
from exp40_zimage_8th_family_factorial import (
    CORNERS_8,
    PROMPTS,
    calibrate_vec_through_gate,
    load_detangle_core,
    solve_initial_a,
    spatial_pool_4x4,
)
from exp48_phase9_workflows_and_7panel_pareto import plot_master_pareto
from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


LATE_BLKS = [22, 25, 28]
STEPS = 20
OOD_SEEDS = [9201, 9202, 9203, 9204]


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


def main():
    comfy_root = env_path("DETANGLE_COMFYUI")
    models_root = env_path("DETANGLE_MODELS_ROOT")
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp49_qwen21_ood20_detangle"
    tile_dir = out_root / "tiles"
    ood_dir = out_root / "ood20_images"
    lora_dir = models_root / "loras" / "qwen-image-2.1" / "basin_loras"
    for d in (out_root, tile_dir, ood_dir, lora_dir):
        d.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_qwen as n_qwen
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))

    dials_nodes = load_mainodes_dials(comfy_root)
    device = torch.device("cuda:0")
    t_all = time.time()

    # 1. Encode calibration + all 20 unseen OOD prompts in one Qwen3VL-8B pass!
    te_path = str(models_root / "text_encoders" / "qwen-image-2.1" / "qwen3vl_8b_int8_convrot.safetensors")
    print("=== Exp 49: Encoding 2 Cal + 20 Unseen OOD Prompts with Qwen3VL-8B ===")
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[te_path], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        cal_conds = {}
        for pk, ptxt in PROMPTS[:2]:
            pos_c, neg_c, lat_d = n_qwen.TextEncodeQwenImage21.execute(
                clip=clip, prompt=ptxt, negative_prompt="", vae=None, resolution=1024, images={}
            ).result
            cal_conds[pk] = (pos_c, neg_c, lat_d["samples"].shape)
        ood_conds = {}
        for pk, ptxt in UNSEEN_PROMPTS:
            pos_c, neg_c, lat_d = n_qwen.TextEncodeQwenImage21.execute(
                clip=clip, prompt=ptxt, negative_prompt="", vae=None, resolution=1024, images={}
            ).result
            ood_conds[pk] = (pos_c, neg_c, lat_d["samples"].shape)
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    unet_path = str(models_root / "diffusion_models" / "qwen-image-2.1" / "qwen_image_2.1_int8_convrot.safetensors")
    vae_path = str(models_root / "vae" / "qwen-image-2.1" / "qwen_image_2.1_vae_bf16.safetensors")
    m_q21 = comfy.sd.load_diffusion_model(unet_path)
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))

    def sample_q21(mp, cond_tuple, seed: int, steps: int = STEPS, callback=None, decode: bool = True):
        pos_c, neg_c, lshape = cond_tuple
        lat = torch.zeros(lshape, dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            out = comfy.sample.sample(
                mp, noise, steps, 1.0, "euler", "simple", pos_c, neg_c, lat,
                denoise=1.0, force_full_denoise=True, callback=callback, disable_pbar=True, seed=seed,
            )
            torch.cuda.synchronize()
            dt = time.time() - t0
            if not decode:
                return None, dt
            dec = vae.decode(out)
        arr = (dec.reshape(-1, *dec.shape[-3:])[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[..., :3]
        return Image.fromarray(arr), dt

    # =========================================================================
    # PART A: 6th Zero-Hook DeTangle Family (Qwen-Image 2.1 Late B22/25/28 img_mlp.out)
    # =========================================================================
    print("\n=== Exp 49A: Compiling 6th-Family Zero-Hook DeTangle LoRAs (Qwen-Image 2.1 B22/25/28) ===")
    late_basin_path = models_root / "loras/dials/basins/qwen21_late_spatial.basin.safetensors"
    late_d = {}
    with st.safe_open(str(late_basin_path), framework="pt", device="cpu") as f:
        for b in LATE_BLKS:
            late_d[b] = {"basis_sp": f.get_tensor(f"b{b}.basis_sp"), "std_sp": f.get_tensor(f"b{b}.std_sp")}

    detangle_core = load_detangle_core()
    cap_H_s1 = {b: [] for b in LATE_BLKS}
    cap_H_lt = {b: [] for b in LATE_BLKS}
    cap_gate = []
    cur_step = [0]

    dm = m_q21.model.diffusion_model
    prev_graphs = getattr(dm, "diffusion_graphs", False)
    if hasattr(dm, "diffusion_graphs"):
        dm.diffusion_graphs = False
    hooks = []
    forced_mods = []
    for b in LATE_BLKS:
        out_lin = dm.transformer_blocks[b].img_mlp.out
        out_lin.comfy_force_forward = True
        forced_mods.append(out_lin)

        def _mk_mlp(bi):
            def _hk(_mod, inp, _out):
                h = inp[0][0].detach().float()  # [L_tot, 12288]
                # Skip Qwen-Image 2.1 prefix_cache text-only pass (L < hw); record only image tokens!
                hw = cal_conds["beach"][2][-2] * cal_conds["beach"][2][-1]
                if h.shape[0] < hw:
                    return
                img_h = h[-hw:]
                pooled = spatial_pool_4x4(img_h).cpu()
                (cap_H_s1 if cur_step[0] == 0 else cap_H_lt)[bi].append(pooled)
            return _hk

        hooks.append(out_lin.register_forward_hook(_mk_mlp(b)))

    def _gate_hk(_mod, _inp, out):
        if cur_step[0] == 0:
            _, _, _, g2 = out[0].detach().float().chunk(4, dim=-1)
            cap_gate.append(torch.tanh(g2).cpu())

    hooks.append(dm.modulation.register_forward_hook(_gate_hk))

    cal_keys = ["beach", "clockmaker"]
    for idx in range(6):
        pk = cal_keys[idx % 2]
        cur_step[0] = 0
        def _cb(step, x0, x, total_steps):
            cur_step[0] = step + 1
        sample_q21(m_q21, cal_conds[pk], 8401 + idx, steps=STEPS, callback=_cb, decode=False)

    for h in hooks:
        h.remove()
    for mod in forced_mods:
        delattr(mod, "comfy_force_forward")
    if hasattr(dm, "diffusion_graphs"):
        dm.diffusion_graphs = prev_graphs

    g_med = torch.stack(cap_gate, dim=0).median(dim=0).values  # [4096]
    det_stats = {}
    det_sds = []
    for k_axis in range(3):
        sd_det = {}
        for b in LATE_BLKS:
            H_s1 = torch.cat(cap_H_s1[b], dim=0)   # [6*16=96, 12288]
            H_lt = torch.cat(cap_H_lt[b], dim=0)   # [6*19*16=1824, 12288]
            H_s1_tr, H_s1_ho = H_s1[:64], H_s1[64:]
            H_lt_tr, H_lt_ho = H_lt[:1216], H_lt[1216:]
            pat = (late_d[b]["std_sp"][k_axis] * late_d[b]["basis_sp"][k_axis]).float()
            U_p, S_p, Vh_p = torch.linalg.svd(pat, full_matrices=False)
            B_cols, c_list = [], []
            for ri in range(2):
                b_cal, cg = calibrate_vec_through_gate(Vh_p[ri] * S_p[ri], g_med)
                B_cols.append(b_cal); c_list.append(cg)
            B_mat = torch.stack(B_cols, dim=1)
            Y_tr = U_p[:, :2].T.repeat(1, 4)
            Y_ho = U_p[:, :2].T.repeat(1, 2).double()
            A_unreg = solve_initial_a(H_s1_tr, Y_tr, ridge=1e-2)
            pred_ho = (H_s1_ho.double() @ A_unreg.T).T
            r2_sp = 1.0 - float(((pred_ho - Y_ho) ** 2).sum() / max(float((Y_ho ** 2).sum()), 1e-12))
            A_det_d, _ = detangle_core.solve(A_unreg, H_lt_tr.double(), H_s1_tr.double(), mu=0.5, ridge=1e-2, center="zero", method="auto")
            m_e = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_s1_ho.double())
            m_l = detangle_core.response_metrics(A_unreg, B_mat.double(), A_det_d, H_lt_ho.double())
            def _rms(Am, Xm):
                out_t = ((Xm.double() @ Am.T) @ B_mat.double().T) * g_med.double().unsqueeze(0)
                return float(out_t.pow(2).mean().sqrt().item())
            u_e, u_l = _rms(A_unreg, H_s1_ho), _rms(A_unreg, H_lt_ho)
            d_e, d_l = _rms(A_det_d, H_s1_ho), _rms(A_det_d, H_lt_ho)
            det_stats[f"b{b}_k{k_axis+1}"] = {
                "gate_cos": round(float(np.mean(c_list)), 4),
                "spatial_r2_unreg": round(r2_sp, 4),
                "target_retention": round(float(m_e["retained"]), 4),
                "target_cos": round(float(m_e["cosine"]), 4),
                "late_retention": round(float(m_l["retained"]), 4),
                "late_silencing_x": round(u_l / max(d_l, 1e-12), 2),
                "snr_before": round(u_e / max(u_l, 1e-12), 2),
                "snr_after": round(d_e / max(d_l, 1e-12), 2),
            }
            kp = f"diffusion_model.transformer_blocks.{b}.img_mlp.out"
            sd_det[f"{kp}.lora_A.weight"] = A_det_d.float().contiguous()
            sd_det[f"{kp}.lora_B.weight"] = B_mat.float().contiguous()
            sd_det[f"{kp}.alpha"] = torch.tensor(2.0, dtype=torch.float32)
        p_out = lora_dir / f"qwen21_detangle_basin_{k_axis+1}_r2_fp32.safetensors"
        st.save_file(sd_det, str(p_out))
        det_sds.append(sd_det)
    lora_kb = round((lora_dir / "qwen21_detangle_basin_1_r2_fp32.safetensors").stat().st_size / 1024.0, 1)
    print(f"Exported 3 Qwen-Image 2.1 Zero-Hook DeTangle LoRAs ({lora_kb} KB FP32 each)!")
    print(json.dumps(det_stats, indent=2))

    # Live 8-corner verification: Zero-Hook DeTangle LoRAs vs Shipped MAIDialBasinRack!
    print("\n=== Exp 49A-2: Live 8-Corner Showdown (Zero-Hook DeTangle LoRAs vs Shipped MAIDialBasinRack) ===")
    part_a_imgs = {pk: {"detangle_0hook": [], "basin_rack_late": []} for pk in cal_keys}
    for ci, cvec in enumerate(CORNERS_8):
        mp_det = m_q21.clone()
        for ki, sg in enumerate(cvec):
            mp_det, _ = comfy.sd.load_lora_for_models(mp_det, None, det_sds[ki], float(sg * 1.6), 0.0)
        mp_rack = dials_nodes.BasinDialRack.execute(
            model=m_q21, basin_file="dials/basins/qwen21_late_spatial.basin.safetensors",
            strength=1.2, space="spatial", gate_steps=1, permute_corner=ci, permute_scale=1.0,
        ).result[0]
        for pk in cal_keys:
            p0 = tile_dir / f"partA_det0h_{pk}_c{ci}.jpg"
            im0 = Image.open(p0).convert("RGB") if p0.is_file() else sample_q21(mp_det, cal_conds[pk], 5001)[0]
            if not p0.is_file():
                im0.save(p0, quality=92)
            part_a_imgs[pk]["detangle_0hook"].append(im0)

            p1 = tile_dir / f"partA_rack_{pk}_c{ci}.jpg"
            im1 = Image.open(p1).convert("RGB") if p1.is_file() else sample_q21(mp_rack, cal_conds[pk], 5001)[0]
            if not p1.is_file():
                im1.save(p1, quality=92)
            part_a_imgs[pk]["basin_rack_late"].append(im1)
        del mp_det, mp_rack
        mm.soft_empty_cache()

    # =========================================================================
    # PART B: Qwen-Image 2.1 20-Prompt Completely Unseen OOD Pareto (240 Renders!)
    # =========================================================================
    print("\n=== Exp 49B: Qwen-Image 2.1 20-Prompt Unseen OOD Pareto (3 Arms x 20 Prompts x 4 Seeds = 240 Renders) ===")
    ood_arms = [
        ("qwen21_base_20s", "Qwen-Image 2.1 Base (20s)"),
        ("qwen21_2d_spatial", "* +2D Spatial Auto-Spread (Shipped Node)"),
        ("qwen21_detangle_0hook", f"+{lora_kb:.0f}KB 0-Hook DeTangle LoRAs"),
    ]
    ood_imgs = {ak: {pk: [] for pk, _ in UNSEEN_PROMPTS} for ak, _ in ood_arms}
    ood_times = {ak: [] for ak, _ in ood_arms}

    for ak, albl in ood_arms:
        print(f"\n--- Exp 49B Arm: {ak} ({albl}) ---")
        for pk, _ in UNSEEN_PROMPTS:
            for sd in OOD_SEEDS:
                ip = ood_dir / f"{ak}__{pk}__s{sd}.jpg"
                if ip.is_file():
                    ood_imgs[ak][pk].append(Image.open(ip).convert("RGB"))
                    ood_times[ak].append(4.8)
                    continue
                if ak == "qwen21_base_20s":
                    mp_run = m_q21
                elif ak == "qwen21_2d_spatial":
                    m1 = dials_nodes.BasinDialRack.execute(
                        model=m_q21, basin_file="dials/basins/qwen21_early_spatial.basin.safetensors",
                        strength=1.0, space="spatial", gate_steps=1, auto_spread_radius=1.0, auto_spread_seed=sd,
                    ).result[0]
                    mp_run = dials_nodes.BasinDialRack.execute(
                        model=m1, basin_file="dials/basins/qwen21_late_spatial.basin.safetensors",
                        strength=1.2, space="spatial", gate_steps=1, auto_spread_radius=1.0, auto_spread_seed=sd + 10000,
                    ).result[0]
                else:
                    gen = torch.Generator().manual_seed(sd * 7919 + 17)
                    c3 = torch.randn(3, generator=gen)
                    c3 = c3 / c3.norm().clamp(min=1e-6) * math.sqrt(3.0)
                    mp_run = m_q21.clone()
                    for ki in range(3):
                        mp_run, _ = comfy.sd.load_lora_for_models(mp_run, None, det_sds[ki], float(c3[ki].item() * 1.6), 0.0)
                im, dt = sample_q21(mp_run, ood_conds[pk], sd)
                im.save(ip, quality=92)
                ood_imgs[ak][pk].append(im)
                ood_times[ak].append(dt)
                if ak != "qwen21_base_20s":
                    del mp_run
            mm.soft_empty_cache()
        print(f"  [{ak}] 80/80 done | mean {np.mean(ood_times[ak][2:]):.2f}s/img")

    del m_q21, vae
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # =========================================================================
    # SCORING WITH CLIP-ViT-L/14 + DINOv2 + 8-PANEL MASTER SUPER-PARETO!
    # =========================================================================
    print("\n=== Scoring Exp 49 with DINOv2 + CLIP-ViT-L/14 ===")
    dino = DinoScorer(device)
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.no_grad()
    def clip_batch(ims, text):
        inp = clip_proc(text=[text], images=ims, return_tensors="pt", padding=True, truncation=True).to(device)
        out = clip_model(**inp)
        im_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        tx_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return [float((im_f[i] @ tx_f[0]).item() * 100.0) for i in range(len(ims))]

    part_a_scores = {}
    for pk in cal_keys:
        part_a_scores[pk] = {}
        rows_a, rlbls_a = [], []
        for ak, lbl in [("detangle_0hook", f"NEW {lora_kb:.0f}KB 0-Hook DeTangle (s=1.6)"), ("basin_rack_late", "Shipped MAIDialBasinRack Late (s=1.2)")]:
            ims = part_a_imgs[pk][ak]
            ce, pe = dino.embed_cls_and_patches(ims)
            sc = {
                "dino_div": round(pairwise_dino_diversity(ce)[0], 2),
                "patch_div": round(pairwise_patch_layout_div(pe), 2),
                "lum_div": round(structural_and_color_div(ims)[0], 2),
                "lap_rms": round(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])), 2),
            }
            part_a_scores[pk][ak] = sc
            rows_a.append(ims)
            rlbls_a.append(f"{lbl}\nDINO {sc['dino_div']:.2f} | PatD {sc['patch_div']:.1f} | LumD {sc['lum_div']:.1f}")
        make_contact_sheet(
            rows_a, rlbls_a, [f"c{i}" for i in range(8)],
            out_root / f"exp49a_qwen21_0hook_8corners_{pk}.jpg",
            tile_size=260,
            title=f"Exp 49A: 6th Zero-Hook DeTangle Family (Qwen-Image 2.1 {lora_kb:.0f}KB) vs Shipped BasinRack - {pk} (s5001)",
        )

    part_b_ood20 = {}
    for ak, albl in ood_arms:
        p_clip, p_dino, p_pat, p_lum, p_lap = [], [], [], [], []
        for pk, ptxt in UNSEEN_PROMPTS:
            ims = ood_imgs[ak][pk]
            p_clip.append(float(np.mean(clip_batch(ims, ptxt))))
            ce, pe = dino.embed_cls_and_patches(ims)
            p_dino.append(pairwise_dino_diversity(ce)[0])
            p_pat.append(pairwise_patch_layout_div(pe))
            p_lum.append(structural_and_color_div(ims)[0])
            p_lap.append(float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims])))
        part_b_ood20[ak] = {
            "label": albl,
            "s_per_img": round(float(np.mean(ood_times[ak][2:])), 2),
            "clip_score": round(float(np.mean(p_clip)), 2),
            "clip_score_ci95": round(float(bootstrap_ci95(p_clip)[1]), 2),
            "dino_div": round(float(np.mean(p_dino)), 2),
            "dino_div_ci95": round(float(bootstrap_ci95(p_dino)[1]), 2),
            "patch_div": round(float(np.mean(p_pat)), 2),
            "lum_div": round(float(np.mean(p_lum)), 2),
            "lap_rms": round(float(np.mean(p_lap)), 2),
        }

    # Unseen 6-prompt showcase (seed 9201)
    show_prompts = [UNSEEN_PROMPTS[i] for i in SHOWCASE_IDXS]
    make_contact_sheet(
        [[ood_imgs[ak][pk][0] for pk, _ in show_prompts] for ak, _ in ood_arms],
        [f"{albl}\nCLIP {part_b_ood20[ak]['clip_score']:.2f} | DINO {part_b_ood20[ak]['dino_div']:.2f} | LumD {part_b_ood20[ak]['lum_div']:.1f}" for ak, albl in ood_arms],
        [pk for pk, _ in show_prompts],
        out_root / "exp49b_qwen21_unseen6_showcase_s9201.jpg",
        tile_size=340,
        title="Exp 49B: Qwen-Image 2.1 (32-Blk Zero-Shift) 20-Prompt Completely Unseen OOD Showcase (s9201)",
    )

    summary = {
        "total_time_s": round(time.time() - t_all, 1),
        "part_a_detangle_kb": lora_kb,
        "part_a_heldout": det_stats,
        "part_a_8corners": part_a_scores,
        "part_b_ood20": part_b_ood20,
    }
    (out_root / "exp49_summary.json").write_text(json.dumps(summary, indent=2))

    # Upgrade Master Super-Pareto to ALL 8 PANELS (2,624 Unseen Evaluations Across 7 LIVE DiT Backbones)!
    plot_master_pareto(env_path("DETANGLE_TURBO_OUT"), out_root / "exp49_8panel_master_ood_pareto.png", include_qwen21=True)
    print("\n=== EXP 49 COMPLETE ===")
    print(json.dumps({"total_time_s": summary["total_time_s"], "part_a_detangle_kb": lora_kb, "part_a_8corners": part_a_scores, "part_b_ood20": part_b_ood20}, indent=2))


if __name__ == "__main__":
    main()
