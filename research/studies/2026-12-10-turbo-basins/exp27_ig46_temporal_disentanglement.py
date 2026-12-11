#!/usr/bin/env python3
"""Exp 27 (Q26): Temporal Disentanglement (Step 1 = Pure Turbo R4 ONLY -> Steps 2-5 = Pure Style Adapter ONLY)
Across TWO Independent Style Adapters on 9.3B Ideogram 4.6!

Directly tests the creator-craft breakthrough predicted by Exp 24A's Spectral Inversion:
  - Step 1: Run ONLY the 26.5 MB Rank-4 Turbo LoRA (Style adapter OFF!) -> clean velocity/layout jump,
            ZERO Step-1 Turbo-vs-Style collision (fixing Exp 24B's beach s5002 twin split!).
  - Steps 2-5: Drop Turbo to 0.0 and turn the high-rank Style adapter FULL ON -> 100% uncontested
            late-block aesthetic/micro-texture refinement!

Part A — `ID_Vintage_Beauties_v1.safetensors` (Rank-32 Standard LoRA @ 0.85, bold vintage Kodak film look):
  Runs inside ONE SINGLE shipped `MAIDialTurboUnclamp` node (`lora_name=R4, graft_lora_name=ID_Vintage_Beauties_v1,
  graft_start_step=2, graft_max_rank=0, graft_strength=0.85`) — ZERO new node code!
  Compares 4 arms x 3 prompts x 4 seeds (48 renders):
    1. `vb_12s_no_style`        : Native IG 4.6 (12s, No Style)
    2. `vb_12s_oracle`          : Native IG 4.6 + ID_Vintage_Beauties_v1 (12s Style Oracle)
    3. `vb_full_4s_collide`     : 847 MB Full Turbo (all 4s) + Vintage LoRA (all 4s — collides every step)
    4. `vb_graft_5s_disentangle`: Shipped MAIDialTurboUnclamp (Turbo R4 S1 -> Full Rank-32 Vintage S2-5!)

Part B — `Realism_Engine_Ideogram_V5.safetensors` (LoKr @ 0.85, SplitSigmas Temporal Disentanglement):
  Directly tests whether keeping Realism V5 OFF on Step 1 and ON for Steps 2-5 eliminates Exp 24B's
  `beach s5002` twin-woman collision while matching/beating Exp 24B's -28% Style Oracle fidelity!
  Compares 4 arms x 3 prompts x 4 seeds (48 renders):
    1. `re_12s_oracle`          : Native IG 4.6 + Realism V5 (12s Style Oracle)
    2. `re_full_4s_collide`     : 847 MB Full Turbo (all 4s) + Realism V5 (all 4s)
    3. `re_graft_5s_all_steps`  : Exp 24B (Turbo R4 S1 -> Native S2-5, Realism V5 ON all 5 steps)
    4. `re_graft_5s_disentangle`: Temporal Disentanglement (Step 1 = Turbo R4 ONLY -> Steps 2-5 = Native + Realism V5!)

Saves contact sheets, individual 512px tiles, and `exp27_metrics.json` under `$DETANGLE_TURBO_OUT/exp27_ig46_temporal_disentangle/`.
"""
from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from aiohttp import web
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from metrics import (
    DinoScorer,
    make_contact_sheet,
    pairwise_dino_diversity,
    pairwise_patch_layout_div,
    sharpness_metrics,
    structural_and_color_div,
)
from moss_turbo_pipe import env_path


PROMPTS_VB = [
    ("beach", "ID_VB1, a candid 35mm vintage film photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic sea stacks glow amber in the low sun, seabirds wheel above frothy tide lines, natural film grain, shallow depth of field."),
    ("clockmaker", "ID_VB1, an elderly female clockmaker with silver hair and wire-rimmed spectacles sitting at a cluttered wooden workbench littered with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow depth of field, vintage 35mm film photograph."),
    ("cafe_portrait", "ID_VB1, close-up editorial portrait of a weathered Italian espresso barista in a dark denim apron pulling a golden shot on a gleaming chrome vintage espresso machine inside a sunlit Milanese coffee bar, steam curling in warm morning shafts of light, chalk menu reading 'ESPRESSO €1.50' on the tiled wall behind him, 50mm lens, natural film grain."),
]

PROMPTS_RE = [
    ("beach", "A candid 35mm photograph of a pretty young woman in her mid-twenties with windswept chestnut hair, wearing a lightweight cream linen sundress, walking barefoot along the wet shoreline of a wide Pacific beach at golden sunset. Behind her, a weathered wooden fishing pier stretches into rolling turquoise surf, dramatic sea stacks glow amber in the low sun, seabirds wheel above frothy tide lines strewn with kelp and driftwood, a small white lighthouse sits on the far headland, natural film grain, shallow depth of field."),
    ("clockmaker", "An elderly female clockmaker with silver hair and wire-rimmed spectacles sitting at a cluttered wooden workbench littered with tiny gold gears, tweezers, a warm brass banker's lamp on the left, hanging antique cuckoo clocks along the shadowed wall behind her, and a sleeping tabby cat curled beside a ceramic teacup on the right, shallow depth of field, 35mm film photograph."),
    ("cafe_portrait", "Close-up editorial portrait of a weathered Italian espresso barista in a dark denim apron pulling a golden shot on a gleaming chrome vintage espresso machine inside a sunlit Milanese coffee bar, steam curling in warm morning shafts of light, chalk menu reading 'ESPRESSO €1.50' on the tiled wall behind him, 50mm lens, natural film grain."),
]

SEEDS = [5001, 5002, 5003, 5004]
STYLE_STRENGTH = 0.85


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
    out_root = env_path("DETANGLE_TURBO_OUT") / "exp27_ig46_temporal_disentangle"
    out_root.mkdir(parents=True, exist_ok=True)
    tiles_dir = out_root / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))

    from comfy.cli_args import args
    args.use_pytorch_cross_attention = True

    import comfy.hooks
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_ideogram4 as n_ig4
    import folder_paths

    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(sub, str(models_root / sub))
    nodes = load_mainodes_dials(comfy_root)

    # 1. Encode prompts with Qwen3-VL-8B and unload
    clip = comfy.sd.load_clip(
        ckpt_paths=[str(models_root / "text_encoders" / "ig4" / "qwen3vl_8b_bf16.safetensors")],
        embedding_directory=None,
        clip_type=comfy.sd.CLIPType.IDEOGRAM4,
    )
    conds_vb = {p: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for p, t in PROMPTS_VB}
    conds_re = {p: clip.encode_from_tokens_scheduled(clip.tokenize(t)) for p, t in PROMPTS_RE}
    neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    base_mp = comfy.sd.load_diffusion_model(str(models_root / "diffusion_models" / "ig4" / "ideogram_4.6_bf16.safetensors"))
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(models_root / "vae" / "flux2-vae.safetensors")))

    sig_12 = n_ig4.Ideogram4Scheduler.execute(steps=12, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_4 = n_ig4.Ideogram4Scheduler.execute(steps=4, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sig_5 = n_ig4.Ideogram4Scheduler.execute(steps=5, width=1024, height=1024, mu=1.25, std=2.25, alpha=0.25).result[0]
    sampler = comfy.samplers.sampler_object("euler")

    full_v1_rel = "ig4/ideogram_4_turbotime_v1.safetensors"
    r4_v1_rel = "ig4/minimal_r1/ideogram_4_turbotime_r4_all_bf16.safetensors"
    vb_rel = "ig4/ID_Vintage_Beauties_v1.safetensors"

    @torch.inference_mode()
    def sample_single(mp, cond, seed: int, sigs: torch.Tensor):
        lat = torch.zeros((1, 128, 64, 64), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(lat, seed, None)
        torch.cuda.synchronize()
        t0 = time.time()
        out_lat = comfy.sample.sample_custom(mp, noise, 1.0, sampler, sigs, cond, neg_cond, lat, disable_pbar=True, seed=seed)
        torch.cuda.synchronize()
        dt = time.time() - t0
        dec = vae.decode(out_lat)[0].detach().float().cpu().numpy()
        return Image.fromarray((dec * 255.0).round().clip(0, 255).astype(np.uint8)), dt

    # =========================================================================
    # PART A: `ID_Vintage_Beauties_v1` (Rank-32 LoRA) via Single Shipped MAIDialTurboUnclamp Node!
    # =========================================================================
    print("\n================ PART A: ID_VINTAGE_BEAUTIES_V1 (SINGLE SHIPPED NODE!) ================")
    vb_sd = comfy.utils.load_torch_file(str(models_root / "loras" / vb_rel), safe_load=True)
    mp_vb_oracle, _ = comfy.sd.load_lora_for_models(base_mp, None, vb_sd, STYLE_STRENGTH, 0.0)
    del vb_sd

    mp_vb_full4 = nodes.TurboUnclamp.execute(
        model=mp_vb_oracle, lora_name=full_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=0, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="none", graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=0,
    ).result[0]
    mp_vb_graft_all5 = nodes.TurboUnclamp.execute(
        model=mp_vb_oracle, lora_name=r4_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="(native_base)", graft_strength=1.0, graft_start_step=2, graft_max_rank=4, graft_min_block=0,
    ).result[0]
    # ★ SINGLE SHIPPED NODE TEMPORAL DISENTANGLEMENT: Turbo R4 on Step 1 ONLY -> Full Rank-32 Vintage LoRA on Steps 2-5 ONLY!
    mp_vb_disentangled = nodes.TurboUnclamp.execute(
        model=base_mp, lora_name=r4_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name=vb_rel, graft_strength=STYLE_STRENGTH,
        graft_start_step=2, graft_max_rank=0, graft_min_block=0,
    ).result[0]

    vb_arms = [
        ("vb_12s_no_style", "Native IG 4.6 (12s, No Style)", mp_base_fn := (lambda c, s: sample_single(base_mp, c, s, sig_12))),
        ("vb_12s_oracle", "Native IG 4.6 + Vintage Beauties R32 (12s Oracle)", lambda c, s: sample_single(mp_vb_oracle, c, s, sig_12)),
        ("vb_full_4s_collide", "847 MB Full 4s + Vintage (All 4s Collide)", lambda c, s: sample_single(mp_vb_full4, c, s, sig_4)),
        ("vb_graft_5s_all5", "5s Graft (Turbo S1 -> Base, Vintage All 5s)", lambda c, s: sample_single(mp_vb_graft_all5, c, s, sig_5)),
        ("vb_graft_5s_disentangle", "5s Disentangled (1 Node: Turbo S1 -> Vintage S2-5!)", lambda c, s: sample_single(mp_vb_disentangled, c, s, sig_5)),
    ]

    vb_ims = {a[0]: {} for a in vb_arms}
    vb_dts = {a[0]: [] for a in vb_arms}
    for aid, albl, fn in vb_arms:
        for pname, _ in PROMPTS_VB:
            plist = []
            for sd in SEEDS:
                im, dt = fn(conds_vb[pname], sd)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"{aid}__{pname}__s{sd}.jpg", quality=92)
                plist.append(im); vb_dts[aid].append(dt)
            vb_ims[aid][pname] = plist
        print(f"  [Part A Vintage {aid:24s}] 12 imgs | {np.mean(vb_dts[aid]):.2f} s/img")

    for pname, _ in PROMPTS_VB:
        make_contact_sheet(
            [vb_ims[a[0]][pname] for a in vb_arms],
            [a[1] for a in vb_arms],
            [f"s{sd}" for sd in SEEDS],
            out_root / f"exp27a_vintage_disentangle_{pname}.jpg",
            tile_size=300,
            title=f"Exp 27A Single-Node Temporal Disentanglement: Turbo R4 S1 -> Vintage Beauties R32 S2-5 ({pname})",
        )

    del mp_vb_oracle, mp_vb_full4, mp_vb_graft_all5, mp_vb_disentangled
    mm.soft_empty_cache()

    # =========================================================================
    # PART B: `Realism_Engine_Ideogram_V5` (LoKr @ 0.85) — Native HookKeyframe Temporal Disentanglement!
    # =========================================================================
    print("\n================ PART B: REALISM_ENGINE_V5 (LoKr) HOOKKEYFRAME STEP-1 SPLIT ================")
    re_sd = comfy.utils.load_torch_file(str(models_root / "loras" / "ig4" / "Realism_Engine_Ideogram_V5.safetensors"), safe_load=True)
    mp_re_oracle, _ = comfy.sd.load_lora_for_models(base_mp, None, re_sd, STYLE_STRENGTH, 0.0)

    # Native ComfyUI HookKeyframe: Realism_V5 LoKr = 0.0 on Step 1 (guarantee_steps=1), 1.0 on Steps 2-5!
    hook_re_s25 = comfy.hooks.create_hook_lora(lora=re_sd, strength_model=STYLE_STRENGTH, strength_clip=0.0)
    kf_s25 = comfy.hooks.HookKeyframeGroup()
    kf_s25.add(comfy.hooks.HookKeyframe(strength=0.0, start_percent=0.0, guarantee_steps=1))
    kf_s25.add(comfy.hooks.HookKeyframe(strength=1.0, start_percent=0.01, guarantee_steps=1))
    hook_re_s25.set_keyframes_on_hooks(kf_s25)
    conds_re_s25 = {}
    for p, c in conds_re.items():
        (c_hk,) = comfy.hooks.set_conds_props(conds=[c], strength=1.0, set_cond_area="default", hooks=hook_re_s25)
        conds_re_s25[p] = c_hk
    del re_sd

    mp_base_graft5 = nodes.TurboUnclamp.execute(
        model=base_mp, lora_name=r4_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="(native_base)", graft_strength=1.0, graft_start_step=2, graft_max_rank=4, graft_min_block=0,
    ).result[0]
    mp_re_full4 = nodes.TurboUnclamp.execute(
        model=mp_re_oracle, lora_name=full_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=0, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="none", graft_strength=1.0, graft_start_step=3, graft_max_rank=4, graft_min_block=0,
    ).result[0]
    mp_re_graft_all5 = nodes.TurboUnclamp.execute(
        model=mp_re_oracle, lora_name=r4_v1_rel, strength=1.0, mean_clamp=1.0, max_rank=4, min_block=0, max_block=-1,
        proj_mode="all", clamp_mode="adaln_projs", step1_scale=1.0, gate_steps=1,
        s_shift=1.0, s_dev=1.0, s_other=1.0, graft_lora_name="(native_base)", graft_strength=1.0, graft_start_step=2, graft_max_rank=4, graft_min_block=0,
    ).result[0]

    re_arms = [
        ("re_12s_no_style", "Native IG 4.6 (12s, No Style)", lambda p, s: sample_single(base_mp, conds_re[p], s, sig_12)),
        ("re_12s_oracle", "Native IG 4.6 + Realism V5 LoKr (12s Oracle)", lambda p, s: sample_single(mp_re_oracle, conds_re[p], s, sig_12)),
        ("re_full_4s_collide", "847 MB Full 4s + Realism V5 (All 4s Collide)", lambda p, s: sample_single(mp_re_full4, conds_re[p], s, sig_4)),
        ("re_graft_5s_all5", "5s Graft (Turbo S1 -> Base, Realism All 5s)", lambda p, s: sample_single(mp_re_graft_all5, conds_re[p], s, sig_5)),
        ("re_graft_5s_disentangle", "5s Disentangled (HookKeyframe: Turbo S1 -> Realism S2-5!)", lambda p, s: sample_single(mp_base_graft5, conds_re_s25[p], s, sig_5)),
    ]

    re_ims = {a[0]: {} for a in re_arms}
    re_dts = {a[0]: [] for a in re_arms}
    for aid, albl, fn in re_arms:
        for pname, _ in PROMPTS_RE:
            plist = []
            for sd in SEEDS:
                im, dt = fn(pname, sd)
                im.resize((512, 512), Image.LANCZOS).save(tiles_dir / f"{aid}__{pname}__s{sd}.jpg", quality=92)
                plist.append(im); re_dts[aid].append(dt)
            re_ims[aid][pname] = plist
        print(f"  [Part B Realism {aid:24s}] 12 imgs | {np.mean(re_dts[aid]):.2f} s/img")

    for pname, _ in PROMPTS_RE:
        make_contact_sheet(
            [re_ims[a[0]][pname] for a in re_arms],
            [a[1] for a in re_arms],
            [f"s{sd}" for sd in SEEDS],
            out_root / f"exp27b_realism_disentangle_{pname}.jpg",
            tile_size=300,
            title=f"Exp 27B HookKeyframe Temporal Disentanglement: Turbo R4 S1 -> Realism V5 LoKr S2-5 ({pname})",
        )

    del base_mp, vae, mp_re_oracle, mp_base_graft5, mp_re_full4, mp_re_graft_all5
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()

    # Score both parts with CLIP-ViT-L/14 + DINOv2 (vsStyleOracle & vsNoStyle & StyleMargin!)
    scorer = DinoScorer(device="cuda:0")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to("cuda:0").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    @torch.inference_mode()
    def clip_mean(ims, txt):
        inp = clip_proc(text=[txt], images=ims, return_tensors="pt", padding=True, truncation=True).to("cuda:0")
        out = clip_model(**inp)
        im_f = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        tx_f = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((im_f @ tx_f[0]).mean().item() * 100.0)

    def score_suite(ims_map, dts_map, prompts_list, no_style_key, oracle_key, tag):
        ref_ns, ref_or = {}, {}
        for p, _ in prompts_list:
            ref_ns[p], _ = scorer.embed_cls_and_patches(ims_map[no_style_key][p])
            ref_or[p], _ = scorer.embed_cls_and_patches(ims_map[oracle_key][p])
        res = {}
        for aid in ims_map:
            per_p = {}
            for p, ptxt in prompts_list:
                ims = ims_map[aid][p]
                emb, patches = scorer.embed_cls_and_patches(ims)
                lum, _ = structural_and_color_div(ims)
                lap = float(np.mean([sharpness_metrics(im)["lap_rms"] for im in ims]))
                vs_or = (1.0 - float((emb @ ref_or[p].T).diag().mean().item())) * 100.0
                vs_ns = (1.0 - float((emb @ ref_ns[p].T).diag().mean().item())) * 100.0
                per_p[p] = {
                    "clip": round(clip_mean(ims, ptxt), 2),
                    "dino_div": round(pairwise_dino_diversity(emb)[0], 2),
                    "patch_div": round(pairwise_patch_layout_div(patches), 2),
                    "lum_div": round(lum, 2),
                    "lap_rms": round(lap, 2),
                    "vs_style_oracle": round(vs_or, 2),
                    "vs_no_style": round(vs_ns, 2),
                    "style_margin": round(vs_ns - vs_or, 2),
                }
            res[aid] = {
                "s_per_img": round(float(np.mean(dts_map[aid])), 2),
                "clip": round(float(np.mean([per_p[p]["clip"] for p, _ in prompts_list])), 2),
                "dino_div": round(float(np.mean([per_p[p]["dino_div"] for p, _ in prompts_list])), 2),
                "patch_div": round(float(np.mean([per_p[p]["patch_div"] for p, _ in prompts_list])), 2),
                "lap_rms": round(float(np.mean([per_p[p]["lap_rms"] for p, _ in prompts_list])), 2),
                "vs_style_oracle": round(float(np.mean([per_p[p]["vs_style_oracle"] for p, _ in prompts_list])), 2),
                "vs_no_style": round(float(np.mean([per_p[p]["vs_no_style"] for p, _ in prompts_list])), 2),
                "style_margin": round(float(np.mean([per_p[p]["style_margin"] for p, _ in prompts_list])), 2),
                "per_prompt": per_p,
            }
            m = res[aid]
            print(
                f"  [{tag} {aid:24s}] {m['s_per_img']:4.2f}s | CLIP={m['clip']:5.2f} | DINO={m['dino_div']:5.2f} | "
                f"vsOracle={m['vs_style_oracle']:5.2f} | vsNoStyle={m['vs_no_style']:5.2f} | StyleMargin={m['style_margin']:+5.2f}"
            )
        return res

    sc_vb = score_suite(vb_ims, vb_dts, PROMPTS_VB, "vb_12s_no_style", "vb_12s_oracle", "Vintage")
    sc_re = score_suite(re_ims, re_dts, PROMPTS_RE, "re_12s_no_style", "re_12s_oracle", "Realism")

    (out_root / "exp27_metrics.json").write_text(json.dumps({"part_a_vintage": sc_vb, "part_b_realism": sc_re}, indent=2))
    print(f"\nSaved {out_root / 'exp27_metrics.json'}")


if __name__ == "__main__":
    main()
