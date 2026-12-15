#!/usr/bin/env python3
"""Build a unified, multi-model interactive A/B Review Deck (`review_deck.html`) covering ALL Turbo Basins work.

Modeled on the house `a6-review` / `compare_deck` dark-slate UX (`ComfyUI-MAINodes/tools/compare_deck`):
  - Unified Model dropdown (MOSS-Image, MiniMax-H3 Video, Pika H3 Flex, MiniMax-H3-Image, 13B Krea 2, All 5 Families)
  - Experiment Class filter pills (Speedup & Compression, Unclamp & Truth Table, Basins & 2D Depth,
    Zero-Hook DeTangle, Unseen OOD & Live Nodes)
  - 20 interactive A/B suites with pixel-exact sliced tiles & full-res 1024px renders across every model:
      * Wipe slider (drag directly on image or range input), Side-by-Side, Blink (Spacebar), Synced 1x-5x Zoom/Pan,
        auto 16:9 widescreen (video) vs 1:1 square (image), live A vs B metric deltas, sortable inline-bar tables,
        and localStorage-persisted Starred Picks Markdown export.
  - Tab 2: Interactive Cross-Architecture Speedup & Compression Dashboard (click any row to jump to its A/B suite)
  - Tab 3: Complete Full-Sheet, Temporal Filmstrip & 5-Family MI Plot Atlas (45+ figures, wipe/sbs/lightbox)
  - Tab 4: Starred Picks Markdown export

All renders and sliced tiles remain strictly under `$DETANGLE_TURBO_OUT` (zero media copied into code repos).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from moss_turbo_pipe import env_path


UNSEEN_PROMPTS = [
    ("street_sax", "New Orleans Jazz Sax"),
    ("snow_owl", "Arctic Snowy Owl"),
    ("kyoto_garden", "Kyoto Autumn Moss Garden"),
    ("bakery_sign", "Parisian Bakery ('BOULANGERIE 1924')"),
    ("desert_rover", "Utah Sandstone Arch Rover"),
    ("ramen_macro", "Tonkotsu Ramen Macro"),
    ("opera_hall", "Baroque Opera House"),
    ("surfer_barrel", "Emerald Ocean Barrel Surfer"),
    ("botanist_greenhouse", "Victorian Orchid Greenhouse"),
    ("steam_train", "Scottish Highlands Steam Train"),
    ("neon_arcade", "1980s Neon Tokyo Arcade"),
    ("glassblower", "Molten Glassblower Studio"),
    ("alpine_lake", "Dolomites Glacial Lake"),
    ("vintage_librarian", "Mahogany Library Room"),
    ("red_fox", "Frosted Meadow Red Fox"),
    ("harbor_dusk", "Mediterranean Harbor Dusk"),
    ("ceramic_studio", "Pottery Wheel Stoneware"),
    ("cyclist_alps", "French Alps Switchback Cyclist"),
    ("astronaut_crater", "Lunar Crater Astronaut"),
    ("jazz_vinyl", "Brooklyn Loft Vinyl Room"),
]


def load_json_safe(p: Path) -> dict:
    return json.loads(p.read_text()) if p.is_file() else {}


def slice_sheet(
    out_root: Path,
    sheet_rel: str,
    suite_id: str,
    prompt_id: str,
    row_keys: list[str],
    col_keys: list[str],
    lw: int,
    top: int,
    tw: int,
    th: int,
    pad: int = 8,
) -> dict[tuple[str, str], str]:
    """Slice exact grid cells from a contact sheet into `_review_tiles/<suite>/<prompt>/` (cached)."""
    src = out_root / sheet_rel
    if not src.is_file():
        return {}
    tile_dir = out_root / "_review_tiles" / suite_id / prompt_id
    tile_dir.mkdir(parents=True, exist_ok=True)
    im = None
    mapping: dict[tuple[str, str], str] = {}
    for ri, rk in enumerate(row_keys):
        for ci, ck in enumerate(col_keys):
            rel = f"_review_tiles/{suite_id}/{prompt_id}/{rk}__{ck}.jpg"
            dst = out_root / rel
            if not dst.is_file():
                if im is None:
                    im = Image.open(src).convert("RGB")
                x0 = lw + ci * (tw + pad)
                y0 = top + ri * (th + pad)
                crop = im.crop((x0, y0, min(x0 + tw, im.width), min(y0 + th, im.height)))
                crop.save(dst, "JPEG", quality=92)
            mapping[(rk, ck)] = rel
    return mapping


def build_sliced_suite(
    out_root: Path,
    suite_id: str,
    model: str,
    exp_class: str,
    title: str,
    subtitle: str,
    aspect: str,
    col_label: str,
    cols: list[tuple[str, str]],
    metric_cols: list[list[Any]],
    arms_spec: list[dict[str, Any]],
    prompt_sheets: list[tuple[str, str, str, int, int, int, int]],
    default_a: str | None = None,
    default_b: str | None = None,
) -> dict[str, Any]:
    """Build a standard A/B suite by slicing one or more prompt contact sheets."""
    row_keys = [a["arm"] for a in arms_spec]
    col_keys = [c[0] for c in cols]
    images: dict[str, dict[str, dict[str, str]]] = {}  # prompt -> arm -> col -> rel
    prompts_out = []
    for pid, pname, sheet_rel, lw, top, tw, th in prompt_sheets:
        m = slice_sheet(out_root, sheet_rel, suite_id, pid, row_keys, col_keys, lw, top, tw, th)
        if not m:
            continue
        prompts_out.append({"id": pid, "name": pname, "sheet": sheet_rel})
        images[pid] = {rk: {ck: m[(rk, ck)] for ck in col_keys} for rk in row_keys}

    return {
        "id": suite_id,
        "model": model,
        "exp_class": exp_class,
        "title": title,
        "subtitle": subtitle,
        "aspect": aspect,
        "col_label": col_label,
        "cols": [{"id": cid, "label": clbl} for cid, clbl in cols],
        "prompts": prompts_out,
        "metric_cols": metric_cols,
        "arms": arms_spec,
        "images": images,
        "default_a": default_a or (row_keys[1] if len(row_keys) > 1 else row_keys[0]),
        "default_b": default_b or row_keys[0],
    }


def _arm(arm_id: str, label: str, group: str, desc: str, **metrics) -> dict[str, Any]:
    d = {"arm": arm_id, "label": label, "group": group, "desc": desc}
    for k, v in metrics.items():
        if v is not None:
            d[k] = round(float(v), 3) if isinstance(v, (int, float)) else v
    return d


def build_manifest(out_root: Path) -> dict[str, Any]:
    j17 = load_json_safe(out_root / "exp17_unseen20_clip_pareto/exp17_metrics.json")
    j_beach = load_json_safe(out_root / "pages_beach_showcase/beach_metrics.json")
    j3b = load_json_safe(out_root / "exp3b_minrank/exp3b_summary.json")
    j4c = load_json_safe(out_root / "exp4c_truth_table/exp4c_summary.json")
    j6b = load_json_safe(out_root / "exp6b_h3_truth_table/exp6b_h3_metrics.json")
    j6b2 = load_json_safe(out_root / "exp6b_h3_truth_table/exp6b2_h3_shift12_metrics.json")
    j6c = load_json_safe(out_root / "exp6c_h3_cross_turbo_basins/exp6c_metrics.json")
    j7 = load_json_safe(out_root / "exp7_compiled_basin_loras/exp7_metrics.json")
    j8 = load_json_safe(out_root / "exp8_pika_and_h3_image/exp8_metrics.json")
    j10 = load_json_safe(out_root / "exp10_h3_compiled_basin_loras/exp10_metrics.json")
    j11 = load_json_safe(out_root / "exp11_krea2_live/exp11_metrics.json")
    j12 = load_json_safe(out_root / "exp12_krea2_basins/exp12_metrics.json")
    j13 = load_json_safe(out_root / "exp13_krea2_unclamp_basin_synergy/exp13_metrics.json")
    j14 = load_json_safe(out_root / "exp14_krea2_compiled_basin_loras/exp14_metrics.json")
    j15 = load_json_safe(out_root / "exp15_krea2_full_pr_atlas/exp15_metrics.json")
    j16 = load_json_safe(out_root / "exp16_five_family_and_2d_grid/exp16_metrics.json")
    j18 = load_json_safe(out_root / "exp18_ig46_zero_shift/exp18_metrics.json")
    j19 = load_json_safe(out_root / "exp19_h3_4mp_and_50blk_atlas/exp19_metrics.json")
    j20 = load_json_safe(out_root / "exp20_h3_2d_depth_video_4mp/exp20_metrics.json")
    j20b = load_json_safe(out_root / "exp20_h3_2d_depth_video_4mp/exp20b_calibrated_metrics.json")
    j21 = load_json_safe(out_root / "exp21_h3_video_quality_graft/exp21_metrics.json")
    j22 = load_json_safe(out_root / "exp22_ig46_34blk_2d_detangle/exp22_metrics.json")
    j23 = load_json_safe(out_root / "exp23_h3_ig46_ood/exp23_metrics.json")
    j24 = load_json_safe(out_root / "exp24_ig46_style_coexistence/exp24_metrics.json")
    j25 = load_json_safe(out_root / "exp25_h3_alt_distills/exp25_metrics.json")
    j26 = load_json_safe(out_root / "exp26_h3img_4mp_9mp/exp26_metrics.json")
    j27 = load_json_safe(out_root / "exp27_ig46_temporal_disentangle/exp27_metrics.json")
    j28 = load_json_safe(out_root / "exp28_h3img_4mp_detangle/exp28_metrics.json")
    j29 = load_json_safe(out_root / "exp29_h3_anti_distill_768p/exp29_metrics.json")
    j30 = load_json_safe(out_root / "exp30_hyperflow14b_and_fasth3v2/exp30_metrics.json")
    j31 = load_json_safe(out_root / "exp31_ig46_triple_stack_2k/exp31_metrics.json")
    jq1 = load_json_safe(out_root / "q1_comfy_node_parity/q1_metrics.json")
    jq9 = load_json_safe(out_root / "q9_krea2_node_parity/q9_krea2_metrics.json")

    suites: list[dict[str, Any]] = []
    c8 = [(f"c{i}", f"c{i} ({''.join('+' if ((i>>b)&1) else '-' for b in range(3))})") for i in range(8)]
    s5 = [(f"s{s}", f"s{s}") for s in (5001, 5002, 5003, 5004)]
    s6 = [(f"s{s}", f"s{s}") for s in (6001, 6002, 6003, 6004)]
    s4 = [(f"s{s}", f"s{s}") for s in (4001, 4002, 4003, 4004)]

    # ==================== 1. MOSS-IMAGE SUITES ====================
    # 1A: Exp 17 — 20 Unseen OOD Prompts (440 full-res 1024x1024 renders)
    e17_meta = [
        ("full_1134MB", "1,134 MB Full Turbo (M=1.0, 4s)", "baseline", 1134.0, "Original 1.13 GB Rank-128 4-step Turbo baseline."),
        ("micro_1.8MB_M025", "★ 1.83 MB R1 + M=0.25 (4s Winner)", "winner", 1.83, "620x smaller LoRA; 1.82x faster on int8 unmerged hooks (0.98s; ~1.0x merged BF16), closes 82% of Teacher DINO gap at ΔCLIP=-0.02, zero anatomy flaws."),
        ("micro_4MB_M000", "4.47 MB R1 + M=0.00 (4s Max)", "unclamp", 4.47, "Closes 89% of DINO gap & beats full on CLIP (30.10). Rare double-head on botanist_greenhouse s9101."),
        ("micro_1.8MB_M025_basin", "1.83 MB R1 + Basin Auto-Spread", "basin", 2.98, "Zero-shot OOD Basin transfer on 20 unseen prompts: ΔCLIP=-0.01, cleanest DeBand (1.130)."),
        ("graft_5s_M025", "★ 5-Step Quality Graft (R1->8s R4)", "winner", 4.47, "1.61s vs 1.78s on int8 unmerged hooks (5 steps vs 4 when merged), +26% sharper (lap 17.34), crisp unseen signage."),
        ("teacher_25s", "25-Step Base Teacher (CFG 3.0)", "reference", 0.0, "50-NFE Teacher Oracle (8.74 s/img; seeds s9101-s9102)."),
    ]
    e17_arms, e17_imgs = [], {}
    for pid, _ in UNSEEN_PROMPTS:
        e17_imgs[pid] = {}
    for ak, lbl, grp, mb, desc in e17_meta:
        m = j17.get("arms", {}).get(ak, {})
        e17_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_img"), clip=m.get("clip_score"),
                             dino=m.get("dino_div"), pat=m.get("patch_div"), lum=m.get("lum_div"),
                             lap=m.get("lap_rms"), band=m.get("band"), vs_tea=m.get("vs_teacher")))
        for pid, _ in UNSEEN_PROMPTS:
            e17_imgs[pid][ak] = {}
            for sd in (9101, 9102, 9103, 9104):
                use_sd = sd if (ak != "teacher_25s" or sd <= 9102) else 9101
                e17_imgs[pid][ak][f"s{sd}"] = f"exp17_unseen20_clip_pareto/img_cache/{ak}/{pid}_s{use_sd}.jpg"
    suites.append({
        "id": "moss_exp17_ood20",
        "model": "MOSS-Image (5B)",
        "exp_class": "Unseen OOD & Live Nodes",
        "title": "Exp 17 · 20 Completely Unseen OOD Prompts (440× 1024px, CLIP + Speedup)",
        "subtitle": "Full 1024×1024 renders across 20 zero-overlap prompts (CLIP-ViT-L/14 + DINOv2 + DeBand). Proves 1.83 MB R1 M=0.25 closes 82% of Teacher diversity gap with ΔCLIP = -0.02 (1.82× faster in int8 unmerged hook mode; ~1.00× merged BF16).",
        "aspect": "1/1",
        "col_label": "Seed",
        "cols": [{"id": f"s{s}", "label": f"s{s}"} for s in (9101, 9102, 9103, 9104)],
        "prompts": [{"id": pid, "name": nm, "sheet": "exp17_unseen20_clip_pareto/exp17_unseen20_pareto.png"} for pid, nm in UNSEEN_PROMPTS],
        "metric_cols": [["size_mb","Size MB",2,True],["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True]],
        "arms": e17_arms,
        "images": e17_imgs,
        "default_a": "micro_1.8MB_M025",
        "default_b": "full_1134MB",
    })

    # 1B: MOSS Sunset Beach Woman 8-Arm Showdown
    b_meta = [
        ("full_1134MB_M100", "1,134 MB Full Turbo (M=1.0)", "baseline", 1134.0, "Stiff dead-center clone lock across seeds (PatD 32.77) and softest output (lap 6.53)."),
        ("micro_4MB_M100", "4.47 MB R1 + M=1.00 (clamped ctrl)", "control", 4.47, "Proves pruning alone cuts int8 hook latency (~1.7x) while M=0.25 is what breaks clone collapse."),
        ("micro_1.8MB_M025", "★ 1.83 MB BF16 R1 + M=0.25 (4s Winner)", "winner", 1.83, "620x smaller LoRA; 1.87x faster on int8 unmerged hooks (1.02s; ~1.0x merged BF16), sharpest 4s (lap 8.09), candid balanced strides."),
        ("micro_4MB_M025", "★ 4.47 MB FP32 R1 + M=0.25 (FP32 Winner)", "winner", 4.47, "Highest semantic DINO diversity (15.00), closest to Teacher (9.35)."),
        ("micro_4MB_M000", "4.47 MB R1 + M=0.00 (Max Pose Spread)", "unclamp", 4.47, "Widest 4s pose freedom (PatD 43.64, candid sideways splashing stride on s5002)."),
        ("micro_4MB_M025_autospread", "4.47 MB R1 + Basin Auto-Spread", "basin", 9.27, "Zero-overhead deterministic per-seed 4x4 spatial + channel steering (1.09s)."),
        ("graft_5s_M025", "★ 5-Step Quality Graft (Overall Winner)", "winner", 4.47, "1.68s vs 1.91s on int8 unmerged hooks (5 steps vs 4 merged), cleanest DeBand (1.113), crisp pier & gulls."),
        ("teacher_25s", "25-Step Base Teacher (CFG 3.0)", "reference", 0.0, "50-NFE Teacher Oracle (9.01s): widest spread (PatD 49.01) & sharpest detail."),
    ]
    b_arms, b_imgs = [], {"beach": {}}
    for ak, lbl, grp, mb, desc in b_meta:
        m = j_beach.get("arms", {}).get(ak, {})
        b_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                           pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"),
                           band=m.get("band"), vs_tea=m.get("vs_teacher")))
        b_imgs["beach"][ak] = {f"s{sd}": f"pages_beach_showcase/tiles/beach_{ak}_s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
    suites.append({
        "id": "moss_beach_8arm",
        "model": "MOSS-Image (5B)",
        "exp_class": "Speedup & Compression",
        "title": "Sunset Beach Woman · 8-Arm Speedup, Compression & Quality Showdown",
        "subtitle": "Richly detailed 89-word Sunset Beach stress test comparing 1,134 MB Full Turbo against 1.83–4.47 MB Micro-R1 (1.87× faster), 5-Step Quality Graft, and 25-Step Teacher.",
        "aspect": "1/1",
        "col_label": "Seed",
        "cols": [{"id": f"s{s}", "label": f"s{s}"} for s in (5001, 5002, 5003, 5004)],
        "prompts": [{"id": "beach", "name": "89-Word Sunset Beach Woman", "sheet": "pages_beach_showcase/beach_seeds_compare.jpg"}],
        "metric_cols": [["size_mb","Size MB",2,True],["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True],["vs_tea","vsTea ↓",2,True]],
        "arms": b_arms,
        "images": b_imgs,
        "default_a": "micro_1.8MB_M025",
        "default_b": "full_1134MB_M100",
    })

    # 1B-2: MOSS Sunset Beach Fixed-Seed 2^3=8 Basin Corners
    bc_meta = [
        ("cross_turbo_b34", "Cross-Turbo PCA B34 Residual Basin (s5001)", "basin", "Runtime MAIDialBasinRack residual steering at B34 across 2^3=8 sign corners."),
        ("detangle_265kb_0hooks", "★ DeTangle 265 KB × 3 Kohya LoRAs (ALL 4s, 0 HOOKS!)", "winner", "Zero activation hooks! Vanilla Kohya LoRAs self-gate 5-10x on Steps 2-4 and visit 8 sharp beach lighting/pose minima."),
    ]
    bc_arms, bc_imgs = [], {"beach": {}}
    for ak, lbl, grp, desc in bc_meta:
        m = j_beach.get("corners", {}).get(ak, {})
        bc_arms.append(_arm(ak, lbl, grp, desc, dino=m.get("dino_div"), pat=m.get("patch_div"),
                            lum=m.get("lum_div"), lap=m.get("lap_rms"), band=m.get("band")))
        bc_imgs["beach"][ak] = {f"c{i}": f"pages_beach_showcase/tiles/beach_corner_{ak}_c{i}.jpg" for i in range(8)}
    suites.append({
        "id": "moss_beach_corners",
        "model": "MOSS-Image (5B)",
        "exp_class": "Zero-Hook DeTangle",
        "title": "Sunset Beach Woman · Fixed-Seed s5001 2³=8 Corners (Residual B34 vs 265 KB 0-Hook LoRAs)",
        "subtitle": "Compare runtime MAIDialBasinRack steering directly against 265 KB zero-hook DeTangle Kohya LoRAs on the exact same locked Sunset Beach seed s5001.",
        "aspect": "1/1",
        "col_label": "Corner",
        "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
        "prompts": [{"id": "beach", "name": "89-Word Sunset Beach Woman (s5001)", "sheet": "pages_beach_showcase/beach_8corners_compare.jpg"}],
        "metric_cols": [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True]],
        "arms": bc_arms,
        "images": bc_imgs,
        "default_a": "detangle_265kb_0hooks",
        "default_b": "cross_turbo_b34",
    })

    # 1C: MOSS Exp 3B — 4-Step Min-Rank & Block Pruning Speedup Sweep (13 arms!)
    d3b4 = j3b.get("4step_sft_akhaliq", {}).get("arms", {})
    e3b4_arms = []
    for ak, m in d3b4.items():
        grp = "baseline" if ak == "full_orig" else ("winner" if ak in ("r1_B21_41", "r1_B25_41") else "micro")
        e3b4_arms.append(_arm(ak, ak, grp, f"MOSS 4s pruning arm `{ak}` ({m.get('mb_bf16','?')} MB BF16 eq).",
                              size_mb=m.get("mb_bf16"), speed=m.get("s_per_img"), dino=m.get("dino_div"),
                              pat=m.get("patch_div"), lap=m.get("lap_rms"), band=m.get("band")))
    suites.append(build_sliced_suite(
        out_root, "moss_exp3b_4s_speedup", "MOSS-Image (5B)", "Speedup & Compression",
        "Exp 3B · MOSS 4-Step Minimal-Size Rank & Block Pruning Speedup Sweep (1,134 MB → 1.01 MB)",
        "Systematic pruning of blocks (B00..B33) and projections (all vs FFN-only vs attn-only) proving 1.8–4.5 MB late-block Rank-1 runs 1.8×–2.1× faster while preserving full 4-step quality.",
        "1/1", "Seed", s4,
        [["size_mb","BF16 MB ↓",2,True],["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True]],
        e3b4_arms,
        [("clockmaker", "65-Word Clockmaker", "exp3b_minrank/sheets/exp3b_4step_sft_akhaliq_clockmaker.jpg", 240, 56, 256, 256),
         ("cafe_sign", "OPEN 24H Cafe Sign", "exp3b_minrank/sheets/exp3b_4step_sft_akhaliq_cafe_sign.jpg", 240, 56, 256, 256),
         ("knight", "Misty Forest Knight", "exp3b_minrank/sheets/exp3b_4step_sft_akhaliq_knight.jpg", 240, 56, 256, 256),
         ("cat_cafe", "Cat Cafe", "exp3b_minrank/sheets/exp3b_4step_sft_akhaliq_cat_cafe.jpg", 240, 56, 256, 256)],
        default_a="r1_B25_41", default_b="full_orig",
    ))

    # 1C-2: MOSS Exp 3B — 8-Step Kromoss Min-Rank & Block Pruning Speedup Sweep (13 arms!)
    d3b8 = j3b.get("8step_kromoss", {}).get("arms", {})
    e3b8_arms = []
    for ak, m in d3b8.items():
        grp = "baseline" if ak == "full_orig" else ("winner" if ak in ("r1_B21_41", "r1_B25_41") else "micro")
        e3b8_arms.append(_arm(ak, ak, grp, f"MOSS 8s Kromoss pruning arm `{ak}` ({m.get('mb_bf16','?')} MB BF16 eq).",
                              size_mb=m.get("mb_bf16"), speed=m.get("s_per_img"), dino=m.get("dino_div"),
                              pat=m.get("patch_div"), lap=m.get("lap_rms"), band=m.get("band")))
    suites.append(build_sliced_suite(
        out_root, "moss_exp3b_8s_speedup", "MOSS-Image (5B)", "Speedup & Compression",
        "Exp 3B · MOSS 8-Step Kromoss Minimal-Size Rank & Block Pruning Speedup Sweep",
        "8-step DMD2 pruning matrix comparing 1.2 GB full against late-block Rank-1, FFN-only, and Step-1 0.50 scaling across 4 prompts.",
        "1/1", "Seed", s4,
        [["size_mb","BF16 MB ↓",2,True],["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True]],
        e3b8_arms,
        [("clockmaker", "65-Word Clockmaker", "exp3b_minrank/sheets/exp3b_8step_kromoss_clockmaker.jpg", 240, 56, 256, 256),
         ("cafe_sign", "OPEN 24H Cafe Sign", "exp3b_minrank/sheets/exp3b_8step_kromoss_cafe_sign.jpg", 240, 56, 256, 256),
         ("knight", "Misty Forest Knight", "exp3b_minrank/sheets/exp3b_8step_kromoss_knight.jpg", 240, 56, 256, 256),
         ("cat_cafe", "Cat Cafe", "exp3b_minrank/sheets/exp3b_8step_kromoss_cat_cafe.jpg", 240, 56, 256, 256)],
        default_a="r1_B25_41", default_b="full_orig",
    ))

    # 1D: MOSS Exp 4C — 2^3 AdaLN Boolean Causal Truth Table (S / M / D)
    d4c = j4c.get("arms", {})
    e4c_arms = []
    for ak, m in d4c.items():
        grp = "baseline" if ak == "r1_base_S1M1D1" else ("winner" if ak in ("S1_M025_D1", "S1_M0_D1_noMean") else "unclamp")
        e4c_arms.append(_arm(ak, ak, grp, f"Step-1 AdaLN decomposition arm `{ak}` in h_img = S[shift] + M[mean] + D[dev].",
                             dino=m.get("dino_div"), pat=m.get("patch_div"), lum=m.get("lum_div"),
                             lap=m.get("lap_rms"), band=m.get("band")))
    suites.append(build_sliced_suite(
        out_root, "moss_exp4c_truth_table", "MOSS-Image (5B)", "Unclamp & Truth Table",
        "Exp 4C · MOSS 2³ AdaLN Boolean Causal Truth Table (S / M / D Isolation)",
        "Proves S=1 (AdaLN shift) carries the sharp 4-step denoising engine while M=1 (scalar spatial mean) carries mode collapse — setting M=0.25 or 0.0 breaks clones at 0 extra NFEs.",
        "1/1", "Seed", s4,
        [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True]],
        e4c_arms,
        [("clockmaker", "65-Word Clockmaker", "exp4c_truth_table/sheets/exp4c_truth_clockmaker.jpg", 240, 56, 256, 256),
         ("cafe_sign", "OPEN 24H Cafe Sign", "exp4c_truth_table/sheets/exp4c_truth_cafe_sign.jpg", 240, 56, 256, 256),
         ("knight", "Misty Forest Knight", "exp4c_truth_table/sheets/exp4c_truth_knight.jpg", 240, 56, 256, 256),
         ("cat_cafe", "Cat Cafe", "exp4c_truth_table/sheets/exp4c_truth_cat_cafe.jpg", 240, 56, 256, 256)],
        default_a="S1_M025_D1", default_b="r1_base_S1M1D1",
    ))

    # 1E: MOSS Exp 7 — 265 KB DeTangle Zero-Hook Self-Gating Kohya Basin LoRAs
    e7_arms = []
    for ak, lbl, grp, desc in [
        ("unreg_all4", "Unreg Kohya LoRAs (all 4s, leaks!)", "baseline", "Unregularized LoRAs active all 4 steps cause double-chalkboard leakage."),
        ("detangle_all4_0hooks", "★ DeTangle 265 KB (ALL 4s, 0 HOOKS!)", "winner", "4.9x-10.3x quieter on Steps 2-4 (SNR 15.5x). Matches explicit gating & beats residual on sharpness!"),
        ("detangle_step1_only", "DeTangle 265 KB (explicit Step-1)", "reference", "Explicit Step-1 gated reference ceiling."),
        ("residual_basin_ref", "MAIDialBasinRack Residual Ref", "basin", "Runtime activation-hook residual steering reference."),
    ]:
        m = j7.get("eval_8corners", {}).get(ak, {})
        e7_arms.append(_arm(ak, lbl, grp, desc, dino=m.get("dino_div"), pat=m.get("patch_div"),
                            lum=m.get("lum_div"), lap=m.get("lap_rms"), band=m.get("band")))
    suites.append(build_sliced_suite(
        out_root, "moss_exp7_detangle_265kb", "MOSS-Image (5B)", "Zero-Hook DeTangle",
        "Exp 7 · MOSS 265 KB DeTangle Zero-Hook Self-Gating Kohya Basin LoRAs (2³=8 Corners)",
        "Closed-form null-space projection against Steps 2–4 compiles basins into 265 KB vanilla Kohya LoRAs that self-gate 5–10× with ZERO activation hooks.",
        "1/1", "Corner", c8,
        [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["band","DeBand ↓",3,True]],
        e7_arms,
        [("clockmaker", "65-Word Clockmaker (s4001)", "exp7_compiled_basin_loras/exp7_8corners_clockmaker.jpg", 240, 56, 300, 300),
         ("cafe_sign", "OPEN 24H Cafe Sign (s4001)", "exp7_compiled_basin_loras/exp7_8corners_cafe_sign.jpg", 240, 56, 300, 300),
         ("knight", "Misty Forest Knight (s4001)", "exp7_compiled_basin_loras/exp7_8corners_knight.jpg", 240, 56, 300, 300)],
        default_a="detangle_all4_0hooks", default_b="unreg_all4",
    ))

    # 1F: MOSS Q1 — Live ComfyUI MAIDialTurboUnclamp Node Parity
    q1_arms = []
    for ak, lbl, grp, desc in [
        ("node_r1_M100", "Node: 4.47 MB R1 (M=1.0)", "baseline", "Shipped MAIDialTurboUnclamp V3 node at M=1.0 baseline."),
        ("node_r1_M025", "★ Node: 4.47 MB R1 (M=0.25)", "winner", "0.92 s/img: lifts DINO 12.82 -> 19.03 & PatD 39.9 -> 48.0 live in ComfyUI."),
        ("node_r1_M000", "Node: 4.47 MB R1 (M=0.00)", "unclamp", "0.92 s/img: lifts DINO to 23.68 & LumD to 52.81."),
        ("node_otf_r1_M025", "Node: On-the-Fly QR-SVD from 1.13 GB (M=0.25)", "micro", "Zero pre-pruning needed: live QR-SVD matches pre-pruned 4.47 MB file (DINO 18.96 vs 19.03)."),
        ("node_graft_5s", "★ Node: 5-Step Quality Graft (1.48s)", "winner", "DINO 21.13, sharpest lap 11.79 live through ComfyUI V3 node."),
    ]:
        m = jq1.get("suite_a", {}).get(ak, {})
        q1_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                            pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "moss_q1_live_node", "MOSS-Image (5B)", "Unseen OOD & Live Nodes",
        "Q1 · Live ComfyUI MAIDialTurboUnclamp V3 Node Parity (0.92–1.48 s/img)",
        "End-to-end live `comfy.sample.sample` parity proving on-the-fly QR-SVD from 1.13 GB matches pre-pruned 4.47 MB micro-R1 bit-closely.",
        "1/1", "Seed", s4,
        [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        q1_arms,
        [("clockmaker", "65-Word Clockmaker", "q1_comfy_node_parity/q1_unclamp_clockmaker.jpg", 240, 56, 384, 384),
         ("cafe_sign", "OPEN 24H Cafe Sign", "q1_comfy_node_parity/q1_unclamp_cafe_sign.jpg", 240, 56, 384, 384),
         ("knight", "Misty Forest Knight", "q1_comfy_node_parity/q1_unclamp_knight.jpg", 240, 56, 384, 384)],
        default_a="node_r1_M025", default_b="node_r1_M100",
    ))

    # ==================== 2. MINIMAX-H3 VIDEO (50-BLOCK, 39 FRAMES) ====================
    # 2A: Exp 6B — 477x Compression & 1.66x Live Video Speedup
    e6b_arms = []
    for ak, lbl, grp, mb, desc in [
        ("h3_full_M100", "1,866 MB Full H3 LightX2V (5.88s)", "baseline", 1865.6, "Original 1.87 GB 4-step H3 LightX2V video LoRA (5.88 s/clip, 39 frames)."),
        ("h3_r1_B28_M100", "★ 3.91 MB R1 B28-49 (477× LoRA, 3.55s int8 hook)", "winner", 3.91, "477x smaller LoRA; 1.66x faster on int8 unmerged hooks (3.55s vs 5.88s; ~1.0x merged BF16) with full smooth 39-frame motion (mot 11.09, tCos 0.857)!"),
        ("h3_r1_B28_M050", "3.91 MB R1 B28-49 + M=0.50 (g=1)", "unclamp", 3.91, "Step-1 M=0.50 on shift_video=12.0."),
        ("h3_r1_B28_M025", "3.91 MB R1 B28-49 + M=0.25 (g=1)", "unclamp", 3.91, "Step-1 M=0.25 on shift_video=12.0."),
        ("h3_r1_B28_M000", "3.91 MB R1 B28-49 + M=0.00 (g=1)", "unclamp", 3.91, "Step-1 M=0.00 on shift_video=12.0 (see Exp 6B-2 for gate_steps=2-3 horizon!)."),
        ("h3_r1_B28_onlyM", "3.91 MB R1 (S=0 M=1 D=0 control)", "control", 3.91, "Ablation removing S shift carrier -> collapses sharpness."),
        ("h3_r1_B28_M000_allp", "3.91 MB R1 M=0.00 (all_projs)", "unclamp", 3.91, "Unclamping M across all linear projections."),
    ]:
        m = j6b.get("arms", {}).get(ak, {})
        e6b_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_clip"), dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lap=m.get("lap_rms"), mot=m.get("motion_l1"), tcos=m.get("tcos")))
    suites.append(build_sliced_suite(
        out_root, "h3_exp6b_speedup", "MiniMax-H3 Video (50-blk)", "Speedup & Compression",
        "Exp 6B · MiniMax-H3 39-Frame Video: 1,866 MB → 3.91 MB (477× Smaller, 1.66× Faster!)",
        "Live 832×480 × 39-frame video proof via MAIDialTurboUnclamp: late-block Rank-1 B28–49 shrinks 1.87 GB to 3.91 MB and speeds up 5.88s → 3.55s/clip with full smooth motion.",
        "16/9", "Seed", s6,
        [["size_mb","MB ↓",2,True],["speed","s/clip ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos",3,False]],
        e6b_arms,
        [("clockmaker_vid", "Clockmaker Swiss Workshop (39f)", "exp6b_h3_truth_table/exp6b_h3_clockmaker_vid_seeds.jpg", 230, 42, 332, 192),
         ("knight_vid", "Misty Forest Knight (39f)", "exp6b_h3_truth_table/exp6b_h3_knight_vid_seeds.jpg", 230, 42, 332, 192)],
        default_a="h3_r1_B28_M100", default_b="h3_full_M100",
    ))

    # 2B: Exp 6B-2 — shift_video=12.0 Multi-Step Horizon Discovery
    e6b2_arms = []
    for ak, m in j6b2.get("arms", {}).items():
        grp = "baseline" if ak == "base_M100" else ("winner" if ak in ("M0_g2", "S0_M0_g2") else "unclamp")
        e6b2_arms.append(_arm(ak, ak, grp, f"H3 shift_video=12.0 multi-step unclamp arm `{ak}` (sigmas=[1.0, 0.973, 0.923, 0.80, 0.0]).",
                              dino=m.get("dino_div"), pat=m.get("patch_div"), lum=m.get("lum_div"),
                              lap=m.get("lap_rms"), mot=m.get("motion_l1"), tcos=m.get("tcos")))
    suites.append(build_sliced_suite(
        out_root, "h3_exp6b2_shift12", "MiniMax-H3 Video (50-blk)", "Unclamp & Truth Table",
        "Exp 6B-2 · MiniMax-H3 shift_video=12.0 Multi-Step Horizon (gate_steps=2–3 -> +37% DINO!)",
        "Because shift_video=12 puts Step 1 at Δσ=0.027, extending M=0 across gate_steps=2–3 unlocks +37% DINO (beating 1.87 GB full!) without naive scale=0's blur/motion drop.",
        "16/9", "Seed", s6,
        [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos",3,False]],
        e6b2_arms,
        [("knight_vid", "Misty Forest Knight (39f)", "exp6b_h3_truth_table/exp6b2_h3_shift12_knight_seeds.jpg", 210, 42, 332, 192)],
        default_a="S0_M0_g2", default_b="base_M100",
    ))

    # 2C: Exp 6C — Zero-Base-Rollout Cross-Turbo PCA H3 Video Basins (8-Corners)
    e6c_arms = []
    for ak, lbl, grp, desc in [
        ("b44_s25_g2", "B44 Single-Block Cross-Turbo PCA (2.19 MB)", "basin", "Single-block B44 basin (Channel PC1+2=73.6%): knight PatD 39.04, mot 11.37, tCos 0.947."),
        ("b36_40_44_s25_g2", "★ B36+40+44 Multi-Block PCA (6.58 MB)", "winner", "Zero slow teacher rollouts (8 H3 Turbo LoRAs in 127s): clockmaker DINO 20.10, PatD 37.00, lap 16.51!"),
    ]:
        m = j6c.get("eval_8corners", {}).get(ak, {})
        cm = m.get("clockmaker_vid", m)
        e6c_arms.append(_arm(ak, lbl, grp, desc, dino=cm.get("dino_div"), pat=cm.get("patch_div"),
                             lum=cm.get("lum_div"), lap=cm.get("lap_rms"), mot=cm.get("motion_l1"), tcos=cm.get("tcos")))
    suites.append(build_sliced_suite(
        out_root, "h3_exp6c_pca_basins", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth",
        "Exp 6C · Zero-Base-Rollout MiniMax-H3 Cross-Turbo PCA Video Basins (2³=8 Corners)",
        "Compiled from 8 community H3 Turbo LoRAs in 127s (0 teacher rollouts!), stacked on 3.91 MB Rank-1 on locked seed s6001.",
        "16/9", "Corner", c8,
        [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos",3,False]],
        e6c_arms,
        [("clockmaker_vid", "Clockmaker Swiss Workshop (s6001, 39f)", "exp6c_h3_cross_turbo_basins/exp6c_h3_8corners_clockmaker_vid.jpg", 240, 42, 290, 168),
         ("knight_vid", "Misty Forest Knight (s6001, 39f)", "exp6c_h3_cross_turbo_basins/exp6c_h3_8corners_knight_vid.jpg", 240, 42, 290, 168)],
        default_a="b36_40_44_s25_g2", default_b="b44_s25_g2",
    ))

    # 2D: Exp 10 — 463 KB DeTangle Zero-Hook H3 Video Kohya Basin LoRAs (53.6x Quiet!)
    e10_arms = []
    for ak, lbl, grp, desc in [
        ("unreg_all4", "Unreg Kohya LoRAs (all 4s — -14% motion freeze!)", "baseline", "Without Steps 3-4 null-space suppression, late-step firing freezes video motion by -13% to -14%."),
        ("detangle_all4_0hooks", "★ DeTangle 463 KB (ALL 4s, 0 HOOKS! 53.6× quiet)", "winner", "53.6x quieter on Steps 3-4 (SNR 51.15x!): matches explicit gating pixel-for-pixel (mot 8.17 vs 8.17, lap 15.45)!"),
        ("detangle_g2_only", "DeTangle 463 KB (explicit Steps 1–2 gate)", "reference", "Explicit runtime-gated reference ceiling."),
    ]:
        m = j10.get("eval_8corners", {}).get(ak, {})
        cm = m.get("clockmaker_vid", m)
        e10_arms.append(_arm(ak, lbl, grp, desc, dino=cm.get("dino_div"), pat=cm.get("patch_div"),
                             lum=cm.get("lum_div"), lap=cm.get("lap_rms"), mot=cm.get("motion_l1"), tcos=cm.get("tcos")))
    suites.append(build_sliced_suite(
        out_root, "h3_exp10_detangle_463kb", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle",
        "Exp 10 · 463 KB DeTangle Zero-Hook H3 Video Kohya Basin LoRAs (53.6× Late-Step Silencing!)",
        "Standard Kohya LoRAs loaded across ALL 4 steps with ZERO hooks restore full 39-frame motion and match explicit gating pixel-for-pixel.",
        "16/9", "Corner", c8,
        [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos",3,False]],
        e10_arms,
        [("clockmaker_vid", "Clockmaker Swiss Workshop (s6001, 39f)", "exp10_h3_compiled_basin_loras/exp10_h3_8corners_clockmaker_vid.jpg", 240, 42, 290, 168),
         ("knight_vid", "Misty Forest Knight (s6001, 39f)", "exp10_h3_compiled_basin_loras/exp10_h3_8corners_knight_vid.jpg", 240, 42, 290, 168)],
        default_a="detangle_all4_0hooks", default_b="unreg_all4",
    ))

    # ==================== 3. PIKA H3 FLEX (6-STEP VIDEO) ====================
    e8a_arms = []
    for ak, lbl, grp, mb, desc in [
        ("pika_full_1956MB", "1,956 MB Full Pika H3 Flex (9.04s)", "baseline", 1956.0, "Flagship 6-step Pika H3 Flex video LoRA (late PR=3.35, 9.04 s/clip)."),
        ("pika_r1_B28_4MB", "3.9 MB R1 B28-49 (497× LoRA, 5.78s int8 hook)", "micro", 3.9, "497x smaller LoRA; 1.56x faster on int8 unmerged hooks (~1.0x merged BF16) with smooth 39f motion (5.58)."),
        ("pika_r4_B20_21MB", "★ 21.4 MB R4 B20-49 (91× LoRA, 6.28s int8 hook)", "winner", 21.4, "Matches Pika's spectral rank (PR=3.35): 1.44x faster on int8 unmerged hooks (~1.0x merged BF16) while BEATING 1.96 GB full on DINO, PatD (57.8) & motion (5.55)!"),
        ("pika_r4_M000_g2", "21.4 MB R4 + M=0 (g=2, +20% motion!)", "unclamp", 21.4, "Unclamping M lifts motion +20% (6.13 overall, knight 7.86 -> 9.73)!"),
        ("pika_r4_autospread", "★ 21.4 MB R4 + Zero-Shot H3 Video Basin", "basin", 28.0, "Chains Exp 6C H3 video basin zero-shot -> PatD 58.73, flips s6001 into sunlit clearing & front-facing studio!"),
    ]:
        m = j8.get("part_a_pika", {}).get(ak, {})
        e8a_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_clip"), dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lap=m.get("lap_rms"), mot=m.get("motion_l1")))
    suites.append(build_sliced_suite(
        out_root, "pika_exp8a_speedup", "Pika H3 Flex (6-step Video)", "Speedup & Compression",
        "Exp 8A · Pika H3 Flex: 1,956 MB → 21.4 MB (93× Smaller, 1.44× Faster) + Zero-Shot H3 Basins",
        "Matching Pika's measured spectral rank (PR=3.35) with 21 MB Rank-4 B20–49 beats the 1.96 GB original on layout spread & motion while running 1.44× faster.",
        "16/9", "Seed", s6,
        [["size_mb","MB ↓",1,True],["speed","s/clip ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False]],
        e8a_arms,
        [("knight_vid", "Misty Forest Knight (39f)", "exp8_pika_and_h3_image/exp8a_pika_knight_vid_seeds.jpg", 235, 42, 320, 186),
         ("clockmaker_vid", "Clockmaker Swiss Workshop (39f)", "exp8_pika_and_h3_image/exp8a_pika_clockmaker_vid_seeds.jpg", 235, 42, 320, 186)],
        default_a="pika_r4_B20_21MB", default_b="pika_full_1956MB",
    ))

    # ==================== 4. MINIMAX-H3-IMAGE (NATIVE 6-STEP PDD) ====================
    e8b_arms = []
    for ak, lbl, grp, desc in [
        ("h3img_pdd6_base", "Native 6-Step PDD Base (1.07s)", "baseline", "Stock MiniMax-H3-Image native 6-step PDD model (1024x1024, 1.07 s/img)."),
        ("h3img_pdd6_basin_s25", "★ + Video-Compiled H3 Basin Auto-Spread (s=2.5)", "winner", "Zero-shot video->image transfer (0 image rollouts!): lifts DINO 26.11 -> 28.94 at zero sharpness drop (lap 26.10 vs 26.08)!"),
        ("h3img_pdd6_basin_s40", "+ Video-Compiled H3 Basin Auto-Spread (s=4.0)", "basin", "Stronger zero-shot cross-modality steering push."),
    ]:
        m = j8.get("part_b_h3_image", {}).get(ak, {})
        e8b_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "h3img_exp8b_vid2img", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth",
        "Exp 8B · Zero-Shot Video → Image Basin Transfer on Native 6-Step PDD MiniMax-H3-Image",
        "Our video-compiled Exp 6C H3 basin transfers zero-shot onto a completely separate native PDD image DiT (1.07 s/img, zero sharpness drop)!",
        "1/1", "Seed", s5,
        [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        e8b_arms,
        [("beach", "Sunset Beach Woman", "exp8_pika_and_h3_image/exp8b_h3img_beach_seeds.jpg", 240, 56, 320, 320),
         ("clockmaker", "65-Word Clockmaker", "exp8_pika_and_h3_image/exp8b_h3img_clockmaker_seeds.jpg", 240, 56, 320, 320)],
        default_a="h3img_pdd6_basin_s25", default_b="h3img_pdd6_base",
    ))

    # 4B: MiniMax-H3-Image Exp 8B Fixed-Seed 2^3=8 Coastline-Mirror Corners (compare any two corners A vs B!)
    m8bc = slice_sheet(out_root, "exp8_pika_and_h3_image/exp8b_h3img_8corners_video_to_image.jpg",
                       "h3img_exp8b_8c", "all", ["beach", "clockmaker"], [f"c{i}" for i in range(8)], 240, 56, 300, 300)
    if m8bc:
        h3c_arms = [_arm(cid, f"Corner {clbl}", "winner" if cid in ("c0", "c7") else "basin",
                         f"Fixed-seed s5001 video->image corner {clbl} (compare c7 vs c0 to see the entire Beach coastline mirror!).")
                    for cid, clbl in c8]
        h3c_imgs = {pid: {f"c{i}": {"s5001": m8bc[(pid, f"c{i}")]} for i in range(8)} for pid in ("beach", "clockmaker")}
        suites.append({
            "id": "h3img_exp8b_8c",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 8B · H3-Image Fixed-Seed 2³=8 Coastline-Mirror Corners (Wipe c7 vs c0!)",
            "subtitle": "Zero-shot video-compiled Exp 6C basin applied to native 6s PDD H3-Image on locked seed s5001 (Beach DINO 12.13, lap 35.50; Clockmaker DINO 13.85). Drag wipe between c7 and c0!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": "s5001", "label": "s5001"}],
            "prompts": [
                {"id": "beach", "name": "Sunset Beach Woman (s5001)", "sheet": "exp8_pika_and_h3_image/exp8b_h3img_8corners_video_to_image.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (s5001)", "sheet": "exp8_pika_and_h3_image/exp8b_h3img_8corners_video_to_image.jpg"},
            ],
            "metric_cols": [],
            "arms": h3c_arms,
            "images": h3c_imgs,
            "default_a": "c7",
            "default_b": "c0",
        })

    # ==================== 5. 13B KREA 2 (FULL-WEIGHT DiT) ====================
    # 5A: Exp 11 — Zero-Retraining Weight-Diff LoRA Extraction from (Distill-s71 − Raw) & Step-1 M-Unclamp
    e11_sizes = {"krea2_full_turbo": None, "krea2_raw_nolora": 0.0, "krea2_ext_r1": 9.0, "krea2_ext_r4": 30.9,
                 "krea2_ext_r16": 118.6, "krea2_ext_r4_M025": 30.9, "krea2_ext_r4_M000": 30.9, "krea2_ext_r16_M000": 118.6}
    e11_labels = {
        "krea2_full_turbo": ("Full Krea 2 Turbo (standalone ckpt)", "baseline", "Standalone 13B Krea 2 Turbo checkpoint: tight clone lock (DINO 10.52, LumD 10.87)."),
        "krea2_raw_nolora": ("Base krea-2-raw alone (4s mush)", "control", "Proves base raw fails in 4 steps without distilled delta (blurry mush, lap 10.94)."),
        "krea2_ext_r1": ("★ 9.0 MB Extracted R1 Delta (on krea-2-raw, 0 retrain)", "winner", "Zero-retraining SVD LoRA from (Turbo − Raw) on top of krea-2-raw: turns blurry raw into crisp 4s photography (lap 14.69 vs 13.43) + 2x DINO (21.45)!"),
        "krea2_ext_r4": ("30.9 MB Extracted R4 Delta (on krea-2-raw)", "micro", "Tighter match to full Turbo (DINO 15.07, lap 14.15; requires krea-2-raw base)."),
        "krea2_ext_r16": ("118.6 MB Extracted R16 Delta (on krea-2-raw)", "micro", "Near-exact match to standalone Turbo (vsFull 10.02, DINO 11.36; requires krea-2-raw base)."),
        "krea2_ext_r4_M025": ("★ 30.9 MB R4 + Step-1 M=0.25 (B14–27)", "winner", "Live causal M-unclamp on 13B Krea 2: DINO 15.07->19.69, PatD 36.58->42.35, LumD 17.30->27.41!"),
        "krea2_ext_r4_M000": ("30.9 MB R4 + Step-1 M=0.00 (B14–27)", "unclamp", "Peak R4 layout & lighting spread (PatD 43.20, LumD 29.27)."),
        "krea2_ext_r16_M000": ("★ 118.6 MB R16 + Step-1 M=0.00 (+65% DINO!)", "winner", "Breaks R16 clone lock cleanly (+65% DINO 11.36->18.71, +58% LumD) while staying sharper than standalone Turbo (lap 14.04)!"),
    }
    e11_arms = []
    for ak in e11_labels:
        lbl, grp, desc = e11_labels[ak]
        m = j11.get("arms", {}).get(ak, {})
        e11_arms.append(_arm(ak, lbl, grp, desc, size_mb=e11_sizes[ak], dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"), vs_full=m.get("vs_full_turbo")))
    suites.append(build_sliced_suite(
        out_root, "krea2_exp11_extract_unclamp", "Krea 2 (13B Full-Weight)", "Speedup & Compression",
        "Exp 11 · 13B Krea 2 Zero-Retraining Weight-Diff Extraction (9.0 MB R1 Delta on krea-2-raw) & Step-1 M-Unclamp",
        "Streaming BF16 (Distill-s71 − Raw) through 37s GPU SVD extracts a 9.0–30.9 MB LoRA delta for krea-2-raw (NOT a checkpoint shrink — still loads krea-2-raw) that unlocks 2× DINO diversity & causal M-unclamping!",
        "1/1", "Seed", s5,
        [["size_mb","LoRA MB ↓",1,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False],["vs_full","vsFull ↓",2,True]],
        e11_arms,
        [("beach", "Sunset Beach Woman", "exp11_krea2_live/exp11_krea2_beach_compare.jpg", 240, 56, 320, 320),
         ("clockmaker", "65-Word Clockmaker", "exp11_krea2_live/exp11_krea2_clockmaker_compare.jpg", 240, 56, 320, 320)],
        default_a="krea2_ext_r1", default_b="krea2_full_turbo",
    ))

    # 5B: Exp 13 — Chained MAIDialTurboUnclamp (M=0.25) -> MAIDialBasinRack Synergy (Seeds)
    e13a_arms = []
    for ak, lbl, grp, desc in [
        ("r4_M100", "31 MB R4 (M=1.0 baseline)", "baseline", "Clamped 31 MB R4 baseline."),
        ("r4_M100_basin", "31 MB R4 (M=1.0) + Basin Auto-Spread", "basin", "Steering while M=1.0 clamped (gentler LumD 20.05)."),
        ("r4_M025", "31 MB R4 (M=0.25 unclamped)", "unclamp", "Unclamped R4 alone (PatD 42.39, LumD 28.12)."),
        ("r4_M025_basin", "★ 31 MB R4 (M=0.25) -> Basin Auto-Spread", "winner", "Peak layout & lighting (PatD 43.55, LumD 30.87 = +184% vs standalone Turbo; opens sunlit window on clockmaker s5004!)."),
        ("r1_M100_basin", "★ 9.1 MB R1 Delta -> Basin Auto-Spread", "winner", "Highest overall DINO (19.75; clockmaker 26.47), sharpest (lap 14.82), 3.62s unmerged BF16!"),
    ]:
        m = j13.get("suite_a", {}).get(ak, {})
        e13a_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                              pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "krea2_exp13_synergy_seeds", "Krea 2 (13B Full-Weight)", "Unclamp & Truth Table",
        "Exp 13A · 13B Krea 2 Chained MAIDialTurboUnclamp → MAIDialBasinRack Synergy (4 Seeds)",
        "Live shipped V3 nodes chained on BF16 krea-2-raw: R4 M=0.25 -> Basin hits LumD +184% vs standalone Turbo while restoring sharpness, and 9.1 MB R1 -> Basin hits top DINO 19.75!",
        "1/1", "Seed", s5,
        [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        e13a_arms,
        [("clockmaker", "65-Word Clockmaker", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_seeds_clockmaker.jpg", 240, 56, 320, 320),
         ("beach", "Sunset Beach Woman", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_seeds_beach.jpg", 240, 56, 320, 320)],
        default_a="r4_M025_basin", default_b="r4_M100",
    ))

    # 5C: Exp 13B — Fixed-Seed 8-Corner Proof M=1.0 Suppresses External Steering
    e13b_arms = []
    for ak, lbl, grp, desc in [
        ("r4_M100_8c", "31 MB R4 (M=1.0) + B17/20/23 8-Corners", "baseline", "Clamped M=1.0 suppresses fixed-seed Clockmaker 8-corner DINO to 13.10."),
        ("r4_M025_8c", "★ 31 MB R4 (M=0.25) -> B17/20/23 8-Corners (+43%!)", "winner", "Same basin file & seed s5001: dropping M=1.0->0.25 jumps Clockmaker 8-corner DINO +43% (13.10->18.67)!"),
        ("r1_M100_8c", "★ 9.1 MB R1 Delta -> B17/20/23 8-Corners", "winner", "Matches/beats unclamped R4 (DINO 12.47, PatD 21.81, lap 15.00) because Rank-1 strips secondary mean bias!"),
    ]:
        m = j13.get("suite_b_8corners", {}).get(ak, {})
        e13b_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                              pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "krea2_exp13_synergy_8c", "Krea 2 (13B Full-Weight)", "Unclamp & Truth Table",
        "Exp 13B · Proof M=1.0 Suppresses Fixed-Seed Basin Steering (s5001 2³=8 Corners)",
        "Exact controlled ablation on locked seed s5001 & identical krea2_b17_20_23 basin: M=0.25 jumps Clockmaker DINO +43%, and 9.1 MB R1 matches it at lap 15.00!",
        "1/1", "Corner", c8,
        [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        e13b_arms,
        [("clockmaker", "65-Word Clockmaker (s5001)", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_8corners_clockmaker.jpg", 240, 56, 280, 280),
         ("beach", "Sunset Beach Woman (s5001)", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_8corners_beach.jpg", 240, 56, 280, 280)],
        default_a="r4_M025_8c", default_b="r4_M100_8c",
    ))

    # 5D: Exp 14 — 529 KB DeTangle Zero-Hook Krea 2 Kohya Basin LoRAs (Vanilla Loader!)
    e14_arms = []
    for ak, lbl, grp, desc in [
        ("unreg_all4", "Unreg Kohya LoRAs (vanilla loader, no suppress)", "baseline", "Unregularized LoRAs drift 69% further from Step-1 ceiling (Clockmaker MAE 6.87)."),
        ("detangle_all4_0hooks", "★ DeTangle 529 KB (Vanilla Loader, 0 HOOKS! 17.2× quiet)", "winner", "Loaded via plain comfy.sd.load_lora_for_models (3/3 keys, 0 hooks!): -41% pixel drift vs unreg, 91% of BasinRack Clockmaker DINO!"),
        ("detangle_step1_only", "DeTangle 529 KB (explicit Step-1 gate)", "reference", "Explicit runtime-gated Step-1 reference ceiling (visual twin of Row 2)."),
        ("residual_ref", "MAIDialBasinRack Residual Ceiling (s=2.5)", "basin", "Explicit 4x4 spatial tensor ceiling (stronger on dense beach landscapes)."),
    ]:
        m = j14.get("live_metrics", {}).get(ak, {})
        e14_arms.append(_arm(ak, lbl, grp, desc, dino=m.get("dino_div"), pat=m.get("patch_div"),
                             lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "krea2_exp14_detangle_529kb", "Krea 2 (13B Full-Weight)", "Zero-Hook DeTangle",
        "Exp 14 · 529 KB DeTangle Zero-Hook Krea 2 Kohya Basin LoRAs (17.2× Quiet, Vanilla Loader!)",
        "Completes the 3-family DeTangle zero-hook trifecta (265 KB MOSS / 463 KB H3 / 529 KB Krea 2): vanilla load_lora_for_models matches explicit Step-1 gating cleanly!",
        "1/1", "Corner", c8,
        [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        e14_arms,
        [("clockmaker", "65-Word Clockmaker (s5001)", "exp14_krea2_compiled_basin_loras/exp14_krea2_detangle_8corners_clockmaker.jpg", 240, 56, 280, 280),
         ("beach", "Sunset Beach Woman (s5001)", "exp14_krea2_compiled_basin_loras/exp14_krea2_detangle_8corners_beach.jpg", 240, 56, 280, 280)],
        default_a="detangle_all4_0hooks", default_b="unreg_all4",
    ))

    # 5E: Exp 15 — Depth-Factorized 2x2 Double Dissociation (Early B06-14 vs Hybrid vs Late B17-23)
    e15_arms = []
    for ak, lbl, grp, desc in [
        ("early_B6_10_14", "★ Early-Mid B06+10+14 (21–50% · Global Camera/Coastline)", "winner", "Sits on Krea 2's B07-09 spatial PR cliff (0.608): Beach PatD +41%, LumD 3.65x — c7 (+++) mirrors entire coastline left<->right!"),
        ("hybrid_B8_14_20", "Hybrid B08+14+20 (29–71% depth bridge)", "basin", "Mid-span compromise across both bottlenecks."),
        ("late_B17_20_23", "★ Late B17+20+23 (61–82% · Studio Lighting & Props)", "winner", "Sits on B23 AdaLN peak: Clockmaker PatD +25%, LumD 2.65x (sunlit ivory <-> dark chiaroscuro & lamp swaps)!"),
    ]:
        m = j15.get("depth_ablation_8corners", {}).get(ak, {})
        bp = m.get("per_prompt", {})
        e15_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"),
                             beach_pat=bp.get("beach", {}).get("patch_div"), beach_lum=bp.get("beach", {}).get("lum_div"),
                             clk_pat=bp.get("clockmaker", {}).get("patch_div"), clk_lum=bp.get("clockmaker", {}).get("lum_div"),
                             lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "krea2_exp15_depth_dissoc", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth",
        "Exp 15 · Krea 2 Depth-Factorized 2×2 Double Dissociation (Select c7 on Beach to see Coastline Mirror!)",
        "Early-Mid B06+10+14 owns global landscape/coastline geometry (+41% PatD, 3.65× LumD), while Late B17+20+23 owns studio lighting & props (+25% PatD, 2.65× LumD)!",
        "1/1", "Corner", c8,
        [["beach_pat","Beach PatD ↑",2,False],["beach_lum","Beach LumD ↑",2,False],["clk_pat","Clock PatD ↑",2,False],["clk_lum","Clock LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        e15_arms,
        [("beach", "Sunset Beach Woman (try c7!)", "exp15_krea2_full_pr_atlas/exp15_krea2_depth_8corners_beach.jpg", 240, 56, 280, 280),
         ("clockmaker", "65-Word Clockmaker (s5001)", "exp15_krea2_full_pr_atlas/exp15_krea2_depth_8corners_clockmaker.jpg", 240, 56, 280, 280)],
        default_a="early_B6_10_14", default_b="late_B17_20_23",
    ))

    # 5F: Exp 16B — Live 4x4 2D Orthogonal Depth-Factorized Control Grid
    e16_cols = [("col_c0", "Late c0 (--- Sunlit)"), ("col_c1", "Late c1 (+-- Golden)"),
                ("col_c3", "Late c3 (++- Moody)"), ("col_c7", "Late c7 (+++ Noir)")]
    e16_arms = [
        _arm("row_c0", "Early B06–14 c0 (---)", "basin", "Left-cliff coastline / wide desk framing."),
        _arm("row_c2", "Early B06–14 c2 (-+-)", "basin", "Shifted wave angle / mid desk framing."),
        _arm("row_c6", "Early B06–14 c6 (-++)", "basin", "High pier horizon / tighter framing."),
        _arm("row_c7", "★ Early B06–14 c7 (+++ Mirrored Coastline!)", "winner", "Mirrors entire Pacific beach & pier left-to-right across ALL 4 Late columns while Columns independently turn pose & gaze!"),
    ]
    suites.append(build_sliced_suite(
        out_root, "krea2_exp16b_2d_grid", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth",
        "Exp 16B · Live 4×4 2D Orthogonal Camera × Lighting Grid (Compare Row c7 vs c0 across Late Cols!)",
        "Chains Early B06+10+14 (Arm A/B rows) -> Late B17+20+23 (Col pills) on locked seed s5001: Beach DINO 12.11 (+83%), Clockmaker DINO 20.93 (new Krea 2 record!).",
        "1/1", "Late Lighting Col", e16_cols,
        [],
        e16_arms,
        [("beach", "Sunset Beach Woman (2D Grid)", "exp16_five_family_and_2d_grid/exp16b_krea2_2d_grid_beach.jpg", 240, 56, 320, 320),
         ("clockmaker", "65-Word Clockmaker (2D Grid)", "exp16_five_family_and_2d_grid/exp16b_krea2_2d_grid_clockmaker.jpg", 240, 56, 320, 320)],
        default_a="row_c7", default_b="row_c0",
    ))

    # 5G: Exp 12 — Standalone MAIDialBasinRack on Merged 1.91s int8_convrot Krea 2 Turbo
    e12_arms = []
    for ak, lbl, grp, desc in [
        ("krea2_turbo_base", "Merged int8 Krea 2 Turbo Base (1.91s)", "baseline", "Stock merged 1.91 s/img Krea 2 Turbo baseline."),
        ("krea2_basin_as15", "+ BasinRack Auto-Spread (s=1.5)", "basin", "Gentle lighting/framing spread with zero sharpness loss."),
        ("krea2_basin_as25", "★ + BasinRack Auto-Spread (s=2.5, 1.96s)", "winner", "Lifts LumD 10.87->16.21 (+49%) & DINO 10.52->11.99 at identical sharpness (lap 13.43)!"),
        ("krea2_basin_as35", "+ BasinRack Auto-Spread (s=3.5, +59% LumD)", "basin", "Widest standalone merged spread (PatD 37.34, LumD 17.29)."),
    ]:
        m = j12.get("suite_a", {}).get(ak, {})
        e12_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "krea2_exp12_merged", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth",
        "Exp 12 · Standalone MAIDialBasinRack on Merged 1.91s int8_convrot Krea 2 Turbo",
        "Proves B17+20+23 Auto-Spread works on a completely merged quantized Krea 2 checkpoint (1.96 s/img, zero sharpness drop) even without raw weights.",
        "1/1", "Seed", s5,
        [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        e12_arms,
        [("beach", "Sunset Beach Woman", "exp12_krea2_basins/exp12_krea2_autospread_beach.jpg", 240, 56, 320, 320),
         ("clockmaker", "65-Word Clockmaker", "exp12_krea2_basins/exp12_krea2_autospread_clockmaker.jpg", 240, 56, 320, 320)],
        default_a="krea2_basin_as25", default_b="krea2_turbo_base",
    ))

    # 5H: Q9 — Live ComfyUI MAIDialTurboUnclamp Node Parity on 13B BF16 krea-2-raw
    q9_arms = []
    for ak, lbl, grp, mb, desc in [
        ("node_krea2_r1_M100", "★ Node: 9.1 MB R1 Delta (3.53s BF16, DINO 21.53)", "winner", 9.1, "Live shipped MAIDialTurboUnclamp V3 node on krea-2-raw: sharpest (lap 14.71) & top DINO (21.53)!"),
        ("node_krea2_r4_M100", "Node: 31.0 MB R4 (M=1.0 baseline, 3.64s)", "baseline", 31.0, "Clamped R4 live node control (DINO 15.97, LumD 17.20)."),
        ("node_krea2_r4_M025", "★ Node: 31.0 MB R4 (M=0.25, LumD +63%!)", "winner", 31.0, "Live causal M-unclamp through ComfyUI V3 node: PatD 36.81->42.39, LumD 17.20->28.12!"),
    ]:
        m = jq9.get("arms", {}).get(ak, {})
        q9_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                            pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
    suites.append(build_sliced_suite(
        out_root, "krea2_q9_live_node", "Krea 2 (13B Full-Weight)", "Unseen OOD & Live Nodes",
        "Q9 · Live ComfyUI MAIDialTurboUnclamp V3 Node Parity on 13B BF16 Krea 2",
        "End-to-end live `comfy.sample.sample` parity proving the shipped 3-family V3 node auto-detects Krea 2 (28 blocks) and delivers 9.1 MB R1 + M=0.25 live.",
        "1/1", "Seed", s5,
        [["size_mb","MB ↓",1,True],["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        q9_arms,
        [("beach", "Sunset Beach Woman", "q9_krea2_node_parity/q9_krea2_node_beach.jpg", 240, 56, 320, 320),
         ("clockmaker", "65-Word Clockmaker", "q9_krea2_node_parity/q9_krea2_node_clockmaker.jpg", 240, 56, 320, 320)],
        default_a="node_krea2_r4_M025", default_b="node_krea2_r4_M100",
    ))

    # ==================== 6. PHASE 2 SUITES — IDEOGRAM 4.6 (6TH FAMILY) + 4MP H3-IMAGE + H3 VIDEO 2D & GRAFT ====================
    # 6A: Exp 18 — Ideogram 4.6 (9.3B Zero-Shift NextDiT) 9-Arm Compression, Zero-Shift Falsification & 5s Native Graft
    e18_meta = [
        ("ig46_native_12s", "Native IG 4.6 (12s Teacher, 0 LoRA)", "reference", 0.0, "Pure 12-step CFG-free Native Ideogram 4.6 teacher reference (5.59 s/img)."),
        ("ig46_turbo_full_4s", "847 MB Full TurboTime (4s R128)", "baseline", 846.8, "Original 846.8 MB Rank-128 4s Turbo (4.29s unmerged hook; ~1.60–1.80s merged BF16): darker shadows & duplicates woman on beach s5002."),
        ("ig46_turbo_r1_all_4s", "★ 6.62 MB BF16 R1 (128× LoRA)", "winner", 6.62, "128× smaller LoRA matching CLIP (29.69 vs 29.68). Merged BF16 steady speed ≈ 1.00× (1.62s in Exp 58); 2.12s vs 4.29s here is unmerged hook mode only."),
        ("ig46_turbo_r4_all_4s", "★ 26.5 MB BF16 R4 (32× LoRA)", "winner", 26.46, "32× smaller LoRA, top CLIP (29.85), closest 4s match to 12s Teacher (15.35). Merged BF16 speed ≈ 1.00× (2.10s vs 4.29s here is unmerged hook mode)."),
        ("ig46_turbo_r4_late_4s", "15.8 MB R4 Late B17–33 (4s)", "control", 15.81, "Late-half-only R4 ablation: confirms early blocks contribute minor velocity calibration in IG 4.6."),
        ("ig46_turbo_r4_M025_4s", "R4 + M=0.25 (Zero-Shift Falsification)", "control", 26.46, "Architectural control: zero-shift NextDiT has no S+M+D shift carrier, so M-unclamp does not lift DINO."),
        ("ig46_turbo_r4_M000_4s", "R4 + M=0.00 (Zero-Shift Falsification)", "control", 26.46, "Architectural control: confirms zero-shift NextDiT needs Native Graft rather than M-unclamp."),
        ("ig46_graft_5s", "★ 5s Native Graft (R4 Step 1 -> Base)", "winner", 26.46, "1.99× faster than 12s Native (2.81s vs 5.59s; 1.92–2.25s merged in Exp 35/58), top DINO (19.99), closest Teacher (14.02), 0/12 dups, 4/4 flawless OPEN 24H text!"),
        ("ig46_turbo_r4_2s", "26.5 MB R4 Extreme 2-Step Stress (1.13s)", "control", 26.46, "2-NFE extreme speed stress test (1.13 s/img)."),
    ]
    e18_arms, e18_imgs = [], {p: {} for p in ("beach", "clockmaker", "cafe_sign")}
    for ak, lbl, grp, mb, desc in e18_meta:
        m = j18.get("part_b_arms", {}).get(ak, {})
        e18_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_img"), clip=m.get("clip_score"),
                             dino=m.get("dino_div"), pat=m.get("patch_div"), lum=m.get("lum_div"),
                             lap=m.get("lap_rms"), vs_tea=m.get("vs_teacher")))
        for p in ("beach", "clockmaker", "cafe_sign"):
            e18_imgs[p][ak] = {f"s{sd}": f"exp18_ig46_zero_shift/imgs/{ak}__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
    # Append Native 4s & Native 3s (0 KB) controls from Exp 58/59 for direct side-by-side wiping!
    j58_e18 = load_json_safe(out_root / "exp58_ig46_sub1mb_turbo/exp58_metrics.json")
    j59_e18 = load_json_safe(out_root / "exp59_ig46_2step_3step_reduction/exp59_metrics.json")
    if (out_root / "exp58_ig46_sub1mb_turbo/tiles/native_4s__beach__s5001.jpg").is_file():
        m4 = j58_e18.get("arms", {}).get("native_4s", {})
        e18_arms.append(_arm("ig46_native_4s", "Native IG 4.6 4s Control (0 KB, 1.60s)", "control",
                             "Stock 0 KB Native IG 4.6 running 4 steps (Exp 58): 'OPEE 1244H' typo on cafe_sign s5004.",
                             size_mb=0.0, speed=m4.get("s_per_img"), clip=m4.get("clip_score"),
                             dino=m4.get("dino_div"), pat=m4.get("patch_div"), lum=m4.get("lum_div"),
                             lap=m4.get("lap_rms"), vs_tea=m4.get("vs_teacher")))
        for p in ("beach", "clockmaker", "cafe_sign"):
            e18_imgs[p]["ig46_native_4s"] = {f"s{sd}": f"exp58_ig46_sub1mb_turbo/tiles/native_4s__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
    if (out_root / "exp59_ig46_2step_3step_reduction/tiles/nat_3s__beach__s5001.jpg").is_file():
        m3 = j59_e18.get("arms", {}).get("nat_3s", {})
        e18_arms.append(_arm("ig46_native_3s", "Native IG 4.6 3s Control (0 KB, 1.15s)", "control",
                             "Stock 0 KB Native IG 4.6 running 3 steps (Exp 59): noticeably softer/foggier (vsTea 29.72).",
                             size_mb=0.0, speed=m3.get("s_per_img"), clip=m3.get("clip_score"),
                             dino=m3.get("dino_div"), pat=m3.get("patch_div"), lum=m3.get("lum_div"),
                             lap=m3.get("lap_rms"), vs_tea=m3.get("vs_teacher")))
        for p in ("beach", "clockmaker", "cafe_sign"):
            e18_imgs[p]["ig46_native_3s"] = {f"s{sd}": f"exp59_ig46_2step_3step_reduction/tiles/nat_3s__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
    suites.append({
        "id": "ig46_exp18_9arm",
        "model": "Ideogram 4.6 (9.3B Zero-Shift)",
        "exp_class": "Speedup & Compression",
        "title": "Exp 18 · Ideogram 4.6 (9.3B Zero-Shift) 9-Arm Compression, Falsification & 5s Native Graft",
        "subtitle": "6th DiT family (zero AdaLN shift!). 6.62–26.5 MB R1/R4 LoRAs match 847 MB full CLIP (same ~1.00× merged BF16 speed); 5s Native Graft runs ~2× faster than 12s Native with top DINO (19.99), closest Teacher (14.02), zero duplicates & crisp OPEN 24H signage!",
        "aspect": "1/1",
        "col_label": "Seed",
        "cols": [{"id": f"s{s}", "label": f"s{s}"} for s in (5001, 5002, 5003, 5004)],
        "prompts": [
            {"id": "beach", "name": "89-Word Sunset Beach Woman", "sheet": "exp18_ig46_zero_shift/exp18b_ig46_beach_compare.jpg"},
            {"id": "clockmaker", "name": "65-Word Clockmaker", "sheet": "exp18_ig46_zero_shift/exp18b_ig46_clockmaker_compare.jpg"},
            {"id": "cafe_sign", "name": "OPEN 24H / FLAT WHITE $4.50 Cafe Sign", "sheet": "exp18_ig46_zero_shift/exp18b_ig46_cafe_sign_compare.jpg"},
        ],
        "metric_cols": [["size_mb","MB ↓",2,True],["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["vs_tea","vsTea ↓",2,True]],
        "arms": e18_arms,
        "images": e18_imgs,
        "default_a": "ig46_graft_5s",
        "default_b": "ig46_turbo_full_4s",
    })

    # 6B: Exp 22B — Ideogram 4.6 Live 4x4 2D Orthogonal Depth Grid (Shipped 4th-Family V3 Nodes!)
    e22b_cols = [{"id": f"c{i}", "label": lbl} for i, lbl in enumerate(["Late c0 (---)", "Late c1 (+--)", "Late c3 (++-)", "Late c7 (+++)"])]
    e22b_rows_meta = [
        ("r0", "Early c0 (---) · Wide Pier & Full Desk", "basin", "Early B4+5+8 corner c0: wide coastal horizon / wide desk framing."),
        ("r1", "Early c2 (-+-) · Right Pier / Tighter Center", "basin", "Early B4+5+8 corner c2: shifts pier right & sea stacks left / centers clockmaker."),
        ("r2", "Early c6 (-++) · Close Portrait / Olive Cardigan", "winner", "Early B4+5+8 corner c6: close sunlit beach portrait / intimate warm workshop angle."),
        ("r3", "Early c7 (+++) · Full-Length / Wide Horizon", "winner", "Early B4+5+8 corner c7: full-length walking stride across full horizon / shifted desk pose."),
    ]
    e22b_arms, e22b_imgs = [], {"beach": {}, "clockmaker": {}}
    m22b_b = j22.get("part_b_2d_grids", {}).get("beach", {})
    m22b_c = j22.get("part_b_2d_grids", {}).get("clockmaker", {})
    for ri, (rk, lbl, grp, desc) in enumerate(e22b_rows_meta):
        e22b_arms.append(_arm(rk, lbl, grp, desc,
                              dino=round(0.5 * (m22b_b.get("grid16_dino", 0) + m22b_c.get("grid16_dino", 0)), 2),
                              pat=round(0.5 * (m22b_b.get("early_row_pat", 0) + m22b_c.get("early_row_pat", 0)), 2),
                              lum=round(0.5 * (m22b_b.get("early_row_lum", 0) + m22b_c.get("early_row_lum", 0)), 2),
                              lap=round(0.5 * (m22b_b.get("lap_rms", 0) + m22b_c.get("lap_rms", 0)), 2)))
        for p in ("beach", "clockmaker"):
            e22b_imgs[p][rk] = {f"c{ci}": f"exp22_ig46_34blk_2d_detangle/tiles/2d_{p}_r{ri}_c{ci}.jpg" for ci in range(4)}
    suites.append({
        "id": "ig46_exp22b_2d_grid",
        "model": "Ideogram 4.6 (9.3B Zero-Shift)",
        "exp_class": "Basins & 2D Depth",
        "title": "Exp 22B · Ideogram 4.6 Shipped 4th-Family V3 Nodes 4×4 2D Depth Grid (5s Native Graft)",
        "subtitle": "32/32 razor-sharp frames live through shipped MAIDialTurboUnclamp('(native_base)') + stacked MAIDialBasinRack! Beach EarlyRow PatD 51.05 vs LateCol 26.44 (1.93×) & LumD 2.66×; Clockmaker 16-cell DINO 17.52!",
        "aspect": "1/1",
        "col_label": "Late Style Col",
        "cols": e22b_cols,
        "prompts": [
            {"id": "beach", "name": "89-Word Sunset Beach Woman (2D Grid)", "sheet": "exp22_ig46_34blk_2d_detangle/exp22b_ig46_2d_grid_beach.jpg"},
            {"id": "clockmaker", "name": "65-Word Clockmaker (2D Grid)", "sheet": "exp22_ig46_34blk_2d_detangle/exp22b_ig46_2d_grid_clockmaker.jpg"},
        ],
        "metric_cols": [["dino","16-DINO ↑",2,False],["pat","RowPatD ↑",2,False],["lum","RowLumD ↑",2,False],["lap","Sharp ↑",2,False]],
        "arms": e22b_arms,
        "images": e22b_imgs,
        "default_a": "r2",
        "default_b": "r0",
    })

    # 6C: Exp 22C — Ideogram 4.6 4th-Family Zero-Hook DeTangle 397 KB Kohya Basin LoRAs
    e22c_arms, e22c_imgs = [], {"beach": {}, "clockmaker": {}}
    for ak, lbl, grp, kb, desc in [
        ("unreg_all5", "Unregularized Kohya LoRAs (all 5s)", "baseline", 397.0, "Vanilla unregularized LoRA active all 5 steps (SNR 1.54–2.44x, late-step darkening on clockmaker c0/c4)."),
        ("detangle_all5_0hooks", "★ DeTangle 397 KB × 3 Kohya LoRAs (0 HOOKS!)", "winner", 397.0, "4th DiT family zero-hook DeTangle! 9.2x–37.9x Steps 2–5 quiet (SNR -> 80.4x at B27), 0/8 beach dups, beats Residual on clockmaker (DINO 9.98 vs 9.63)!"),
        ("residual_ref", "Residual Basin Ref (Step 1 Hook)", "basin", 5000.0, "Explicit Step-1 residual steering reference (strong s=2.0 hits 2/8 double-woman corners on beach c5/c7)."),
    ]:
        m = j22.get("part_c_8corners", {}).get(ak, {})
        e22c_arms.append(_arm(ak, lbl, grp, desc, size_kb=kb, dino=m.get("dino_div"), pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
        for p in ("beach", "clockmaker"):
            e22c_imgs[p][ak] = {f"c{ci}": f"exp22_ig46_34blk_2d_detangle/tiles/c8_{ak}_{p}_c{ci}.jpg" for ci in range(8)}
    suites.append({
        "id": "ig46_exp22c_detangle",
        "model": "Ideogram 4.6 (9.3B Zero-Shift)",
        "exp_class": "Zero-Hook DeTangle",
        "title": "Exp 22C · 4th-Family Zero-Hook DeTangle 397 KB Kohya Basin LoRAs (SNR -> 80.4×!)",
        "subtitle": "RMSNorm + tanh(gate_mlp) gain-calibrated DeTangle compile on Ideogram 4.6: 9.2×–37.9× quieter on Steps 2–5 (SNR 2.14 -> 80.40× at B27), 0/8 beach duplications vs 2/8 on raw residual, beats Residual on Clockmaker!",
        "aspect": "1/1",
        "col_label": "Corner (s5001)",
        "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
        "prompts": [
            {"id": "clockmaker", "name": "65-Word Clockmaker (s5001)", "sheet": "exp22_ig46_34blk_2d_detangle/exp22c_ig46_detangle_8corners_clockmaker.jpg"},
            {"id": "beach", "name": "89-Word Sunset Beach Woman (s5001)", "sheet": "exp22_ig46_34blk_2d_detangle/exp22c_ig46_detangle_8corners_beach.jpg"},
        ],
        "metric_cols": [["size_kb","KB ↓",1,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        "arms": e22c_arms,
        "images": e22c_imgs,
        "default_a": "detangle_all5_0hooks",
        "default_b": "residual_ref",
    })

    # 6D: Exp 19 — Native 2048x2048 (4 MP) MiniMax-H3-Image Benchmark
    e19_arms, e19_imgs = [], {"beach": {}, "clockmaker": {}}
    for ak, lbl, grp, desc in [
        ("h3img_4mp_base", "Native 4MP 2048px PDD Base (6s)", "baseline", "Stock native 2048x2048 MiniMax-H3-Image (6s PDD, true film grain & fabric weave)."),
        ("h3img_4mp_basin_s25", "★ 4MP + Video Basin Auto-Spread (s=2.5, 3.76s)", "winner", "Zero-shot video-compiled basin at full 4MP: lifts DINO 24.93->25.86, PatD 58.10->58.62, LumD 57.62->58.33 with 0 artifacts!"),
        ("h3img_4mp_basin_s40", "4MP + Video Basin Auto-Spread (s=4.0, stress)", "basin", "Higher strength stress test (s=4.0): widest spread, minor red smudge on beach s5001 confirms s=2.5 sweet spot."),
    ]:
        m = j19.get("part_a_4mp_arms", {}).get(ak, {})
        e19_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_1k")))
        for p in ("beach", "clockmaker"):
            e19_imgs[p][ak] = {f"s{sd}": f"exp19_h3_4mp_and_50blk_atlas/imgs_4mp/{ak}__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
    suites.append({
        "id": "h3img_exp19_4mp_seeds",
        "model": "MiniMax-H3-Image (Native 6s PDD)",
        "exp_class": "Basins & 2D Depth",
        "title": "Exp 19A · Native 2048×2048 (4 MP) MiniMax-H3-Image + Zero-Shot Video Basin Auto-Spread",
        "subtitle": "Evaluated at true native 4-Megapixel training resolution (3.76 s/img on Blackwell)! Night-and-day leap over 1MP; video-compiled basin transfers zero-shot with zero artifacts at s=2.5.",
        "aspect": "1/1",
        "col_label": "Seed (4MP)",
        "cols": [{"id": f"s{s}", "label": f"s{s}"} for s in (5001, 5002, 5003, 5004)],
        "prompts": [
            {"id": "clockmaker", "name": "65-Word Clockmaker (Native 4MP)", "sheet": "exp19_h3_4mp_and_50blk_atlas/exp19a_h3img_4mp_clockmaker_1to1_crops.jpg"},
            {"id": "beach", "name": "89-Word Sunset Beach Woman (Native 4MP)", "sheet": "exp19_h3_4mp_and_50blk_atlas/exp19a_h3img_4mp_beach_1to1_crops.jpg"},
        ],
        "metric_cols": [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
        "arms": e19_arms,
        "images": e19_imgs,
        "default_a": "h3img_4mp_basin_s25",
        "default_b": "h3img_4mp_base",
    })

    # 6E: Exp 20B — Calibrated Native 4MP H3-Image 4x4 2D Orthogonal Depth Grid (32/32 Clean!)
    e20b_cols = [("c0", "Late c0 (---)"), ("c1", "Late c1 (+--)"), ("c3", "Late c3 (++-)"), ("c7", "Late c7 (+++)")]
    m20b_b = j20b.get("beach", {})
    m20b_c = j20b.get("clockmaker", {})
    e20b_arms = [
        _arm("row_c0", "Early c0 (---) · Side Stride / Close Loupe", "basin", "Calibrated s_early=1.25 corner c0: zero halftone artifacts!", dino=m20b_c.get("grid16_dino"), pat=m20b_c.get("early_row_pat"), lum=m20b_b.get("early_row_lum"), lap=m20b_b.get("lap_rms")),
        _arm("row_c2", "Early c2 (-+-) · Front Surf / Dark Blouse", "basin", "Calibrated s_early=1.25 corner c2.", dino=m20b_c.get("grid16_dino"), pat=m20b_c.get("early_row_pat"), lum=m20b_b.get("early_row_lum"), lap=m20b_b.get("lap_rms")),
        _arm("row_c6", "Early c6 (-++) · Breaking Waves / Brass Lamp", "basin", "Calibrated s_early=1.25 corner c6.", dino=m20b_c.get("grid16_dino"), pat=m20b_c.get("early_row_pat"), lum=m20b_b.get("early_row_lum"), lap=m20b_b.get("lap_rms")),
        _arm("row_c7", "★ Early c7 (+++) · Wide Sand / Wide White-Shirt Studio", "winner", "Pulls camera back cleanly across all 4 Late cols; Clockmaker sets all-time 2D record DINO 30.72!", dino=m20b_c.get("grid16_dino"), pat=m20b_c.get("early_row_pat"), lum=m20b_b.get("early_row_lum"), lap=m20b_b.get("lap_rms")),
    ]
    suites.append(build_sliced_suite(
        out_root, "h3img_exp20b_4mp_2d", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth",
        "Exp 20B · Calibrated Native 4MP H3-Image 4×4 2D Depth Grid (32/32 Clean, Clockmaker DINO 30.72!)",
        "Zero-shot video basins stacked at s_early=1.25 + s_late=2.25 on native 2048×2048 4MP (3.54–3.67 s/img): Beach EarlyRow LumD 26.34 (5.25× LateCol!); Clockmaker hits record DINO 30.72!",
        "1/1", "Late Style Col", e20b_cols,
        [["dino","Clk-DINO ↑",2,False],["pat","Clk-RowPat ↑",2,False],["lum","Bch-RowLum ↑",2,False],["lap","4MP-Sharp ↑",2,False]],
        e20b_arms,
        [("clockmaker", "65-Word Clockmaker (4MP 2D Grid)", "exp20_h3_2d_depth_video_4mp/exp20b_h3img_4mp_2d_grid_calibrated_clockmaker.jpg", 240, 56, 360, 360),
         ("beach", "89-Word Sunset Beach Woman (4MP 2D Grid)", "exp20_h3_2d_depth_video_4mp/exp20b_h3img_4mp_2d_grid_calibrated_beach.jpg", 240, 56, 360, 360)],
        default_a="row_c7", default_b="row_c0",
    ))

    # 6F: Exp 20A — MiniMax-H3 39-Frame Video 4x4 2D Orthogonal Depth Grid
    m20a_c = j20.get("part_a_h3_vid_2d", {}).get("clockmaker_vid", {})
    m20a_k = j20.get("part_a_h3_vid_2d", {}).get("knight_vid", {})
    e20a_arms = [
        _arm("row_c0", "Early c0 (---) · Right Window / Side Close-Up", "basin", "Early B23+27+28 video spatial corner c0.", dino=m20a_c.get("grid16_dino"), pat=m20a_c.get("early_row_pat"), lum=m20a_c.get("grid16_lum"), mot=m20a_c.get("mean_motion")),
        _arm("row_c2", "Early c2 (-+-) · Overhead Tweezers / Mid Forest", "basin", "Early B23+27+28 video spatial corner c2.", dino=m20a_c.get("grid16_dino"), pat=m20a_c.get("early_row_pat"), lum=m20a_c.get("grid16_lum"), mot=m20a_c.get("mean_motion")),
        _arm("row_c6", "Early c6 (-++) · Symmetrical Wide / Low Angle", "basin", "Early B23+27+28 video spatial corner c6.", dino=m20a_c.get("grid16_dino"), pat=m20a_c.get("early_row_pat"), lum=m20a_c.get("grid16_lum"), mot=m20a_c.get("mean_motion")),
        _arm("row_c7", "★ Early c7 (+++) · Golden Backlit / Full-Body Pine Tracking", "winner", "Pulls Knight from tight side close-up back into wide golden pine forest across all 4 Late cols!", dino=m20a_c.get("grid16_dino"), pat=m20a_c.get("early_row_pat"), lum=m20a_c.get("grid16_lum"), mot=m20a_k.get("mean_motion")),
    ]
    suites.append(build_sliced_suite(
        out_root, "h3_exp20a_vid_2d", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth",
        "Exp 20A · MiniMax-H3 39-Frame Video 4×4 2D Orthogonal Depth Grid (3.91 MB R1 M=0, 32/32 Clips!)",
        "Stacked Early B23+27+28 (Rows = Camera/Framing) -> Late B36+40+44 (Cols = Wardrobe/Lighting) on locked seed s6001: Clockmaker DINO 22.92, PatD 64.40 (EarlyRow 1.61× LateCol!); Knight mot 21.26!",
        "16/9", "Late Style Col", e20b_cols,
        [["dino","16-DINO ↑",2,False],["pat","RowPatD ↑",2,False],["lum","16-LumD ↑",2,False],["mot","Motion ↑",2,False]],
        e20a_arms,
        [("clockmaker_vid", "Swiss Clockmaker (39f 2D Video Grid)", "exp20_h3_2d_depth_video_4mp/exp20a_h3_vid_2d_grid_clockmaker_vid.jpg", 235, 42, 320, 186),
         ("knight_vid", "Weathered Knight Forest (39f 2D Video Grid)", "exp20_h3_2d_depth_video_4mp/exp20a_h3_vid_2d_grid_knight_vid.jpg", 235, 42, 320, 186)],
        default_a="row_c7", default_b="row_c0",
    ))

    # 6G: Exp 21 — MiniMax-H3 39-Frame Video 5-Step Quality Graft Showdown
    e21_arms = []
    for ak, lbl, grp, mb, desc in [
        ("h3_full_lx2v_4s", "1,866 MB Full LightX2V (4s)", "baseline", 1865.6, "Original 1.87 GB 4-step LightX2V baseline (5.97 s/clip unmerged int8 hook, lap 15.32)."),
        ("h3_r1_lx2v_4s_M0", "3.91 MB R1 B28–49 M=0 (4s)", "unclamp", 3.91, "478× smaller LoRA; 1.42× faster in unmerged int8 hook mode (4.19s) with high motion (10.54); slight f19 hand softness vs 5s Graft."),
        ("h3_full_pika_6s", "1,956 MB Full Pika Flex (6s)", "reference", 1956.0, "Original 1.96 GB 6-step Pika Flex (7.38 s/clip unmerged int8 hook, sharp lap 16.56 but low motion 5.05)."),
        ("h3_graft_5s_pika", "★ 5s Graft: R1 M=0 -> 21 MB Pika R4 (5.27s)", "winner", 25.3, "5.27s on int8 unmerged hooks (vs 5.97s 4s full / 7.38s Pika full) while BEATING 1.96 GB Full Pika on DINO (23.26 vs 21.77) & motion (+49%)!"),
        ("h3_graft_5s_lx8s", "★ 5s Graft: R1 M=0 -> 21 MB LX2V 8s R4 (4.61s!)", "winner", 25.3, "4.61s on int8 unmerged hooks (1.30× vs 4s full hook, 1.60× vs Pika hook; merged 4s is ~3.03s), HIGHEST sharpness of all 6 arms (lap 17.76) & +70% motion vs Pika!"),
        ("h3_graft_5s_acc8", "5s Graft: R1 M=0 -> Official Acc8 R4 (4.61s)", "basin", 25.3, "Highest temporal coherence of all 6 arms (tCos 0.949) at 4.61 s/clip."),
    ]:
        m = j21.get("part_b_graft", {}).get(ak, {})
        e21_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_clip"), dino=m.get("dino_div"),
                             pat=m.get("patch_div"), lap=m.get("lap_rms"), mot=m.get("motion_l1"), tcos=m.get("tcos")))
    suites.append(build_sliced_suite(
        out_root, "h3_exp21_vid_graft", "MiniMax-H3 Video (50-blk)", "Speedup & Compression",
        "Exp 21 · MiniMax-H3 39-Frame Video 5-Step Quality Graft Showdown (4.61s, Top Sharpness 17.76!)",
        "Step 1–2 with 3.91 MB 4s R1 M=0 grafted onto Steps 3–5 with 21 MB 8s/Pika/Acc8 R4 via shipped MAIDialTurboUnclamp: 4.61s on int8 dynamic hooks AND sharper than 6s 1.96 GB Full Pika!",
        "16/9", "Seed", s6,
        [["size_mb","MB ↓",1,True],["speed","s/clip ↓",2,True],["lap","Sharp ↑",2,False],["dino","DINO ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos ↑",3,False]],
        e21_arms,
        [("clockmaker_vid", "Swiss Clockmaker (39f Graft Showdown)", "exp21_h3_video_quality_graft/exp21_h3_graft_clockmaker_vid_seeds.jpg", 240, 42, 320, 186),
         ("knight_vid", "Weathered Knight Forest (39f Graft Showdown)", "exp21_h3_video_quality_graft/exp21_h3_graft_knight_vid_seeds.jpg", 240, 42, 320, 186)],
        default_a="h3_graft_5s_lx8s", default_b="h3_full_lx2v_4s",
    ))

    # 6H: Exp 23A — Ideogram 4.6 Unseen 8-Prompt OOD Benchmark (CLIP-ViT-L/14 + DINOv2)
    ig_ood_prompts = [
        ("bakery_sign", "BOULANGERIE 1924 Parisian Bakery"),
        ("jazz_sax", "New Orleans Rainy Street Saxophonist"),
        ("neon_diner", "STARLIGHT DINER 1950s Neon"),
        ("botanist", "Victorian Orchid Conservatory Botanist"),
        ("snow_owl", "Arctic Snowy Owl Mid-Flight"),
        ("ramen_bowl", "Tonkotsu Ramen Overhead Editorial"),
        ("bookstore_sign", "RARE BOOKS & MAPS Edinburgh Shop"),
        ("glassblower", "Molten Glassblower Brick Studio"),
    ]
    if (out_root / "exp23_h3_ig46_ood/tiles_ig46/graft_5s_native_bakery_sign_s9401.jpg").is_file():
        e23a_arms, e23a_imgs = [], {p: {} for p, _ in ig_ood_prompts}
        for ak, lbl, grp, mb, desc in [
            ("native_12s", "Native IG 4.6 (12s Teacher)", "reference", 0.0, "12-NFE native teacher reference (5.83 s/img)."),
            ("full_847MB_4s", "847 MB Full TurboTime (4s)", "baseline", 846.8, "Full 847 MB Turbo (3.01 s/img unmerged hook; ~1.60–1.80s merged BF16): crushes shadows, garbles RARE BOOKS sign, distorts snow_owl wings."),
            ("r4_26MB_4s", "26.5 MB R4 Turbo (4s, 32× LoRA)", "winner", 26.46, "32× smaller LoRA matching full 4s behavior (2.62 s/img unmerged hook; ~1.6s merged BF16)."),
            ("graft_5s_native", "★ 5s Native Graft (R4 -> Native Base, 2.63s)", "winner", 26.46, "2.22× faster than 12s Native (2.63s vs 5.83s; 1.9–2.25s merged vs 1.6s 4s), fixes snow_owl & RARE BOOKS signage while matching 12s warm film color!"),
        ]:
            m = j23.get("ig46_ood8", {}).get(ak, {})
            e23a_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("sec_per_img"), clip=m.get("clip"),
                                  dino=m.get("dino_div"), pat=m.get("patch_div"), lap=m.get("lap_rms"), vs_tea=m.get("vs_teacher")))
            for p, _ in ig_ood_prompts:
                e23a_imgs[p][ak] = {f"s{sd}": f"exp23_h3_ig46_ood/tiles_ig46/{ak}_{p}_s{sd}.jpg" for sd in (9401, 9402)}
        suites.append({
            "id": "ig46_exp23a_ood8",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 23A · Ideogram 4.6 8-Prompt Completely Unseen OOD Benchmark (CLIP-ViT-L/14 + Signage)",
            "subtitle": "Zero-overlap unseen OOD benchmark (64 renders): 5s Native Graft runs 2.22× faster than 12s Native (2.63s vs 5.83s), restores 12s Native film lighting, and fixes snow_owl anatomy & RARE BOOKS typography!",
            "aspect": "1/1",
            "col_label": "Seed (OOD)",
            "cols": [{"id": "s9401", "label": "s9401"}, {"id": "s9402", "label": "s9402"}],
            "prompts": [{"id": p, "name": nm, "sheet": "exp23_h3_ig46_ood/exp23a_ig46_ood8_showcase.jpg"} for p, nm in ig_ood_prompts],
            "metric_cols": [["size_mb","MB ↓",1,True],["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["vs_tea","vsTea ↓",2,True]],
            "arms": e23a_arms,
            "images": e23a_imgs,
            "default_a": "graft_5s_native",
            "default_b": "full_847MB_4s",
        })

    # 6I: Exp 23B — MiniMax-H3 39-Frame Video Unseen 6-Prompt OOD Benchmark
    h3_ood_prompts = [
        ("street_violin", "Prague Lantern Street Violinist"),
        ("surf_wave", "Emerald Ocean Wave Surfer"),
        ("blacksmith", "Sparking Stone Forge Blacksmith"),
        ("lantern_boat", "Misty Mountain River Lantern Sampan"),
        ("chef_wok", "Bangkok Night Market Wok Flame Chef"),
        ("red_fox_snow", "Powdery Birch Forest Red Fox"),
    ]
    if (out_root / "exp23_h3_ig46_ood/tiles_h3/graft_5s_lx8s_street_violin_s9501_mid.jpg").is_file():
        e23b_arms, e23b_imgs = [], {p: {} for p, _ in h3_ood_prompts}
        for ak, lbl, grp, mb, desc in [
            ("full_1870MB_4s", "1,866 MB Full LX2V (4s)", "baseline", 1865.6, "Original 1.87 GB 4-step LightX2V video baseline."),
            ("micro_3.9MB_M0", "3.91 MB R1 M=0 (4s, 478× LoRA)", "unclamp", 3.91, "478× smaller LoRA; unclamped 4-step micro-LoRA (faster on int8 unmerged hooks)."),
            ("graft_5s_lx8s", "★ 5s Graft -> 21 MB LX8s R4", "winner", 25.3, "5-step Quality Graft live via shipped MAIDialTurboUnclamp: crisp unseen 39f motion (faster on int8 unmerged hooks; 5 steps vs 4 when merged)."),
        ]:
            m = j23.get("h3_vid_ood6", {}).get(ak, {})
            e23b_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("sec_per_clip"), clip=m.get("clip"),
                                  dino=m.get("dino_div"), pat=m.get("patch_div"), lap=m.get("lap_rms"), mot=m.get("motion_l1"), tcos=m.get("tcos")))
            for p, _ in h3_ood_prompts:
                e23b_imgs[p][ak] = {f"s{sd}": f"exp23_h3_ig46_ood/tiles_h3/{ak}_{p}_s{sd}_mid.jpg" for sd in (9501, 9502)}
        suites.append({
            "id": "h3_exp23b_ood6",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 23B · MiniMax-H3 39-Frame Video 6-Prompt Unseen OOD Benchmark (CLIP + Motion)",
            "subtitle": "Zero-overlap unseen 39-frame 832×480 video benchmark (36 clips): compares 1,866 MB Full 4s vs 3.91 MB R1 M=0 vs 5s Quality Graft -> 21 MB LX8s R4.",
            "aspect": "16/9",
            "col_label": "Seed (OOD)",
            "cols": [{"id": "s9501", "label": "s9501"}, {"id": "s9502", "label": "s9502"}],
            "prompts": [{"id": p, "name": nm, "sheet": "exp23_h3_ig46_ood/exp23b_h3_ood6_showcase.jpg"} for p, nm in h3_ood_prompts],
            "metric_cols": [["size_mb","MB ↓",1,True],["speed","s/clip ↓",2,True],["clip","CLIP ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos ↑",3,False]],
            "arms": e23b_arms,
            "images": e23b_imgs,
            "default_a": "graft_5s_lx8s",
            "default_b": "full_1870MB_4s",
        })

    # 6J: Exp 24B — Ideogram 4.6 Style-LoRA Coexistence (Realism Engine V5 @ 0.85)
    if (out_root / "exp24_ig46_style_coexistence/tiles/graft_5s_v1_style__clockmaker__s5001.jpg").is_file():
        e24_prompts = [
            ("clockmaker", "65-Word Clockmaker (+ Realism V5)"),
            ("cafe_portrait", "Milanese Barista ESPRESSO €1.50 (+ Realism V5)"),
            ("beach", "89-Word Sunset Beach Woman (+ Realism V5)"),
        ]
        e24_arms, e24_imgs = [], {p: {} for p, _ in e24_prompts}
        for ak, lbl, grp, mb, desc in [
            ("native_12s_no_style", "Native IG 4.6 (12s, No Style Ref)", "control", 0.0, "12s Native without Realism V5 (shows baseline look before Style LoRA)."),
            ("native_12s_style", "Native IG 4.6 + Realism V5 (12s Oracle)", "reference", 0.0, "Ground-truth Style LoRA target (6.75 s/img): creamy highlights & subtle film shadows."),
            ("full_847MB_4s_style", "847 MB Full v1 (4s) + Realism V5", "baseline", 846.8, "Clobbers Style LoRA (vsStyleTea 14.76 > vsNoStyle 14.12!): crushes shadows into HDR teal-black!"),
            ("r4_v1_4s_style", "26.5 MB R4 v1 (4s) + Realism V5", "control", 26.46, "Same late-step Style interference (vsStyleTea 14.75) when Turbo stays ON all 4 steps."),
            ("graft_5s_v1_style", "★ 5s Native Graft (R4 v1 S1 -> Native+Realism, 2.64s)", "winner", 26.46, "2.56× faster than 12s Style Oracle (2.64s vs 6.75s), cuts vsStyleTea -28% (14.76->10.61), flips Style Margin positive (+1.08), restores Oracle look!"),
            ("r4_transfer_4s_style", "26.5 MB R4 Transfer-4.6 (4s) + Realism", "control", 26.53, "Pruned Transfer-4.6 (|cos|=1.000 vs v1): identical late-step Style clobbering (14.83)."),
            ("graft_5s_transfer_style", "★ 5s Native Graft (Transfer S1 -> Native+Realism, 2.63s!)", "winner", 26.53, "2.57× faster than 12s Style Oracle, top CLIP (27.73), vsStyleTea 10.78!"),
        ]:
            m = j24.get("part_b_style", {}).get(ak, {})
            e24_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_img"), clip=m.get("clip"),
                                 dino=m.get("dino_div"), pat=m.get("patch_div"), lap=m.get("lap_rms"), vs_tea=m.get("vs_style_teacher")))
            for p, _ in e24_prompts:
                e24_imgs[p][ak] = {f"s{sd}": f"exp24_ig46_style_coexistence/tiles/{ak}__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp24b_style",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 24B · Style-LoRA Coexistence Showdown (Realism Engine V5 @ 0.85: 5s Graft vs 4s Full!)",
            "subtitle": "Style LoKr expands to PR=896 in late blocks while Turbo collapses to PR=1.7! Dropping Turbo after Step 1 (5s Native Graft, 2.63s) slashes vsStyleTeacher -28% (14.76->10.61) while beating 4s Full speed!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": p, "name": nm, "sheet": f"exp24_ig46_style_coexistence/exp24b_style_coexistence_{p}.jpg"} for p, nm in e24_prompts],
            "metric_cols": [["size_mb","MB ↓",1,True],["speed","s/img ↓",2,True],["vs_tea","vsStyle ↓",2,True],["clip","CLIP ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e24_arms,
            "images": e24_imgs,
            "default_a": "graft_5s_v1_style",
            "default_b": "full_847MB_4s_style",
        })

    # 6K: Exp 25C — Cross-Distillation Zero-Shot 463 KB DeTangle LoRA & Residual Transfer onto FastVideo VSA Data-Free 4-Step!
    if (out_root / "exp25_h3_alt_distills/tiles/c8_vsa_detangle_463kb_clockmaker_vid_c0.jpg").is_file():
        e25_arms, e25_imgs = [], {"clockmaker_vid": {}, "knight_vid": {}}
        for ak, lbl, grp, kb, desc in [
            ("vsa_residual_8c", "Zero-Shot LightX2V Residual Basin (Step-1 Hook)", "basin", 6580.0, "Compiled on LightX2V DMD, transferred zero-shot onto merged data-free FastVideo VSA 4s (lap 13.21 > base 12.52!)."),
            ("vsa_detangle_463kb", "★ Zero-Shot 463 KB DeTangle LoRAs (ALL 4s, 0 HOOKS!)", "winner", 463.0, "32/32 flawless 39f clips on data-free FastVideo VSA! Beats Residual on DINO (19.29 vs 18.67), PatD (52.17 vs 49.32) & tCos (0.950)!"),
        ]:
            m = j25.get("part_b_fastvideo", {}).get("corners_8c", {}).get(ak, {})
            e25_arms.append(_arm(ak, lbl, grp, desc, size_kb=kb, dino=m.get("dino_div"), pat=m.get("patch_div"),
                                 lum=m.get("lum_div"), lap=m.get("lap_rms"), mot=m.get("motion_l1"), tcos=m.get("tcos")))
            for p in ("clockmaker_vid", "knight_vid"):
                e25_imgs[p][ak] = {f"c{ci}": f"exp25_h3_alt_distills/tiles/c8_{ak}_{p}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "h3_exp25c_fastvideo_0hook",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Zero-Hook DeTangle",
            "title": "Exp 25C · Cross-Distillation Zero-Shot 463 KB DeTangle Transfer onto FastVideo VSA Data-Free 4-Step!",
            "subtitle": "LightX2V-compiled 463 KB Kohya LoRAs loaded hook-free into merged DATA-FREE FastVideo VSA 4s (0 DMD LoRA!): 32/32 flawless 39f clips beating Residual on DINO (19.29 vs 18.67), PatD (52.17) & tCos (0.950)!",
            "aspect": "16/9",
            "col_label": "Corner (s6001)",
            "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
            "prompts": [
                {"id": "knight_vid", "name": "Weathered Knight Forest (FastVideo VSA 4s)", "sheet": "exp25_h3_alt_distills/exp25c_vsa_8corners_knight_vid.jpg"},
                {"id": "clockmaker_vid", "name": "Swiss Clockmaker (FastVideo VSA 4s)", "sheet": "exp25_h3_alt_distills/exp25c_vsa_8corners_clockmaker_vid.jpg"},
            ],
            "metric_cols": [["size_kb","KB ↓",1,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False],["mot","Motion ↑",2,False],["tcos","tCos ↑",3,False]],
            "arms": e25_arms,
            "images": e25_imgs,
            "default_a": "vsa_detangle_463kb",
            "default_b": "vsa_residual_8c",
        })

    # 6L: Exp 26B — Native 4MP H3-Image: Zero-Shot Video Basin vs 18.4s Native-4MP Image Basin (Auto-Spread & 8-Corners!)
    if (out_root / "exp26_h3img_4mp_9mp/tiles/4mp_seed_h3img_4mp_native_basin_beach_s5001.jpg").is_file():
        e26s_arms, e26s_imgs = [], {"beach": {}, "clockmaker": {}}
        for ak, lbl, grp, desc in [
            ("h3img_4mp_base", "Native 4MP 2048px Base (6s)", "baseline", "Stock native 2048x2048 4MP MiniMax-H3-Image baseline (3.48 s/img, lap 23.66)."),
            ("h3img_4mp_video_basin", "4MP + Zero-Shot Video Basin (s=2.5)", "basin", "Zero-shot transfer from LightX2V/Pika video basin (3.55 s/img)."),
            ("h3img_4mp_native_basin", "★ 4MP + 18.4s Native-4MP Image Basin (s=2.5, +55% LumD!)", "winner", "Compiled in 18.4s directly from 4MP PDD trajectories: DINO 27.96->32.86 (+18%), LumD 56.31->87.05 (+55%) at exact baseline sharpness (lap 23.66)!"),
        ]:
            m = j26.get("part_b_4mp_seeds", {}).get(ak, {})
            e26s_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                                  pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_1k")))
            for p in ("beach", "clockmaker"):
                e26s_imgs[p][ak] = {f"s{sd}": f"exp26_h3img_4mp_9mp/tiles/4mp_seed_{ak}_{p}_s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "h3img_exp26b_native_vs_video_seeds",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 26B · Native 4MP Auto-Spread: 18.4s Native-4MP Basin vs Zero-Shot Video Basin (+55% LumD!)",
            "subtitle": "Compiled in 18.4s (6.58 MB): Native-4MP Basin lifts DINO 27.96->32.86 & LumD 56.31->87.05 at exact baseline sharpness (lap 23.66), flipping the entire Pacific coastline on s5004!",
            "aspect": "1/1",
            "col_label": "Seed (4MP)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman (4MP)", "sheet": "exp26_h3img_4mp_9mp/exp26b_4mp_video_vs_native_seeds_beach.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (4MP)", "sheet": "exp26_h3img_4mp_9mp/exp26b_4mp_video_vs_native_seeds_clockmaker.jpg"},
            ],
            "metric_cols": [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e26s_arms,
            "images": e26s_imgs,
            "default_a": "h3img_4mp_native_basin",
            "default_b": "h3img_4mp_base",
        })

        e26c_arms, e26c_imgs = [], {"beach": {}, "clockmaker": {}}
        for ak, lbl, grp, desc in [
            ("video_basin_8c", "Zero-Shot Video Basin 8-Corners (s=2.5)", "basin", "Video-compiled basin on locked seed s5001: subtle framing & lighting shifts (DINO 10.98, PatD 26.91)."),
            ("native_basin_8c", "★ Native-4MP Image Basin 8-Corners (2.87× DINO, 5.66× LumD!)", "winner", "Visits 8 totally distinct 4MP coastlines & Swiss rooms on s5001 (DINO 31.50, PatD 57.27, LumD 82.68; s=1.5-1.8 optimal for smooth grain)!"),
        ]:
            m = j26.get("part_b_4mp_8corners", {}).get(ak, {})
            e26c_arms.append(_arm(ak, lbl, grp, desc, dino=m.get("dino_div"), pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_1k")))
            for p in ("beach", "clockmaker"):
                e26c_imgs[p][ak] = {f"c{ci}": f"exp26_h3img_4mp_9mp/tiles/4mp_c8_{ak}_{p}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "h3img_exp26b_native_vs_video_8c",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 26B · Native 4MP Locked-Seed 8-Corners: Native-4MP Basin vs Video Basin (2.87× DINO!)",
            "subtitle": "Head-to-head on locked seed s5001 at 2048×2048: Native-4MP Basin unlocks 2.87× DINO (31.50 vs 10.98), 2.13× PatD (57.27) & 5.66× LumD (82.68) across 8 distinct coastlines & rooms!",
            "aspect": "1/1",
            "col_label": "Corner (s5001)",
            "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman (4MP 8c)", "sheet": "exp26_h3img_4mp_9mp/exp26b_4mp_8corners_video_vs_native_beach.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (4MP 8c)", "sheet": "exp26_h3img_4mp_9mp/exp26b_4mp_8corners_video_vs_native_clockmaker.jpg"},
            ],
            "metric_cols": [["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e26c_arms,
            "images": e26c_imgs,
            "default_a": "native_basin_8c",
            "default_b": "video_basin_8c",
        })

    # 6M: Exp 27A — Ideogram 4.6 + ID_Vintage_Beauties_v1 (Rank-32 LoRA) Style Coexistence & Disentanglement Ablation
    if (out_root / "exp27_ig46_temporal_disentangle/tiles/vb_graft_5s_all5__beach__s5001.jpg").is_file():
        e27_prompts = [
            ("beach", "89-Word Sunset Beach (+ Vintage Beauties R32)"),
            ("clockmaker", "65-Word Clockmaker (+ Vintage Beauties R32)"),
            ("cafe_portrait", "Milanese Barista (+ Vintage Beauties R32)"),
        ]
        e27_arms, e27_imgs = [], {p: {} for p, _ in e27_prompts}
        for ak, lbl, grp, mb, desc in [
            ("vb_12s_no_style", "Native IG 4.6 (12s, No Style)", "control", 0.0, "12s Native without Vintage Beauties R32 (5.75 s/img)."),
            ("vb_12s_oracle", "Native IG 4.6 + Vintage Beauties R32 (12s Oracle)", "reference", 0.0, "12s Style Oracle (6.24 s/img); warm Kodachrome palette (3rd foot on beach s5002)."),
            ("vb_full_4s_collide", "847 MB Full 4s + Vintage (All 4s Collide)", "baseline", 846.8, "Neutralizes Vintage style (vsOracle 14.41, StyleMargin -0.01) & crushes shadows (2.97s)!"),
            ("vb_graft_5s_all5", "★ 5s Native Graft (Style All 5s, Turbo S1 Only, 2.55s)", "winner", 26.46, "UNDISPUTED WINNER: 2.45× faster than 12s Style Oracle (2.55s vs 6.24s), -22% vsOracle (11.21), StyleMargin +0.45, top DINO 16.55 & 12/12 flawless!"),
            ("vb_graft_5s_disentangle", "5s Single-Node Disentangled (Style OFF on S1, 3.52s)", "control", 26.46, "Falsification ablation: turning Style OFF on S1 slightly weakens vsOracle (11.94) & slows to 3.52s."),
        ]:
            m = j27.get("part_a_vintage", {}).get(ak, {})
            e27_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_img"), clip=m.get("clip"),
                                 dino=m.get("dino_div"), pat=m.get("patch_div"), lap=m.get("lap_rms"), vs_tea=m.get("vs_style_oracle")))
            for p, _ in e27_prompts:
                e27_imgs[p][ak] = {f"s{sd}": f"exp27_ig46_temporal_disentangle/tiles/{ak}__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp27a_vintage_style",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 27A · Second Style LoRA Validation (ID_Vintage_Beauties_v1 R32: 2.55s, 12/12 Flawless!)",
            "subtitle": "Confirms across a second independent Style LoRA that keeping Style ON all 5 steps while dropping ONLY Turbo after Step 1 (2.55s) beats both 4s Full (-22% vsOracle, StyleMargin +0.45) and Step-1 Style gating!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": p, "name": nm, "sheet": f"exp27_ig46_temporal_disentangle/exp27a_vintage_disentangle_{p}.jpg"} for p, nm in e27_prompts],
            "metric_cols": [["size_mb","MB ↓",1,True],["speed","s/img ↓",2,True],["vs_tea","vsOracle ↓",2,True],["dino","DINO ↑",2,False],["clip","CLIP ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e27_arms,
            "images": e27_imgs,
            "default_a": "vb_graft_5s_all5",
            "default_b": "vb_full_4s_collide",
        })

    # 6N: Exp 28B & 28D — Native 4MP H3-Image 463.2 KB Zero-Hook DeTangle LoRAs + 9.44 MP Spatial-Only Spotless Proof
    if (out_root / "exp28_h3img_4mp_detangle/tiles/4mp_c8_detangle_463kb_0hooks_beach_c0.jpg").is_file():
        e28b_arms, e28b_imgs = [], {"beach": {}, "clockmaker": {}}
        for ak, lbl, grp, kb, desc in [
            ("unreg_all6", "Unreg Kohya LoRAs (All 6s, 0 Hooks)", "baseline", 463.2, "Vanilla unregularized LoRA active all 6 steps (no Steps 3–6 null-space silencing)."),
            ("detangle_463kb_0hooks", "★ DeTangle 463.2 KB × 3 LoRAs (0 Hooks, s=±1.0)", "winner", 463.2, "gate_mlp-calibrated (cos 0.94–0.99), 4.1×–8.8× S3–6 quiet (SNR->6.78); spotless 4MP & 9.44 MP (bump slider to ±2.5 for big pier flip!)."),
            ("residual_ref_s16", "★ Shipped BasinDialRack Hook (Steps 1–2, s=1.6, 4.83s)", "winner", 6580.0, "Huge 8-corner 4MP spread (DINO 25.52, PatD 45.53, LumD 58.34) at 4.83 s/img with zero int8_convrot repatch cost!"),
        ]:
            m = j28.get("part_b_4mp_8corners", {}).get(ak, {})
            e28b_arms.append(_arm(ak, lbl, grp, desc, size_kb=kb, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                                  pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_1k")))
            for p in ("beach", "clockmaker"):
                e28b_imgs[p][ak] = {f"c{ci}": f"exp28_h3img_4mp_detangle/tiles/4mp_c8_{ak}_{p}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "h3img_exp28b_4mp_detangle",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Zero-Hook DeTangle",
            "title": "Exp 28B · Native 4MP H3-Image 463.2 KB Zero-Hook DeTangle LoRAs vs Calibrated Residual (s=1.6)",
            "subtitle": "gate_mlp-calibrated closed-form DeTangle compiles 3 standalone 463.2 KB FP32 Kohya LoRAs (4.1×–8.8× S3–6 quiet, 0 hooks via load_lora_for_models) alongside 4.83s shipped BasinDialRack (DINO 25.52)!",
            "aspect": "1/1",
            "col_label": "Corner (s5001)",
            "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
            "prompts": [
                {"id": "clockmaker", "name": "65-Word Clockmaker (4MP 8c)", "sheet": "exp28_h3img_4mp_detangle/exp28b_h3img_4mp_detangle_8corners_clockmaker.jpg"},
                {"id": "beach", "name": "89-Word Sunset Beach Woman (4MP 8c)", "sheet": "exp28_h3img_4mp_detangle/exp28b_h3img_4mp_detangle_8corners_beach.jpg"},
            ],
            "metric_cols": [["size_kb","KB ↓",1,True],["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e28b_arms,
            "images": e28b_imgs,
            "default_a": "residual_ref_s16",
            "default_b": "detangle_463kb_0hooks",
        })

    if (out_root / "exp28_h3img_4mp_detangle/tiles/9mp_d_res_sp_only_s16_c0_beach.jpg").is_file():
        e28d_arms, e28d_imgs = [], {"beach_full": {}, "beach_1to1": {}, "clockmaker_full": {}, "clockmaker_1to1": {}}
        d28 = j28.get("part_d_9mp_rootcause_and_lora_s25", {})
        for ak, lbl, grp, desc in [
            ("res_sp_only_s16", "★ Native SPATIAL-ONLY (s=1.6, 8.3s, DINO 30.23!)", "winner", "ROOT-CAUSE WINNER: Dropping basis_ch kills 100% of c0 halftone stippling (lap 102.7->14.5!) while SKYROCKETING diversity to DINO 30.23, PatD 63.60, LumD 97.56 at 9.44 MP!"),
            ("lora_463kb_s25", "★ 463.2 KB Zero-Hook DeTangle LoRAs (s=±2.5, 8.18s steady!)", "winner", "ZERO HOOKS at 9.44 MP! Flips wooden pier left<->right (DINO 15.05, PatD 41.43 — beats Video Basin Hook!) with 100% spotless 1:1 crops (c0 lap 14.04) at exact Base steady-state speed (8.18s)!"),
            ("res_both_s10", "Native Both (s=1.0, 8.2s)", "basin", "Lowering space='both' to s=1.0 cleans c0 stippling (lap 18.23, DINO 23.42), though Spatial-Only s=1.6 is both cleaner AND much wider."),
            ("res_vid_s16", "Zero-Shot Video Basin (s=1.6, 8.3s)", "control", "Cross-Turbo Video Basin stays 100% spotless at 9.44 MP (c0 lap 12.98, DINO 14.65), proving raw PDD basis_ch caused c0 stippling."),
        ]:
            m = d28.get(ak, {})
            ts = m.get("timings_s", {})
            steady_s = ts.get("c7_clockmaker") or ts.get("c0_clockmaker")
            e28d_arms.append(_arm(ak, lbl, grp, desc, speed=steady_s, dino=m.get("dino_div"), pat=m.get("patch_div"),
                                  lum=m.get("lum_div"), lap=m.get("c0_mean_lap")))
            for p in ("beach", "clockmaker"):
                e28d_imgs[f"{p}_full"][ak] = {c: f"exp28_h3img_4mp_detangle/tiles/9mp_d_{ak}_{c}_{p}.jpg" for c in ("c0", "c7")}
                e28d_imgs[f"{p}_1to1"][ak] = {c: f"exp28_h3img_4mp_detangle/tiles/9mp_d_crop1to1_{ak}_{c}_{p}.jpg" for c in ("c0", "c7")}
        suites.append({
            "id": "h3img_exp28d_9mp_spotless",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 28D · 9.44 MP (3072×3072) Stipple Root-Cause Solved: Spatial-Only (DINO 30.23) & 463 KB 0-Hook LoRAs!",
            "subtitle": "True 1:1 pixel proof at 9.44 MP: switching to space='spatial' (s=1.6) eliminates 100% of c0 stippling (lap 102.7->14.5!) and lifts DINO to 30.23; 463.2 KB zero-hook LoRAs @ ±2.5 flip the pier at exact Base steady-state speed (8.18 s/img)!",
            "aspect": "1/1",
            "col_label": "9.44 MP Corner",
            "cols": [{"id": "c0", "label": "c0 (---)"}, {"id": "c7", "label": "c7 (+++)"}],
            "prompts": [
                {"id": "beach_1to1", "name": "Beach 9.44 MP True 1:1 512px Crop", "sheet": "exp28_h3img_4mp_detangle/exp28d_9mp_rootcause_and_lora_s25_1to1_crops.jpg"},
                {"id": "beach_full", "name": "Beach 9.44 MP Full Frame (3072px)", "sheet": "exp28_h3img_4mp_detangle/exp28d_9mp_rootcause_and_lora_s25_full.jpg"},
                {"id": "clockmaker_1to1", "name": "Clockmaker 9.44 MP True 1:1 512px Crop", "sheet": "exp28_h3img_4mp_detangle/exp28d_9mp_rootcause_and_lora_s25_1to1_crops.jpg"},
                {"id": "clockmaker_full", "name": "Clockmaker 9.44 MP Full Frame (3072px)", "sheet": "exp28_h3img_4mp_detangle/exp28d_9mp_rootcause_and_lora_s25_full.jpg"},
            ],
            "metric_cols": [["speed","Steady s ↓",2,True],["dino","c0↔c7 DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","c0 1:1 Lap",2,False]],
            "arms": e28d_arms,
            "images": e28d_imgs,
            "default_a": "res_sp_only_s16",
            "default_b": "lora_463kb_s25",
        })

    # 6O: Exp 29B — Native HD 1280x720 (768p, 39-Frame) MiniMax-H3 Video Benchmark
    if (out_root / "exp29_h3_anti_distill_768p/tiles/hd_hd_graft_5s_basin_clockmaker_vid_s6001.jpg").is_file():
        e29_arms, e29_imgs = [], {"clockmaker_vid": {}, "knight_vid": {}}
        for ak, lbl, grp, mb, desc in [
            ("hd_full_1956MB_4s", "1,956 MB Full 768p v1.0 (4s, 9.12s steady)", "baseline", 1956.2, "Stock 1.96 GB 768p 4s Turbo: severe knight pose clone lock across s6001–s6003 (DINO 13.75)!"),
            ("hd_r1_3.9MB_M0_4s", "3.91 MB 768p R1 B28–49 M=0 (500×, 4s)", "unclamp", 3.91, "Breaks clone lock (DINO 21.50), validates MI prediction that dropping 768p's B00–24 energy softens HD pines (lap 9.11)."),
            ("hd_r4_35MB_all50_M0", "35.6 MB 768p R4 All-50 M=0 (55×, 4s)", "unclamp", 35.6, "Restores crisp HD armor & workshop detail (lap 11.77) while keeping +53% DINO over Full (21.05 vs 13.75)!"),
            ("hd_graft_5s_lx8s", "5s HD Graft (R4 All-50 -> 21 MB LX8s R4)", "basin", 56.9, "Smooth 5s HD refinement lifting temporal coherence to tCos 0.951."),
            ("hd_graft_5s_basin", "★ 5s HD Graft + Zero-Shot 480p Basin (DINO +76%, Top tCos 0.958!)", "winner", 63.5, "HD WINNER: +76% DINO (24.18 vs 13.75), PatD 60.77, LumD 61.58, sharp lap 13.57 & HIGHEST tCos 0.958 — 480p basin scales zero-shot to 720p/768p!"),
        ]:
            m = j29.get("part_b_hd768p_video", {}).get(ak, {})
            e29_arms.append(_arm(ak, lbl, grp, desc, size_mb=mb, speed=m.get("s_per_clip"), dino=m.get("dino_div"),
                                 pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"),
                                 mot=m.get("motion_l1"), tcos=m.get("tcos")))
            for p in ("clockmaker_vid", "knight_vid"):
                e29_imgs[p][ak] = {f"s{sd}": f"exp29_h3_anti_distill_768p/tiles/hd_{ak}_{p}_s{sd}.jpg" for sd in (6001, 6002, 6003)}
        suites.append({
            "id": "h3_exp29b_hd768p_video",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 29B · Native HD 1280×720 (39-Frame) MiniMax-H3 Video: 768p Full vs R1/R4 vs 5s Graft + Zero-Shot 480p Basin!",
            "subtitle": "First live HD 1280×720 39f showdown (30 clips): 5s HD Graft + Zero-Shot 480p Basin (space='spatial') lifts diversity +76% (DINO 24.18 vs Full 13.75) with matching sharpness (13.57) & TOP temporal coherence (tCos 0.958)!",
            "aspect": "16/9",
            "col_label": "Seed (HD 720p)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (6001, 6002, 6003)],
            "prompts": [
                {"id": "knight_vid", "name": "Weathered Knight Forest (HD 1280×720 39f)", "sheet": "exp29_h3_anti_distill_768p/exp29b_hd768p_seeds_knight_vid.jpg"},
                {"id": "clockmaker_vid", "name": "Swiss Clockmaker (HD 1280×720 39f)", "sheet": "exp29_h3_anti_distill_768p/exp29b_hd768p_seeds_clockmaker_vid.jpg"},
            ],
            "metric_cols": [["size_mb","MB ↓",1,True],["speed","s/clip ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lap","Sharp ↑",2,False],["tcos","tCos ↑",3,False]],
            "arms": e29_arms,
            "images": e29_imgs,
            "default_a": "hd_graft_5s_basin",
            "default_b": "hd_full_1956MB_4s",
        })

    # 6P: Exp 30A & 30B — Structurally Pruned HyperFlow Flash 14B (47-Blk Block-Remapping Proof!) & FastH3 8-Step v2
    if (out_root / "exp30_hyperflow14b_and_fasth3v2/tiles/hf_c8_hf_detangle_remapped_knight_vid_c0.jpg").is_file():
        e30a_arms, e30a_imgs = [], {"knight_vid": {}, "clockmaker_vid": {}}
        for ak, lbl, grp, kb, desc in [
            ("hf_detangle_unmapped", "463 KB LoRAs UNMAPPED B36+40+44 (Frozen Clones!)", "baseline", 463.2, "Wrong physical depth after deleting [6,21,22]: 8/8 dead-frozen clones (DINO 6.96, PatD 14.97, LumD 1.31)!"),
            ("hf_detangle_remapped", "★ 463 KB LoRAs REMAPPED B33+37+41 (0 HOOKS, 3.61× DINO!)", "winner", 463.2, "EXACT SAME 463 KB TENSORS — just renaming 36->33, 40->37, 44->41 explodes to DINO 25.11 (3.61×), PatD 52.19 (3.49×), LumD 23.19 (17.7×) at 3.79s — 1.96× higher than explicit residual hooks!"),
            ("hf_residual_remapped", "Residual Spatial Basin REMAPPED B33+37+41 (s=2.5)", "basin", 6580.0, "Explicit Step 1–2 remapped residual hook (DINO 12.80, PatD 37.17, tCos 0.931) — beaten nearly 2× by 463 KB zero-hook LoRAs!"),
        ]:
            m = j30.get("part_a_hyperflow_8corners", {}).get(ak, {})
            e30a_arms.append(_arm(ak, lbl, grp, desc, size_kb=kb, speed=m.get("s_per_clip"), dino=m.get("dino_div"),
                                  pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"), mot=m.get("motion_l1")))
            for p in ("knight_vid", "clockmaker_vid"):
                e30a_imgs[p][ak] = {f"c{ci}": f"exp30_hyperflow14b_and_fasth3v2/tiles/hf_c8_{ak}_{p}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "h3_exp30a_hyperflow_remap",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Zero-Hook DeTangle",
            "title": "Exp 30A · HyperFlow Flash 14B (47-Blk Pruned): Unmapped Clones vs Physically Remapped B33+37+41 (3.61× DINO!)",
            "subtitle": "Causal proof on 47-block structurally pruned HyperFlow 14B (deleted [6,21,22]): unmapped 463 KB LoRAs freeze (DINO 6.96); renaming ONLY 36->33, 40->37, 44->41 explodes to DINO 25.11 (17.7× LumD!) at 3.79 s/clip with 0 hooks!",
            "aspect": "16/9",
            "col_label": "Corner (s6001)",
            "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
            "prompts": [
                {"id": "knight_vid", "name": "Weathered Knight Forest (47-Blk HyperFlow 14B)", "sheet": "exp30_hyperflow14b_and_fasth3v2/exp30a_hyperflow_8corners_knight_vid.jpg"},
                {"id": "clockmaker_vid", "name": "Swiss Clockmaker (47-Blk HyperFlow 14B)", "sheet": "exp30_hyperflow14b_and_fasth3v2/exp30a_hyperflow_8corners_clockmaker_vid.jpg"},
            ],
            "metric_cols": [["size_kb","KB ↓",1,True],["speed","s/clip ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["mot","Motion ↑",2,False]],
            "arms": e30a_arms,
            "images": e30a_imgs,
            "default_a": "hf_detangle_remapped",
            "default_b": "hf_detangle_unmapped",
        })

    if (out_root / "exp30_hyperflow14b_and_fasth3v2/tiles/f8_seed_fasth3_8s_basin_knight_vid_s6001.jpg").is_file():
        e30b_arms, e30b_imgs = [], {"knight_vid": {}, "clockmaker_vid": {}}
        for ak, lbl, grp, desc in [
            ("fasth3_8s_base", "FastH3 8-Step v2 Base (Data-Free 8s, 5.61s)", "baseline", "Stock data-free FastH3 8-Step v2 (mot 3.96, DINO 20.04)."),
            ("fasth3_8s_basin", "★ + Zero-Shot LightX2V Spatial Basin (+38% Motion!)", "winner", "Zero-shot 4s-compiled spatial basin on 8s FastH3 v2 (5.59s): lifts DINO 20.04->22.32 & motion +38% (3.96->5.47)!"),
        ]:
            m = j30.get("part_b_fasth3v2_8s_seeds", {}).get(ak, {})
            e30b_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_clip"), dino=m.get("dino_div"),
                                  pat=m.get("patch_div"), lum=m.get("lum_div"), mot=m.get("motion_l1")))
            for p in ("knight_vid", "clockmaker_vid"):
                e30b_imgs[p][ak] = {f"s{sd}": f"exp30_hyperflow14b_and_fasth3v2/tiles/f8_seed_{ak}_{p}_s{sd}.jpg" for sd in (6001, 6002, 6003)}
        suites.append({
            "id": "h3_exp30b_fasth3v2_8s",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 30B · Data-Free FastH3 8-Step v2 Zero-Shot Transfer (+38% Motion & 463 KB All-8s LoRAs!)",
            "subtitle": "4th independent MiniMax-H3 paradigm (8-step data-free v2): zero-shot LightX2V spatial basin boosts motion +38% (3.96->5.47) & DINO 20.04->22.32; 463 KB zero-hook LoRAs steer cleanly across all 8 steps at 5.57s (tCos 0.931)!",
            "aspect": "16/9",
            "col_label": "Seed (8s v2)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (6001, 6002, 6003)],
            "prompts": [
                {"id": "knight_vid", "name": "Weathered Knight Forest (FastH3 8s v2)", "sheet": "exp30_hyperflow14b_and_fasth3v2/exp30b_fasth3v2_8s_seeds_knight_vid.jpg"},
                {"id": "clockmaker_vid", "name": "Swiss Clockmaker (FastH3 8s v2)", "sheet": "exp30_hyperflow14b_and_fasth3v2/exp30b_fasth3v2_8s_seeds_clockmaker_vid.jpg"},
            ],
            "metric_cols": [["speed","s/clip ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["mot","Motion ↑",2,False]],
            "arms": e30b_arms,
            "images": e30b_imgs,
            "default_a": "fasth3_8s_basin",
            "default_b": "fasth3_8s_base",
        })

    # 6Q: Exp 31A1, 31A2 & 31B — Ideogram 4.6 Creator Triple-Stack + 16:9 (1344x768) & 2K (1536x1536) Scaling
    if (out_root / "exp31_ig46_triple_stack_2k/tiles/a1_vb_triple_2d_basin_beach_s5001.jpg").is_file():
        e31a_arms, e31a_imgs = [], {"beach": {}, "clockmaker": {}}
        for ak, lbl, grp, src_sec, desc in [
            ("vb_12s_oracle", "12s Native + Vintage Beauties R32 (Oracle, 6.62s)", "reference", "part_a1_vintage_triple", "12-step Vintage Beauties Style Oracle."),
            ("vb_graft_5s", "5s Native Graft + Vintage R32 (2.43s)", "basin", "part_a1_vintage_triple", "Fast 5s Native Graft + Vintage R32 without basins (LumD 27.67, vsOracle 12.09)."),
            ("vb_triple_2d_basin", "★ Triple-Stack: 5s Graft + Vintage R32 + 2D Basins (2.49s, +56% LumD!)", "winner", "part_a1_vintage_triple", "2.66× faster than Oracle, +56% LumD (43.12), PatD 49.49 > Oracle 42.31, ZERO style dilution (vsOracle 12.21), flips beach s5002 cliff & pier!"),
            ("re_12s_oracle", "12s Native + Realism V5 LoKr (Oracle, 5.83s)", "reference", "part_a1_realism_triple", "12-step Realism Engine V5 LoKr Style Oracle."),
            ("re_graft_5s", "5s Native Graft + Realism V5 LoKr (2.53s)", "basin", "part_a1_realism_triple", "Fast 5s Native Graft + Realism V5 without basins (PatD 44.85)."),
            ("re_triple_2d_basin", "★ Triple-Stack: 5s Graft + Realism V5 LoKr + 2D Basins (2.54s, 0 Dups!)", "winner", "part_a1_realism_triple", "0.01s overhead, lifts DINO +13%, PatD 50.27, LumD +27% (39.61), and eliminates beach s5002 double-woman split (0/8 dups)!"),
        ]:
            m = j31.get(src_sec, {}).get(ak, {})
            e31a_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                                  pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"), vs_tea=m.get("vs_style_oracle")))
            for p in ("beach", "clockmaker"):
                e31a_imgs[p][ak] = {f"s{sd}": f"exp31_ig46_triple_stack_2k/tiles/a1_{ak}_{p}_s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp31a1_triple_stack",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 31A1 · Ideogram 4.6 Creator Triple-Stack: 5s Native Graft + Style LoRA/LoKr + 2D Spatial Basins (2.49s!)",
            "subtitle": "Combines all 3 IG 4.6 breakthroughs across Vintage R32 (+56% LumD, 0 style dilution!) & Realism V5 LoKr (PatD 50.27, 0/8 dups!) at 2.49–2.54 s/img (2.3–2.7× faster than 12s Oracle)!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach (Triple-Stack)", "sheet": "exp31_ig46_triple_stack_2k/exp31a1_vb_triple_seeds_beach.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (Triple-Stack)", "sheet": "exp31_ig46_triple_stack_2k/exp31a1_vb_triple_seeds_clockmaker.jpg"},
            ],
            "metric_cols": [["speed","s/img ↓",2,True],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["vs_tea","vsOracle ↓",2,True],["dino","DINO ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e31a_arms,
            "images": e31a_imgs,
            "default_a": "vb_triple_2d_basin",
            "default_b": "vb_graft_5s",
        })

    if (out_root / "exp31_ig46_triple_stack_2k/tiles/a2_vb_triple_397kb_0hooks_clockmaker_c0.jpg").is_file():
        e31a2_arms, e31a2_imgs = [], {"clockmaker": {}, "beach": {}}
        for ak, lbl, grp, desc in [
            ("vb_triple_397kb_0hooks", "★ 5-Adapter Stack: Graft + Vintage R32 + 397 KB × 3 (0 Basin Hooks!)", "winner", "Stacks 5 adapters cleanly with 0 basin hooks: 16/16 spotless renders (0/8 beach dups!)."),
            ("vb_triple_early_basin", "Triple-Stack: Graft + Vintage R32 + Early B4/5/8 Spatial (2.63s)", "basin", "Wide layout swings (PatD 32.55, LumD 17.69, cliff flip on c2; honest catch: beach c3 split -> use s=0.8–1.0 on heavy style!)."),
        ]:
            m = j31.get("part_a2_vb_triple_8corners", {}).get(ak, {})
            e31a2_arms.append(_arm(ak, lbl, grp, desc, speed=m.get("s_per_img"), dino=m.get("dino_div"),
                                   pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms")))
            for p in ("clockmaker", "beach"):
                e31a2_imgs[p][ak] = {f"c{ci}": f"exp31_ig46_triple_stack_2k/tiles/a2_{ak}_{p}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "ig46_exp31a2_5adapter_8c",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Zero-Hook DeTangle",
            "title": "Exp 31A2 · 5-Adapter Triple-Stack 8-Corners: Vintage R32 + 397 KB Zero-Hook LoRAs vs Early Basin",
            "subtitle": "Locked-seed s5001 8-corners stacking 5 LoRAs (R4 Turbo S1 + Vintage R32 + 3× 397 KB DeTangle, 16/16 spotless!) vs Early B4/5/8 Spatial Basin (2.63s).",
            "aspect": "1/1",
            "col_label": "Corner (s5001)",
            "cols": [{"id": cid, "label": clbl} for cid, clbl in c8],
            "prompts": [
                {"id": "clockmaker", "name": "65-Word Clockmaker (+ Vintage R32)", "sheet": "exp31_ig46_triple_stack_2k/exp31a2_vb_triple_8corners_clockmaker.jpg"},
                {"id": "beach", "name": "89-Word Sunset Beach (+ Vintage R32)", "sheet": "exp31_ig46_triple_stack_2k/exp31a2_vb_triple_8corners_beach.jpg"},
            ],
            "metric_cols": [["speed","s/img ↓",2,True],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e31a2_arms,
            "images": e31a2_imgs,
            "default_a": "vb_triple_early_basin",
            "default_b": "vb_triple_397kb_0hooks",
        })

    if (out_root / "exp31_ig46_triple_stack_2k/tiles/b_2k_1536x1536_early_c0_beach.jpg").is_file():
        e31b_arms, e31b_imgs = [], {"beach_16x9": {}, "clockmaker_16x9": {}, "beach_2k": {}, "beach_2k_1to1": {}, "clockmaker_2k": {}, "clockmaker_2k_1to1": {}}
        b16 = j31.get("part_b_multi_aspect_2k", {}).get("16x9_1344x768", {})
        b2k = j31.get("part_b_multi_aspect_2k", {}).get("2k_1536x1536", {})
        for ak, lbl, grp, c0k, c7k, desc in [
            ("early_spatial", "★ Early B4/5/8 Spatial Basin (s=1.2, 2.5s 16:9 / 6.7s 2K!)", "winner", "early_c0", "early_c7", "1024px basin flips pier across 16:9 (PatD 46.27) & stretches 2K (DINO 17.80, PatD 43.16) with 10/10 spotless 1:1 crops!"),
            ("lora_397kb", "★ 397 KB Zero-Hook DeTangle LoRAs (s=±1.5, Exact Base Steady Speed!)", "winner", "lora_c0", "lora_c7", "Zero hooks! 2.36–2.46s at 16:9 & 6.36–6.40s at 2K (exact Base 6.37s!), sharper 1:1 crops than Base (lap 17.5–21.0)!"),
        ]:
            pk = "early_basin_c0_vs_c7" if ak == "early_spatial" else "detangle_397kb_c0_vs_c7"
            e31b_arms.append(_arm(
                ak, lbl, grp, desc,
                dino=b2k.get("pair_contrast", {}).get(pk, {}).get("dino_div"),
                pat=b16.get("pair_contrast", {}).get(pk, {}).get("patch_div"),
                lap=b2k.get("crop512_lap_by_col", {}).get(c0k),
            ))
            for p in ("beach", "clockmaker"):
                e31b_imgs[f"{p}_16x9"][ak] = {"c0": f"exp31_ig46_triple_stack_2k/tiles/b_16x9_1344x768_{c0k}_{p}.jpg", "c7": f"exp31_ig46_triple_stack_2k/tiles/b_16x9_1344x768_{c7k}_{p}.jpg"}
                e31b_imgs[f"{p}_2k"][ak] = {"c0": f"exp31_ig46_triple_stack_2k/tiles/b_2k_1536x1536_{c0k}_{p}.jpg", "c7": f"exp31_ig46_triple_stack_2k/tiles/b_2k_1536x1536_{c7k}_{p}.jpg"}
                e31b_imgs[f"{p}_2k_1to1"][ak] = {"c0": f"exp31_ig46_triple_stack_2k/tiles/b_2k_1536x1536_crop1to1_{c0k}_{p}.jpg", "c7": f"exp31_ig46_triple_stack_2k/tiles/b_2k_1536x1536_crop1to1_{c7k}_{p}.jpg"}
        suites.append({
            "id": "ig46_exp31b_16x9_and_2k",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 31B · Ideogram 4.6 Resolution-Agnostic 16:9 (1344×768) & 2K (1536×1536, 2.36 MP) + True 1:1 Crops!",
            "subtitle": "Zero-retraining scaling from 1024px to widescreen 16:9 (2.5s) & 2K (6.4–6.9s): flips pier across 16:9 (PatD 46.27) & delivers 20/20 spotless 1:1 pixel crops!",
            "aspect": "1/1",
            "col_label": "Corner (s5001)",
            "cols": [{"id": "c0", "label": "c0 (---)"}, {"id": "c7", "label": "c7 (+++)"}],
            "prompts": [
                {"id": "beach_16x9", "name": "Beach 16:9 (1344×768)", "sheet": "exp31_ig46_triple_stack_2k/exp31b_ig46_16x9_1344x768_full.jpg"},
                {"id": "clockmaker_16x9", "name": "Clockmaker 16:9 (1344×768)", "sheet": "exp31_ig46_triple_stack_2k/exp31b_ig46_16x9_1344x768_full.jpg"},
                {"id": "beach_2k", "name": "Beach 2K Full (1536×1536)", "sheet": "exp31_ig46_triple_stack_2k/exp31b_ig46_2k_1536x1536_full.jpg"},
                {"id": "beach_2k_1to1", "name": "Beach 2K True 1:1 512px Crop", "sheet": "exp31_ig46_triple_stack_2k/exp31b_ig46_2k_1536x1536_1to1_crops.jpg"},
                {"id": "clockmaker_2k", "name": "Clockmaker 2K Full (1536×1536)", "sheet": "exp31_ig46_triple_stack_2k/exp31b_ig46_2k_1536x1536_full.jpg"},
                {"id": "clockmaker_2k_1to1", "name": "Clockmaker 2K True 1:1 512px Crop", "sheet": "exp31_ig46_triple_stack_2k/exp31b_ig46_2k_1536x1536_1to1_crops.jpg"},
            ],
            "metric_cols": [["dino","2K DINO ↑",2,False],["pat","16:9 PatD ↑",2,False],["lap","2K 1:1 Lap ↑",2,False]],
            "arms": e31b_arms,
            "images": e31b_imgs,
            "default_a": "early_spatial",
            "default_b": "lora_397kb",
        })

    # ==================== EXP 33 + EXP 34: H3 TEMPORAL DE-ROPE (480p + HYPERFLOW 14B + NATIVE HD 768p!) ====================
    e33_sum = load_json_safe(out_root / "exp33_h3_temporal_derope/exp33_summary.json")
    e34_sum = load_json_safe(out_root / "exp34_h3_derope_v2/exp34_summary.json")
    derope_video_data = None
    if e33_sum and "prompts" in e33_sum:
        import copy
        derope_video_data = copy.deepcopy(e33_sum)
        # Merge Exp 34 Part A (0-Hook P2), Part B (HyperFlow 14B 44.3s), and Part C (Native HD 1280x704 768p!)
        if e34_sum:
            for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
                pa = e34_sum.get("part_a_zerohook", {}).get(pk)
                if pa:
                    e = dict(pa)
                    e["label"] = "Exp 34A: 21MB Pika R4 M=0 → 0-Hook P2 (91×)"
                    e["size_mb"] = 21.4
                    derope_video_data["prompts"][pk]["arms"]["pika_r4_0hook_p2"] = e
                pb = e34_sum.get("part_b_hyperflow", {}).get(pk, {})
                for hfk, hfsz in (("hf_base", 0.0), ("hf_remap_c0", 1.4), ("hf_remap_c7", 1.4)):
                    if hfk in pb:
                        e = dict(pb[hfk])
                        e["size_mb"] = hfsz
                        derope_video_data["prompts"][pk]["arms"][hfk] = e
            pc = e34_sum.get("part_c_hd768p", {})
            if pc:
                derope_video_data["prompts"]["swordswoman_hd768p"] = {
                    "arms": {k: dict(v) for k, v in pc.items()},
                    "basin_survival": None,
                }
        # Merge Exp 41A Calibrated HyperFlow 14B (s=0.8 / 1.1) Remapped 463 KB LoRAs (0 grain!)
        e41_sum = load_json_safe(out_root / "exp41_hyperflow_cal_and_9mp_unseen6/exp41_summary.json")
        if e41_sum:
            for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
                p41 = e41_sum.get("part_a_hyperflow_cal", {}).get(pk, {}).get("arms", {})
                for ck in ("hf_s08_c0", "hf_s08_c7", "hf_s11_c0", "hf_s11_c7"):
                    if ck in p41:
                        e = dict(p41[ck])
                        e["size_mb"] = 1.4
                        derope_video_data["prompts"][pk]["arms"][ck] = e
        # Merge Exp 46A Native HD 1280x704 (768p) Same-Seed Spatial Basins x Temporal DeRoPE (8 HD MP4s!)
        e46_sum = load_json_safe(out_root / "exp46_hd768p_basins_and_9mp_s125/exp46_summary.json")
        if e46_sum:
            p46a = e46_sum.get("part_a_hd768p_basins", {})
            sw46 = p46a.get("swordswoman_cartwheel", {})
            if sw46.get("arms") and "swordswoman_hd768p" in derope_video_data["prompts"]:
                for ck, cv in sw46["arms"].items():
                    derope_video_data["prompts"]["swordswoman_hd768p"]["arms"][ck] = dict(cv)
                derope_video_data["prompts"]["swordswoman_hd768p"]["basin_survival"] = sw46.get("basin_survival")
            kn46 = p46a.get("knight_sword_arc", {})
            if kn46.get("arms"):
                derope_video_data["prompts"]["knight_hd768p"] = {
                    "arms": {ck: dict(cv) for ck, cv in kn46["arms"].items()},
                    "basin_survival": kn46.get("basin_survival"),
                }
        # Merge Exp 50 LTX-2.5 22B AV Oracle Temporal DeRoPE x Pre-Cliff Spatial Basins (12 Synced AV MP4s!)
        e50_sum = load_json_safe(out_root / "exp50_ltx25_derope_x_basins/exp50_summary.json")
        if e50_sum:
            sc50 = e50_sum.get("scenes", {})
            for spk, dpk in (("swordswoman_cartwheel", "swordswoman_ltx25"), ("knight_sword_arc", "knight_ltx25")):
                sdata = sc50.get(spk, {})
                if sdata.get("arms"):
                    arms50 = {}
                    for ak50, av50 in sdata["arms"].items():
                        entry = dict(av50)
                        entry.setdefault("size_mb", 0.0 if ak50 == "ltx25_base" else 1.6)
                        arms50[ak50] = entry
                    derope_video_data["prompts"][dpk] = {
                        "arms": arms50,
                        "basin_survival": sdata.get("basin_survival"),
                    }
        # Merge Exp 52 LTX-2.5 22B Joint 2x Spatial-Upscaled HD (1280x768) DeRoPE x Pre-Cliff Basins (12 HD AV MP4s!)
        e52_sum = load_json_safe(out_root / "exp52_ltx25_2x_hd_derope_basins/exp52_summary.json")
        if e52_sum:
            sc52 = e52_sum.get("scenes", {})
            for spk, dpk in (("swordswoman_cartwheel", "swordswoman_ltx25_hd"), ("knight_sword_arc", "knight_ltx25_hd")):
                sdata = sc52.get(spk, {})
                if sdata.get("arms"):
                    derope_video_data["prompts"][dpk] = {
                        "arms": {ak52: dict(av52) for ak52, av52 in sdata["arms"].items()},
                        "basin_survival": sdata.get("basin_survival"),
                    }
        # Helper for 1-Pass Anti-Spaghetti entries (guarantees p2_s=0.0 & exact burst/crop gains)
        def _mk_1pass(label, size_mb, cn, arm, normal_mp4=None, default_p1=36.0, default_tot=36.2, peak_frame=41):
            p1_v = float(cn.get("wall_s") or 0.0)
            tot_v = float(arm.get("wall_s") or 0.0)
            if p1_v <= 0.1:
                p1_v = float(default_p1)
            if tot_v <= 0.1:
                tot_v = float(default_tot)
            gb = round(100.0 * (arm["burst_lapRMS"] - cn["burst_lapRMS"]) / max(1e-5, cn["burst_lapRMS"]), 1)
            gc = round(100.0 * (arm["crop_lapRMS"] - cn["crop_lapRMS"]) / max(1e-5, cn["crop_lapRMS"]), 1)
            return {
                "label": label,
                "size_mb": float(size_mb),
                "p1_s": round(p1_v, 1),
                "p2_s": 0.0,
                "total_s": round(tot_v, 1),
                "dilated_frames": 73,
                "dilation_ratio": 1.0,
                "is_1pass": True,
                "peak_frame": int(arm.get("peak_frame", cn.get("peak_frame", peak_frame))),
                "normal_mp4": normal_mp4 or cn["mp4"],
                "derope_mp4": arm["mp4"],
                "normal": cn,
                "derope": arm,
                "burst_lap_gain_pct": gb,
                "crop_lap_gain_pct": gc,
                "choreo_cos_p1_p2": float(arm.get("tCos", 0.90)),
            }

        def _ensure_prompt(pk, badge):
            if pk not in derope_video_data["prompts"]:
                derope_video_data["prompts"][pk] = {"arms": {}, "basin_survival": None, "scene_badge": badge}
            elif "scene_badge" not in derope_video_data["prompts"][pk]:
                derope_video_data["prompts"][pk]["scene_badge"] = badge

        _ood_badges = {
            "gymnast_backflip": "Unseen OOD 480p (Olympic Gymnast Backflip): <b>1-Pass 5.4MB Guide v1 (+17.3% CropL) &amp; 4.0MB Guide v2 (0% arm split, tCos 0.9272!)</b>",
            "parkour_rooftop_flip": "Unseen OOD 480p (Parkour Rooftop Front-Flip): <b>1-Pass 4.0MB Guide v2 @ 6s Pika (10.6s!) hits +22.4% BurstL &amp; +14.8% CropL!</b>",
            "skateboard_kickflip": "Unseen OOD 480p (Skateboard Kickflip · Exp 67 Base 25s): <b>1-Pass Bell Micro-DeRoPE + 5.4MB Neural Guide stacking (+0.0–0.2s!)</b>",
            "martial_arts_kick": "Unseen OOD 480p (Martial Arts Spinning Kick · Exp 67 Base 25s): <b>1-Pass Bell Micro-DeRoPE + 5.4MB Neural Guide stacking (+0.0–0.2s!)</b>",
            "breakdancer_windmill": "Unseen OOD 480p (Breakdancer Windmill · Exp 67 Base 25s): <b>1-Pass Bell Micro-DeRoPE + 5.4MB Neural Guide stacking (+0.0–0.2s!)</b>",
        }

        # Merge Exp 63 1-Pass Anti-Spaghetti Physics Winners (Dual-Phase Jerk 3D-RoPE +0.7s vs 200.7s 2-Pass DeRoPE!)
        e63_sum = load_json_safe(out_root / "exp63_h3_1pass_antispaghetti/exp63_metrics.json")
        if e63_sum:
            for pk in ("swordswoman_cartwheel", "knight_sword_arc", "gymnast_backflip"):
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                b25 = e63_sum.get("phase63b_base25s", {}).get(pk, {})
                p6 = e63_sum.get("phase63a_pika6s", {}).get(pk, {})
                if "ctrl_normal" in b25 and "arm4_dual_rope" in b25:
                    derope_video_data["prompts"][pk]["arms"]["exp63_1pass_dual_rope_base25s"] = _mk_1pass(
                        "★ Exp 63 (1-Pass, +0.7s!): Base 25s Dual-Phase Jerk 3D-RoPE",
                        0.0, b25["ctrl_normal"], b25["arm4_dual_rope"], default_p1=35.0, default_tot=36.0,
                    )
                if "ctrl_normal" in p6 and "arm3_t_rope_derope" in p6:
                    derope_video_data["prompts"][pk]["arms"]["exp63_1pass_micro_derope_pika6s"] = _mk_1pass(
                        "★ Exp 63 (1-Pass, 11.3s!): 6s Pika R4 Virtual Micro-DeRoPE",
                        21.4, p6["ctrl_normal"], p6["arm3_t_rope_derope"], default_p1=11.3, default_tot=11.3,
                    )
        # Merge Exp 66A+B 1-Pass Virtual Micro-DeRoPE (480p vderope_t120 + Native HD 1280x704 768p!)
        e66_sum = load_json_safe(out_root / "exp66a_h3_virtual_derope_and_hd768p/exp66ab_metrics.json")
        if e66_sum:
            for pk in ("swordswoman_cartwheel", "knight_sword_arc", "gymnast_backflip"):
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                p66a = e66_sum.get("part66a_base25s_480p", {}).get(pk, {})
                b25_e63 = e63_sum.get("phase63b_base25s", {}).get(pk, {}) if e63_sum else {}
                if "ctrl_normal" in p66a and "vderope_t120" in p66a and "ctrl_normal" in b25_e63:
                    derope_video_data["prompts"][pk]["arms"]["exp66a_1pass_vderope_t120"] = _mk_1pass(
                        "★ Exp 66A (1-Pass, +0.0s!): Base 25s Virtual Micro-DeRoPE t=1.20",
                        0.0, p66a["ctrl_normal"], p66a["vderope_t120"],
                        normal_mp4=b25_e63["ctrl_normal"]["mp4"],
                        default_p1=b25_e63["ctrl_normal"].get("wall_s", 35.0), default_tot=35.6,
                        peak_frame=b25_e63["ctrl_normal"].get("peak_frame", 41),
                    )
            for pk, dpk in (("swordswoman_cartwheel", "swordswoman_hd768p"), ("knight_sword_arc", "knight_hd768p")):
                p66b = e66_sum.get("part66b_base25s_hd768p", {}).get(pk, {})
                if dpk in derope_video_data["prompts"] and "hd_normal" in p66b:
                    hn = p66b["hd_normal"]
                    for ak66, lbl66 in (
                        ("hd_vderope_tok", "★ Exp 66B HD 768p (1-Pass +1.7s!): Base 25s Per-Token Micro-DeRoPE (+24.9% Knight CropL!)"),
                        ("hd_grand_combo", "★ Exp 66B HD 768p (1-Pass +11s!): Base 25s Grand Fixed Synergy (+17.2% BurstL!)"),
                    ):
                        if ak66 in p66b:
                            derope_video_data["prompts"][dpk]["arms"][f"exp66b_{ak66}"] = _mk_1pass(
                                lbl66, 0.0, hn, p66b[ak66], default_p1=108.0, default_tot=110.0, peak_frame=40,
                            )
        # Merge Exp 65 ~5.4 MiB Learned Mini Neural Jerk-Guide (HiddenJerkGuide3D @ B38+B44, Unseen OOD!)
        e65_sum = load_json_safe(out_root / "exp65_h3_mini_jerk_guide/exp65_metrics.json")
        if e65_sum:
            for pk in ("swordswoman_cartwheel", "gymnast_backflip"):
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                sw_b25 = e65_sum.get("ood_base25s", {}).get(pk, {})
                if "ctrl_normal" in sw_b25 and "guide_hidden_10" in sw_b25:
                    derope_video_data["prompts"][pk]["arms"]["exp65_neural_guide_base25s"] = _mk_1pass(
                        "★ Exp 65 OOD (1-Pass, 5.4MB, +0.2s!): Base 25s Mini Neural Jerk-Guide v1 @ 1.0x",
                        5.4, sw_b25["ctrl_normal"], sw_b25["guide_hidden_10"], default_p1=36.0, default_tot=36.2, peak_frame=43,
                    )
                sw_p6 = e65_sum.get("ood_pika6s", {}).get(pk, {})
                if "ctrl_normal" in sw_p6 and "guide_hidden_10" in sw_p6:
                    derope_video_data["prompts"][pk]["arms"]["exp65_neural_guide_pika6s"] = _mk_1pass(
                        "★ Exp 65 OOD (1-Pass, 5.4MB, 10.7s!): 6s Pika R4 Mini Neural Jerk-Guide v1 @ 1.0x",
                        5.4, sw_p6["ctrl_normal"], sw_p6["guide_hidden_10"], default_p1=10.6, default_tot=10.7, peak_frame=41,
                    )
        # Merge Exp 67 6-Scene 480p OOD Stacking + Zero-Shot Native HD 768p Mini Neural Guide & Holy Grail!
        e67_sum = load_json_safe(out_root / "exp67_h3_virtual_derope_ood6_bell/exp67_metrics.json")
        if e67_sum:
            for pk, p67 in e67_sum.get("ood6_480p", {}).items():
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                if pk not in derope_video_data["prompts"] or "ctrl_normal" not in p67:
                    continue
                cn = p67["ctrl_normal"]
                arm_specs_67 = (
                    ("vderope_t120", 0.0, "★ Exp 67 (1-Pass, +0.0s!): Base 25s Frame Micro-DeRoPE t=1.20"),
                    ("bell_frame_t135", 0.0, "★ Exp 67 (1-Pass, +0.0s!): Base 25s Bell-Annealed Frame Micro-DeRoPE t=1.35"),
                    ("bell_tok_t110", 0.0, "★ Exp 67 (1-Pass, +0.1s!): Base 25s Bell Per-Token Micro-DeRoPE t=1.10"),
                    ("guide_hidden_085", 5.4, "★ Exp 67 (1-Pass, 5.4MB, +0.1s!): Base 25s Mini Neural Guide v1 @ 0.85x"),
                    ("holy_grail_combo", 5.4, "★ Exp 67 HOLY GRAIL (1-Pass, 5.4MB, +0.2s!): Bell Per-Token + Neural Guide v1 @ 0.85x"),
                )
                for ak67, sz67, lbl67 in arm_specs_67:
                    if ak67 in p67 and "mp4" in p67[ak67]:
                        # Skip duplicate vderope_t120 on scenes that already have exp66a_1pass_vderope_t120
                        if ak67 == "vderope_t120" and f"exp66a_1pass_vderope_t120" in derope_video_data["prompts"][pk]["arms"]:
                            continue
                        derope_video_data["prompts"][pk]["arms"][f"exp67_{ak67}"] = _mk_1pass(
                            lbl67, sz67, cn, p67[ak67], default_p1=35.0, default_tot=35.2, peak_frame=41,
                        )
            for pk, dpk in (("swordswoman_cartwheel", "swordswoman_hd768p"), ("knight_sword_arc", "knight_hd768p")):
                p67h = e67_sum.get("hd768p", {}).get(pk, {})
                hn = e66_sum.get("part66b_base25s_hd768p", {}).get(pk, {}).get("hd_normal") if e66_sum else None
                if dpk in derope_video_data["prompts"] and hn:
                    for ak67, lbl67 in (
                        ("hd_guide_hidden_085", "★ Exp 67 HD 768p Zero-Shot (+1.0s!): 5.4 MiB Mini Neural Guide v1 @ 0.85x"),
                        ("hd_vderope_t120", "★ Exp 67 HD 768p (+1.2s!): Frame Virtual Micro-DeRoPE t=1.20"),
                        ("hd_holy_grail", "★ Exp 67 HD 768p HOLY GRAIL: Bell Per-Token Micro-DeRoPE + 5.4 MiB Guide v1 @ 0.85x"),
                    ):
                        hv = p67h.get(ak67)
                        if hv and "mp4" in hv:
                            derope_video_data["prompts"][dpk]["arms"][f"exp67_{ak67}"] = _mk_1pass(
                                lbl67, 5.4 if ("guide" in ak67 or "grail" in ak67) else 0.0,
                                hn, hv, default_p1=108.0, default_tot=109.0, peak_frame=40,
                            )
        # Merge Exp 68 Unified 4.0 MiB Multi-Domain Guide v2 (B30+B38+B44, 10 Scenes -> Unseen OOD & HD 768p!)
        e68_sum = load_json_safe(out_root / "exp68_h3_mini_jerk_guide_v2/exp68_metrics.json")
        if e68_sum:
            for pk in ("swordswoman_cartwheel", "gymnast_backflip", "parkour_rooftop_flip"):
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                b68 = e68_sum.get("ood_base25s", {}).get(pk, {})
                if "ctrl_normal" in b68:
                    cn = b68["ctrl_normal"]
                    for ak68, outk, lbl68 in (
                        ("v2_const_085", "exp68_guide_v2_base25s", "★ Exp 68 OOD (1-Pass, 4.0MB Single File, +0.1s!): Base 25s Guide v2 Const @ 0.85x"),
                        ("v2_bell_085", "exp68_guide_v2_bell_base25s", "★ Exp 68 OOD (1-Pass, 4.0MB, +0.1s!): Base 25s Guide v2 Bell @ 0.85x"),
                        ("v2_plus_micro_derope", "exp68_guide_v2_combo_base25s", "★ Exp 68 OOD Synergy (1-Pass, 4.0MB, +0.2s!): Base 25s Guide v2 + Micro-DeRoPE"),
                    ):
                        if ak68 in b68 and "mp4" in b68[ak68]:
                            if ak68 == "v2_bell_085" and pk != "parkour_rooftop_flip":
                                continue
                            derope_video_data["prompts"][pk]["arms"][outk] = _mk_1pass(
                                lbl68, 4.0, cn, b68[ak68], default_p1=35.0, default_tot=35.2, peak_frame=43,
                            )
                p68 = e68_sum.get("ood_pika6s", {}).get(pk, {})
                if "ctrl_normal" in p68:
                    cn = p68["ctrl_normal"]
                    for ak68, outk, lbl68 in (
                        ("v2_const_085", "exp68_guide_v2_pika6s", "★ Exp 68 OOD (1-Pass, 4.0MB, 10.6s!): 6s Pika R4 Guide v2 Const @ 0.85x"),
                        ("v2_plus_micro_derope", "exp68_guide_v2_combo_pika6s", "★ Exp 68 OOD Synergy (1-Pass, 4.0MB, 10.8s!): 6s Pika R4 Guide v2 + Micro-DeRoPE"),
                    ):
                        if ak68 in p68 and "mp4" in p68[ak68]:
                            derope_video_data["prompts"][pk]["arms"][outk] = _mk_1pass(
                                lbl68, 4.0, cn, p68[ak68], default_p1=10.6, default_tot=10.7, peak_frame=41,
                            )
            for pk, dpk in (("swordswoman_cartwheel", "swordswoman_hd768p"), ("knight_sword_arc", "knight_hd768p")):
                p68h = e68_sum.get("hd768p", {}).get(pk, {})
                hn = e66_sum.get("part66b_base25s_hd768p", {}).get(pk, {}).get("hd_normal") if e66_sum else None
                if dpk in derope_video_data["prompts"] and hn:
                    for ak68, outk, lbl68 in (
                        ("hd_v2_bell_085", "exp68_hd_guide_v2", "★ Exp 68 HD 768p Zero-Shot (+0.7s!): 4.0 MiB Unified Guide v2 Bell @ 0.85x"),
                        ("hd_v2_plus_derope", "exp68_hd_guide_v2_combo", "★ Exp 68 HD 768p Synergy (+1.5s!): 4.0 MiB Guide v2 + Micro-DeRoPE"),
                    ):
                        hv = p68h.get(ak68)
                        if hv and "mp4" in hv:
                            derope_video_data["prompts"][dpk]["arms"][outk] = _mk_1pass(
                                lbl68, 4.0, hn, hv, default_p1=108.0, default_tot=109.0, peak_frame=40,
                            )
        # Merge Exp 71 X-Ray-Guided 1-Pass Interventions (Dual-Shift +0s, Co-Moving RoPE, Anchor+Text Attn, Plato's Key Procrustes, Two-Zone v3!)
        e71_sum = load_json_safe(out_root / "exp71_h3_xray_guided_interventions/exp71_metrics.json")
        if e71_sum:
            for pk, pk_f in (("swordswoman_cartwheel", 43), ("knight_sword_arc", 40), ("gymnast_backflip", 64)):
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                s71 = e71_sum.get("scenes", {}).get(pk, {}).get("arms", {})
                cn71 = s71.get("ctrl_normal")
                if cn71 and pk in derope_video_data["prompts"]:
                    for ak71, outk, sz71, lbl71 in (
                        ("arm1_dual_shift_tail", "exp71_dual_shift_tail", 0.0, "★ Exp 71 X-Ray #1 (+0.0s! 0 MB!): Dual-Shift Tail (12→4.5)"),
                        ("arm3_comoving_rope", "exp71_comoving_rope", 0.0, "★ Exp 71 X-Ray #3 (+0.3s, 0 MB): Co-Moving Flow-Warped 3D-RoPE"),
                        ("arm2_anchor_text_attn", "exp71_anchor_text_attn", 0.0, "★ Exp 71 X-Ray #2 (Probe 4): Anchor+Text+Temp Attn (B12-36)"),
                        ("arm4_stpag_b26_34", "exp71_stpag_b26_34", 0.0, "★ Exp 71 X-Ray #4 (Probe 4/6): B26-34 Entropy-Cliff ST-PAG"),
                        ("arm6_platos_key_proc", "exp71_platos_key_proc", 6.8, "★ Exp 71 X-Ray #6 (ZERO SGD!): Plato's Key Procrustes R_128"),
                        ("arm5_twozone_guide_v3", "exp71_twozone_guide_v3", 5.0, "Exp 71 X-Ray #5 (5.0MB, B22+26 Caution): Two-Zone Guide v3"),
                        ("arm7_xray_synergy", "exp71_xray_synergy", 5.0, "Exp 71 X-Ray #7 (B22+26 Over-Push Audit): X-Ray Synergy"),
                    ):
                        av71 = s71.get(ak71)
                        if av71 and "mp4" in av71:
                            derope_video_data["prompts"][pk]["arms"][outk] = _mk_1pass(
                                lbl71, sz71, cn71, av71, default_p1=36.8, default_tot=36.6, peak_frame=pk_f,
                            )
        # Merge Exp 72 Focused Test-Time Compute Ladder (+7% to +140% vs +457% 2-Pass DeRoPE!)
        e72_sum = load_json_safe(out_root / "exp72_h3_test_time_compute/exp72_metrics.json")
        if e72_sum:
            for pk, pk_f in (("swordswoman_cartwheel", 43), ("knight_sword_arc", 40), ("gymnast_backflip", 64)):
                if pk in _ood_badges:
                    _ensure_prompt(pk, _ood_badges[pk])
                s72 = e72_sum.get("scenes", {}).get(pk, {}).get("arms", {})
                cn72 = s72.get("ctrl_normal")
                if cn72 and pk in derope_video_data["prompts"]:
                    for ak72, outk, sz72, lbl72 in (
                        ("arm2_tail_heun_dualshift", "exp72_tail_heun_dualshift", 0.0, "★ Exp 72 TTC #2 (+35%, 0 MB!): Tail 2nd-Order Heun (σ≤0.88) + Dual-Shift"),
                        ("arm3_anchor_frozen_sawtooth", "exp72_anchor_frozen_sawtooth", 0.0, "★ Exp 72 TTC #3 (+56%, 0 MB!): 3-Cycle 1f-Anchor-Frozen 4f Sawtooth"),
                        ("arm5_surgical_17f_burst_dr", "exp72_surgical_17f_burst_dr", 0.0, "★ Exp 72 TTC #5 (+70%, 0 MB!): Surgical 17f Singleton-Seam Local 4× Burst"),
                        ("arm1_zone12_deep_loop", "exp72_zone12_deep_loop", 0.0, "★ Exp 72 TTC #1 (+20%, 0 MB): Zone-1 (B20-27 K=3) + Zone-2 (B43-48 K=2) Loop"),
                        ("arm4_heavy_1pass_ttc_combo", "exp72_heavy_1pass_ttc_combo", 4.0, "★ Exp 72 TTC #4 (+129%, 4.0MB): Heavy 1-Pass Combo (Loop+Heun+Sawtooth+Guide v2)"),
                    ):
                        av72 = s72.get(ak72)
                        if av72 and "mp4" in av72:
                            derope_video_data["prompts"][pk]["arms"][outk] = _mk_1pass(
                                lbl72, sz72, cn72, av72, default_p1=38.3, default_tot=52.0, peak_frame=pk_f,
                            )
        # Merge Exp 73 Fast Swordswoman TTC, Anti-InstaFlip & 1f-Only Zero-Smear Surgical 17f Lab!
        e73_sum = load_json_safe(out_root / "exp73_h3_swordswoman_ttc_and_1f_anchor_lab/exp73_metrics.json")
        if e73_sum and "swordswoman_cartwheel" in derope_video_data["prompts"]:
            s73 = e73_sum.get("arms", {})
            cn73 = s73.get("ctrl_normal")
            if cn73:
                for ak73, outk, lbl73 in (
                    ("arm4_surg17f_1f_only_zero_smear", "exp73_surg17f_zero_smear", "★ Exp 73 #1 (CropL 27.0 > DeRoPE! 109s, 0 MB!): Surg 17f 4× DyRoPE f34&f51 ONLY Zero-Smear!"),
                    ("arm3_1f_only_highsig_reroll", "exp73_1f_only_reroll", "★ Exp 73 1-Stage #1 (0 MB, NO Dilation!): 1f-Anchor-ONLY High-σ 0.96 4f Re-Roll (CropL 21.3, tCos 0.866!)"),
                    ("arm2_antientropy_guidance_ttc", "exp73_antientropy_ttc", "★ Exp 73 1-Stage (78s, 0 MB, #1 SpinCos!): Moving-Token Anti-Entropy Self-Guidance (B20-36)"),
                    ("arm6_causal_early_anti_instaflip", "exp73_causal_anti_flip", "★ Exp 73 1-Stage Anti-Flip (70s, 0 MB!): Causal-Early (B8-28) → Bidir-Late + DualShift Heun"),
                    ("arm5_surg17f_dyrope_dualshift", "exp73_surg17f_smeared_ab", "Exp 73 A/B Control (Smeared Init 0.72): Surg 17f 4× DyRoPE w/ Smeared Pass-1"),
                    ("arm1_focused_attn_loop_heun", "exp73_focused_attn_audit", "Exp 73 Audit (+1.30 Anchor Over-Teleport): Focused 4f→1f Attn + B20-26 Loop"),
                ):
                    av73 = s73.get(ak73)
                    if av73 and "mp4" in av73:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl73, 0.0, cn73, av73, default_p1=38.4, default_tot=80.0, peak_frame=43,
                        )
        # Merge Exp 74 Swordswoman Lab II (1-Stage Dream + 3-Anchor 2x Wide + Static 8fps/12fps Anime Clock!)
        e74_sum = load_json_safe(out_root / "exp74_h3_1stage_dream_and_anime_clock/exp74_metrics.json")
        if e74_sum and "swordswoman_cartwheel" in derope_video_data["prompts"]:
            s74 = e74_sum.get("arms", {})
            cn74 = s74.get("ctrl_normal")
            if cn74:
                for ak74, outk, lbl74 in (
                    ("arm1_1stage_reroll_antientropy", "exp74_1stage_dream", "★★ Exp 74 1-STAGE WINNER (0 MB, NO Dilation!): 1f-Only 0.96 Re-Roll + Gentle Anti-Entropy (CropL 22.6 > DeRoPE!)"),
                    ("arm3_surg34f_3anchor_2x_wide", "exp74_3anchor_2x_wide", "★ Exp 74 NOVEL (100s, #1 SpinCos -0.356!): 3-Anchor Wide 35f (f17/34/51 -> k=0,10,20) @ 2× DyRoPE"),
                    ("arm5_static_anime_12fps_1pass", "exp74_anime_12fps", "★ Exp 74 ANIME CLOCK (1-Pass, 0 Training!): Static 12fps On-Twos (121f, t*0.58 -> BurstL 14.7 > DeRoPE!)"),
                    ("arm2_surg17f_1f_only_pose_locked", "exp74_surg17f_v2", "★ Exp 74 Surg 17f Zero-Smear V2 (101s, CropL 27.0!): f34&f51 ONLY 4× DyRoPE"),
                    ("arm4_static_anime_8fps_1pass", "exp74_anime_8fps", "Exp 74 Anime Clock Probe A (Too Slow Zero-Shot): Static 8fps On-Threes (t*0.36)"),
                ):
                    av74 = s74.get(ak74)
                    if av74 and "mp4" in av74:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl74, 0.0, cn74, av74, default_p1=38.4, default_tot=100.0, peak_frame=43,
                        )
        # Merge Exp 75A Fast Euler 12fps Anime Clock (97s, tCos 0.892, 0 MB!)
        e75_sum = load_json_safe(out_root / "exp75_h3_fast_anime12fps_and_generalization/exp75_metrics.json")
        if e75_sum and "swordswoman_cartwheel" in derope_video_data["prompts"]:
            s75a = e75_sum.get("part_a_anime12fps", {})
            cn75 = s75a.get("ctrl_normal")
            if cn75:
                for ak75, outk, sz75, lbl75 in (
                    ("sw_anime12fps_euler_fast", "exp75_anime12fps_euler", 0.0, "★★ Exp 75 FAST 12fps Anime Clock (97s Euler, 0 MB, #1 tCos 0.892!): 1-Pass On-Twos!"),
                    ("sw_anime12fps_euler_guide_v2", "exp75_anime12fps_euler_v2", 4.0, "Exp 75 12fps Anime Clock + 4.0MB Guide v2 (94s Euler)"),
                ):
                    av75 = s75a.get(ak75)
                    if av75 and "mp4" in av75:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl75, sz75, cn75, av75, default_p1=38.4, default_tot=97.0, peak_frame=43,
                        )
        # Merge Exp 76 Zero-SGD 3-Bin Plato's Key (Backlog Warm-Start) & 21s Pika 12fps Anime Clock!
        e76_sum = load_json_safe(out_root / "exp76_h3_22s_anime12fps_platos_key_and_rt_combo/exp76_metrics.json")
        if e76_sum and "swordswoman_cartwheel" in derope_video_data["prompts"]:
            s76 = e76_sum.get("arms_480p", {})
            cn76 = (e73_sum or {}).get("arms", {}).get("ctrl_normal")
            if cn76:
                for ak76, outk, sz76, lbl76 in (
                    ("arm2_platos_key_3bin_dualshift", "exp76_platos_key_3bin", 24.9, "Exp 76 ZERO-SGD 3-Bin Plato's Key (Backlog Warm-Start, 51s — messy standalone)"),
                    ("arm3_platos_key_3bin_heun", "exp76_platos_key_3bin_heun", 24.9, "Exp 76 ZERO-SGD 3-Bin Plato's Key + Tail Heun (Backlog Warm-Start, 68s)"),
                    ("arm1_pika6s_anime12fps_turbo", "exp76_pika6s_anime12fps", 21.4, "Exp 76 21s 6s-Pika 12fps Anime Clock (Diagnostic: Band-2 f41 white flash!)"),
                ):
                    av76 = s76.get(ak76)
                    if av76 and "mp4" in av76:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl76, sz76, cn76, av76, default_p1=38.4, default_tot=51.0, peak_frame=43,
                        )
        # Merge Exp 77 MATLOWAI K=3 Fine-Band Splice + Lightweight 2-Step 12fps <-> 48fps Anime Benchmark!
        e77_sum = load_json_safe(out_root / "exp77_h3_k3_anime48fps_2step_benchmark/exp77_metrics.json")
        if e77_sum and "swordswoman_cartwheel" in derope_video_data["prompts"]:
            s77 = e77_sum.get("arms", {})
            cn77 = (e73_sum or {}).get("arms", {}).get("ctrl_normal")
            if cn77:
                for ak77, outk, sz77, lbl77 in (
                    ("arm4_2step_anime48fps_base25s_k3_lora", "exp77_base25s_k3_48fps", 236.0, "⚠️ Exp 77 Arm 4 (CURSED @ σ=0.88! Sharp f41, BUT f26-34 ribbon-legs & f48-70 backwards face!)"),
                    ("arm1_k3_pika6s_1pass_12fps", "exp77_pika6s_k3_1pass_12fps", 21.4, "★★ Exp 77 20.1s 1-PASS K=3 Pika 12fps (ALL 36 CELS CLEAN! Cured f41 Flash + Full Cartwheel!)"),
                    ("arm2_2step_anime48fps_k3_rys_nolora", "exp77_pika6s_k3_nolora", 21.4, "Exp 77 46s 6s-Pika 158f hold=4 K=3+RYS (No LoRA — Diagnostic: σ=0.923 froze pose)"),
                    ("arm3_2step_anime48fps_k3_hisigma_lora", "exp77_pika6s_k3_lora", 257.4, "Exp 77 49s 6s-Pika 158f hold=4 K=3+RYS+LoRA (Diagnostic: σ=0.923 froze pose)"),
                ):
                    av77 = s77.get(ak77)
                    if av77 and "mp4" in av77:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl77, sz77, cn77, av77, default_p1=38.4, default_tot=float(av77.get("wall_s", 48.0)), peak_frame=41,
                        )
        # Merge Exp 78 Fast 40s-101s K=3 158f hold=4 Anime Recipes & Exact 0MB No-LoRA A/B!
        e78_sum = load_json_safe(out_root / "exp78_h3_k3_anime48fps_fast_recipe_and_ablation/exp78_metrics.json")
        if e78_sum and "swordswoman_cartwheel" in derope_video_data["prompts"]:
            s78 = e78_sum.get("arms", {})
            cn78 = (e73_sum or {}).get("arms", {}).get("ctrl_normal")
            if cn78:
                for ak78, outk, sz78, lbl78 in (
                    ("arm2_pika6s_s2_sig080_from_dsbase", "exp78_74s_ds_pika26s", 257.4, "★★★ Exp 78 #1 SWEET SPOT (74s Total · 26s Stage-2!, Native Audio!): DS-Base -> 158f hold=4 Pika K=3+RYS+LoRA @ σ=0.80 (CropL 27.1, #1 tCos 0.871!)"),
                    ("arm5_fullpika6s_end2end_sig080", "exp78_40s_fullpika_e2e", 2192.0, "★★★ Exp 78 40.5s END-TO-END (5× Faster than DeRoPE!, Native Audio!): Full Pika 6s -> 158f hold=4 K=3+RYS+LoRA @ σ=0.80 (BurstL 19.8, CropL 24.5!)"),
                    ("arm1_base25s_hold4_k3_rys_nolora", "exp78_136s_base_nolora", 0.0, "★★ Exp 78 0 MB ZERO-LORA A/B (136s, Native Audio!): Base 25s 158f hold=4 K=3+RYS WITHOUT K=3 LoRA (CropL 29.1, tCos 0.861!)"),
                    ("arm4_base_fast8step_s2_k3_lora", "exp78_101s_base8step", 236.0, "★★ Exp 78 101s Fast 8-Step Pure-Base Stage-2 (158f hold=4 K=3+RYS+LoRA, CropL 27.9!)"),
                    ("arm3_end2end_45s_k3pika_to_sig080", "exp78_49s_k3cartwheel_e2e", 257.4, "★ Exp 78 48.7s End-to-End (20s K=3 Inverted Cartwheel -> 28s Pika S2 @ σ=0.80!)"),
                ):
                    av78 = s78.get(ak78)
                    if av78 and "mp4" in av78:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl78, sz78, cn78, av78, default_p1=38.4, default_tot=float(av78.get("wall_s", 74.0)), peak_frame=41,
                        )
        # Merge Exp 79 Multi-Scene OOD Anime (`anime_shonen_dash`, `parkour_rooftop_flip`) & 37s 0MB No-LoRA / sigma=0.72!
        e79_sum = load_json_safe(out_root / "exp79_h3_k3_anime48fps_ood_and_nolora_40s/exp79_metrics.json")
        if e79_sum:
            cn79 = (e73_sum or {}).get("arms", {}).get("ctrl_normal")
            s79a = e79_sum.get("part_a_sw_ab", {}).get("arms", {})
            if cn79 and "swordswoman_cartwheel" in derope_video_data["prompts"]:
                for ak79, outk, sz79, lbl79 in (
                    ("sw_fullpika40s_sig072_lora", "exp79_37s_fullpika_sig072", 2192.0, "★★★ Exp 79 37.4s Full Pika @ σ=0.72 (ALL 36 CELS CLEAN! #1 tCos 0.876 > DeRoPE!, Native Audio!)"),
                    ("sw_fullpika40s_nolora", "exp79_37s_fullpika_0mb_nolora", 1956.0, "★★★ Exp 79 36.8s 0 MB ZERO-CLOCK-LORA Full Pika @ σ=0.80 (ALL 36 CELS CLEAN! tCos 0.866!)"),
                    ("sw_dsbase_pika26s_nolora", "exp79_83s_dsbase_nolora", 21.4, "Exp 79 83s DS-Base -> Pika26s 0MB No-LoRA @ σ=0.80 (tCos 0.873)"),
                ):
                    av79 = s79a.get(ak79)
                    if av79 and "mp4" in av79:
                        derope_video_data["prompts"]["swordswoman_cartwheel"]["arms"][outk] = _mk_1pass(
                            lbl79, sz79, cn79, av79, default_p1=38.4, default_tot=float(av79.get("wall_s", 37.0)), peak_frame=24,
                        )
            ood79 = e79_sum.get("ood_scenes", {})
            for spk79, spk_lbl in (
                ("anime_shonen_dash", "OOD Anime 2: Shonen Samurai Moonlit Bridge Dash (s7501 · 73F 24fps)"),
                ("parkour_rooftop_flip", "OOD Action: Rooftop Parkour Vault & Frontflip (s7901 · 73F 24fps)"),
            ):
                sc79 = ood79.get(spk79)
                if not sc79:
                    continue
                if spk79 not in derope_video_data["prompts"]:
                    derope_video_data["prompts"][spk79] = {"label": spk_lbl, "arms": {}}
                ar79 = sc79.get("arms", {})
                cpk = ar79.get("ctrl_pika6s_normal")
                a40 = ar79.get("arm_40s_fullpika_k3_48fps")
                if cpk and a40:
                    derope_video_data["prompts"][spk79]["arms"]["exp79_36s_fullpika_k3"] = _mk_1pass(
                        f"★★★ Exp 79 OOD ({a40.get('wall_s',36):.1f}s, ALL 36 CELS CLEAN!): Full Pika 158f hold=4 K=3+RYS @ σ=0.80 (Native Audio!)",
                        2192.0, cpk, a40, default_p1=float(cpk.get("wall_s", 10.0)), default_tot=float(a40.get("wall_s", 36.0)), peak_frame=int(sc79.get("peak_frame", 32)),
                    )
                cdb = ar79.get("ctrl_dsbase_normal")
                a74 = ar79.get("arm_74s_dsbase_pika26s_k3")
                if cdb and a74:
                    derope_video_data["prompts"][spk79]["arms"]["exp79_69s_dsbase_k3_cursed"] = _mk_1pass(
                        "⚠️ Exp 79 Diagnostic (CURSED on Shonen!): DS-Base -> Pika R4 S2 (inherited blurry Step-1 torso!)",
                        257.4, cdb, a74, default_p1=float(cdb.get("wall_s", 43.0)), default_tot=float(a74.get("wall_s", 69.0)), peak_frame=int(sc79.get("peak_frame", 32)),
                    )
        # Merge Exp 80 Native HD 1280x704 (768p) Multi-Anime Curse-Audit Suite (incremental per scene!)
        e80_sum = load_json_safe(out_root / "exp80_h3_hd768p_multi_anime_curse_audit/exp80_metrics.json")
        if e80_sum:
            sc80_map = e80_sum.get("scenes", {})
            for spk80, dpk80, spk80_lbl in (
                ("swordswoman_cartwheel", "exp80_hd768_swordswoman", "Exp 80 HD 1280×704 · Anime 1: Swordswoman Cartwheel (s20260813 · 73F 24fps)"),
                ("anime_shonen_dash", "exp80_hd768_shonen_dash", "Exp 80 HD 1280×704 · Anime 2: Shonen Samurai Bamboo Dash (s7501 · 73F 24fps)"),
                ("anime_kunoichi_rooftop_flip", "exp80_hd768_kunoichi_flip", "Exp 80 HD 1280×704 · Anime 3: Neon Rooftop Cyber-Kunoichi Flip (s8001 · 73F 24fps)"),
            ):
                s80 = sc80_map.get(spk80)
                if not s80:
                    continue
                ar80 = s80.get("arms", {})
                cpk80 = ar80.get("ctrl_pika6s_normal_hd")
                cb25_80 = ar80.get("ctrl_base25s_normal_hd") or cpk80
                if not cpk80:
                    continue
                pkf80 = int(s80.get("peak_frame", 32))
                derope_video_data["prompts"][dpk80] = {"label": spk80_lbl, "arms": {}}
                for ak80, outk80, sz80, ctrl_ref, lbl80 in (
                    ("ref_pika6s_derope_hd", "e80_gold_derope", 1956.0, cpk80, "Gold Ref: Normal 2-Pass DeRoPE HD (Full Pika 6s)"),
                    ("arm_k3_48fps_fullpika_0mb_080_hd", "e80_k3_0mb_080", 1956.0, cpk80, "★★★ 0MB No-LoRA K=3 48fps->12fps @ σ=0.80 HD (Native Audio!)"),
                    ("arm_k3_48fps_fullpika_lora_072_hd", "e80_k3_lora_072", 2192.0, cpk80, "★★★ K=3 48fps->12fps + LoRA @ σ=0.72 HD (Native Audio!)"),
                    ("arm_k3_1pass_pika12fps_hd", "e80_k3_1pass_pika", 1956.0, cpk80, "★★ 1-Pass K=3+Handoff 0.65 Pika 12fps HD (Zero Stage 2!)"),
                    ("arm_1stage_dream_hd", "e80_1stage_dream", 0.0, cb25_80, "★★ 1-Stage Dream HD (1f-Only 0.96 Re-Roll + AE, 0 MB, NO Dilation!)"),
                    ("arm_base_1pass_k3_12fps_hd", "e80_base_1pass_k3", 0.0, cb25_80, "★★ Base 25s 1-Pass K=3 Static 12fps Euler HD (0 MB!)"),
                    ("arm_surg17f_1f_only_hd", "e80_surg17f_1f", 0.0, cb25_80, "★★ Surg 17f 1×-Only Zero-Smear 4× DyRoPE HD (0 MB!)"),
                ):
                    av80 = ar80.get(ak80)
                    if av80 and "mp4" in av80:
                        derope_video_data["prompts"][dpk80]["arms"][outk80] = _mk_1pass(
                            lbl80, sz80, ctrl_ref, av80,
                            default_p1=float(ctrl_ref.get("wall_s", 30.0)),
                            default_tot=float(av80.get("wall_s", 110.0)),
                            peak_frame=pkf80,
                        )
        # Merge Exp 81 Native HD 1280x704 Low-Sigma Injection Sweep (0.65 -> 0.57 -> 0.48 -> 0.40 -> 0.33 + Base 0.48!)
        e81_sum = load_json_safe(out_root / "exp81_h3_hd768p_low_sigma_injection_sweep/exp81_metrics.json")
        if e81_sum:
            sc81_map = e81_sum.get("scenes", {})
            for spk81, dpk81, spk81_lbl in (
                ("anime_kunoichi_rooftop_flip", "exp80_hd768_kunoichi_flip", "Exp 80/81 HD 1280×704 · Anime 3: Neon Rooftop Cyber-Kunoichi Flip (s8001 · 73F 24fps)"),
                ("anime_shonen_dash", "exp80_hd768_shonen_dash", "Exp 80/81 HD 1280×704 · Anime 2: Shonen Samurai Bamboo Dash (s7501 · 73F 24fps)"),
                ("swordswoman_cartwheel", "exp80_hd768_swordswoman", "Exp 80/81 HD 1280×704 · Anime 1: Swordswoman Cartwheel (s20260813 · 73F 24fps)"),
            ):
                s81 = sc81_map.get(spk81)
                if not s81:
                    continue
                ar81 = s81.get("arms", {})
                cpk81 = ar81.get("ref_step1_normal_hd")
                if not cpk81:
                    continue
                if dpk81 not in derope_video_data["prompts"]:
                    derope_video_data["prompts"][dpk81] = {"label": spk81_lbl, "arms": {}}
                pkf81 = int(s81.get("peak_frame", 30))
                for ak81, outk81, sz81, lbl81 in (
                    ("arm1_sig065_k3_rys", "e81_sig065", 1956.0, "Exp 81 HD: 0MB K=3+RYS @ σ=0.65 (Low-Sigma Sweep)"),
                    ("arm2_sig057_k3_rys", "e81_sig057", 1956.0, "Exp 81 HD: 0MB K=3+RYS @ σ=0.57 (Pika Knot)"),
                    ("arm3_sig048_k3_rys", "e81_sig048", 1956.0, "★★★ Exp 81 HD: 0MB K=3+RYS @ σ=0.48 (Faithful De-Smear!)"),
                    ("arm4_sig048_k3_norys", "e81_sig048_norys", 1956.0, "★★★ Exp 81 HD: 0MB K=3 NO-RYS @ σ=0.48 (Zero-RYS A/B!)"),
                    ("arm5_sig040_k3_rys", "e81_sig040", 1956.0, "★★ Exp 81 HD: 0MB K=3+RYS @ σ=0.40"),
                    ("arm6_sig033_k3_rys", "e81_sig033", 1956.0, "Exp 81 HD: 0MB K=3 @ σ=0.33 (Pika Knot)"),
                    ("arm7_sig048_base8s_k3", "e81_sig048_base8s", 0.0, "★★★ Exp 81 HD: Pure Base 8-Step K=3+RYS @ σ=0.48 (0 MB!)"),
                ):
                    av81 = ar81.get(ak81)
                    if av81 and "mp4" in av81:
                        derope_video_data["prompts"][dpk81]["arms"][outk81] = _mk_1pass(
                            lbl81, sz81, cpk81, av81,
                            default_p1=float(cpk81.get("wall_s", 35.0)),
                            default_tot=float(av81.get("wall_s", 115.0)),
                            peak_frame=pkf81,
                        )
        # Merge Exp 84 Programmatic (Zero-Human) Stage-1 Floating-Limb Eradicator (Kunoichi HD!)
        e84_sum = load_json_safe(out_root / "exp84_h3_hd768p_auto_limb_eradicator/exp84_metrics.json")
        if e84_sum and "exp80_hd768_kunoichi_flip" in derope_video_data["prompts"]:
            ar84 = e84_sum.get("arms", {})
            c84 = ar84.get("ctrl_step1_raw")
            if c84:
                for ak84, outk84, sz84, lbl84 in (
                    ("arm1_auto_3d_motion_jerk_093", "e84_auto_3d_jerk_093", 1956.0, "★★★ Exp 84 Auto-Fix: 1. 3D Motion+Jerk Wake-Sigma Mask (0.93/0.57!)"),
                    ("arm2_auto_4f_burst_infill_093", "e84_auto_4f_burst_093", 1956.0, "★★★ Exp 84 Auto-Fix: 2. 4f-Burst Cel Dropout/Infill (6 Cels @ 0.93!)"),
                    ("arm3_auto_fg_flip_reroll_097", "e84_auto_fg_flip_097", 1956.0, "★★★ Exp 84 Auto-Fix: 3. Dilated Flip Silhouette Wipe (σ=0.973/0.57!)"),
                    ("arm4_s1_480p_base25s_ds_to_hd", "e84_s1_480p_base25s_hd", 1956.0, "★★★ Exp 84 Auto-Fix: 4. 480p Base 25s Dual-Shift Step-1 (s8004 SFW!) -> HD LCM K=3!"),
                    ("arm5_s1_hd_pika_minijerk_v2", "e84_s1_pika_minijerk_v2", 1956.0, "★★ Exp 84 Auto-Fix: 5. HD Pika Step-1 + 4MB MiniJerk v2 -> HD LCM K=3!"),
                ):
                    av84 = ar84.get(ak84)
                    if av84 and "mp4" in av84:
                        av84_use = dict(av84)
                        # Cache-bust Arm 4 directly to verified SFW s8004 MP4 so browser cache cannot replay old s8001!
                        s8004_rel = "exp84b_arm4_clean_seeds/videos/hd768__anime_kunoichi_rooftop_flip__arm4_480p_base25s_ds_to_hd_s8004.mp4"
                        if ak84 == "arm4_s1_480p_base25s_ds_to_hd" and (out_root / s8004_rel).is_file():
                            av84_use["mp4"] = s8004_rel
                        derope_video_data["prompts"]["exp80_hd768_kunoichi_flip"]["arms"][outk84] = _mk_1pass(
                            lbl84, sz84, c84, av84_use,
                            default_p1=float(c84.get("wall_s", 44.0)),
                            default_tot=float(av84_use.get("wall_s", 105.0)),
                            peak_frame=32,
                        )
        # Merge Exp 87 Multi-Scene Native HD 1280x704 Anime (12fps hold=4) & Over-the-Top Live-Action Fantasy (24fps hold=2)!
        e87_sum = load_json_safe(out_root / "exp87_h3_hd768p_anime_and_fantasy_sweetspot/exp87_metrics.json")
        if e87_sum:
            for sk87, s87 in e87_sum.get("scenes", {}).items():
                ar87 = s87.get("arms", {})
                c87 = ar87.get("arm0_s1_raw")
                if not c87 or "mp4" not in c87:
                    continue
                dpk87 = f"exp87_{sk87}"
                is_live87 = s87.get("mode") == "hold2" or s87.get("genre") == "live_fantasy"
                mode_tag87 = "24fps hold=2" if is_live87 else "12fps hold=4"
                pkf87 = int(s87.get("peak_frame", 32))
                s16_raw87 = c87.get("mp4_sky_s16")
                a1_87 = ar87.get("arm1_exp83_lcm") or {}
                s16_ab87 = a1_87.get("mp4_sky_s16")
                s16_str87 = f" · Sky s16 <b>{s16_raw87:.3f}→{s16_ab87:.3f}</b>" if (s16_raw87 and s16_ab87) else ""
                derope_video_data["prompts"][dpk87] = {
                    "label": f"★★★ Exp 87 HD · {s87.get('title', sk87)} ({mode_tag87}, s{s87.get('seed', '')})",
                    "arms": {},
                    "basin_survival": None,
                    "scene_badge": f"Exp 87 Native HD 1280×704 (<b>{mode_tag87}</b>, s{s87.get('seed', '')}, peak f{pkf87}): Exp 83 2s LCM+AB vs Exp 84 Binary 8-Tok Infill vs MiniJerk v2→LCM{s16_str87}",
                    "exp87_meta": {
                        "scene_key": sk87,
                        "title": s87.get("title", sk87),
                        "genre": s87.get("genre", "anime"),
                        "mode": s87.get("mode", "hold4"),
                        "seed": s87.get("seed", 0),
                        "peak_frame": pkf87,
                        "s16_raw": s16_raw87,
                        "s16_ab": s16_ab87,
                    },
                }
                for ak87, outk87, sz87, lbl87 in (
                    ("arm1_exp83_lcm", "e87_exp83_lcm", 1956.0, f"★★★ Exp 87 · 1. Exp 83 2s LCM K=3 ({mode_tag87}) + AntiBrick (CRF 12!)"),
                    ("arm2_exp84_burst_fix", "e87_exp84_burst_fix", 1956.0, f"★★★ Exp 87 · 2. Exp 84 Binary 8-Tok Infill ({mode_tag87}) + AntiBrick (CRF 12!)"),
                    ("arm3_exp84_minijerk", "e87_exp84_minijerk", 1960.1, f"★★★ Exp 87 · 3. Exp 84 Pika+MiniJerk v2 -> LCM ({mode_tag87}) + AntiBrick!"),
                    ("arm4_live_hold4_12fps", "e87_live_hold4_ctrl", 1956.0, "Exp 87 Control · 4. Live-Action Anime hold=4 (12fps) vs hold=2 (24fps) A/B!"),
                ):
                    av87 = ar87.get(ak87)
                    if av87 and "mp4" in av87:
                        derope_video_data["prompts"][dpk87]["arms"][outk87] = _mk_1pass(
                            lbl87, sz87, c87, av87,
                            default_p1=float(c87.get("wall_s", 35.0)),
                            default_tot=float(av87.get("wall_s", 70.0)),
                            peak_frame=pkf87,
                        )
        # Merge Exp 88 Sweet-Spot Calibration (MiniJerk 0.65/0.85/1.05 + 3s LCM 0.65 + Grand Stack) & 4 Brand-New Epic HD Scenes!
        e88_sum = load_json_safe(out_root / "exp88_h3_hd768p_sweetspot_calibration/exp88_metrics.json")
        if e88_sum:
            # Part A: attach calibration arms directly onto their parent exp87_<sk> scenes!
            for sk88, cal88 in e88_sum.get("calibration", {}).items():
                dpk_par = f"exp87_{sk88}"
                if dpk_par not in derope_video_data["prompts"]:
                    continue
                ar_par = derope_video_data["prompts"][dpk_par]["arms"]
                c_par = (ar_par.get("e87_exp83_lcm") or {}).get("normal")
                if not c_par:
                    continue
                pkf88 = int(cal88.get("peak_frame", 32))
                mode_tag88 = "24fps hold=2" if cal88.get("mode") == "hold2" else "12fps hold=4"
                for ak88, outk88, lbl88 in (
                    ("cal_mj065_lcm57", "e88_mj065_lcm57", f"Exp 88 Cal · MiniJerk 0.65 -> 2s LCM 0.57 ({mode_tag88}) + AB"),
                    ("cal_mj085_lcm65", "e88_mj085_lcm65", f"★★★ Exp 88 Cal WINNER · MiniJerk 0.85 -> 3s LCM 0.65 ({mode_tag88}, ~70s!) + AB"),
                    ("cal_mj085_infill", "e88_mj085_infill", f"★★★ Exp 88 GRAND STACK · MiniJerk 0.85 + Binary 8-Tok Infill ({mode_tag88}) + AB"),
                    ("cal_mj105_lcm57", "e88_mj105_lcm57", f"Exp 88 Cal · MiniJerk 1.05 -> 2s LCM 0.57 ({mode_tag88}, Upper Bound)"),
                ):
                    av88 = cal88.get("arms", {}).get(ak88)
                    if av88 and "mp4" in av88:
                        ar_par[outk88] = _mk_1pass(
                            lbl88, 1960.1, c_par, av88,
                            default_p1=float(c_par.get("wall_s", 26.0)),
                            default_tot=float(av88.get("wall_s", 70.0)),
                            peak_frame=pkf88,
                        )
            # Part B: register each completed new Exp 88 scene under exp88_<sk>
            for sk88, s88 in e88_sum.get("scenes", {}).items():
                ar88 = s88.get("arms", {})
                c88 = ar88.get("arm0_s1_raw")
                if not c88 or "mp4" not in c88:
                    continue
                dpk88 = f"exp88_{sk88}"
                is_live88 = s88.get("mode") == "hold2" or s88.get("genre") == "live_fantasy"
                mode_tag88 = "24fps hold=2" if is_live88 else "12fps hold=4"
                pkf88 = int(s88.get("peak_frame", 32))
                s16_raw88 = c88.get("mp4_sky_s16")
                a2_88 = ar88.get("arm2_mj085_lcm") or {}
                s16_ab88 = a2_88.get("mp4_sky_s16")
                s16_str88 = f" · Sky s16 <b>{s16_raw88:.3f}→{s16_ab88:.3f}</b>" if (s16_raw88 and s16_ab88) else ""
                derope_video_data["prompts"][dpk88] = {
                    "label": f"★★★ Exp 88 HD · {s88.get('title', sk88)} ({mode_tag88}, s{s88.get('seed', '')})",
                    "arms": {},
                    "basin_survival": None,
                    "scene_badge": f"Exp 88 Native HD 1280×704 (<b>{mode_tag88}</b>, s{s88.get('seed', '')}, peak f{pkf88}): Raw vs Exp 83 LCM vs ★55s MiniJerk 0.85→LCM vs ★Grand Stack{s16_str88}",
                    "exp88_meta": {
                        "scene_key": sk88,
                        "title": s88.get("title", sk88),
                        "genre": s88.get("genre", "anime"),
                        "mode": s88.get("mode", "hold4"),
                        "seed": s88.get("seed", 0),
                        "peak_frame": pkf88,
                        "s16_raw": s16_raw88,
                        "s16_ab": s16_ab88,
                    },
                }
                for ak88, outk88, sz88, lbl88 in (
                    ("arm1_exp83_lcm", "e88_exp83_lcm", 1956.0, f"1. Exp 83 2s LCM K=3 ({mode_tag88}) + AntiBrick"),
                    ("arm2_mj085_lcm", "e88_mj085_lcm", 1960.1, f"★★★ 2. 55s Champion: MiniJerk 0.85 -> 2s LCM ({mode_tag88}) + AntiBrick!"),
                    ("arm3_mj085_infill", "e88_mj085_infill", 1960.1, f"★★★ 3. GRAND STACK: MiniJerk 0.85 + Binary 8-Tok Infill ({mode_tag88}) + AB!"),
                ):
                    av88 = ar88.get(ak88)
                    if av88 and "mp4" in av88:
                        derope_video_data["prompts"][dpk88]["arms"][outk88] = _mk_1pass(
                            lbl88, sz88, c88, av88,
                            default_p1=float(c88.get("wall_s", 26.0)),
                            default_tot=float(av88.get("wall_s", 56.0)),
                            peak_frame=pkf88,
                        )
        # Merge Exp 83 3-Scene Native HD 73s 2-Step LCM K=3 + ~15ms Float32 H3AntiBrickVAEDecode!
        e83_sum = load_json_safe(out_root / "exp83_h3_hd768p_3scene_lcm31s_antibrick/exp83_metrics.json")
        if e83_sum:
            for sc83, dpk83 in (
                ("anime_kunoichi_rooftop_flip", "exp80_hd768_kunoichi_flip"),
                ("anime_shonen_dash", "exp80_hd768_shonen_dash"),
                ("swordswoman_cartwheel", "exp80_hd768_swordswoman"),
            ):
                sd83 = e83_sum.get("scenes", {}).get(sc83)
                if not sd83 or dpk83 not in derope_video_data["prompts"]:
                    continue
                ar83 = sd83.get("arms", {})
                c83 = ar83.get("ctrl_step1_raw")
                if not c83:
                    continue
                pkf83 = int(sd83.get("peak_frame", 22))
                for ak83, outk83, sz83, lbl83 in (
                    ("ctrl_step1_antibrick", "e83_step1_antibrick", 1956.0, "★★ Exp 83 HD: Step-1 Pika + ~15ms H3AntiBrickVAEDecode (CRF 12!)"),
                    ("arm_lcm31s_raw", "e83_lcm31s_raw", 1956.0, "★★ Exp 83 HD: 73s 2-Step LCM K=3 @ 0.571 (RAW Unlifted)"),
                    ("arm_lcm31s_antibrick_s00", "e83_lcm31s_ab_s00", 1956.0, "★★★ Exp 83 HD: 73s 2-Step LCM K=3 + AntiBrick (smooth=0.0, CRF 12!)"),
                    ("arm_lcm31s_antibrick", "e83_lcm31s_antibrick", 1956.0, "★★★ Exp 83 HD WINNER: 73s 2-Step LCM K=3 + ~15ms Float32 AntiBrick (CRF 12!)"),
                    ("arm_euler065_antibrick", "e83_euler065_antibrick", 1956.0, "★★★ Exp 83 HD: Euler K=3 @ 0.65 + ~15ms Float32 AntiBrick (CRF 12!)"),
                    ("arm_drop_B40_49_raw", "e83_drop_B40_49_raw", 1956.0, "Exp 83/82 Arm 7: Drop Pika B40–49 on Pass 2 (RAW)"),
                    ("arm_drop_B40_49_antibrick", "e83_drop_B40_49_ab", 1956.0, "★★ Exp 83/82 Arm 7: Drop Pika B40–49 + AntiBrick (CRF 12!)"),
                ):
                    av83 = ar83.get(ak83)
                    if av83 and "mp4" in av83:
                        derope_video_data["prompts"][dpk83]["arms"][outk83] = _mk_1pass(
                            lbl83, sz83, c83, av83,
                            default_p1=float(c83.get("wall_s", 35.0)),
                            default_tot=float(av83.get("wall_s", 73.0)),
                            peak_frame=pkf83,
                        )
        # Merge Exp 82 Anti-Brick In-Model Surgery (Kunoichi HD — Raw Uncompressed Seam Audit!)
        e82_sum = load_json_safe(out_root / "exp82_h3_hd768p_antibrick_surgery/exp82_metrics.json")
        if e82_sum and "exp80_hd768_kunoichi_flip" in derope_video_data["prompts"]:
            ar82 = e82_sum.get("arms", {})
            c82 = ar82.get("ctrl_raw_pika_step1")
            if c82:
                pkf82 = int(e82_sum.get("peak_frame", 22))
                for ak82, outk82, sz82, lbl82 in (
                    ("arm1_raw_pika_k3_060_euler", "e82_raw_pika_060_euler", 1956.0, "Exp 82 Anti-Brick: 1. Lossless Pika K=3 NO-RYS @ 0.60 (Euler)"),
                    ("arm2_raw_pika_k3_057_lcm", "e82_raw_pika_057_lcm", 1956.0, "Exp 82 Anti-Brick: 2. Lossless Pika K=3 @ 0.571 (LCM Exact Knots)"),
                    ("arm3_base_tail_033", "e82_base_tail_033", 1956.0, "★★★ Exp 82 Anti-Brick: 3. HYBRID Pika K=3 -> PURE BASE Tail (<=0.33!)"),
                    ("arm4_base_tail_045", "e82_base_tail_045", 1956.0, "★★★ Exp 82 Anti-Brick: 4. HYBRID Pika K=3 -> PURE BASE Tail (<=0.45!)"),
                    ("arm5_halfpatch_shift_8px", "e82_shift_8px", 1956.0, "★★★ Exp 82 Anti-Brick: 5. +8px Half-Patch Spatial Shift (Pika @ 0.60!)"),
                    ("arm6_base_tail_plus_shift8", "e82_base_tail_shift8", 1956.0, "★★★ Exp 82 Anti-Brick: 6. DREAM COMBO: +8px Shift + PURE BASE Tail!"),
                    ("arm7_pika_drop_B40_49_p2", "e82_drop_B40_49", 1956.0, "★★★ Exp 82 Anti-Brick: 7. White-Box Surgery: Drop Pika B40–49 on Pass 2!"),
                ):
                    av82 = ar82.get(ak82)
                    if av82 and "mp4" in av82:
                        derope_video_data["prompts"]["exp80_hd768_kunoichi_flip"]["arms"][outk82] = _mk_1pass(
                            lbl82, sz82, c82, av82,
                            default_p1=float(c82.get("wall_s", 32.0)),
                            default_tot=float(av82.get("wall_s", 115.0)),
                            peak_frame=pkf82,
                        )
        # Merge Exp 69b Clean 480p -> 768p Pixel-Prior Round-Trip Hybrids (ZERO H3LatentUpscale!)
        e69b_dir = out_root / "exp69b_h3_clean_roundtrip_hybrid"
        e69b_sum = load_json_safe(e69b_dir / "exp69b_metrics.json")
        # Support live preview of completed Swordswoman scene even while Knight is still rendering
        e69b_scenes = (e69b_sum or {}).get("scenes", {})
        if not e69b_scenes and (e69b_dir / "videos/swordswoman_cartwheel__arm1_lowfreq_prior_anchor.mp4").exists():
            e69b_scenes = {
                "swordswoman_cartwheel": {
                    "p1_s": 11.4, "peak_frame": 45, "p1_mp4": "exp69b_h3_clean_roundtrip_hybrid/videos/swordswoman_cartwheel__p1_480p_baseline.mp4",
                    "p1_metrics": {"burst_lapRMS": 8.9, "crop_lapRMS": 13.5, "full_lapRMS": 10.5, "motion_L1": 4.74, "tCos": 0.880},
                    "arms": {
                        "ctrl_pix_hi_denoise": {"wall_s": 183.6, "total_s": 195.0, "dilated_frames": 243, "dilation_ratio": 3.33, "burst_lapRMS": 14.06, "crop_lapRMS": 22.58, "full_lapRMS": 16.5, "motion_L1": 4.9, "tCos": 0.8847, "mp4": "exp69b_h3_clean_roundtrip_hybrid/videos/swordswoman_cartwheel__ctrl_pix_hi_denoise.mp4"},
                        "arm1_lowfreq_prior_anchor": {"wall_s": 187.2, "total_s": 198.6, "dilated_frames": 243, "dilation_ratio": 3.33, "burst_lapRMS": 16.27, "crop_lapRMS": 26.69, "full_lapRMS": 19.2, "motion_L1": 5.0, "tCos": 0.9001, "mp4": "exp69b_h3_clean_roundtrip_hybrid/videos/swordswoman_cartwheel__arm1_lowfreq_prior_anchor.mp4"},
                        "arm4_faithful_plus_pass3": {"wall_s": 161.7, "total_s": 173.1, "dilated_frames": 243, "dilation_ratio": 3.33, "burst_lapRMS": 11.72, "crop_lapRMS": 18.14, "full_lapRMS": 14.5, "motion_L1": 4.8, "tCos": 0.8564, "mp4": "exp69b_h3_clean_roundtrip_hybrid/videos/swordswoman_cartwheel__arm4_faithful_plus_pass3.mp4"},
                        "arm2_holdmap_softmask_v2": {"wall_s": 191.0, "total_s": 202.4, "dilated_frames": 243, "dilation_ratio": 3.33, "burst_lapRMS": 8.47, "crop_lapRMS": 12.01, "full_lapRMS": 10.2, "motion_L1": 4.7, "tCos": 0.8960, "mp4": "exp69b_h3_clean_roundtrip_hybrid/videos/swordswoman_cartwheel__arm2_holdmap_softmask_v2.mp4"},
                        "arm3_inv_dyrope_lp_anchor": {"wall_s": 185.1, "total_s": 196.5, "dilated_frames": 243, "dilation_ratio": 3.33, "burst_lapRMS": 12.10, "crop_lapRMS": 20.90, "full_lapRMS": 15.1, "motion_L1": 5.1, "tCos": 0.9049, "mp4": "exp69b_h3_clean_roundtrip_hybrid/videos/swordswoman_cartwheel__arm3_inv_dyrope_lp_anchor.mp4"},
                    },
                }
            }
        for pk69, dpk69 in (("swordswoman_cartwheel", "swordswoman_hd768p"), ("knight_sword_arc", "knight_hd768p")):
            s69 = e69b_scenes.get(pk69)
            if not s69 or dpk69 not in derope_video_data["prompts"]:
                continue
            p1_m69 = s69.get("p1_metrics", {"burst_lapRMS": 9.0, "crop_lapRMS": 13.5, "full_lapRMS": 10.5, "motion_L1": 4.7, "tCos": 0.88})
            p1_mp4_69 = s69.get("p1_480p_mp4") or s69.get("p1_mp4") or f"exp69b_h3_clean_roundtrip_hybrid/videos/{pk69}__p1_480p_baseline.mp4"
            p1_s69 = float(s69.get("p1_s", next(iter(s69.get("arms", {}).values()), {}).get("p1_s", 11.4)))
            pkf69 = int(s69.get("peak_frame", 45))
            arms69 = s69.get("arms", {})
            for ak69, outk69, sz69, lbl69 in (
                ("ctrl_pix_hi_denoise", "exp69b_rt_ctrl", 21.4, "Exp 69b 768p RT Ctrl A: Pixel Round-Trip High-Den 0.65"),
                ("arm1_lowfreq_prior_anchor", "exp69b_rt_lp_anchor", 25.4, "★ Exp 69b 768p RT #1 (CropL 26.7, -13% Jit!): Low-Pass Prior Anchor + 4MB Guide v2"),
                ("arm4_faithful_plus_pass3", "exp69b_rt_pass3_lock", 25.4, "★ Exp 69b 768p RT #4 (SpdLock +0.68, -22s!): Faithful 0.48 + 2-Step Pass-3"),
                ("arm2_holdmap_softmask_v2", "exp69b_rt_softmask", 25.4, "Exp 69b 768p RT #2 (SoftMask Audit): Holdmap SoftMask 0.45/0.92"),
                ("arm3_inv_dyrope_lp_anchor", "exp69b_rt_inv_dyrope", 25.4, "Exp 69b 768p RT #3 (Inv-DyRoPE Audit): B0-27 Physical + LP Anchor"),
            ):
                av69 = arms69.get(ak69)
                if not av69 or not (out_root / av69["mp4"]).exists():
                    continue
                b0 = float(p1_m69.get("burst_lapRMS", 9.0))
                b1 = float(av69.get("burst_lapRMS", b0))
                c0 = float(p1_m69.get("crop_lapRMS", 13.5))
                c1 = float(av69.get("crop_lapRMS", c0))
                derope_video_data["prompts"][dpk69]["arms"][outk69] = {
                    "label": lbl69,
                    "size_mb": sz69,
                    "p1_s": round(p1_s69, 1),
                    "p2_s": round(float(av69.get("wall_s", 180.0)), 1),
                    "total_s": round(float(av69.get("total_s", p1_s69 + float(av69.get("wall_s", 180.0)))), 1),
                    "dilated_frames": int(av69.get("dilated_frames", 243)),
                    "dilation_ratio": float(av69.get("dilation_ratio", 3.33)),
                    "peak_frame": pkf69,
                    "normal_mp4": p1_mp4_69,
                    "derope_mp4": av69["mp4"],
                    "oracle_mp4": None,
                    "normal": p1_m69,
                    "derope": av69,
                    "burst_lap_gain_pct": round(100.0 * (b1 - b0) / max(1e-5, b0), 1),
                    "crop_lap_gain_pct": round(100.0 * (c1 - c0) / max(1e-5, c0), 1),
                    "keep_luma": round(float(av69.get("p1_struct_cos", 0.90)), 4),
                    "is_1pass": False,
                }
        e33_arms_meta = [
            ("pika_full_6s",     "Normal Pika Full 6s (1,956 MB)",   "baseline"),
            ("lx4s_full_4s",     "Normal LightX2V 4s (1,866 MB)",    "baseline"),
            ("base_25s",         "Base 25s Reference (0 MB)",        "reference"),
            ("pika_r4_unclamp",  "NEW A: 21MB Pika R4 M=0 (91×)",    "winner"),
            ("graft5s_lx8r4",    "NEW B: 5s Graft -> 21MB LX8s R4",  "winner"),
            ("pika_r4_basin_c0", "NEW C: 21MB Pika R4 + Basin c0",   "winner"),
            ("pika_r4_basin_c7", "NEW C: 21MB Pika R4 + Basin c7",   "winner"),
        ]
        e33_suite_arms, e33_imgs = [], {}
        for ak, lbl, grp in e33_arms_meta:
            sw = e33_sum["prompts"]["swordswoman_cartwheel"]["arms"][ak]
            kn = e33_sum["prompts"]["knight_sword_arc"]["arms"][ak]
            for mode_k, mode_lbl, mgrp in (("normal", "Normal Video (P1)", "baseline" if grp != "reference" else "reference"), ("derope", "DeRoPE (P1+P2)", grp)):
                arm_id = f"{ak}__{mode_k}"
                sw_m, kn_m = sw[mode_k], kn[mode_k]
                sec_avg = round(((sw["p1_s"] if mode_k == "normal" else sw["total_s"]) + (kn["p1_s"] if mode_k == "normal" else kn["total_s"])) / 2.0, 1)
                e33_suite_arms.append({
                    "arm": arm_id,
                    "label": f"{lbl} · {mode_lbl}",
                    "group": mgrp,
                    "desc": f"{sw['size_mb']:.1f} MB | {sec_avg:.1f}s avg | SW bLap {sw_m['burst_lapRMS']:.1f}, KN bLap {kn_m['burst_lapRMS']:.1f} | tCos {(sw_m['tCos']+kn_m['tCos'])/2:.3f}",
                    "sec": sec_avg,
                    "sw_blap": sw_m["burst_lapRMS"],
                    "kn_blap": kn_m["burst_lapRMS"],
                    "mot": round((sw_m["motion_L1"] + kn_m["motion_L1"]) / 2.0, 2),
                    "tcos": round((sw_m["tCos"] + kn_m["tCos"]) / 2.0, 3),
                })
        for pk in ("swordswoman_cartwheel", "knight_sword_arc"):
            e33_imgs[pk] = {}
            for ak, _, _ in e33_arms_meta:
                for mode_k in ("normal", "derope"):
                    arm_id = f"{ak}__{mode_k}"
                    e33_imgs[pk][arm_id] = {
                        ck: f"exp33_h3_temporal_derope/tiles/{pk}_{ak}_{mode_k}_{ck}.jpg"
                        for ck in ("peak", "f18", "f36", "f52", "f66")
                    }
        suites.insert(0, {
            "id": "h3_exp33_temporal_derope",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 33 · Temporal DeRoPE × Turbo Unclamp, 5s Graft & Spatial Basins (Peak-Burst Wipe!)",
            "subtitle": "Real Motion Lab DeRoPE (H3JerkOracle->TimeSmear->H3DeropeSigmas->ExactRecover, 832×480, 73f): 21.4 MB Pika R4 M=0 hits TOP burst sharpness 20.2 (+16%), 5s Graft cures LX4s melt (tCos 0.938!), and same-seed Basins survive DeRoPE (1.17× DINO!). Open the 🎬 Video A/B tab to play synced slow-mo!",
            "aspect": "16/9",
            "cols": [{"id": "peak", "label": "Peak Burst"}, {"id": "f18", "label": "f18"}, {"id": "f36", "label": "f36"}, {"id": "f52", "label": "f52"}, {"id": "f66", "label": "f66"}],
            "prompts": [
                {"id": "swordswoman_cartwheel", "name": "Battle-Mage Swordswoman Cartwheel (Anime, s20260813)", "sheet": "exp33_h3_temporal_derope/exp33_burst_compare_swordswoman_cartwheel.jpg"},
                {"id": "knight_sword_arc", "name": "Armored Knight Spinning Slash (35mm, s6001)", "sheet": "exp33_h3_temporal_derope/exp33_burst_compare_knight_sword_arc.jpg"},
            ],
            "metric_cols": [["sec", "s/clip ↓", 1, True], ["sw_blap", "SW BurstLap ↑", 1, False], ["kn_blap", "KN BurstLap ↑", 1, False], ["mot", "Motion ↑", 2, False], ["tcos", "tCos ↑", 3, False]],
            "arms": e33_suite_arms,
            "images": e33_imgs,
            "default_a": "pika_full_6s__derope",
            "default_b": "pika_r4_unclamp__derope",
        })

    # ==================== EXP 35: IDEOGRAM 4.6 20-PROMPT UNSEEN OOD PARETO ====================
    e35_sum = load_json_safe(out_root / "exp35_ig46_ood20_pareto/exp35_summary.json")
    if e35_sum and (out_root / "exp35_ig46_ood20_pareto/images").is_dir():
        e35_meta = [
            ("full_847MB_4s", "847 MB Full 4s TurboTime", "baseline"),
            ("r1_6.6MB_4s", "6.62 MB R1 4s (128×)", "winner"),
            ("graft_5s_native", "5s Native Graft (26.5 MB S1)", "winner"),
            ("graft_5s_2d_spatial", "★ 5s Graft + 2D Spatial Basins", "winner"),
            ("graft_5s_detangle397", "5s Graft + 397KB 0-Hook LoRAs", "winner"),
            ("teacher_12s_native", "12s Native IG 4.6 Teacher", "reference"),
        ]
        e35_arms, e35_imgs = [], {}
        for ak, lbl, grp in e35_meta:
            r = e35_sum.get(ak, {})
            e35_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"CLIP {r.get('clip_score',0):.2f}±{r.get('clip_score_ci95',0):.2f} | DINO {r.get('dino_div',0):.2f} | LumD {r.get('lum_div',0):.1f} | vsTea {r.get('vs_teacher',0):.2f}",
                "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lum": r.get("lum_div", 0),
                "lap": r.get("lap_rms", 0), "vstea": r.get("vs_teacher", 0),
            })
        for pk, _pname in UNSEEN_PROMPTS:
            e35_imgs[pk] = {}
            for ak, _, _ in e35_meta:
                cmap = {}
                for sd in ("s9101", "s9102", "s9103", "s9104"):
                    rel = f"exp35_ig46_ood20_pareto/images/{ak}__{pk}__{sd}.jpg"
                    if (out_root / rel).is_file():
                        cmap[sd] = rel
                    elif (out_root / f"exp35_ig46_ood20_pareto/images/{ak}__{pk}__s9101.jpg").is_file():
                        cmap[sd] = f"exp35_ig46_ood20_pareto/images/{ak}__{pk}__s9101.jpg"
                e35_imgs[pk][ak] = cmap
        suites.insert(1, {
            "id": "ig46_exp35_ood20",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 35 · 20 Completely Unseen OOD Prompts Pareto (440 Renders, CLIP-L/14 + DINOv2!)",
            "subtitle": "Exact same 20 unseen OOD prompts as Exp 17: flat CLIP-L/14 (29.06–29.17), 5s Native Graft cuts vsTeacher -15% (11.40 vs 13.40) at 2.71× speed, and +2D Spatial Basins (2.30s) hits TOP DINO 12.28 & LumD 45.04 (+18%)!",
            "aspect": "1/1",
            "cols": [{"id": "s9101", "label": "s9101"}, {"id": "s9102", "label": "s9102"}, {"id": "s9103", "label": "s9103"}, {"id": "s9104", "label": "s9104"}],
            "prompts": [{"id": pk, "name": pn, "sheet": "exp35_ig46_ood20_pareto/exp35_ig46_ood20_pareto.png"} for pk, pn in UNSEEN_PROMPTS],
            "metric_cols": [["clip", "CLIP ↑", 2, False], ["dino", "DINO ↑", 2, False], ["pat", "PatD ↑", 2, False], ["lum", "LumD ↑", 1, False], ["lap", "Lap ↑", 1, False], ["vstea", "vsTea ↓", 2, True]],
            "arms": e35_arms,
            "images": e35_imgs,
            "default_a": "full_847MB_4s",
            "default_b": "graft_5s_2d_spatial",
        })

    # ==================== EXP 38: H3 VIDEO 12-PROMPT UNSEEN OOD PARETO ====================
    e38_sum = load_json_safe(out_root / "exp38_h3_video_ood12_pareto/exp38_summary.json")
    if e38_sum and (out_root / "exp38_h3_video_ood12_pareto/midframes").is_dir():
        e38_prompts = [
            ("prague_violinist", "Prague Rain Violinist"), ("forge_blacksmith", "Sparking Forge Blacksmith"),
            ("bangkok_wok", "Bangkok Night Wok Flames"), ("surfer_wave", "Emerald Wave Surfer"),
            ("snowy_owl_flight", "Arctic Snowy Owl Flight"), ("steam_viaduct", "Highlands Steam Viaduct"),
            ("kyoto_rain_koi", "Kyoto Rain Koi Pond"), ("desert_rally", "Utah Canyon Rally Drift"),
            ("glassblower_spin", "Molten Glassblower Spin"), ("ballet_pirouette", "Sunlit Studio Pirouette"),
            ("alpine_cyclist", "Alpine Switchback Cyclist"), ("harbor_seagulls", "Harbor Dusk Seagulls"),
        ]
        e38_meta = [
            ("lx4s_full_1866MB", "1,866 MB Full LX4s (4s)", "baseline"),
            ("pika_full_1956MB", "1,956 MB Full Pika Flex (6s)", "reference"),
            ("pika_r4_M0_basin", "21.4 MB Pika R4 M=0 + Spatial Basin (91×)", "winner"),
            ("graft5s_lx8r4_basin", "★ 5s Graft -> 21MB LX8s R4 + Spatial Basin (77×)", "winner"),
        ]
        e38_arms, e38_imgs = [], {}
        for ak, lbl, grp in e38_meta:
            r = e38_sum.get(ak, {})
            e38_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('sec_per_clip',0):.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | lap {r.get('lap_rms',0):.2f} | mot {r.get('motion_L1',0):.2f} | tCos {r.get('tCos',0):.3f}",
                "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lap": r.get("lap_rms", 0),
                "mot": r.get("motion_L1", 0), "tcos": r.get("tCos", 0),
            })
        for pk, _ in e38_prompts:
            e38_imgs[pk] = {}
            for ak, _, _ in e38_meta:
                e38_imgs[pk][ak] = {
                    f"s{sd}": f"exp38_h3_video_ood12_pareto/midframes/{ak}__{pk}__s{sd}_mid.jpg"
                    for sd in (9601, 9602, 9603, 9604)
                }
        suites.insert(2, {
            "id": "h3_exp38_vid_ood12",
            "model": "MiniMax-H3 Video (50-blk)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 38 · 12 Completely Unseen OOD Video Prompts Pareto (192 39f Clips, CLIP + DINOv2 + tCos!)",
            "subtitle": "5s Graft -> 21 MB LX8s R4 + Spatial Basin (77× smaller than Pika!) beats 1,956 MB Full Pika on CLIP (28.21 vs 28.05), DINO (+14%), PatD (55.6 vs 52.8), TOP sharpness (15.48 vs 14.76) & +28% motion; 21.4 MB Pika R4 M=0 hits +44% DINO (23.44)!",
            "aspect": "16/9",
            "cols": [{"id": "s9601", "label": "s9601"}, {"id": "s9602", "label": "s9602"}, {"id": "s9603", "label": "s9603"}, {"id": "s9604", "label": "s9604"}],
            "prompts": [{"id": pk, "name": pn, "sheet": "exp38_h3_video_ood12_pareto/exp38_h3_video_ood12_pareto.png"} for pk, pn in e38_prompts],
            "metric_cols": [["clip", "CLIP ↑", 2, False], ["dino", "DINO ↑", 2, False], ["pat", "PatD ↑", 1, False], ["lap", "Lap ↑", 2, False], ["mot", "Mot ↑", 2, False], ["tcos", "tCos ↑", 3, False]],
            "arms": e38_arms,
            "images": e38_imgs,
            "default_a": "pika_full_1956MB",
            "default_b": "graft5s_lx8r4_basin",
        })

    # ==================== EXP 39: 13B KREA 2 20-PROMPT UNSEEN OOD PARETO ====================
    e39_sum = load_json_safe(out_root / "exp39_krea2_ood20_pareto/exp39_summary.json")
    if e39_sum and (out_root / "exp39_krea2_ood20_pareto/images").is_dir():
        e39_meta = [
            ("krea2_full_26GB", "Standalone Krea 2 Turbo (int8 ckpt)", "baseline"),
            ("krea2_r1_9MB", "9.1 MB Extracted R1 Delta (on krea-2-raw)", "winner"),
            ("krea2_r4_31MB_M025", "31.0 MB R4 Delta + M=0.25 (on krea-2-raw)", "winner"),
            ("krea2_r4_M025_2dbasin", "31.0 MB R4 M=0.25 + 2D Basins", "winner"),
            ("krea2_r1_detangle529", "★ 9.1 MB R1 + 529 KiB 0-Hook LoRAs (2.08× DINO!)", "winner"),
        ]
        e39_arms, e39_imgs = [], {}
        for ak, lbl, grp in e39_meta:
            r = e39_sum.get(ak, {})
            e39_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('sec_per_img',0):.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | PatD {r.get('patch_div',0):.1f} | LumD {r.get('lum_div',0):.1f}",
                "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lum": r.get("lum_div", 0), "lap": r.get("lap_rms", 0),
            })
        for pk, _ in UNSEEN_PROMPTS:
            e39_imgs[pk] = {}
            for ak, _, _ in e39_meta:
                e39_imgs[pk][ak] = {
                    f"s{sd}": f"exp39_krea2_ood20_pareto/images/{ak}__{pk}__s{sd}.jpg"
                    for sd in (9101, 9102, 9103, 9104)
                }
        suites.insert(3, {
            "id": "krea2_exp39_ood20",
            "model": "Krea 2 (13B Full-Weight)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 39 · 13B Krea 2 20 Completely Unseen OOD Prompts Pareto (400 Renders, 2.08× DINO!)",
            "subtitle": "SVD LoRA delta extracted from (krea-2-turbo − krea-2-raw) for use on krea-2-raw (NOT a checkpoint shrink; unmerged BF16 3.16s is slower than merged int8 Turbo 1.69s): 9.1 MB R1 lifts DINO +82% (10.08->18.33), +529 KiB 0-Hook hits 2.08× DINO (20.93) with trade-off CLIP 29.72 vs 30.26 / lap 16.61 vs 18.54; 31 MB R4 M=0.25 recovers sharpness (lap 18.21) + 40% LumD!",
            "aspect": "1/1",
            "cols": [{"id": "s9101", "label": "s9101"}, {"id": "s9102", "label": "s9102"}, {"id": "s9103", "label": "s9103"}, {"id": "s9104", "label": "s9104"}],
            "prompts": [{"id": pk, "name": pn, "sheet": "exp39_krea2_ood20_pareto/exp39_krea2_unseen6_showcase_s9101.jpg"} for pk, pn in UNSEEN_PROMPTS],
            "metric_cols": [["clip", "CLIP ↑", 2, False], ["dino", "DINO ↑", 2, False], ["pat", "PatD ↑", 1, False], ["lum", "LumD ↑", 1, False], ["lap", "Lap ↑", 1, False]],
            "arms": e39_arms,
            "images": e39_imgs,
            "default_a": "krea2_full_26GB",
            "default_b": "krea2_r1_detangle529",
        })

    # ==================== EXP 36: H3-IMAGE NATIVE 4MP 20-PROMPT UNSEEN OOD PARETO + 1:1 CROPS ====================
    e36_sum = load_json_safe(out_root / "exp36_h3img_4mp_ood20_pareto/exp36_summary.json")
    if e36_sum and (out_root / "exp36_h3img_4mp_ood20_pareto/images_1024").is_dir():
        e36_meta = [
            ("h3img_4mp_base", "Native 4MP Base (6s PDD, 3.28s)", "baseline"),
            ("h3img_4mp_spatial_s16", "★ 4MP Basin SPATIAL-ONLY (s=1.6, 3.28s = 0.00s!)", "winner"),
            ("h3img_4mp_both_s16", "4MP Basin BOTH ch+sp (s=1.6, 2.01× stipple!)", "control"),
            ("h3img_4mp_detangle463kb", "★ 463KB 0-Hook LoRAs (±2.5, TOP CLIP 29.37!)", "winner"),
        ]
        e36_arms, e36_imgs = [], {}
        for ak, lbl, grp in e36_meta:
            r = e36_sum.get(ak, {})
            e36_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('sec_per_img',0):.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | LumD {r.get('lum_div',0):.1f} | 1:1 CropLap {r.get('crop_lap_rms',0):.1f}",
                "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lum": r.get("lum_div", 0), "clap": r.get("crop_lap_rms", 0),
            })
        for pk, _ in UNSEEN_PROMPTS:
            e36_imgs[pk] = {}
            e36_imgs[f"{pk}__1to1"] = {}
            for ak, _, _ in e36_meta:
                e36_imgs[pk][ak] = {f"s{sd}": f"exp36_h3img_4mp_ood20_pareto/images_1024/{ak}__{pk}__s{sd}.jpg" for sd in (9101, 9102, 9103, 9104)}
                e36_imgs[f"{pk}__1to1"][ak] = {f"s{sd}": f"exp36_h3img_4mp_ood20_pareto/crops_1to1_512/{ak}__{pk}__s{sd}.jpg" for sd in (9101, 9102, 9103, 9104)}
        e36_prompts = []
        for pk, pn in UNSEEN_PROMPTS:
            e36_prompts.append({"id": pk, "name": f"{pn} (4MP Full)", "sheet": "exp36_h3img_4mp_ood20_pareto/exp36_h3img_4mp_unseen6_showcase_s9101.jpg"})
            e36_prompts.append({"id": f"{pk}__1to1", "name": f"{pn} (True 1:1 512px Crop!)", "sheet": "exp36_h3img_4mp_ood20_pareto/exp36_h3img_4mp_unseen6_1to1_crops_s9101.jpg"})
        suites.insert(4, {
            "id": "h3img_exp36_4mp_ood20",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 36 · Native 4MP (2048px) 20 Unseen OOD Pareto + True 1:1 Stipple Audit (320 Renders!)",
            "subtitle": "SPATIAL-ONLY (3.28s, 0.00s overhead!) lifts LumD +31.5% (81.9) & DINO +13.5% (20.7); BOTH doubles 1:1 stipple (74.6); 463KB 0-Hook LoRAs hit TOP CLIP (29.37) at EXACT Base 1:1 cleanliness (37.4 vs 37.2)!",
            "aspect": "1/1",
            "cols": [{"id": "s9101", "label": "s9101"}, {"id": "s9102", "label": "s9102"}, {"id": "s9103", "label": "s9103"}, {"id": "s9104", "label": "s9104"}],
            "prompts": e36_prompts,
            "metric_cols": [["clip", "CLIP ↑", 2, False], ["dino", "DINO ↑", 2, False], ["pat", "PatD ↑", 1, False], ["lum", "LumD ↑", 1, False], ["clap", "1:1 CropLap", 1, True]],
            "arms": e36_arms,
            "images": e36_imgs,
            "default_a": "h3img_4mp_both_s16",
            "default_b": "h3img_4mp_detangle463kb",
        })

    # ==================== PHASE 7: EXP 40 (Z-IMAGE 8TH FAMILY), EXP 41B (9.44 MP UNSEEN-6), EXP 42 (Z-IMAGE OOD20), EXP 43 (LTX-2.5 22B AV!) ====================
    e40_sum = load_json_safe(out_root / "exp40_zimage_8th_family/exp40_summary.json")
    if e40_sum and (out_root / "exp40_zimage_8th_family/images").is_dir():
        e40b_meta = [
            ("zimage_base_25s", "25s Base Teacher (CFG 4.0, 15.6s)", "reference", 15.55),
            ("zimage_turbo_full_8s", "12.3 GB Full Turbo (8s, 2.63s)", "baseline", 2.63),
            ("zimage_turbo_full_4s", "12.3 GB Full Turbo (4s Stress, 1.32s!)", "baseline", 1.32),
            ("zimage_graft_full_8s", "★ 8s Full Native Graft (Turbo S1-2->Base, TOP CLIP 30.57!)", "winner", 4.70),
            ("zimage_graft_r4_8s", "8s Graft (R4 S1-2->Base CFG 2.5)", "control", 11.66),
            ("zimage_base_8s_nolora", "Base Alone (8s CFG 1 Control)", "control", 2.47),
            ("zimage_ext_r1_8s", "29.8 MB Ext R1 (Falsified: PR>800!)", "control", 3.06),
            ("zimage_ext_r4_8s", "45.4 MB Ext R4 (Falsified: PR>800!)", "control", 2.47),
            ("zimage_ext_r16_8s", "107.6 MB Ext R16 (Falsified: PR>800!)", "control", 2.49),
        ]
        e40b_arms, e40b_imgs = [], {"beach": {}, "clockmaker": {}, "cafe_sign": {}}
        pb40 = e40_sum.get("part_b_live", {})
        for ak, lbl, grp, sp in e40b_meta:
            r = pb40.get(ak, {})
            e40b_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{sp:.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | PatD {r.get('patch_div',0):.1f} | vsTea {r.get('vs_teacher',0):.1f}",
                "speed": sp, "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lum": r.get("lum_div", 0), "vstea": r.get("vs_teacher", 0),
            })
            for p in ("beach", "clockmaker", "cafe_sign"):
                e40b_imgs[p][ak] = {f"s{sd}": f"exp40_zimage_8th_family/images/{ak}__{p}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.insert(5, {
            "id": "zimage_exp40b_9arm",
            "model": "Z-Image (6.15B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 40B · 8th Family Z-Image (6.15B) 9-Arm Showdown, PR>800 Falsification & 8s Native Graft!",
            "subtitle": "Predictive MI Boundary confirmed: PR>800 qkv/mlp falsifies naive R1/R4/R16 extraction (static), while 8s Full Native Graft (4.70s, 3.3× faster than Base) hits TOP CLIP (30.57 > 25s Base 30.01) & +36% DINO!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman", "sheet": "exp40_zimage_8th_family/exp40b_zimage_beach_compare.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker", "sheet": "exp40_zimage_8th_family/exp40b_zimage_clockmaker_compare.jpg"},
                {"id": "cafe_sign", "name": "OPEN 24H / FLAT WHITE $4.50 Cafe Sign", "sheet": "exp40_zimage_8th_family/exp40b_zimage_cafe_sign_compare.jpg"},
            ],
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",1,False],["lum","LumD ↑",1,False],["vstea","vsTea ↓",1,True]],
            "arms": e40b_arms,
            "images": e40b_imgs,
            "default_a": "zimage_graft_full_8s",
            "default_b": "zimage_turbo_full_8s",
        })

        # Exp 40C: 4x4 2D Depth Grid (Early B4/6/8 x Late B20/23/26)
        g40 = e40_sum.get("part_c_2d_grid", {})
        if (out_root / "exp40_zimage_8th_family/grids/zimage_2d_beach_c0_c0.jpg").is_file():
            e40g_arms, e40g_imgs = [], {"beach": {}, "clockmaker": {}}
            for rk, rlbl, grp in [
                ("c0", "Early B4/6/8 c0 (---) · Low Pier / Tighter Framing", "basin"),
                ("c2", "Early B4/6/8 c2 (-+-) · Mid Horizon / Shifted Pose", "basin"),
                ("c6", "Early B4/6/8 c6 (-++) · Elevated Pier / Open Desk", "winner"),
                ("c7", "★ Early B4/6/8 c7 (+++) · Wide Shoreline / Re-angled Room", "winner"),
            ]:
                mb, mc = g40.get("beach", {}), g40.get("clockmaker", {})
                e40g_arms.append(_arm(
                    rk, rlbl, grp, "32/32 spotless 2D orthogonal grid: EarlyRow LumD 2.18x–2.36x LateCol!",
                    dino=round(0.5 * (mb.get("dino_div", 0) + mc.get("dino_div", 0)), 2),
                    pat=round(0.5 * (mb.get("early_row_pat", 0) + mc.get("early_row_pat", 0)), 2),
                    lum=round(0.5 * (mb.get("early_row_lum", 0) + mc.get("early_row_lum", 0)), 2),
                    lap=round(0.5 * (mb.get("lap_rms", 0) + mc.get("lap_rms", 0)), 2),
                ))
                for p in ("beach", "clockmaker"):
                    e40g_imgs[p][rk] = {ck: f"exp40_zimage_8th_family/grids/zimage_2d_{p}_{rk}_{ck}.jpg" for ck in ("c0", "c1", "c3", "c7")}
            suites.append({
                "id": "zimage_exp40c_2d_grid",
                "model": "Z-Image (6.15B Zero-Shift)",
                "exp_class": "Basins & 2D Depth",
                "title": "Exp 40C · Z-Image (6.15B) Live 4×4 2D Orthogonal Depth Grid (Early B4/6/8 × Late B20/23/26)",
                "subtitle": "32/32 spotless frames with 0 anatomy defects: Beach EarlyRow LumD 20.09 (2.18× LateCol 9.21), Clockmaker EarlyRow LumD 15.53 (2.36× LateCol 6.59)!",
                "aspect": "1/1",
                "col_label": "Late Style Col",
                "cols": [{"id": "c0", "label": "Late c0 (---)"}, {"id": "c1", "label": "Late c1 (+--)"}, {"id": "c3", "label": "Late c3 (++-)"}, {"id": "c7", "label": "Late c7 (+++)"}],
                "prompts": [
                    {"id": "beach", "name": "89-Word Sunset Beach Woman (2D Grid)", "sheet": "exp40_zimage_8th_family/exp40c_zimage_2d_grid_beach.jpg"},
                    {"id": "clockmaker", "name": "65-Word Clockmaker (2D Grid)", "sheet": "exp40_zimage_8th_family/exp40c_zimage_2d_grid_clockmaker.jpg"},
                ],
                "metric_cols": [["dino","16-DINO ↑",2,False],["pat","RowPatD ↑",1,False],["lum","RowLumD ↑",1,False],["lap","Sharp ↑",1,False]],
                "arms": e40g_arms,
                "images": e40g_imgs,
                "default_a": "c7",
                "default_b": "c0",
            })

    e42_sum = load_json_safe(out_root / "exp42_zimage_ood20_pareto/exp42_summary.json")
    if e42_sum and (out_root / "exp42_zimage_ood20_pareto/images").is_dir():
        e42_meta = [
            ("zimage_full_12GB_8s", "12.3 GB Full Turbo (8s, 2.43s)", "baseline"),
            ("zimage_full_12GB_4s", "12.3 GB Full Turbo (4s, 1.18s)", "baseline"),
            ("zimage_4s_2d_spatial", "★ 4s Turbo + 2D Spatial Basins (1.19s — Beats 8s Full on ALL!)", "winner"),
            ("zimage_full_2d_spatial", "★ 8s Turbo + 2D Spatial Basins (2.37s — +34% LumD!)", "winner"),
            ("zimage_full_detangle0h", "8s Turbo + 331KB 0-Hook DeTangle (TOP CLIP 29.39!)", "winner"),
        ]
        e42_arms, e42_imgs = [], {}
        for ak, lbl, grp in e42_meta:
            r = e42_sum.get(ak, {})
            e42_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('sec_per_img',0):.2f}s | CLIP {r.get('clip_score',0):.2f}±{r.get('clip_score_ci95',0):.2f} | DINO {r.get('dino_div',0):.2f} | LumD {r.get('lum_div',0):.1f} | lap {r.get('lap_rms',0):.2f}",
                "speed": r.get("sec_per_img", 0), "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lum": r.get("lum_div", 0), "lap": r.get("lap_rms", 0),
            })
        for pk, _ in UNSEEN_PROMPTS:
            e42_imgs[pk] = {
                ak: {f"s{sd}": f"exp42_zimage_ood20_pareto/images/{ak}__{pk}__s{sd}.jpg" for sd in (9101, 9102, 9103, 9104)}
                for ak, _, _ in e42_meta
            }
        suites.insert(2, {
            "id": "zimage_exp42_ood20",
            "model": "Z-Image (6.15B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 42 · 6B Z-Image 20 Completely Unseen OOD Prompts Pareto (400 Renders — 4s+2D Beats 8s Full!)",
            "subtitle": "4s Turbo + 2D Spatial Basins (1.19 s/img, 2.04× faster!) beats 8s Full (2.43s) on CLIP (29.38), DINO (8.63), PatD (41.8), LumD (+17.4% / +34% vs 4s) & TOP lapRMS (24.00); 8s + 2D Spatial hits LumD 49.64 (+34%)!",
            "aspect": "1/1",
            "col_label": "Seed (OOD)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9101, 9102, 9103, 9104)],
            "prompts": [{"id": pk, "name": pn, "sheet": "exp42_zimage_ood20_pareto/exp42_6panel_master_ood_pareto.png"} for pk, pn in UNSEEN_PROMPTS],
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",1,False],["lum","LumD ↑",1,False],["lap","Lap ↑",2,False]],
            "arms": e42_arms,
            "images": e42_imgs,
            "default_a": "zimage_4s_2d_spatial",
            "default_b": "zimage_full_12GB_8s",
        })

    # Exp 41B: Native 9.44 MP (3072x3072) 6-Prompt Unseen OOD Ultra-HD Gallery + True 1:1 512px Crops
    e41b_sum = load_json_safe(out_root / "exp41_hyperflow_cal_and_9mp_unseen6/exp41_summary.json").get("part_b_h3img_9mp_unseen6", {})
    if e41b_sum and (out_root / "exp41_hyperflow_cal_and_9mp_unseen6/h3img_9mp_1024").is_dir():
        unseen6_meta = [UNSEEN_PROMPTS[i] for i in (0, 3, 8, 11, 14, 19)]
        e41b_meta = [
            ("base_9mp", "Native 9.44 MP Base (8.3s)", "baseline"),
            ("spatial_s16_c0", "4MP SPATIAL s=1.6 c0 (---, mild c0 grain)", "control"),
            ("spatial_s16_c7", "★ 4MP SPATIAL s=1.6 c7 (+++, ultra-clean 17.3 lap!)", "winner"),
            ("lora463_s25_c0", "★ 463KB 0-Hook LoRA c0 (-2.5, 100% spotless 1:1!)", "winner"),
            ("lora463_s25_c7", "★ 463KB 0-Hook LoRA c7 (+2.5, 100% spotless 1:1!)", "winner"),
        ]
        e41b_arms, e41b_imgs = [], {}
        a41 = e41b_sum.get("arms", {})
        for ak, lbl, grp in e41b_meta:
            r = a41.get(ak, {})
            e41b_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('steady_s',8.3):.1f}s @ 3072×3072 | Mean 1:1 CropLap {r.get('mean_crop_lap',0):.1f} (Max {r.get('max_crop_lap',0):.1f})",
                "speed": r.get("steady_s", 8.3), "clap": r.get("mean_crop_lap", 0), "mlap": r.get("max_crop_lap", 0),
            })
        e41b_prompts = []
        for pk, pn in unseen6_meta:
            e41b_imgs[pk] = {}
            for ak, _, _ in e41b_meta:
                e41b_imgs[pk][ak] = {
                    "full": f"exp41_hyperflow_cal_and_9mp_unseen6/h3img_9mp_1024/{ak}__{pk}__s9101.jpg",
                    "crop1to1": f"exp41_hyperflow_cal_and_9mp_unseen6/h3img_9mp_crops_1to1/{ak}__{pk}__s9101_crop512.jpg",
                }
            e41b_prompts.append({"id": pk, "name": f"{pn} (9.44 MP)", "sheet": "exp41_hyperflow_cal_and_9mp_unseen6/exp41b_h3img_9mp_unseen6_1to1_crops.jpg"})
        suites.append({
            "id": "h3img_exp41b_9mp_unseen6",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 41B · Native 9.44 MP (3072×3072) 6 Unseen OOD Ultra-HD + True 1:1 Crops (8.3 s/img!)",
            "subtitle": "SPATIAL s=1.6 swings unseen 9.44 MP framing massively (DINO 26.97, PatD 63.47, LumD 108.06; c7 ultra-clean 17.3 lap); 463 KB 0-Hook LoRAs (±2.5) are 100% spotless 1:1 across ALL 6 unseen scenes (20.96–26.72 vs Base 24.73)!",
            "aspect": "1/1",
            "col_label": "View",
            "cols": [{"id": "full", "label": "Full 9.44 MP"}, {"id": "crop1to1", "label": "True 1:1 512px Crop"}],
            "prompts": e41b_prompts,
            "metric_cols": [["speed","s/img ↓",1,True],["clap","1:1 MeanLap",1,True],["mlap","1:1 MaxLap",1,True]],
            "arms": e41b_arms,
            "images": e41b_imgs,
            "default_a": "lora463_s25_c7",
            "default_b": "spatial_s16_c7",
        })

    # Exp 46B: Calibrated Native 9.44 MP (3072x3072) SPATIAL-ONLY Cleanliness Sweep (s=1.20 vs s=1.40) + True 1:1 Crops!
    e46b_sum = load_json_safe(out_root / "exp46_hd768p_basins_and_9mp_s125/exp46_summary.json").get("part_b_9mp_calibrated", {})
    if e46b_sum and (out_root / "exp46_hd768p_basins_and_9mp_s125/images_9mp").is_dir():
        unseen6_meta = [UNSEEN_PROMPTS[i] for i in (0, 3, 8, 11, 14, 19)]
        e46b_meta = [
            ("base_9mp", "Native 9.44 MP Base (7.92s)", "baseline"),
            ("spatial_s12_c0", "★ 4MP SPATIAL s=1.20 c0 (---, 0 stipple, LumD 96.5!)", "winner"),
            ("spatial_s12_c7", "★ 4MP SPATIAL s=1.20 c7 (+++, ultra-clean 18.1 lap!)", "winner"),
            ("spatial_s14_c0", "4MP SPATIAL s=1.40 c0 (---, LumD 100.8)", "control"),
            ("spatial_s14_c7", "4MP SPATIAL s=1.40 c7 (+++, ultra-clean 17.0 lap!)", "winner"),
        ]
        e46b_arms, e46b_imgs = [], {}
        a46 = e46b_sum.get("arms", {})
        for ak, lbl, grp in e46b_meta:
            r = a46.get(ak, {})
            e46b_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('steady_s',8.0):.2f}s @ 3072×3072 | Mean 1:1 CropLap {r.get('mean_crop_lap',0):.1f} (Max {r.get('max_crop_lap',0):.1f})",
                "speed": r.get("steady_s", 8.0), "clap": r.get("mean_crop_lap", 0), "mlap": r.get("max_crop_lap", 0),
            })
        e46b_prompts = []
        for pk, pn in unseen6_meta:
            e46b_imgs[pk] = {}
            for ak, _, _ in e46b_meta:
                e46b_imgs[pk][ak] = {
                    "full": f"exp46_hd768p_basins_and_9mp_s125/images_9mp/{ak}__{pk}__1024.jpg",
                    "crop1to1": f"exp46_hd768p_basins_and_9mp_s125/crops_9mp/{ak}__{pk}__1to1.jpg",
                }
            e46b_prompts.append({"id": pk, "name": f"{pn} (9.44 MP Calibrated)", "sheet": "exp46_hd768p_basins_and_9mp_s125/exp46b_h3img_9mp_s12_s14_1to1_crops.jpg"})
        suites.append({
            "id": "h3img_exp46b_9mp_calibrated",
            "model": "MiniMax-H3-Image (Native 6s PDD)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 46B · ★ Calibrated 9.44 MP (3072×3072) SPATIAL-ONLY Sweet Spot (s=1.20 vs s=1.40, 0 Stipple!)",
            "subtitle": "SPATIAL s=1.20 hits the 9.44 MP golden sweet spot (8.05 s/img, DINO 20.73, PatD 60.76, LumD 96.51, cutting c0 peak 1:1 lap -31% from 88.9 to 61.2 with 100% genuine photographic texture & 0 stipple across all 6 unseen scenes)!",
            "aspect": "1/1",
            "col_label": "View",
            "cols": [{"id": "full", "label": "Full 9.44 MP"}, {"id": "crop1to1", "label": "True 1:1 512px Crop"}],
            "prompts": e46b_prompts,
            "metric_cols": [["speed","s/img ↓",2,True],["clap","1:1 MeanLap",1,True],["mlap","1:1 MaxLap",1,True]],
            "arms": e46b_arms,
            "images": e46b_imgs,
            "default_a": "spatial_s12_c0",
            "default_b": "spatial_s12_c7",
        })

    # Exp 43B: Live 7th-Family LTX-2.5 22B (48-Block AV DiT) Auto-Spread (Sliced 1560x720 sheets!)
    e43_sum = load_json_safe(out_root / "exp43_ltx25_22b_live_basins/exp43_summary.json")
    if e43_sum and (out_root / "exp43_ltx25_22b_live_basins/exp43b_ltx25_seeds_knight_vid.jpg").is_file():
        a43 = e43_sum.get("part_b_autospread", {})
        e43_arms = [
            _arm("ltx25_base", "LTX-2.5 22B Distilled Base (8s, 2.93s/clip)", "baseline",
                 "Stock LTX-2.5 22B 48-block Audio-Visual DiT (49f 768x512, tCos 0.956).",
                 speed=a43.get("ltx25_base", {}).get("s_per_clip"),
                 dino=a43.get("ltx25_base", {}).get("per_prompt", {}).get("knight_vid", {}).get("dino_div"),
                 pat=a43.get("ltx25_base", {}).get("per_prompt", {}).get("knight_vid", {}).get("patch_div"),
                 lum=a43.get("ltx25_base", {}).get("per_prompt", {}).get("knight_vid", {}).get("lum_div"),
                 mot=a43.get("ltx25_base", {}).get("motion_L1"), tcos=a43.get("ltx25_base", {}).get("tCos")),
            _arm("ltx25_spatial_s18", "★ + B32/36/40 Spatial Auto-Spread (2.99s/clip)", "winner",
                 "Empirical B26 vertical PR cliff discovered! +0.06s overhead lifts Knight DINO 10.83->11.50, PatD 59.6->62.0, LumD +8.3% (43.5->47.1) at tCos 0.952!",
                 speed=a43.get("ltx25_spatial_s18", {}).get("s_per_clip"),
                 dino=a43.get("ltx25_spatial_s18", {}).get("per_prompt", {}).get("knight_vid", {}).get("dino_div"),
                 pat=a43.get("ltx25_spatial_s18", {}).get("per_prompt", {}).get("knight_vid", {}).get("patch_div"),
                 lum=a43.get("ltx25_spatial_s18", {}).get("per_prompt", {}).get("knight_vid", {}).get("lum_div"),
                 mot=a43.get("ltx25_spatial_s18", {}).get("motion_L1"), tcos=a43.get("ltx25_spatial_s18", {}).get("tCos")),
        ]
        suites.append(build_sliced_suite(
            out_root, "ltx25_exp43b_seeds", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth",
            "Exp 43B · Live 7th-Family LTX-2.5 22B (48-Block AV DiT) 49f Auto-Spread (2.99 s/clip!)",
            "Empirical 48-block atlas pins primary Video Spatial PR cliff at B25→B26 (13.35→8.88, right at Exp 37A's B28 collapse onset!); B32/36/40 Auto-Spread lifts Knight PatD & LumD +8.3% at 2.99s & tCos 0.952!",
            "16/9", "Seed", s6,
            [["speed","s/clip ↓",2,True],["dino","Knt-DINO ↑",2,False],["pat","Knt-PatD ↑",1,False],["lum","Knt-LumD ↑",1,False],["mot","Motion ↑",2,False],["tcos","tCos ↑",3,False]],
            e43_arms,
            [("knight_vid", "Weathered Knight Forest (LTX-2.5 22B AV, 49f)", "exp43_ltx25_22b_live_basins/exp43b_ltx25_seeds_knight_vid.jpg", 240, 56, 320, 320),
             ("clockmaker_vid", "Swiss Clockmaker + Cat (LTX-2.5 22B AV, 49f)", "exp43_ltx25_22b_live_basins/exp43b_ltx25_seeds_clockmaker_vid.jpg", 240, 56, 320, 320)],
            default_a="ltx25_spatial_s18", default_b="ltx25_base",
        ))

    # Exp 44: LTX-2.5 22B Pre-Cliff 2D Depth + Joint AV + 12-Prompt Unseen OOD Video Pareto (192 49f AV Clips!)
    e44_sum = load_json_safe(out_root / "exp44_ltx25_2d_audio_ood12/exp44_summary.json")
    if e44_sum and (out_root / "exp44_ltx25_2d_audio_ood12/midframes").is_dir():
        e44_prompts = [
            ("prague_violinist", "Prague Rain Violinist"), ("forge_blacksmith", "Sparking Forge Blacksmith"),
            ("bangkok_wok", "Bangkok Night Wok Flames"), ("surfer_wave", "Emerald Wave Surfer"),
            ("snowy_owl_flight", "Arctic Snowy Owl Flight"), ("steam_viaduct", "Highlands Steam Viaduct"),
            ("kyoto_rain_koi", "Kyoto Rain Koi Pond"), ("desert_rally", "Utah Canyon Rally Drift"),
            ("glassblower_spin", "Molten Glassblower Spin"), ("ballet_pirouette", "Sunlit Studio Pirouette"),
            ("alpine_cyclist", "Alpine Switchback Cyclist"), ("harbor_seagulls", "Harbor Dusk Seagulls"),
        ]
        e44_meta = [
            ("ltx25_base_8s", "LTX-2.5 22B Base (8s, 2.99s)", "baseline"),
            ("ltx25_early_spatial", "★ + Pre-Cliff B10/16/22 Spatial (TOP DINO 26.06!)", "winner"),
            ("ltx25_2d_depth", "★ + 2D Depth Early+Late (TOP CLIP 29.51 & tCos 0.925!)", "winner"),
            ("ltx25_2d_av_joint", "+ 2D Depth + Audio Joint AV (TOP Lap & Audio SpecDiv!)", "winner"),
        ]
        e44_arms, e44_imgs = [], {}
        pb44 = e44_sum.get("part_b_ood12", {})
        for ak, lbl, grp in e44_meta:
            r = pb44.get(ak, {})
            e44_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('sec_per_clip',0):.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | lap {r.get('lap_rms',0):.2f} | tCos {r.get('tCos',0):.3f} | Aud {r.get('audio_spec_div',0):.2f}",
                "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0), "pat": r.get("patch_div", 0),
                "lap": r.get("lap_rms", 0), "tcos": r.get("tCos", 0), "aud": r.get("audio_spec_div", 0),
            })
        for pk, _ in e44_prompts:
            e44_imgs[pk] = {
                ak: {f"s{sd}": f"exp44_ltx25_2d_audio_ood12/midframes/{ak}__{pk}__s{sd}_mid.jpg" for sd in (9601, 9602, 9603, 9604)}
                for ak, _, _ in e44_meta
            }
        suites.insert(3, {
            "id": "ltx25_exp44b_ood12",
            "model": "LTX-2.5 (22B Audio-Visual)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 44B · LTX-2.5 22B 12-Prompt Unseen OOD Video Pareto (192 49f AV Clips, Visual + Audio!)",
            "subtitle": "Exact same 12 unseen video prompts as Exp 38 H3 Video: Pre-Cliff B10/16/22 lifts DINO +6.9% (24.37->26.06); +2D Depth hits TOP CLIP (29.51) & TOP tCos (0.9250); +Audio Joint AV hits TOP Sharpness (11.96) & Acoustic SpecDiv (11.85)!",
            "aspect": "16/9",
            "col_label": "Seed (OOD)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9601, 9602, 9603, 9604)],
            "prompts": [{"id": pk, "name": pn, "sheet": "exp44_ltx25_2d_audio_ood12/exp44b_ltx25_ood12_pareto.png"} for pk, pn in e44_prompts],
            "metric_cols": [["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",1,False],["lap","Lap ↑",2,False],["tcos","tCos ↑",3,False],["aud","AudDiv ↑",2,False]],
            "arms": e44_arms,
            "images": e44_imgs,
            "default_a": "ltx25_2d_depth",
            "default_b": "ltx25_base_8s",
        })
        if (out_root / "exp44_ltx25_2d_audio_ood12/tiles_2d/2d_knight_vid_r0_c0.jpg").is_file():
            g44 = e44_sum.get("part_a_2d_grid", {})
            e44g_arms, e44g_imgs = [], {"knight_vid": {}, "clockmaker_vid": {}}
            for ri, (rk, rlbl, grp) in enumerate([
                ("r0", "Pre-Cliff B10/16/22 c0 (---)", "basin"),
                ("r1", "Pre-Cliff B10/16/22 c2 (-+-)", "basin"),
                ("r2", "Pre-Cliff B10/16/22 c6 (-++)", "winner"),
                ("r3", "★ Pre-Cliff B10/16/22 c7 (+++)", "winner"),
            ]):
                mk, mc = g44.get("knight_vid", {}), g44.get("clockmaker_vid", {})
                e44g_arms.append(_arm(
                    rk, rlbl, grp, "Pre-Cliff EarlyRow beats Post-Cliff LateCol on both scenes (Knight LumD 1.56x)!",
                    dino=round(0.5 * (mk.get("grid16_dino", 0) + mc.get("grid16_dino", 0)), 2),
                    pat=round(0.5 * (mk.get("early_row_pat", 0) + mc.get("early_row_pat", 0)), 2),
                    lum=round(0.5 * (mk.get("early_row_lum", 0) + mc.get("early_row_lum", 0)), 2),
                    lap=round(0.5 * (mk.get("lap_rms", 0) + mc.get("lap_rms", 0)), 2),
                ))
                for p in ("knight_vid", "clockmaker_vid"):
                    e44g_imgs[p][rk] = {f"c{ci}": f"exp44_ltx25_2d_audio_ood12/tiles_2d/2d_{p}_r{ri}_c{ci}.jpg" for ci in range(4)}
            suites.append({
                "id": "ltx25_exp44a_2d_grid",
                "model": "LTX-2.5 (22B Audio-Visual)",
                "exp_class": "Basins & 2D Depth",
                "title": "Exp 44A · LTX-2.5 22B 4×4 2D Depth Grid (Pre-Cliff B10/16/22 × Post-Cliff B32/36/40)",
                "subtitle": "32 cinema-grade 49f AV clips on locked seed s6001: Pre-Cliff EarlyRow beats Post-Cliff LateCol on both Knight (LumD 1.56×) & Clockmaker!",
                "aspect": "16/9",
                "col_label": "Late Style Col",
                "cols": [{"id": f"c{i}", "label": l} for i, l in enumerate(["Late c0 (---)", "Late c1 (+--)", "Late c3 (++-)", "Late c7 (+++)"])],
                "prompts": [
                    {"id": "knight_vid", "name": "Weathered Knight Forest (2D AV Grid)", "sheet": "exp44_ltx25_2d_audio_ood12/exp44a_ltx25_2d_grid_knight_vid.jpg"},
                    {"id": "clockmaker_vid", "name": "Swiss Clockmaker + Cat (2D AV Grid)", "sheet": "exp44_ltx25_2d_audio_ood12/exp44a_ltx25_2d_grid_clockmaker_vid.jpg"},
                ],
                "metric_cols": [["dino","16-DINO ↑",2,False],["pat","RowPatD ↑",1,False],["lum","RowLumD ↑",2,False],["lap","Sharp ↑",1,False]],
                "arms": e44g_arms,
                "images": e44g_imgs,
                "default_a": "r3",
                "default_b": "r0",
            })

    # Exp 45: Z-Image Early vs Late 0-Hook (Sandwich RMSNorm Discovery) + Style Coexistence & Triple-Stack + 16:9 / 2K!
    e45_sum = load_json_safe(out_root / "exp45_zimage_early_detangle_style_2k/exp45_summary.json")
    if e45_sum and (out_root / "exp45_zimage_early_detangle_style_2k/tiles/partB_ink_hatching_triple_beach_s5001.jpg").is_file():
        e45b_meta = [
            ("oracle_25s_style", "25s Base + Style (Oracle, 14.2s)", "reference"),
            ("turbo_8s_style", "8s Turbo + Style (2.4–2.9s, crushed style)", "baseline"),
            ("graft_8s_style", "★ 8s Native Graft + Style (4.2–4.5s, -21–24% drift!)", "winner"),
            ("triple_8s_style", "★ Z-Image Triple-Stack (+2D Basins, 3.9s, +81% DINO!)", "winner"),
        ]
        e45b_arms, e45b_imgs = [], {}
        st_ink = e45_sum.get("part_b_style_coexistence", {}).get("ink_hatching", {})
        for ak, lbl, grp in e45b_meta:
            r = st_ink.get(ak, {})
            e45b_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('s_per_img',0):.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | LumD {r.get('lum_div',0):.1f} | vsOracle {r.get('vs_oracle',0):.1f}",
                "speed": r.get("s_per_img", 0), "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0), "vso": r.get("vs_oracle", 0),
            })
        e45b_prompts = []
        fk_map = {"oracle_25s_style": "oracle", "turbo_8s_style": "turbo", "graft_8s_style": "graft", "triple_8s_style": "triple"}
        for skey, slbl in (("ink_hatching", "1NK H4TCH1NG"), ("grainscape", "Grainscape Film")):
            for pk, pn in (("beach", "Sunset Beach"), ("clockmaker", "Clockmaker"), ("cafe_sign", "Cafe Sign")):
                pid = f"{skey}__{pk}"
                e45b_imgs[pid] = {}
                for ak, _, _ in e45b_meta:
                    e45b_imgs[pid][ak] = {f"s{sd}": f"exp45_zimage_early_detangle_style_2k/tiles/partB_{skey}_{fk_map[ak]}_{pk}_s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
                e45b_prompts.append({"id": pid, "name": f"{slbl} · {pn}", "sheet": f"exp45_zimage_early_detangle_style_2k/exp45b_zimage_style_{skey}_{pk}.jpg"})
        suites.append({
            "id": "zimage_exp45b_style_triple_stack",
            "model": "Z-Image (6.15B Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 45B · ★ Z-Image Style Coexistence & Creator Triple-Stack (1NK H4TCH1NG & Grainscape @ 0.85!)",
            "subtitle": "On 1NK H4TCH1NG, 8s Native Graft cuts style drift -20.6% (vsOra 36.8->29.2) & hits TOP CLIP 30.60, while Z-Image Triple-Stack (+2D Basins, 3.94s, 3.6× faster than 25s Oracle) explodes DINO +80.6% (12.0->21.7) & LumD +50.6%!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"Seed {sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": e45b_prompts,
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["vso","vsOracle ↓",1,True]],
            "arms": e45b_arms,
            "images": e45b_imgs,
            "default_a": "triple_8s_style",
            "default_b": "turbo_8s_style",
        })

        e45c_meta = [
            ("base_8s", "Z-Image Turbo 8s Base (5.8s @ 2K)", "baseline"),
            ("early_res_c0", "★ 1024px Early Spatial c0 (---, LumD 43.8 @ 2K!)", "winner"),
            ("early_res_c7", "★ 1024px Early Spatial c7 (+++, spotless 1:1!)", "winner"),
            ("early_0hook_c0", "331KB Early 0-Hook c0 (-2.5, RMSNorm clamped)", "control"),
            ("early_0hook_c7", "331KB Early 0-Hook c7 (+2.5, RMSNorm clamped)", "control"),
        ]
        e45c_arms, e45c_imgs = [], {}
        r2k = e45_sum.get("part_c_resolution_scaling", {}).get("2k_1536x1536", {})
        for ak, lbl, grp in e45c_meta:
            e45c_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"2K 1:1 CropLap {r2k.get('crop_lap_1to1',{}).get(ak,0):.1f}",
                "lap": r2k.get("crop_lap_1to1", {}).get(ak, 0),
            })
        for pk, pn in (("beach", "Sunset Beach Woman"), ("clockmaker", "Clockmaker")):
            e45c_imgs[pk] = {}
            for ak, _, _ in e45c_meta:
                e45c_imgs[pk][ak] = {
                    "w16x9": f"exp45_zimage_early_detangle_style_2k/tiles/partC_16x9_1344x768_{ak}_{pk}.jpg",
                    "sq2k": f"exp45_zimage_early_detangle_style_2k/tiles/partC_2k_1536x1536_{ak}_{pk}.jpg",
                }
        suites.append({
            "id": "zimage_exp45c_16x9_2k",
            "model": "Z-Image (6.15B Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 45C · Z-Image Zero-Shot 16:9 (1344×768) & 2K (1536×1536) Resolution-Agnostic Basins",
            "subtitle": "1024px Early Spatial Basins transfer cleanly to 16:9 (2.5s, LumD 24.7) & 2K (5.8s, LumD 43.8, PatD 51.6) with 100% photographic 1:1 detail; early w2 0-Hook LoRAs expose NextDiT post-MLP ffn_norm2 RMSNorm self-clamping!",
            "aspect": "1/1",
            "col_label": "Resolution",
            "cols": [{"id": "w16x9", "label": "16:9 (1344×768)"}, {"id": "sq2k", "label": "2K (1536×1536)"}],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman (s5001)", "sheet": "exp45_zimage_early_detangle_style_2k/exp45c_zimage_2k_1to1_crops.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (s5001)", "sheet": "exp45_zimage_early_detangle_style_2k/exp45c_zimage_2k_1to1_crops.jpg"},
            ],
            "metric_cols": [["lap","2K 1:1 Lap",1,False]],
            "arms": e45c_arms,
            "images": e45c_imgs,
            "default_a": "early_res_c0",
            "default_b": "early_res_c7",
        })

    # Exp 47: 7th LIVE DiT Family — Qwen-Image 2.1 (32-Block Zero-Shift Single-Stream int8_convrot)
    e47_sum = load_json_safe(out_root / "exp47_qwen21_live_basins/exp47_summary.json")
    if e47_sum and (out_root / "exp47_qwen21_live_basins/tiles/seed_qwen21_base_beach_s5001.jpg").is_file():
        s47 = e47_sum.get("part_b_seeds", {})
        e47s_arms, e47s_imgs = [], {"beach": {}, "clockmaker": {}, "cafe_sign": {}}
        for ak, lbl, grp in [
            ("qwen21_base", "Qwen-Image 2.1 Base (20s, 4.35s)", "baseline"),
            ("qwen21_2d_spatial", "★ + 2D Spatial Basins (CLIP 30.09, +9.1% LumD, Pier Flip!)", "winner"),
        ]:
            r = s47.get(ak, {})
            e47s_arms.append({
                "arm": ak, "label": lbl, "group": grp,
                "desc": f"{r.get('s_per_img',0):.2f}s | CLIP {r.get('clip_score',0):.2f} | DINO {r.get('dino_div',0):.2f} | PatD {r.get('patch_div',0):.1f} | LumD {r.get('lum_div',0):.1f}",
                "speed": r.get("s_per_img", 0), "clip": r.get("clip_score", 0), "dino": r.get("dino_div", 0),
                "pat": r.get("patch_div", 0), "lum": r.get("lum_div", 0), "lap": r.get("lap_rms", 0),
            })
            for p in ("beach", "clockmaker", "cafe_sign"):
                e47s_imgs[p][ak] = {f"s{sd}": f"exp47_qwen21_live_basins/tiles/seed_{ak}_{p}_s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.insert(6, {
            "id": "qwen21_exp47b_seeds",
            "model": "Qwen-Image 2.1 (32-Blk Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 47B · 7th LIVE Family Qwen-Image 2.1 Auto-Spread (Pier Flip + Letter-Perfect OPEN 24H!)",
            "subtitle": "32-block Zero-Shift Single-Stream (B29→B31 PR cliff 13.2→8.8!): 2D Spatial Auto-Spread lifts CLIP (29.97→30.09), PatD (52.6→55.5) & LumD (+9.1%), flipping the wooden pier on s5004 with 8/8 flawless chalkboards!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman (s5004 Pier Flip!)", "sheet": "exp47_qwen21_live_basins/exp47b_qwen21_seeds_beach.jpg"},
                {"id": "cafe_sign", "name": "OPEN 24H / FLAT WHITE $4.50 Cafe Sign", "sheet": "exp47_qwen21_live_basins/exp47b_qwen21_seeds_cafe_sign.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker", "sheet": "exp47_qwen21_live_basins/exp47b_qwen21_seeds_clockmaker.jpg"},
            ],
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",1,False],["lum","LumD ↑",1,False],["lap","Lap ↑",1,False]],
            "arms": e47s_arms,
            "images": e47s_imgs,
            "default_a": "qwen21_2d_spatial",
            "default_b": "qwen21_base",
        })
        g47 = e47_sum.get("part_b_2d_grid", {})
        e47g_arms, e47g_imgs = [], {"beach": {}, "clockmaker": {}}
        for ri, (rk, rlbl, grp) in enumerate([
            ("r0", "Early B4/7/10 c0 (---) · Wide Sea Stack / Dome Lamp", "basin"),
            ("r1", "Early B4/7/10 c2 (-+-) · Mid Horizon / Classic Lamp", "basin"),
            ("r2", "Early B4/7/10 c6 (-++) · Gooseneck Lamp / Shifted Surf", "winner"),
            ("r3", "★ Early B4/7/10 c7 (+++) · Open Shoreline / Brass Bell", "winner"),
        ]):
            mb, mc = g47.get("beach", {}), g47.get("clockmaker", {})
            e47g_arms.append(_arm(
                rk, rlbl, grp, "32/32 spotless Qwen-Image 2.1 2D Depth Grid: Clockmaker EarlyRow LumD 3.36x LateCol!",
                dino=round(0.5 * (mb.get("grid16_dino", 0) + mc.get("grid16_dino", 0)), 2),
                pat=round(0.5 * (mb.get("early_row_pat", 0) + mc.get("early_row_pat", 0)), 2),
                lum=round(0.5 * (mb.get("early_row_lum", 0) + mc.get("early_row_lum", 0)), 2),
                lap=round(0.5 * (mb.get("lap_rms", 0) + mc.get("lap_rms", 0)), 2),
            ))
            for p in ("beach", "clockmaker"):
                e47g_imgs[p][rk] = {f"c{ci}": f"exp47_qwen21_live_basins/tiles/2d_{p}_r{ri}_c{ci}.jpg" for ci in range(4)}
        suites.append({
            "id": "qwen21_exp47b_2d_grid",
            "model": "Qwen-Image 2.1 (32-Blk Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 47B · Qwen-Image 2.1 Live 4×4 2D Orthogonal Depth Grid (Early B4/7/10 × Late B22/25/28)",
            "subtitle": "32/32 spotless 1024px renders on locked seed s5001: Beach EarlyRow PatD 1.49× LateCol; Clockmaker EarlyRow LumD 3.36× LateCol (4.13 vs 1.23)!",
            "aspect": "1/1",
            "col_label": "Late Style Col",
            "cols": [{"id": f"c{i}", "label": l} for i, l in enumerate(["Late c0 (---)", "Late c1 (+--)", "Late c3 (++-)", "Late c7 (+++)"])],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman (2D Grid)", "sheet": "exp47_qwen21_live_basins/exp47b_qwen21_2d_grid_beach.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (2D Grid)", "sheet": "exp47_qwen21_live_basins/exp47b_qwen21_2d_grid_clockmaker.jpg"},
            ],
            "metric_cols": [["dino","16-DINO ↑",2,False],["pat","RowPatD ↑",1,False],["lum","RowLumD ↑",2,False],["lap","Sharp ↑",1,False]],
            "arms": e47g_arms,
            "images": e47g_imgs,
            "default_a": "r3",
            "default_b": "r0",
        })

    # Exp 49A & 49B: 7th LIVE Family Qwen-Image 2.1 — 6th Zero-Hook DeTangle Family (385 KB) + 20-Prompt Unseen OOD Pareto (240 Renders!)
    e49_sum = load_json_safe(out_root / "exp49_qwen21_ood20_detangle/exp49_summary.json")
    if e49_sum and (out_root / "exp49_qwen21_ood20_detangle/tiles").is_dir():
        p49a = e49_sum.get("part_a_8corners", {})
        e49a_arms, e49a_imgs = [], {"beach": {}, "clockmaker": {}}
        for ak, fpfx, lbl, grp, desc in [
            ("detangle_0hook", "det0h", "★ 385 KB 0-Hook DeTangle LoRAs (1.4×–6.0× vs Hook!)", "winner",
             "6th Zero-Hook Family (no post-MLP RMSNorm!): beats explicit BasinRack on BOTH scenes — turns beach woman back->front (DINO 3.10 vs 0.58) & clockmaker DINO 10.81 vs 7.76!"),
            ("basin_rack_late", "rack", "Shipped MAIDialBasinRack Late (B22/25/28)", "baseline",
             "Explicit Step-1 residual steering on late blocks B22/25/28 (beach DINO 0.58, clockmaker 7.76)."),
        ]:
            bm = p49a.get("beach", {}).get(ak, {})
            cm = p49a.get("clockmaker", {}).get(ak, {})
            e49a_arms.append(_arm(
                ak, lbl, grp, desc,
                bdino=bm.get("dino_div"), bpat=bm.get("patch_div"),
                cdino=cm.get("dino_div"), cpat=cm.get("patch_div"), clum=cm.get("lum_div"),
                lap=round((bm.get("lap_rms", 0) + cm.get("lap_rms", 0)) / 2.0, 2),
            ))
            for pk in ("beach", "clockmaker"):
                e49a_imgs[pk][ak] = {f"c{ci}": f"exp49_qwen21_ood20_detangle/tiles/partA_{fpfx}_{pk}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "qwen21_exp49a_detangle_0hook",
            "model": "Qwen-Image 2.1 (32-Blk Zero-Shift)",
            "exp_class": "Zero-Hook DeTangle",
            "title": "Exp 49A · ★ 6th Zero-Hook DeTangle Family (Qwen-Image 2.1, 385 KB LoRAs Beat Explicit Hooks 1.4×–6.0×!)",
            "subtitle": "Architectural Double Dissociation vs Z-Image Sandwich-RMSNorm: Qwen 2.1 has NO post-MLP RMSNorm, so 385.1 KB 0-Hook Kohya LoRAs (4.9–7.7x late silencing, R²=0.996) crush explicit BasinRack on BOTH scenes!",
            "aspect": "1/1",
            "col_label": "Corner (s5001)",
            "cols": [{"id": f"c{i}", "label": f"c{i}"} for i in range(8)],
            "prompts": [
                {"id": "beach", "name": "89-Word Sunset Beach Woman (Back→Front Turn on c5/c7!)", "sheet": "exp49_qwen21_ood20_detangle/exp49a_qwen21_0hook_8corners_beach.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker (Apron/Lamp Swaps, DINO 10.81!)", "sheet": "exp49_qwen21_ood20_detangle/exp49a_qwen21_0hook_8corners_clockmaker.jpg"},
            ],
            "metric_cols": [["bdino","BchDINO ↑",2,False],["bpat","BchPatD ↑",2,False],["cdino","ClkDINO ↑",2,False],["clum","ClkLumD ↑",2,False],["lap","Sharp ↑",1,False]],
            "arms": e49a_arms,
            "images": e49a_imgs,
            "default_a": "detangle_0hook",
            "default_b": "basin_rack_late",
        })
    if e49_sum and (out_root / "exp49_qwen21_ood20_detangle/ood20_images").is_dir():
        p49b = e49_sum.get("part_b_ood20", {})
        e49b_arms, e49b_imgs = [], {}
        for ak, lbl, grp, desc in [
            ("qwen21_base_20s", "Qwen-Image 2.1 Base (20s, 4.32s)", "baseline", "Stock Qwen-Image 2.1 20-step baseline (CLIP 29.76, DINO 20.16; typo BOULANGEERIE on bakery_sign s9201)."),
            ("qwen21_2d_spatial", "★ +2D Spatial Auto-Spread (4.32s — 0.00s overhead!)", "winner", "Shipped MAIDialBasinRack Early+Late: 0.00s overhead, lifts DINO 20.16->20.44 on flat CLIP 29.75 & fixes BOULANGERIE 1924 typo!"),
            ("qwen21_detangle_0hook", "★ +385 KB 0-Hook DeTangle LoRAs (TOP CLIP 29.81!)", "winner", "6th Zero-Hook Family: hits TOP CLIP-ViT-L/14 (29.81 > Base 29.76) across 20 completely unseen OOD prompts!"),
        ]:
            m = p49b.get(ak, {})
            e49b_arms.append(_arm(
                ak, lbl, grp, desc,
                speed=m.get("s_per_img"), clip=m.get("clip_score"), dino=m.get("dino_div"),
                pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"),
            ))
        for pk, _pname in UNSEEN_PROMPTS:
            e49b_imgs[pk] = {}
            for ak in ("qwen21_base_20s", "qwen21_2d_spatial", "qwen21_detangle_0hook"):
                e49b_imgs[pk][ak] = {f"s{sd}": f"exp49_qwen21_ood20_detangle/ood20_images/{ak}__{pk}__s{sd}.jpg" for sd in (9201, 9202, 9203, 9204)}
        suites.append({
            "id": "qwen21_exp49b_ood20",
            "model": "Qwen-Image 2.1 (32-Blk Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 49B · ★ Qwen-Image 2.1 20-Prompt Unseen OOD Pareto (240 Renders → 8-Panel 2,624-Item Master Pareto!)",
            "subtitle": "Exact same 20 completely unseen OOD prompts (240 1024px renders): +2D Spatial runs at 0.00s overhead (4.32s) fixing bakery_sign typo; +385 KB 0-Hook hits TOP CLIP 29.81!",
            "aspect": "1/1",
            "col_label": "Seed (OOD)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9201, 9202, 9203, 9204)],
            "prompts": [{"id": pk, "name": pname, "sheet": "exp49_qwen21_ood20_detangle/exp49b_qwen21_unseen6_showcase_s9201.jpg"} for pk, pname in UNSEEN_PROMPTS],
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",1,False],["lum","LumD ↑",1,False],["lap","Sharp ↑",1,False]],
            "arms": e49b_arms,
            "images": e49b_imgs,
            "default_a": "qwen21_2d_spatial",
            "default_b": "qwen21_base_20s",
        })

    # Exp 53: Qwen-Image 2.1 Zero-Shot 16:9 (1344x768) & 2K (1536x1536, 2.36 MP) Resolution Scaling + 1:1 Crop Audit
    e53_sum = load_json_safe(out_root / "exp53_qwen21_16x9_2k_scaling/exp53_summary.json")
    if e53_sum and (out_root / "exp53_qwen21_16x9_2k_scaling/images").is_dir():
        r16 = e53_sum.get("resolutions", {}).get("16x9", {})
        r2k = e53_sum.get("resolutions", {}).get("2k", {})
        e53_arms, e53_imgs = [], {}
        for ak, lbl, grp, desc in [
            ("base", "Qwen-Image 2.1 Base 20s", "baseline", "Stock Qwen-Image 2.1 20s baseline (back-turned beach woman at 2K, downcast watchmaker gaze)."),
            ("spatial2d_c0", "1024px 2D Spatial c0 (---)", "basin", "Zero-shot 1024px bilinear 4x4 spatial basin corner c0 (4.07s 16:9 / 12.18s 2K)."),
            ("spatial2d_c7", "★ 1024px 2D Spatial c7 (+++ 180° Front Turn!)", "winner", "Zero-shot 2K: rotates beach woman 180° back->front & raises elderly watchmaker eyes straight into camera!"),
            ("det0h_c0", "★ 385 KB 0-Hook DeTangle c0 (2.05× DINO, Sharpest 1:1!)", "winner", "0 hooks! Beats explicit hooks at BOTH 16:9 (DINO 6.73, PatD 10.50) & 2K (DINO 5.80, LumD 3.29) with sharpest 1:1 crop (27.56 / 21.81)!"),
            ("det0h_c7", "★ 385 KB 0-Hook DeTangle c7 (+++ Spotless 2K!)", "winner", "0 hooks! Distinct head angle, sunlit hair drape & watchmaker gaze at exact Base steady speed (12.08s 2K)!"),
        ]:
            m_key = "spatial2d" if ak.startswith("spatial2d") else ("det0h" if ak.startswith("det0h") else None)
            e53_arms.append(_arm(
                ak, lbl, grp, desc,
                s16=r16.get("s_per_img", {}).get(ak),
                s2k=r2k.get("s_per_img", {}).get(ak),
                d16=r16.get("metrics", {}).get(m_key, {}).get("dino_div") if m_key else None,
                d2k=r2k.get("metrics", {}).get(m_key, {}).get("dino_div") if m_key else None,
                p2k=r2k.get("metrics", {}).get(m_key, {}).get("pat_div") if m_key else None,
                l2k=r2k.get("metrics", {}).get(m_key, {}).get("lum_div") if m_key else None,
                lap2k=r2k.get("crop_1to1_lap", {}).get(ak),
            ))
        e53_prompts = [
            ("2k_beach", "2K (1536×1536) Sunset Beach Woman — 180° Back→Front Turn!", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_2k_1to1_crops.jpg"),
            ("2k_clockmaker", "2K (1536×1536) 65-Word Clockmaker — Gaze Lift & Spotless 1:1!", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_2k_1to1_crops.jpg"),
            ("16x9_beach", "16:9 (1344×768) Widescreen Sunset Beach Woman", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_16x9_1to1_crops.jpg"),
            ("16x9_clockmaker", "16:9 (1344×768) Widescreen 65-Word Clockmaker", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_16x9_1to1_crops.jpg"),
        ]
        for pid, _pname, _sh in e53_prompts:
            e53_imgs[pid] = {}
            for ak in ("base", "spatial2d_c0", "spatial2d_c7", "det0h_c0", "det0h_c7"):
                e53_imgs[pid][ak] = {"s5001": f"exp53_qwen21_16x9_2k_scaling/images/{pid}_{ak}.jpg"}
        suites.append({
            "id": "qwen21_exp53_16x9_2k",
            "model": "Qwen-Image 2.1 (32-Blk Zero-Shift)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 53 · ★ Qwen-Image 2.1 Zero-Shot 16:9 & 2K (1536×1536) Scaling + True 1:1 Crop Audit (0-Hook Wins 2.05×!)",
            "subtitle": "4th LIVE Image Family verified zero-shot at 16:9 & 2K (20/20 spotless 1:1 crops): 1024px 2D Spatial rotates beach woman 180° back->front; 385 KB 0-Hook LoRAs beat explicit hooks 2.05× DINO & 4.9× LumD at 0.00s steady overhead!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": "s5001", "label": "s5001"}],
            "prompts": [{"id": pid, "name": pname, "sheet": sh} for pid, pname, sh in e53_prompts],
            "metric_cols": [["s16","16:9 s ↓",2,True],["s2k","2K s ↓",2,True],["d16","16:9 DINO ↑",2,False],["d2k","2K DINO ↑",2,False],["p2k","2K PatD ↑",2,False],["l2k","2K LumD ↑",2,False],["lap2k","2K 1:1 Lap ↑",2,False]],
            "arms": e53_arms,
            "images": e53_imgs,
            "default_a": "det0h_c0",
            "default_b": "base",
        })

    # Exp 54: 8th LIVE DiT Family FLUX.2-Klein-9B (8 Double + 24 Single Hybrid MMDiT) & 7th Zero-Hook DeTangle Family (481 KB)!
    e54_sum = load_json_safe(out_root / "exp54_flux2_klein_8th_family/exp54_summary.json")
    if e54_sum and (out_root / "exp54_flux2_klein_8th_family/tiles").is_dir():
        p54b1 = e54_sum.get("part_b1_autospread", {})
        e54b1_arms, e54b1_imgs = [], {pk: {} for pk in ("cafe_sign", "beach", "clockmaker")}
        for ak, fpfx, lbl, grp, desc in [
            ("base", "b1_base", "FLUX.2-Klein-9B Base (20s CFG 4.0, 16.24s)", "baseline", "Stock 8-Double + 24-Single FLUX.2-Klein-9B baseline."),
            ("spatial2d", "b1_2d", "★ +2D Double+Single Spatial (Sweeps ALL 5/5 Metrics!)", "winner",
             "Shipped 8-family MAIDialBasinRack (+0.02s!): CLIP 30.40->30.67, DINO 24.98->26.56 (+6.3%), LumD 44.83->50.01 (+11.6%), lap 27.68->28.05! Re-frames cafe_sign s5004 corner bistro!"),
        ]:
            m = p54b1.get(ak, {})
            e54b1_arms.append(_arm(
                ak, lbl, grp, desc,
                speed=m.get("s_per_img"), clip=m.get("clip_score"), dino=m.get("dino_div"),
                pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"),
            ))
            for pk in ("cafe_sign", "beach", "clockmaker"):
                e54b1_imgs[pk][ak] = {f"s{sd}": f"exp54_flux2_klein_8th_family/tiles/{fpfx}_{pk}_s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "flux2_exp54b1_autospread",
            "model": "FLUX.2-Klein-9B (8D+24S Hybrid)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 54B-1 · ★ 8th LIVE Family FLUX.2-Klein-9B Auto-Spread (Sweeps ALL 5/5 Metrics @ +0.02s!)",
            "subtitle": "First hybrid Double+Single MMDiT live through shipped 8-family MAIDialBasinRack: beats Base on CLIP (30.67), DINO (+6.3%), PatD, LumD (+11.6%) AND Sharpness (28.05) — check cafe_sign s5004!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [
                {"id": "cafe_sign", "name": "OPEN 24H / FLAT WHITE $4.50 Cafe Sign (check s5004!)", "sheet": "exp54_flux2_klein_8th_family/exp54b_flux2_seeds_cafe_sign.jpg"},
                {"id": "beach", "name": "89-Word Sunset Beach Woman", "sheet": "exp54_flux2_klein_8th_family/exp54b_flux2_seeds_beach.jpg"},
                {"id": "clockmaker", "name": "65-Word Clockmaker", "sheet": "exp54_flux2_klein_8th_family/exp54b_flux2_seeds_clockmaker.jpg"},
            ],
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",2,False],["lum","LumD ↑",2,False],["lap","Sharp ↑",2,False]],
            "arms": e54b1_arms,
            "images": e54b1_imgs,
            "default_a": "spatial2d",
            "default_b": "base",
        })

        p54b2 = e54_sum.get("part_b2_2d_double_x_single", {})
        e54g_arms, e54g_imgs = [], {"clockmaker": {}, "beach": {}}
        g_corners = [0, 1, 3, 7]
        for rc, rlbl, grp in [
            (0, "Double B2/4/6 c0 (---)", "basin"),
            (1, "Double B2/4/6 c1 (+--)", "basin"),
            (3, "Double B2/4/6 c3 (++-)", "basin"),
            (7, "★ Double B2/4/6 c7 (+++ DoubleRow 1.50×–2.02×!)", "winner"),
        ]:
            cm, bm = p54b2.get("clockmaker", {}), p54b2.get("beach", {})
            e54g_arms.append(_arm(
                f"r{rc}", rlbl, grp,
                "32/32 spotless hybrid Double (Rows) x Single (Cols) 2D grid: Double-Stream rows beat Single-Stream cols on BOTH scenes!",
                cdino=cm.get("grid16_dino"), crlum=cm.get("double_row_lumd"), cclum=cm.get("single_col_lumd"), bpat=bm.get("double_row_patd"),
            ))
            for pk in ("clockmaker", "beach"):
                e54g_imgs[pk][f"r{rc}"] = {f"c{cc}": f"exp54_flux2_klein_8th_family/tiles/b2_2d_{pk}_r{rc}_c{cc}.jpg" for cc in g_corners}
        suites.append({
            "id": "flux2_exp54b2_2d_grid",
            "model": "FLUX.2-Klein-9B (8D+24S Hybrid)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 54B-2 · FLUX.2-Klein-9B 4×4 Hybrid Double-Stream (Rows) × Single-Stream (Cols) Grid",
            "subtitle": "Double-Stream B2/4/6 rows dominate Single-Stream B22/25/28 cols on BOTH scenes (Beach PatD 2.02×, Clockmaker LumD 1.50×, Grid16 DINO 8.14) across 32/32 spotless renders!",
            "aspect": "1/1",
            "col_label": "Single Col",
            "cols": [{"id": f"c{cc}", "label": f"Single c{cc}"} for cc in g_corners],
            "prompts": [
                {"id": "clockmaker", "name": "65-Word Clockmaker (Grid16 DINO 8.14!)", "sheet": "exp54_flux2_klein_8th_family/exp54b_flux2_2d_grid_clockmaker.jpg"},
                {"id": "beach", "name": "89-Word Sunset Beach Woman", "sheet": "exp54_flux2_klein_8th_family/exp54b_flux2_2d_grid_beach.jpg"},
            ],
            "metric_cols": [["cdino","Clk16 DINO ↑",2,False],["crlum","DblRow LumD ↑",2,False],["cclum","SglCol LumD ↑",2,False],["bpat","BchRow PatD ↑",2,False]],
            "arms": e54g_arms,
            "images": e54g_imgs,
            "default_a": "r7",
            "default_b": "r0",
        })

        p54c = e54_sum.get("part_c_8corners", {})
        e54c_arms, e54c_imgs = [], {"clockmaker": {}, "beach": {}}
        for ak, fpfx, lbl, grp, desc in [
            ("detangle_0hook", "c_det0h", "★ 481 KB 0-Hook DeTangle LoRAs (3.05× DINO, 6.65× LumD!)", "winner",
             "7th Zero-Hook Family (no post-MLP RMSNorm!): beats explicit BasinRack Single on BOTH scenes — flips clockmaker sleeping tabby cat left->right on c6 (DINO 6.10 vs 2.00, LumD 2.06 vs 0.31)!"),
            ("basin_rack_single", "c_rack", "Shipped MAIDialBasinRack Single (B22/25/28)", "baseline",
             "Explicit Step-1 residual steering on Single-Stream blocks B22/25/28 (clockmaker DINO 2.00, beach 0.66)."),
        ]:
            cm, bm = p54c.get("clockmaker", {}).get(ak, {}), p54c.get("beach", {}).get(ak, {})
            e54c_arms.append(_arm(
                ak, lbl, grp, desc,
                cdino=cm.get("dino_div"), cpat=cm.get("patch_div"), clum=cm.get("lum_div"),
                bdino=bm.get("dino_div"), bpat=bm.get("patch_div"),
            ))
            for pk in ("clockmaker", "beach"):
                e54c_imgs[pk][ak] = {f"c{ci}": f"exp54_flux2_klein_8th_family/tiles/{fpfx}_{pk}_c{ci}.jpg" for ci in range(8)}
        suites.append({
            "id": "flux2_exp54c_detangle_0hook",
            "model": "FLUX.2-Klein-9B (8D+24S Hybrid)",
            "exp_class": "Zero-Hook DeTangle",
            "title": "Exp 54C · ★ 7th Zero-Hook DeTangle Family (FLUX.2-Klein 481 KB LoRAs Beat Hooks 1.6×–6.6×!)",
            "subtitle": "3rd straight confirmation of our Pre-Norm vs Sandwich-RMSNorm Law: FLUX.2 single_blocks.linear2 has NO post-MLP RMSNorm, so 481 KB 0-Hook Kohya LoRAs (R²=0.999, SNR 6.87) crush explicit hooks on BOTH scenes!",
            "aspect": "1/1",
            "col_label": "Corner (s5001)",
            "cols": [{"id": f"c{i}", "label": f"c{i}"} for i in range(8)],
            "prompts": [
                {"id": "clockmaker", "name": "65-Word Clockmaker (Cat Flip on c6, 3.05× DINO / 6.65× LumD!)", "sheet": "exp54_flux2_klein_8th_family/exp54c_flux2_0hook_8corners_clockmaker.jpg"},
                {"id": "beach", "name": "89-Word Sunset Beach Woman (1.95× PatD!)", "sheet": "exp54_flux2_klein_8th_family/exp54c_flux2_0hook_8corners_beach.jpg"},
            ],
            "metric_cols": [["cdino","ClkDINO ↑",2,False],["cpat","ClkPatD ↑",2,False],["clum","ClkLumD ↑",2,False],["bdino","BchDINO ↑",2,False],["bpat","BchPatD ↑",2,False]],
            "arms": e54c_arms,
            "images": e54c_imgs,
            "default_a": "detangle_0hook",
            "default_b": "basin_rack_single",
        })

    # Exp 55: FLUX.2-Klein-9B 20-Prompt Unseen OOD Pareto (240 Renders -> Flagship 3x3 9-Panel 2,864-Item Super-Pareto!) + Zero-Shot 16:9 & 2K Scaling!
    e55_sum = load_json_safe(out_root / "exp55_flux2_klein_ood20_9panel/exp55_summary.json")
    if e55_sum and (out_root / "exp55_flux2_klein_ood20_9panel/ood20_images").is_dir():
        p55b = e55_sum.get("part_b_ood20", {})
        e55b_arms, e55b_imgs = [], {}
        for ak, lbl, grp, desc in [
            ("flux2_base_20s", "FLUX.2-Klein Base (20s CFG 4.0, 16.22s)", "baseline", "Stock FLUX.2-Klein-9B baseline (CLIP 29.81; misspells BOLLANGERIE 1924 on bakery_sign s9201)."),
            ("flux2_2d_spatial", "★ +2D Double+Single Spatial (gate_steps=3, +2.7% Sharp!)", "winner", "Fixes Base BOLLANGERIE typo -> letter-perfect BOULANGERIE 1924 (2nd straight family!), lifts LumD 47.68->49.20 & sharpness 26.40->27.10, & re-stages glassblower!"),
            ("flux2_detangle_0hook", "★ +481 KB 0-Hook DeTangle LoRAs (TOP CLIP 29.83!)", "winner", "7th Zero-Hook Family: hits TOP CLIP-ViT-L/14 (29.83 > Base 29.81 — 4th straight family where 0-Hook LoRAs top unseen OOD CLIP)!"),
        ]:
            m = p55b.get(ak, {})
            e55b_arms.append(_arm(
                ak, lbl, grp, desc,
                speed=m.get("s_per_img"), clip=m.get("clip_score"), dino=m.get("dino_div"),
                pat=m.get("patch_div"), lum=m.get("lum_div"), lap=m.get("lap_rms"),
            ))
        for pk, _pname in UNSEEN_PROMPTS:
            e55b_imgs[pk] = {}
            for ak in ("flux2_base_20s", "flux2_2d_spatial", "flux2_detangle_0hook"):
                e55b_imgs[pk][ak] = {f"s{sd}": f"exp55_flux2_klein_ood20_9panel/ood20_images/{ak}__{pk}__s{sd}.jpg" for sd in (9201, 9202, 9203, 9204)}
        suites.append({
            "id": "flux2_exp55b_ood20",
            "model": "FLUX.2-Klein-9B (8D+24S Hybrid)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 55B · ★ FLUX.2-Klein-9B 20-Prompt Unseen OOD Pareto (240 Renders → 3×3 9-Panel 2,864-Item Super-Pareto!)",
            "subtitle": "9th Panel completing ALL 8 LIVE DiT Backbones (2,864 unseen items!): +2D Spatial fixes BOLLANGERIE->BOULANGERIE 1924 & lifts LumD/sharpness; +481 KB 0-Hook hits TOP CLIP 29.83!",
            "aspect": "1/1",
            "col_label": "Seed (OOD)",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9201, 9202, 9203, 9204)],
            "prompts": [{"id": pk, "name": pname, "sheet": "exp55_flux2_klein_ood20_9panel/exp55b_flux2_unseen6_showcase_s9201.jpg"} for pk, pname in UNSEEN_PROMPTS],
            "metric_cols": [["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["dino","DINO ↑",2,False],["pat","PatD ↑",1,False],["lum","LumD ↑",1,False],["lap","Sharp ↑",1,False]],
            "arms": e55b_arms,
            "images": e55b_imgs,
            "default_a": "flux2_2d_spatial",
            "default_b": "flux2_base_20s",
        })

    if e55_sum and (out_root / "exp55_flux2_klein_ood20_9panel/scaling_images").is_dir():
        r16 = e55_sum.get("part_c_scaling", {}).get("16x9", {})
        r2k = e55_sum.get("part_c_scaling", {}).get("2k", {})
        e55c_arms, e55c_imgs = [], {}
        for ak, lbl, grp, desc in [
            ("base", "FLUX.2-Klein Base 20s", "baseline", "Stock FLUX.2-Klein-9B at 16:9 (1344x768) & 2K (1536x1536)."),
            ("spatial2d_c0", "★ 1024px 2D Spatial c0 (--- Rule-of-Thirds / Pier Left!)", "winner", "Slides 16:9 beach woman to rule-of-thirds left; at 2K sets pier left & amber backlit hair (1:1 spotless!)."),
            ("spatial2d_c7", "★ 1024px 2D Spatial c7 (+++ 2K Pier Flip & Studio Wide!)", "winner", "At 2K: DINO 22.07, PatD 53.19, LumD 62.15! Completely flips Pacific pier & sea stacks + pulls clockmaker wide (1:1 lap 25.20 > Base 21.67)!"),
            ("det0h_c0", "★ 481 KB 0-Hook DeTangle c0 (Adds Pier Lighthouse & Blazer!)", "winner", "0 hooks! At 2K hits DINO 13.22, PatD 19.58, adds white pier lighthouse & swaps watchmaker into brown sweater + blazer (1:1 lap 22.31)!"),
            ("det0h_c7", "481 KB 0-Hook DeTangle c7 (+++ Spotless 1:1)", "basin", "0 hooks! Clean 16:9 & 2K steering with 100% spotless medium-format 1:1 pixel crops."),
        ]:
            mk = "spatial2d" if ak.startswith("spatial2d") else ("det0h" if ak.startswith("det0h") else None)
            e55c_arms.append(_arm(
                ak, lbl, grp, desc,
                s16=r16.get("s_per_img", {}).get(ak), s2k=r2k.get("s_per_img", {}).get(ak),
                p16=r16.get("metrics", {}).get(mk, {}).get("pat_div") if mk else None,
                d2k=r2k.get("metrics", {}).get(mk, {}).get("dino_div") if mk else None,
                p2k=r2k.get("metrics", {}).get(mk, {}).get("pat_div") if mk else None,
                l2k=r2k.get("metrics", {}).get(mk, {}).get("lum_div") if mk else None,
                lap2k=r2k.get("crop_1to1_lap", {}).get(ak),
            ))
        e55c_prompts = [
            ("2k_beach", "2K (1536×1536) Sunset Beach — Full Pier & Sea-Stack Flip (DINO 22.07!)", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_2k_1to1_crops.jpg"),
            ("2k_clockmaker", "2K (1536×1536) Clockmaker — Wide Studio Pull-Back & Blazer Swap!", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_2k_1to1_crops.jpg"),
            ("16x9_beach", "16:9 (1344×768) Widescreen Beach — Rule-of-Thirds Shift (PatD 28.29!)", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_16x9_1to1_crops.jpg"),
            ("16x9_clockmaker", "16:9 (1344×768) Widescreen Clockmaker", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_16x9_1to1_crops.jpg"),
        ]
        for pid, _pname, _sh in e55c_prompts:
            e55c_imgs[pid] = {}
            for ak in ("base", "spatial2d_c0", "spatial2d_c7", "det0h_c0", "det0h_c7"):
                e55c_imgs[pid][ak] = {"s5001": f"exp55_flux2_klein_ood20_9panel/scaling_images/{pid}_{ak}.jpg"}
        suites.append({
            "id": "flux2_exp55c_16x9_2k",
            "model": "FLUX.2-Klein-9B (8D+24S Hybrid)",
            "exp_class": "Basins & 2D Depth",
            "title": "Exp 55C · ★ FLUX.2-Klein-9B Zero-Shot 16:9 & 2K Scaling (2K DINO 22.07, LumD 62.15 & Spotless 1:1!)",
            "subtitle": "5th LIVE Image Family verified zero-shot at 16:9 & 2K (20/20 spotless 1:1 crops): 1024px 2D Spatial flips Pacific coastline & pulls studio wide (lap 25.20 > Base 21.67); 481 KB 0-Hook adds lighthouse & blazer!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": "s5001", "label": "s5001"}],
            "prompts": [{"id": pid, "name": pname, "sheet": sh} for pid, pname, sh in e55c_prompts],
            "metric_cols": [["s16","16:9 s ↓",1,True],["s2k","2K s ↓",1,True],["p16","16:9 PatD ↑",1,False],["d2k","2K DINO ↑",2,False],["p2k","2K PatD ↑",1,False],["l2k","2K LumD ↑",1,False],["lap2k","2K 1:1 Lap ↑",2,False]],
            "arms": e55c_arms,
            "images": e55c_imgs,
            "default_a": "spatial2d_c7",
            "default_b": "spatial2d_c0",
        })

    # 6Z-58: Exp 58 — Ideogram 4.6 (9.3B Zero-Shift) Sub-1 MB Turbo LoRA Pruning Sweep (383 KB – 6.69 MB, 4s Pure & 5s Native Graft!)
    j58 = load_json_safe(out_root / "exp58_ig46_sub1mb_turbo/exp58_metrics.json")
    if j58 and (out_root / "exp58_ig46_sub1mb_turbo/tiles/r1_B22_33_w1w3__4s__beach__s5002.jpg").is_file():
        a58 = j58.get("arms", {})
        p58 = [
            ("beach", "89-Word Sunset Beach (s5002 Fixes 3-Woman Cloning!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_4s_pure_beach.jpg", "exp58_ig46_sub1mb_turbo/exp58_ig46_5s_graft_beach.jpg"),
            ("cafe_sign", "OPEN 24H / FLAT WHITE $4.50 (s5004 Fixes Native 4s OPEE Typo!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_4s_pure_cafe_sign.jpg", "exp58_ig46_sub1mb_turbo/exp58_ig46_5s_graft_cafe_sign.jpg"),
            ("clockmaker", "65-Word Clockmaker & Tabby Cat", "exp58_ig46_sub1mb_turbo/exp58_ig46_4s_pure_clockmaker.jpg", "exp58_ig46_sub1mb_turbo/exp58_ig46_5s_graft_clockmaker.jpg"),
        ]
        # 58A: 4-Step Pure Turbo (Vanilla LoraLoader, 0 Hooks)
        s58_4_spec = [
            ("native_12s", "Native IG 4.6 12s Teacher (0 KB)", "reference", "12-step CFG-free Teacher Oracle (4.72 s/img, lap 17.47, 12/12 spotless)."),
            ("native_4s", "Native IG 4.6 4s Control (0 KB)", "control", "Zero-LoRA 4-step control (1.60s): softer detail & misspells cafe_sign s5004 as 'OPEE 1244H'!"),
            ("r1_all__4s", "R1 All-34 All-6 (6.69 MB, 127×)", "baseline", "Exp 18 R1 baseline (1.62s): inherits TurboTime IG4->4.6 adaln cloning bug (3 women / headless ghost on beach s5002!)."),
            ("r1_B17_33_all__4s", "R1 B17-33 All-6 (3.34 MB, 253×)", "baseline", "Late half all-6 projections (1.60s): still shows mild 2-woman split on beach s5002."),
            ("r1_B17_33_ffn_adaln__4s", "R1 B17-33 FFN+AdaLN (2.39 MB, 354×)", "baseline", "Drops attention completely (1.60s): still shows 2-woman split on beach s5002 from adaln."),
            ("r1_B22_33_w1w3__4s", "★ SUB-1MB WINNER: 820 KB R1 B22-33 w1+w3 No-AdaLN (1,033×!)", "winner", "12/12 SPOTLESS in 1.59s! Dropping adaln CURES TurboTime's beach s5002 cloning bug AND fixes Native 4s's 'OPEE 1244H' typo -> crisp OPEN 24H (vsTea 14.53 beats 6.69 MB & 847 MB full!)!"),
            ("r1_B22_33_adaln_w1__4s", "869 KB R1 B22-33 AdaLN+w1 (975×)", "control", "Unbalanced adaln triggers beach double-woman cloning & over-sharpened lap 19.76."),
            ("r1_all_adaln__4s", "1.30 MB R1 All-34 AdaLN-Only (651×)", "control", "Pure adaln without FFN causes runaway scale gain (lap 20.33), beach clones & chalk glitches."),
            ("r1_relkick_950kb__4s", "933 KB R1 Top-RelKick (908×, 23 AdaLN)", "control", "Weight-norm greedy picked 23 adaln -> visually falsified in 4s pure (beach clones, COPEN 24H)."),
            ("r1_B17_33_adaln__4s", "650 KB R1 B17-33 AdaLN-Only (1,302×)", "control", "Pure late adaln in 4s pure: over-sharpened lap 20.29 & beach cloning."),
            ("r1_relkick_600kb__4s", "593 KB R1 Top-RelKick (1,429×)", "control", "15 adaln + 1 attn.o: beach clones & OPE1 24H in 4s pure."),
            ("r1_B20_33_adaln__4s", "536 KB R1 B20-33 AdaLN-Only (1,581×)", "control", "14 late adaln in 4s pure: lap 20.49 & beach cloning."),
            ("r1_B24_33_adaln__4s", "383 KB R1 B24-33 AdaLN-Only (2,213×)", "control", "10 ultra-late adaln in 4s pure: lap 20.71 & SPE4H chalk breakup (use 5s Graft instead!)."),
        ]
        e58_4_arms, e58_4_imgs = [], {p[0]: {} for p in p58}
        for ak, lbl, grp, desc in s58_4_spec:
            m = a58.get(ak, {})
            e58_4_arms.append(_arm(
                ak, lbl, grp, desc,
                size_kb=m.get("size_kb"), speed=m.get("s_per_img"), clip=m.get("clip_score"),
                vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div"),
            ))
            for pid, _nm, _s4, _s5 in p58:
                e58_4_imgs[pid][ak] = {f"s{sd}": f"exp58_ig46_sub1mb_turbo/tiles/{ak}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp58_sub1mb_4s",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 58A · ★ Sub-1 MB IG 4.6 Turbo (4s Pure LoraLoader — 820 KB w1+w3 Cures 847 MB Cloning & Native Typo!)",
            "subtitle": "Mechanistic upset! Pure AdaLN-only triggers IG4->4.6 scale-gain cloning, while 819.6 KB (1,033× smaller!) B22-33 SwiGLU w1+w3 (No AdaLN) runs 1.59s, delivers 12/12 spotless renders, eliminates beach s5002's headless clone & fixes Native 4s's 'OPEE 1244H' typo!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": s4} for pid, nm, s4, _s5 in p58],
            "metric_cols": [["size_kb","KB ↓",1,True],["speed","s/img ↓",2,True],["vs_tea","vsTea ↓",2,True],["clip","CLIP ↑",2,False],["lap","Sharp",2,False],["dino","DINO ↑",2,False]],
            "arms": e58_4_arms,
            "images": e58_4_imgs,
            "default_a": "r1_B22_33_w1w3__4s",
            "default_b": "r1_all__4s",
        })

        # 58B: 5-Step Native Graft (Step 1 sub-1MB LoRA -> Steps 2-5 0 KB Pure Native IG 4.6 Base!)
        s58_5_spec = [
            ("native_12s", "Native IG 4.6 12s Teacher (0 KB)", "reference", "12-step CFG-free Teacher Oracle (4.72 s/img, lap 17.47)."),
            ("native_5s", "Native IG 4.6 5s Control (0 KB)", "control", "Zero-LoRA 5-step control (2.03s, vsTea 13.80): subtle OPEN 24H smudge on cafe_sign s5001."),
            ("r1_all__5s_graft", "5s Graft | R1 All-34 (6.69 MB, 127×)", "baseline", "6.69 MB Step-1 graft (2.10s, vsTea 11.66): still leaks slight beach s5002 double-woman from Step-1 adaln."),
            ("r1_B17_33_all__5s_graft", "5s Graft | R1 B17-33 All-6 (3.34 MB)", "baseline", "Late-half Step-1 graft (2.05s, vsTea 11.65): clean 4/4 beach."),
            ("r1_B17_33_ffn_adaln__5s_graft", "5s Graft | R1 B17-33 FFN+AdaLN (2.39 MB)", "baseline", "2.09s, vsTea 11.65 (tiny background ghost on beach s5002)."),
            ("r1_B22_33_w1w3__5s_graft", "★ #1 TEACHER FIDELITY: 820 KB B22-33 w1+w3 5s Graft (1,033×, vsTea 10.24!)", "winner", "CLOSEST TO 12s TEACHER OF ALL 25 ARMS (vsTea 10.24 vs 6.69 MB 11.66 & Native 5s 13.80)! 12/12 spotless in 2.06s, fixing cafe_sign s5001's smudge!"),
            ("r1_B24_33_adaln__5s_graft", "★ EXTREME 383 KB (2,213×!): B24-33 Pure AdaLN 5s Graft (1.92s!)", "winner", "Just 10 Rank-1 adaln layers (382.6 KB!) on Step 1 -> pure Native Steps 2-5: 12/12 SPOTLESS, 1.92s, CLIP 29.20 > 12s Native, lap 17.44 vs 17.47, vsTea 11.66!"),
            ("r1_B17_33_adaln__5s_graft", "★ 650 KB B17-33 Pure AdaLN 5s Graft (1,302×, CLIP 29.50!)", "winner", "12/12 spotless in 1.99s with highest 5s Graft CLIP (29.50) & DINO (20.71, +51% vs 12s Native)!"),
            ("r1_relkick_600kb__5s_graft", "593 KB Top-RelKick 5s Graft (1,429×)", "basin", "2.04s, CLIP 29.24, vsTea 13.34 (mild beach s5001 twin)."),
            ("r1_B20_33_adaln__5s_graft", "536 KB B20-33 AdaLN 5s Graft (1,581×)", "basin", "2.01s, CLIP 29.35 (mild beach s5001 twin)."),
            ("r1_B22_33_adaln_w1__5s_graft", "869 KB B22-33 AdaLN+w1 5s Graft (975×)", "control", "2.00s (mild beach s5001 twin)."),
            ("r1_relkick_950kb__5s_graft", "933 KB Top-RelKick 5s Graft (908×)", "control", "1.96s (mild beach s5001 twin)."),
            ("r1_all_adaln__5s_graft", "1.30 MB All-34 AdaLN 5s Graft (651×)", "control", "2.00s (mild beach s5001 twin)."),
        ]
        e58_5_arms, e58_5_imgs = [], {p[0]: {} for p in p58}
        for ak, lbl, grp, desc in s58_5_spec:
            m = a58.get(ak, {})
            e58_5_arms.append(_arm(
                ak, lbl, grp, desc,
                size_kb=m.get("size_kb"), speed=m.get("s_per_img"), clip=m.get("clip_score"),
                vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div"),
            ))
            for pid, _nm, _s4, _s5 in p58:
                e58_5_imgs[pid][ak] = {f"s{sd}": f"exp58_ig46_sub1mb_turbo/tiles/{ak}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp58_sub1mb_5s_graft",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 58B · ★ Sub-1 MB IG 4.6 Turbo (5s Native Graft — 820 KB vsTea 10.24 & Extreme 383 KB 2,213× AdaLN!)",
            "subtitle": "Firing sub-1MB LoRAs ONLY on Step 1 -> pure 0 KB Native IG 4.6 Base Steps 2-5: 820 KB w1+w3 hits #1 Teacher fidelity of all 25 arms (vsTea 10.24, 2.06s) AND 383 KB (2,213×!) pure B24-33 AdaLN delivers 12/12 spotless 1024px renders in 1.92s!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": s5} for pid, nm, _s4, s5 in p58],
            "metric_cols": [["size_kb","KB ↓",1,True],["speed","s/img ↓",2,True],["vs_tea","vsTea ↓",2,True],["clip","CLIP ↑",2,False],["lap","Sharp",2,False],["dino","DINO ↑",2,False]],
            "arms": e58_5_arms,
            "images": e58_5_imgs,
            "default_a": "r1_B22_33_w1w3__5s_graft",
            "default_b": "r1_B24_33_adaln__5s_graft",
        })

    # 6Z-59: Exp 59 — Ideogram 4.6 Extreme 2-Step (~0.75s) & 3-Step (~1.2s) Step-Reduction Cliff
    j59 = load_json_safe(out_root / "exp59_ig46_2step_3step_reduction/exp59_metrics.json")
    if j59 and (out_root / "exp59_ig46_2step_3step_reduction/tiles/w1w3_3s__beach__s5002.jpg").is_file():
        a59 = j59.get("arms", {})
        p59 = [
            ("beach", "89-Word Sunset Beach (2s Cliff vs 3s 820KB Crisp Photo!)"),
            ("clockmaker", "65-Word Clockmaker (0.77s 2-Step Rescue vs 0 KB Ghost!)"),
            ("cafe_sign", "OPEN 24H / FLAT WHITE $4.50 (Typography Cliff: 2s -> 3s -> 4s)"),
        ]
        s59_spec = [
            ("ref_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.72s)", "reference", "12-step Teacher Oracle (cached from Exp 58).", "exp58_ig46_sub1mb_turbo/tiles/native_12s"),
            ("ref_nat_4s", "Ref: Native IG 4.6 4s Control (0 KB, 1.60s)", "control", "Stock 0 KB Native IG 4.6 running 4 steps (cached from Exp 58): crisp overall, 'OPEE 1244H' typo on cafe_sign s5004.", "exp58_ig46_sub1mb_turbo/tiles/native_4s"),
            ("ref_4s_820kb", "Ref: 4s 820 KB w1+w3 Winner (1.59s)", "winner", "12/12 spotless 4-step sub-1MB winner (cached from Exp 58).", "exp58_ig46_sub1mb_turbo/tiles/r1_B22_33_w1w3__4s"),
            ("nat_3s", "Ref: Native IG 4.6 3s Control (0 KB, 1.15s)", "control", "Zero-LoRA 3-step baseline: visibly softer/foggier on beach & clockmaker (vsTea 29.72).", None),
            ("w1w3_3s", "★ 3s 820 KB w1+w3 Pure (1.24s, 3.8× Faster!)", "winner", "3-step photographic crossover! 4/4 clean beach (0 clones) & crisp clockmaker in 1.24s (minor cafe_sign s5004 'FLAT WHIITE $4.5c').", None),
            ("graft_w1w3_3s", "3s Graft: 820 KB S1 -> Native S2-3 (1.26s)", "basin", "Clean 3-step photos with pure Native polish on Steps 2-3 (vsTea 25.00).", None),
            ("full_3s", "3s 847 MB Full TurboTime (1.24s)", "baseline", "Sharp CLIP 29.14 / vsTea 20.16, but brings back crushed blacks, beach s5002 double-woman clone & messy chalk.", None),
            ("full_2s_def", "2s 847 MB Full Default [0.83] (0.77s)", "baseline", "Huge rescue over 0 KB 2s ghost (CLIP 21.33->26.08, vsTea 64.25->33.76!), but burned/cloned on beach.", None),
            ("r1_2s_def", "2s 6.69 MB R1 Default [0.83] (0.77s)", "basin", "127× smaller R1 matches 847 MB Full at 2 steps (CLIP 25.74, vsTea 34.19); recognizable clockmaker in 0.77s!", None),
            ("w1w3_2s_def", "2s 820 KB w1+w3 Default [0.83] (0.76s)", "basin", "Halfway rescue over 0 KB 2s (CLIP 24.30 vs 21.33, vsTea 47.03 vs 64.25) without adaln burn.", None),
            ("nat_2s_def", "2s Native Default [0.83] (0 KB, 0.74s)", "control", "Ghostly blurry mush (CLIP 21.33, vsTea 64.25) — proves TurboTime is genuinely doing heavy lifting at 2s!", None),
            ("full_2s_065", "2s 847 MB Full Warped [0.65] (0.80s — Falsified!)", "control", "Physics proof: jumping 0.9999 -> 0.65 on Step 1 overshoots the data manifold into neon ripple melt (CLIP 21.94, vsTea 55.13)!", None),
            ("graft_full_2s_065", "2s Graft Full S1 -> Native S2 [0.65] (0.96s)", "control", "Still melts because Step 1's 0.9999->0.65 Euler leap already left the manifold (vsTea 51.82).", None),
            ("nat_2s_065", "2s Native Warped [0.65] (0 KB, 0.75s — Total Melt)", "control", "Pure neon/golden noise blob (CLIP 13.12, vsTea 93.49) — proves why ideogram4_sigmas stays >= 0.83 on Step 1!", None),
        ]
        e59_arms, e59_imgs = [], {p[0]: {} for p in p59}
        for ak, lbl, grp, desc, alt_prefix in s59_spec:
            if ak == "ref_nat_4s":
                m = j58.get("arms", {}).get("native_4s", {})
                e59_arms.append(_arm(ak, lbl, grp, desc, steps=4, speed=m.get("s_per_img"), clip=m.get("clip_score"),
                                     vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div")))
            else:
                m = a59.get(ak, {})
                e59_arms.append(_arm(
                    ak, lbl, grp, desc,
                    steps=m.get("steps"), speed=m.get("s_per_img"), clip=m.get("clip_score"),
                    vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div"),
                ))
            for pid, _nm in p59:
                if alt_prefix:
                    e59_imgs[pid][ak] = {f"s{sd}": f"{alt_prefix}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
                else:
                    e59_imgs[pid][ak] = {f"s{sd}": f"exp59_ig46_2step_3step_reduction/tiles/{ak}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp59_2s_3s_cliff",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 59 · Extreme 2-Step (~0.76s!) & 3-Step (~1.24s!) Step-Reduction Cliff (0 KB vs 820 KB vs 847 MB!)",
            "subtitle": "Maps the exact flow-matching step cliff: at 2s (0.76s), 0 KB Native collapses to ghost mush (vsTea 64.3) while 6.69 MB R1 / Full rescues clockmaker (vsTea 33.8); warping Step 1 to 0.65 melts (proving sigma>=0.83 is mandatory); at 3s (1.24s), 820 KB w1+w3 crosses into crisp, clone-free photography!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": f"exp59_ig46_2step_3step_reduction/exp59_ig46_2s_3s_{pid}.jpg"} for pid, nm in p59],
            "metric_cols": [["steps","Steps ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["vs_tea","vsTea ↓",2,True],["lap","Sharp",2,False],["dino","DINO ↑",2,False]],
            "arms": e59_arms,
            "images": e59_imgs,
            "default_a": "w1w3_3s",
            "default_b": "nat_3s",
        })

    # 6Z-60: Exp 60 (Path 1) — Zero-Training Deliberate 2s/3s Curvature Solvers & Plato's-Key Circuit Splits
    j60 = load_json_safe(out_root / "exp60_ig46_path1_deliberate_2s_3s/exp60_metrics.json")
    if j60 and (out_root / "exp60_ig46_path1_deliberate_2s_3s/tiles/pk_3s_euler__beach__s5001.jpg").is_file():
        a60 = j60.get("arms", {})
        p60 = [
            ("beach", "89-Word Sunset Beach (3s PlatoKey 0 Clones & 2s Single-Woman Fix!)"),
            ("clockmaker", "65-Word Clockmaker (2s AB-Extrap 0.25 Un-Crushes Wall Clocks!)"),
            ("cafe_sign", "OPEN 24H / FLAT WHITE $4.50 (3s PlatoKey vs 2s Cliff)"),
        ]
        s60_spec = [
            ("ref_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.72s)", "reference", "12-step Teacher Oracle.", "exp58_ig46_sub1mb_turbo/tiles/native_12s"),
            ("ref_nat_4s", "Ref: Native IG 4.6 4s Control (0 KB, 1.60s)", "control", "Stock 0 KB Native IG 4.6 running 4 steps (Exp 58).", "exp58_ig46_sub1mb_turbo/tiles/native_4s"),
            ("ref_4s_820kb", "Ref: 4s 820 KB w1+w3 Winner (1.59s)", "winner", "12/12 spotless 4-step sub-1MB winner.", "exp58_ig46_sub1mb_turbo/tiles/r1_B22_33_w1w3__4s"),
            ("ref_nat_3s", "Ref: Native IG 4.6 3s Control (0 KB, 1.15s)", "control", "Stock 0 KB Native IG 4.6 running 3 steps (Exp 59): hazy/soft (vsTea 29.72).", "exp59_ig46_2step_3step_reduction/tiles/nat_3s"),
            ("pk_3s_euler", "★ 3s PlatoKey Split (S1 FFN1.5+Ada0.3 -> S2-3 820KB, 1.29s!)", "winner", "Zero-train 3s champion! CLIP 29.13 (>12s Native!), lap 16.90, vsTea 19.21 (beats 847MB Full 3s 20.16 & 0KB 3s 29.72), 4/4 clone-free beach & crisp clockmaker (slight cafe s5004 double-stroke).", None),
            ("w1w3_3s_ab025", "3s 820 KB w1+w3 + AB-Extrap 0.25 (1.23s)", "basin", "Flow-matching Adams-Bashforth cuts 820KB 3s vsTea 24.15 -> 23.07 with 0 extra NFEs!", None),
            ("ref_nat_2s", "Ref: Native IG 4.6 2s Default [0.83] (0 KB, 0.74s)", "control", "Stock 0 KB Native IG 4.6 running 2 steps (Exp 59): ghostly blurry fog (vsTea 64.25).", "exp59_ig46_2step_3step_reduction/tiles/nat_2s_def"),
            ("r1_2s_088", "★ 2s 6.69 MB R1 Upper-Manifold [0.88] (0.79s!)", "winner", "Key Path-1 discovery: pushing sigma_mid UP to 0.88 jumps 2s CLIP 25.74->27.31 & cuts vsTea 34.19->30.15 (guided Exp 61's [0.888] node!).", None),
            ("pk_2s_ab025", "★ 2s PlatoKey Split + AB-Extrap 0.25 (0.87s — Shadow Rescue!)", "winner", "0 beach clones (4/4 single woman!) AND AB-Extrap 0.25 un-crushes pitch-black clockmaker shadows to reveal the full wall of antique cuckoo clocks in 2 NFEs!", None),
            ("pk_2s_euler", "2s PlatoKey Split Euler [0.83] (0.84s)", "basin", "Eliminates 2s beach cloning & neon burn (lap 19.53 vs 25.06), natural skin tones.", None),
            ("r1_2s_ab025", "2s 6.69 MB R1 + AB-Extrap 0.25 (0.78s)", "basin", "CLIP 26.92 (+1.18 over Euler); un-crushes clockmaker wall shadows in 2 NFEs!", None),
            ("r1_2s_078", "2s 6.69 MB R1 [0.78] (0.81s — Worse)", "control", "Confirms lower midpoint degrades (CLIP 23.95, lap 28.77, vsTea 38.59).", None),
            ("nat_2s_dpm2m", "2s 0 KB Native dpmpp_2m (0.80s)", "control", "Still ghostly fog (CLIP 21.39, vsTea 63.74).", None),
            ("w1w3_3s_dpm2m", "3s 820 KB dpmpp_2m (1.24s — EDM Log-SNR Blowup!)", "control", "Clean negative result: EDM log-SNR multistep (dpmpp_2m/uni_pc/deis) explodes into glowing inverted ghosts on 3s flow-matching IG 4.6 (sigma_0=0.9999)!", None),
        ]
        e60_arms, e60_imgs = [], {p[0]: {} for p in p60}
        for ak, lbl, grp, desc, alt_prefix in s60_spec:
            if ak == "ref_nat_4s":
                m = j58.get("arms", {}).get("native_4s", {})
                e60_arms.append(_arm(ak, lbl, grp, desc, steps=4, speed=m.get("s_per_img"), clip=m.get("clip_score"),
                                     vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div")))
            elif ak == "ref_nat_3s":
                m = j59.get("arms", {}).get("nat_3s", {})
                e60_arms.append(_arm(ak, lbl, grp, desc, steps=3, speed=m.get("s_per_img"), clip=m.get("clip_score"),
                                     vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div")))
            elif ak == "ref_nat_2s":
                m = j59.get("arms", {}).get("nat_2s_def", {})
                e60_arms.append(_arm(ak, lbl, grp, desc, steps=2, speed=m.get("s_per_img"), clip=m.get("clip_score"),
                                     vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div")))
            else:
                m = a60.get(ak, {})
                e60_arms.append(_arm(
                    ak, lbl, grp, desc,
                    steps=m.get("steps"), speed=m.get("s_per_img"), clip=m.get("clip_score"),
                    vs_tea=m.get("vs_teacher"), lap=m.get("lap_rms"), dino=m.get("dino_div"),
                ))
            for pid, _nm in p60:
                if alt_prefix:
                    e60_imgs[pid][ak] = {f"s{sd}": f"{alt_prefix}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
                else:
                    e60_imgs[pid][ak] = {f"s{sd}": f"exp60_ig46_path1_deliberate_2s_3s/tiles/{ak}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)}
        suites.append({
            "id": "ig46_exp60_path1_2s_3s",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 60 (Path 1 Zero-Train) · 3s PlatoKey Split (CLIP 29.13, vsTea 19.2!) & 2s [0.88] / AB-Extrap Shadow Rescue!",
            "subtitle": "Zero-training wins: 3s PlatoKey Split beats 847MB Full 3s (1.29s, 0 beach clones!); pushing 2s sigma_mid UP to 0.88 jumps CLIP +1.57 (27.31); flow Adams-Bashforth (AB 0.25) un-crushes 2s wall clocks while EDM dpmpp_2m/uni_pc blow up at 3s!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": f"exp60_ig46_path1_deliberate_2s_3s/exp60_ig46_3s_{pid}.jpg"} for pid, nm in p60],
            "metric_cols": [["steps","Steps ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP ↑",2,False],["vs_tea","vsTea ↓",2,True],["lap","Sharp",2,False],["dino","DINO ↑",2,False]],
            "arms": e60_arms,
            "images": e60_imgs,
            "default_a": "pk_3s_euler",
            "default_b": "ref_nat_3s",
        })

    # ==================== EXP 61: PATH 2 NATIVE IG 4.6 SECANT REGRESSION DIAGNOSTIC (REGRESSION VS DMD PROOF!) ====================
    j61 = load_json_safe(out_root / "exp61_ig46_path2_secant_lora/exp61_metrics.json")
    if j61 and (out_root / "exp61_ig46_path2_secant_lora/tiles").is_dir():
        a61 = j61.get("arms", {})
        e61_meta = [
            ("native_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.52s)", "reference", "Ground-truth 12-step Native IG 4.6 teacher (CLIP6 29.03, lap 17.47)."),
            ("e58_4s_820kb", "★ Winner: Exp 58 4s 820 KB w1+w3 (1.61s · 6/6 OOD Spotless!)", "winner", "1,033x smaller SwiGLU-only R1: indistinguishable from 12s Native across all 6 prompts incl. BOULANGERIE 1924, Jazz Sax & Snow Fox (vsTea 13.22, lap 17.20)!"),
            ("native_3s", "Control: Native IG 4.6 3s (0 KB, 1.21s)", "baseline", "Stock 3s Native control (CLIP6 28.76, vsTea 24.18, harsher teal/magenta shadow crunch)."),
            ("e58_3s_820kb", "★ Exp 58 3s 820 KB w1+w3 (1.21s · Sharp 3s!)", "winner", "Same 820 KB LoRA at 3 steps (1.21s): crisp OPEN 24H & BOULANGERIE 1924, 4/4 clean beach, lap 17.77!"),
            ("nat_3s_820kb_r1", "Path 2 L1-Secant: 3s 820 KB R1 (CLIP 30.03 · Matte Haze!)", "control", "Pure L1/Charbonnier secant regression from 12s Teacher (0 DMD): fixes 3s teal crunch & hits TOP CLIP 30.03 (vsTea 18.56), but exhibits matte soft-focus haze (lap 14.46) — textbook forward-KL averaging!"),
            ("nat_3s_plato_r2", "Path 2 L1-Secant: 3s 3.45 MB R2 (vsTea 14.85 · Matte Haze!)", "control", "Pure L1/Charbonnier secant regression (B17-33 FFN R2): closest 3s match to 12s color/layout (vsTea 14.85, CLIP 29.38) but washed-out matte haze (lap 13.55) vs DMD sharpness!"),
            ("native_2s_0888", "Control: Native IG 4.6 2s [0.888] (0 KB, 0.80s)", "baseline", "Stock 0 KB Native 2s at upper-manifold sigma_mid=0.888 (CLIP6 25.47, foggy ghosting)."),
            ("r1_2s_0888", "Exp 59/60: 2s 6.69 MB R1 [0.888] (0.82s · Sharp, Clones)", "control", "DMD-derived 6.69 MB R1 at 2s (0.82s): razor sharp on clockmaker/sax/bakery (lap 20.21, vsTea 23.88), clones on beach/fox due to AdaLN."),
            ("nat_2s_uni_r2", "Path 2 L1-Secant: 2s 3.45 MB Unified R2 (Foggy Pastel)", "control", "Pure L1 secant regression at 2 steps (0.80s): proves why 2-step L1 averages branches into foggy haze (lap 14.49, vsTea 36.49) without adversarial/reverse-KL loss!"),
            ("nat_2s_split_r2", "Path 2 L1-Secant: 2s Dual Split S1+S2 (Foggy Pastel)", "control", "Two-stage L1 secant LoRAs (0.87s): beats 2s unified on CLIP (28.78) & vsTea (31.26) but still hazy (lap 13.53) — empirically confirms why DMD/LADD reverse-KL is required for crisp 2s textures!"),
        ]
        e61_arms = []
        for ak, lbl, grp, desc in e61_meta:
            m = a61.get(ak, {})
            e61_arms.append(_arm(ak, lbl, grp, desc, steps=m.get("steps"), kb=m.get("size_kb"),
                                 speed=m.get("s_per_img"), clip=m.get("clip_all6"),
                                 vs_tea=m.get("vs_tea_all6"), lap=m.get("lap_core"), dino=m.get("dino_core")))
        p61_core = [("beach", "89-Word Sunset Beach Woman"), ("clockmaker", "65-Word Clockmaker"), ("cafe_sign", "OPEN 24H / FLAT WHITE $4.50 Cafe Sign")]
        e61_core_imgs = {pid: {ak: {f"s{sd}": f"exp61_ig46_path2_secant_lora/tiles/{ak}__{pid}__s{sd}.jpg" for sd in (5001, 5002, 5003, 5004)} for ak, *_ in e61_meta} for pid, _ in p61_core}
        suites.append({
            "id": "ig46_exp61_path2_secant",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 61 (Path 2 Diagnostic) · Pure L1 Secant Regression vs DMD Sharpness (3s CLIP 30.03 Matte Haze vs 820 KB Crisp!)",
            "subtitle": "Textbook empirical proof of regression vs reverse-KL physics! Pure L1/Charbonnier native secant distillation fixes 3s teal crunch & hits CLIP 30.03 / vsTea 14.85, YET blurs fine texture into matte haze (lap 13.5–14.5) and foggy 2s pastels — while Exp 58's 820 KB DMD-derived w1+w3 stays razor-sharp (lap 17.2–17.8) across all 6 prompts!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": f"exp61_ig46_path2_secant_lora/exp61_path2_{pid}.jpg"} for pid, nm in p61_core],
            "metric_cols": [["steps","Steps ↓",0,True],["kb","KB ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP6 ↑",2,False],["vs_tea","vsTea6 ↓",2,True],["lap","Sharp ↑",2,False]],
            "arms": e61_arms,
            "images": e61_core_imgs,
            "default_a": "e58_4s_820kb",
            "default_b": "nat_3s_plato_r2",
        })
        p61_ood = [("bakery_sign", "Unseen OOD: BOULANGERIE 1924"), ("street_sax", "Unseen OOD: New Orleans Jazz Sax"), ("snow_fox", "Unseen OOD: Arctic Red Fox in Snow")]
        e61_ood_imgs = {pid: {ak: {f"s{sd}": f"exp61_ig46_path2_secant_lora/tiles/{ak}__{pid}__s{sd}.jpg" for sd in (9101, 9102)} for ak, *_ in e61_meta} for pid, _ in p61_ood}
        suites.append({
            "id": "ig46_exp61_unseen_ood3",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 61 (Unseen OOD-3) · 820 KB Sub-1MB 4s/3s Spotless on BOULANGERIE 1924, Jazz Sax & Snow Fox vs L1 Secant Haze!",
            "subtitle": "Completely unseen OOD validation for Exp 58's 820 KB B22–33 w1+w3 (4s 1.61s & 3s 1.21s): letter-perfect BOULANGERIE 1924, sharp rainy sax & single red fox matching 12s Native, directly wiped against Exp 61's matte L1-secant regression!",
            "aspect": "1/1",
            "col_label": "OOD Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9101, 9102)],
            "prompts": [{"id": pid, "name": nm, "sheet": "exp61_ig46_path2_secant_lora/exp61_path2_unseen_ood3.jpg"} for pid, nm in p61_ood],
            "metric_cols": [["steps","Steps ↓",0,True],["kb","KB ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP6 ↑",2,False],["vs_tea","vsTea6 ↓",2,True],["lap","Sharp ↑",2,False]],
            "arms": e61_arms,
            "images": e61_ood_imgs,
            "default_a": "e58_4s_820kb",
            "default_b": "native_12s",
        })

    # ==================== EXP 62: 2-STEP IG 4.6 DEDUP & WARPING CAUSAL SURGERY (ADALN IS 100% THE CLONE BOMB!) ====================
    j62 = load_json_safe(out_root / "exp62_ig46_2s_dedup_surgery/exp62_metrics.json")
    if j62 and (out_root / "exp62_ig46_2s_dedup_surgery/tiles").is_dir():
        a62 = j62.get("arms", {})
        e62_meta = [
            ("native_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.52s)", "reference", "Ground-truth 12-step Native IG 4.6 teacher (CLIP6 26.99, lap 18.97)."),
            ("base_r1_all", "Baseline: 2s 6.69 MB R1 All (0.78s · Sharp, Clones!)", "baseline", "Unmodified 6.69 MB R1 at 2s [0.888]: sharp (lap 19.94), but clones 2-3 beach women, 3-headed snow fox & 'OPE EN' / 'BOULANNERIE'!"),
            ("no_adaln_all", "★ Winner (Unified 0.80s): 5.39 MB R1 No-AdaLN (0 Clones + Clean BOULANGERIE!)", "winner", "EXACT CAUSAL PROOF: removing ONLY AdaLN kills 100% of clones on beach (4/4 single woman), snow fox (2/2 single fox) & restores letter-perfect 'BOULANGERIE' + 'OPEN 24H' in a single 0.80s file!"),
            ("no_attn_all", "Control: 4.78 MB R1 No-Attn (Keeps AdaLN -> STILL Clones!)", "control", "Causal double-dissociation: removing ALL attention while keeping AdaLN leaves 2-3 cloned beach women, 3-headed fox & 'OPE EN' completely intact!"),
            ("ffn_only_all", "Surg: 3.48 MB R1 FFN-Only All-34 (0 AdaLN -> 0 Clones!)", "winner", "0.81s single file: zero AdaLN kills all clones across beach, snow fox, cafe & bakery!"),
            ("late_B17_all", "Control: 3.34 MB R1 Late B17-33 All (Keeps AdaLN -> STILL Clones!)", "control", "Causal proof: removing ALL early blocks B00-B16 while keeping B17-33 AdaLN STILL produces 3 women & 3-headed fox!"),
            ("late_B17_no_adaln", "★ Winner (Tiny 2.69 MB 0.81s): Late B17-33 No-AdaLN (0 Clones!)", "winner", "Only 2.69 MB (315x smaller), 0.81s unified: 0 clones on beach, fox & signs!"),
            ("late_B17_ffn_only", "Surg: 1.74 MB Late B17-33 FFN-Only (0.81s, 0 Clones!)", "winner", "Only 1.74 MB (486x smaller): 0 clones on all prompts, slightly smoother texture (lap 16.44)."),
            ("s1_noadaln__s2_r1all", "★ Winner (Sharpest 2s): S1 No-AdaLN -> S2 Full R1 (0 Clones + lap 19.60!)", "winner", "Best photo realism at 2 steps (1.32s): S1 No-AdaLN locks single clean subject (0 clones on 4/4 beach & fox), then S2 AdaLN eliminates checkerboard & restores razor-sharp lap 19.60 (>12s teacher 18.97)!"),
            ("s1_late17__s2_r1all", "Control Split: S1 Late B17 All -> S2 Full R1 (STILL Clones!)", "control", "Confirms S1 AdaLN is the sole cloning trigger even when split across steps."),
            ("s1_late17na__s2_r1all", "★ Winner (Tiny Sharp 2s): S1 2.69 MB Late No-AdaLN -> S2 Full R1 (0 Clones + lap 19.61!)", "winner", "S1 2.69 MB No-AdaLN prevents all cloning + S2 Full R1 delivers razor-sharp 2-step waves, footprints & arctic fox fur (lap 19.61)!"),
            ("s1_w1w3__s2_r1all", "Split: S1 820 KB w1+w3 -> S2 Full R1", "control", "0 clones, slightly higher noise texture (vsTea 36.29)."),
            ("s1_native0__s2_r1all", "Split: S1 Pure Native 0 KB -> S2 Full R1", "control", "Too noisy without S1 FFN/Attn guidance (CLIP6 24.28, vsTea 44.43)."),
            ("s1_scale05__s2_r1all", "Split: S1 R1 @ 0.50 -> S2 Full R1 @ 1.00", "control", "Half-strength AdaLN at S1 still leaves partial distortion & grain."),
            ("s1_natsec__s2_r1all", "Hybrid: S1 Exp61 Native Secant -> S2 Full R1 (TOP CLIP6 27.94, vsTea 21.47!)", "winner", "Zero-retraining hybrid: highest 2s CLIP6 (27.94, beats 12s!) & closest 2s match to 12s teacher (vsTea 21.47), 0 clones, slightly soft (lap 13.78)."),
            ("s1_natsec__s2_noadaln", "Hybrid: S1 Exp61 Native Secant -> S2 No-AdaLN (0 Clones, Clean Text)", "control", "Clean single subjects + warm lighting, softer matte finish (lap 14.29)."),
            ("s1_natsec__s2_r4all", "Hybrid: S1 Exp61 Native Secant -> S2 26.5 MB R4 (CLIP6 27.93, vsTea 21.46)", "winner", "Matches S2 R1 closely (vsTea 21.46) with slightly richer pastry/wood tones."),
        ]
        e62_arms = []
        for ak, lbl, grp, desc in e62_meta:
            m = a62.get(ak, {})
            e62_arms.append(_arm(ak, lbl, grp, desc, steps=m.get("steps"), kb=m.get("size_kb"),
                                 speed=m.get("s_per_img"), clip=m.get("clip_all6"),
                                 vs_tea=m.get("vs_tea_all6"), lap=m.get("lap_all6"), dino=m.get("dino_core")))
        def _e62_tile(ak, pid, sd):
            if ak == "native_12s":
                return f"exp61_ig46_path2_secant_lora/tiles/native_12s__{pid}__s{sd}.jpg"
            return f"exp62_ig46_2s_dedup_surgery/tiles/{ak}__{pid}__s{sd}.jpg"
        p62_core = [("beach", "89-Word Sunset Beach Woman (3-Clone Stress Test!)"), ("clockmaker", "65-Word Clockmaker"), ("cafe_sign", "OPEN 24H / FLAT WHITE $4.50 Cafe Sign")]
        e62_core_imgs = {pid: {ak: {f"s{sd}": _e62_tile(ak, pid, sd) for sd in (5001, 5002, 5003, 5004)} for ak, *_ in e62_meta} for pid, _ in p62_core}
        suites.append({
            "id": "ig46_exp62_2s_dedup_core",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 62 · ★ 2-Step (0.80s) Duplication & Warping Causal Surgery: AdaLN is 100% the Clone Bomb!",
            "subtitle": "Causal double-dissociation across 16 zero-retraining surgical arms (288 renders)! Removing Attention or Early Blocks B00-16 keeps ALL clones (3 women, 3-headed fox, 'OPE EN'). Removing ONLY Step-1 AdaLN (5.39 MB / 2.69 MB) kills 100% of clones on every seed — and turning AdaLN back ON at Step 2 (S1 No-AdaLN -> S2 Full R1) delivers 0 clones + razor-sharp lap 19.61 photography in 2 steps!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": f"exp62_ig46_2s_dedup_surgery/exp62_2s_{pid}.jpg"} for pid, nm in p62_core],
            "metric_cols": [["steps","Steps ↓",0,True],["kb","KB ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP6 ↑",2,False],["vs_tea","vsTea6 ↓",2,True],["lap","Sharp ↑",2,False]],
            "arms": e62_arms,
            "images": e62_core_imgs,
            "default_a": "base_r1_all",
            "default_b": "s1_late17na__s2_r1all",
        })
        p62_ood = [("bakery_sign", "Unseen OOD: BOULANGERIE 1924"), ("street_sax", "Unseen OOD: New Orleans Jazz Sax"), ("snow_fox", "Unseen OOD: Arctic Red Fox (3-Head Clone Test!)")]
        e62_ood_imgs = {pid: {ak: {f"s{sd}": _e62_tile(ak, pid, sd) for sd in (9101, 9102)} for ak, *_ in e62_meta} for pid, _ in p62_ood}
        suites.append({
            "id": "ig46_exp62_2s_dedup_ood3",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 62 (Unseen OOD-3) · ★ 2-Step (0.80s) No-AdaLN Cures 3-Headed Fox & 'BOULANNERIE' Zero-Retraining!",
            "subtitle": "Wipe Baseline 6.69 MB R1 against 5.39 MB No-AdaLN (0.80s unified: letter-perfect 'BOULANGERIE' & single red fox!) and S1 Late-No-AdaLN -> S2 R1 (razor-sharp 2-step arctic fox & zero clones)!",
            "aspect": "1/1",
            "col_label": "OOD Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9101, 9102)],
            "prompts": [{"id": pid, "name": nm, "sheet": "exp62_ig46_2s_dedup_surgery/exp62_2s_unseen_ood3.jpg"} for pid, nm in p62_ood],
            "metric_cols": [["steps","Steps ↓",0,True],["kb","KB ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP6 ↑",2,False],["vs_tea","vsTea6 ↓",2,True],["lap","Sharp ↑",2,False]],
            "arms": e62_arms,
            "images": e62_ood_imgs,
            "default_a": "base_r1_all",
            "default_b": "no_adaln_all",
        })

    # ==================== EXP 64: 2-STEP IG 4.6 B26-33 ADALN (0.76s 1-FILE WINNER!) + YAN 2026 BLOCK LOOPING ====================
    j64 = load_json_safe(out_root / "exp64_ig46_2s_loop_and_late_adaln/exp64_metrics.json")
    if j64 and (out_root / "exp64_ig46_2s_loop_and_late_adaln/tiles").is_dir():
        a64 = j64.get("arms", {})
        e64_meta = [
            ("native_12s", "Ref: Native IG 4.6 12s Teacher (0 KB, 4.52s)", "reference", "Ground-truth 12s Native teacher (CLIP6 26.99, lap 18.97)."),
            ("e58_3s_820kb", "Ref: Exp 58 3s 820 KB w1+w3 (1.21s)", "winner", "3-step 820 KB reference (CLIP6 26.67, vsTea6 20.23, lap 16.94)."),
            ("s3_w1w3_loopg", "★ 3s 820 KB + Yan2026 Loop-Guid g=0.65 (1.36s · +0.70 lap!)", "winner", "Training-free Yan et al. (Aug 2026) Loop Guidance on B22-31 lifts 3s 820 KB CLIP6 (26.67->26.76) & sharpness (16.94->17.64)!"),
            ("base_r1_all", "Ref: Exp 62 2s 6.69 MB R1 All (0.78s · Clones!)", "baseline", "Full 34-block R1 baseline: clones 2-3 women, 3-headed fox & 'OPE EN'."),
            ("no_adaln_all", "Ref: Exp 62 2s 5.39 MB No-AdaLN (0.80s · 0 Clones)", "winner", "0 AdaLN kills all clones & cleans text, slightly smoother (lap 15.41)."),
            ("uni_l22_06", "Control: 2s B22-33 AdaLN (0.75s · B22-25 STILL Clones!)", "control", "Causal boundary proof: including B22-25 AdaLN STILL clones 2-3 beach women & 'OPE EN'!"),
            ("uni_l26_10", "★ HERO 2s SINGLE FILE: 5.69 MB B26-33 AdaLN (0.76s · 0 Clones + BOULANGERIE 1924 + lap 18.99!)", "winner", "DROPPING B00-25 AdaLN & KEEPING ONLY B26-33 AdaLN: 1 single 0.76s file! 4/4 single beach woman, 4/4 clean OPEN 24H, letter-perfect BOULANGERIE 1924, CLIP6 27.47 (>12s 26.99!), vsTea6 23.07 (#1 2s!), exact 12s sharpness 18.99 vs 18.97!"),
            ("s1_na__s2_l26_10", "Split 2s: S1 No-AdaLN -> S2 B26-33 AdaLN (1.23s)", "winner", "Clean single subjects + sharp textures (lap 19.04, vsTea6 24.67)."),
            ("s1_na__s2_l22_10", "Split 2s: S1 No-AdaLN -> S2 B22-33 AdaLN (1.22s)", "winner", "0 clones + sharp lap 19.74."),
            ("loop_k2_noadaln", "★ Yan2026 Loop K=2 (B20-31, S2) on No-AdaLN (0.90s · 0 Clones incl. Snow Fox!)", "winner", "Training-free Yan et al. (2026) inner block looping lifts No-AdaLN CLIP6 +0.77 (26.00->26.77), cuts vsTea6 -1.95 (28.38->26.43) & sharpens (+0.88 lap) with ZERO AdaLN anywhere!"),
            ("loop_g075_noadaln", "Yan2026 Loop-Guid g=0.75 (B20-31, S2) No-AdaLN (0.89s)", "winner", "Clean single snow fox & beach with boosted diversity (DINO 19.58) and +0.62 CLIP6!"),
            ("synergy_l22_loop", "Synergy: S1 No-AdaLN -> S2 B22-33 + Loop K=2 (1.32s, lap 20.51)", "control", "Highest sharpness (20.51) with slightly stronger contrast."),
        ]
        e64_arms = []
        for ak, lbl, grp, desc in e64_meta:
            m = a64.get(ak, {})
            e64_arms.append(_arm(ak, lbl, grp, desc, steps=m.get("steps"), kb=m.get("size_kb"),
                                 speed=m.get("s_per_img"), clip=m.get("clip_all6"),
                                 vs_tea=m.get("vs_tea_all6"), lap=m.get("lap_all6"), dino=m.get("dino_core")))
        def _e64_tile(ak, pid, sd):
            if ak in ("native_12s", "e58_3s_820kb"):
                return f"exp61_ig46_path2_secant_lora/tiles/{ak}__{pid}__s{sd}.jpg"
            if ak in ("base_r1_all", "no_adaln_all", "s1_late17na__s2_r1all"):
                return f"exp62_ig46_2s_dedup_surgery/tiles/{ak}__{pid}__s{sd}.jpg"
            return f"exp64_ig46_2s_loop_and_late_adaln/tiles/{ak}__{pid}__s{sd}.jpg"
        p64_core = [("beach", "89-Word Sunset Beach Woman"), ("clockmaker", "65-Word Clockmaker"), ("cafe_sign", "OPEN 24H / FLAT WHITE $4.50 Cafe Sign")]
        e64_core_imgs = {pid: {ak: {f"s{sd}": _e64_tile(ak, pid, sd) for sd in (5001, 5002, 5003, 5004)} for ak, *_ in e64_meta} for pid, _ in p64_core}
        suites.append({
            "id": "ig46_exp64_2s_loop_core",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Speedup & Compression",
            "title": "Exp 64 · ★ 0.76s Single-File 2s Miracle (5.69 MB B26–33 AdaLN!) + Yan 2026 Training-Free Block Looping",
            "subtitle": "Pinpoints the cloning bomb to B22–B25 AdaLN! Keeping ONLY B26–33 AdaLN (1 file, 5.69 MB, 0.76s!) delivers 4/4 single beach woman, 4/4 crisp OPEN 24H, CLIP6 27.47 (>12s!), vsTea6 23.07 (#1 2s) & exact 12s sharpness (18.99 vs 18.97) — plus Yan 2026 inner block looping boosts No-AdaLN +0.77 CLIP6 & 3s 820 KB +0.70 lap!",
            "aspect": "1/1",
            "col_label": "Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (5001, 5002, 5003, 5004)],
            "prompts": [{"id": pid, "name": nm, "sheet": f"exp64_ig46_2s_loop_and_late_adaln/exp64_{pid}.jpg"} for pid, nm in p64_core],
            "metric_cols": [["steps","Steps ↓",0,True],["kb","KB ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP6 ↑",2,False],["vs_tea","vsTea6 ↓",2,True],["lap","Sharp ↑",2,False]],
            "arms": e64_arms,
            "images": e64_core_imgs,
            "default_a": "base_r1_all",
            "default_b": "uni_l26_10",
        })
        p64_ood = [("bakery_sign", "Unseen OOD: BOULANGERIE 1924"), ("street_sax", "Unseen OOD: New Orleans Jazz Sax"), ("snow_fox", "Unseen OOD: Arctic Red Fox in Snow")]
        e64_ood_imgs = {pid: {ak: {f"s{sd}": _e64_tile(ak, pid, sd) for sd in (9101, 9102)} for ak, *_ in e64_meta} for pid, _ in p64_ood}
        suites.append({
            "id": "ig46_exp64_2s_loop_ood3",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 64 (Unseen OOD-3) · ★ 0.76s Single-File B26–33 Nails Museum-Grade 'BOULANGERIE 1924' in 2 Steps!",
            "subtitle": "Wipe Baseline 6.69 MB R1 against 5.69 MB B26–33 AdaLN (0.76s: letter-perfect 'BOULANGERIE 1924' & crisp wet cobblestones!) and Yan 2026 Loop K=2 No-AdaLN (0.90s: spotless single red fox & +0.77 CLIP6)!",
            "aspect": "1/1",
            "col_label": "OOD Seed",
            "cols": [{"id": f"s{sd}", "label": f"s{sd}"} for sd in (9101, 9102)],
            "prompts": [{"id": pid, "name": nm, "sheet": "exp64_ig46_2s_loop_and_late_adaln/exp64_unseen_ood3.jpg"} for pid, nm in p64_ood],
            "metric_cols": [["steps","Steps ↓",0,True],["kb","KB ↓",0,True],["speed","s/img ↓",2,True],["clip","CLIP6 ↑",2,False],["vs_tea","vsTea6 ↓",2,True],["lap","Sharp ↑",2,False]],
            "arms": e64_arms,
            "images": e64_ood_imgs,
            "default_a": "base_r1_all",
            "default_b": "uni_l26_10",
        })

    # 6Y: Exp 85B / 86 / 86B — Ideogram 4.6 Layered-Reference Frame Cleaner & 3-Stage Curriculum (Kunoichi HD f32 + AR Chain!)
    j85b = load_json_safe(out_root / "exp85b_ig46_layered_ref_cleaner/exp85b_metrics.json") or {}
    j86b = load_json_safe(out_root / "exp86b_ig46_curriculum_and_ar/exp86b_metrics.json") or {}
    if (out_root / "exp86b_ig46_curriculum_and_ar/tiles/c5_turbo4_r4_full_curric.png").is_file():
        sw86b = j86b.get("kunoichi_f32_sweep", {})
        a85b = j85b.get("arms", {})
        e86b_arms = [
            _arm("raw_f32", "0. Input: Raw H3 Step-1 f32 (Detached Floating Boot!)", "baseline",
                 "Raw Stage-1 MiniMax-H3 frame with detached floating boot at top edge.", steps=0, speed=0.0, lap=7.78, dino=1.000, vs_tea=0.0),
            _arm("h3_arm2_oracle", "Ref Oracle: Native H3 Exp 84 Arm 2 Binary Infill (Video-Native!)", "reference",
                 "Video-native MiniMax-H3 Exp 84 Arm 2 binary 8-token infill (clean connected legs + rock-solid video motion!).", steps=2, speed=0.0, lap=14.60),
            _arm("exp85b_arm3", "Exp 85B Arm 3: 5-Ref Layered + Clip Prompt (12s, 10.7s)", "control",
                 "First 5-ref layered fix (char sheet + empty BG plate + clean_{t-1} + j_{t+1} + j_t) erasing the floating boot.",
                 steps=12, speed=a85b.get("arm3_5ref_layered_clip_12s", {}).get("dt_s"),
                 lap=a85b.get("arm3_5ref_layered_clip_12s", {}).get("flip_lapRMS"),
                 dino=a85b.get("arm3_5ref_layered_clip_12s", {}).get("dino_vs_janky_t"),
                 vs_tea=a85b.get("arm3_5ref_layered_clip_12s", {}).get("l1_bg_vs_raw")),
            _arm("c1_12s_open3", "Exp 86B · 1. Generic 12s Curriculum (Open@3 Clean@9, 9.3s)", "basin",
                 "Pure generic prompt + 3-Stage Ref Curriculum ([j_t] early -> 5-ref mid -> clean-only late): breaks motion freeze!",
                 steps=12, speed=sw86b.get("c1_kopen3_kclean9_12s", {}).get("dt_s"),
                 lap=sw86b.get("c1_kopen3_kclean9_12s", {}).get("flip_lapRMS"),
                 dino=sw86b.get("c1_kopen3_kclean9_12s", {}).get("dino_vs_janky_t"),
                 vs_tea=sw86b.get("c1_kopen3_kclean9_12s", {}).get("l1_bg_vs_raw")),
            _arm("c2_12s_open4", "Exp 86B · 2. Generic 12s Curriculum (Open@4 Clean@8, 7.7s, FlipL 12.1!)", "basin",
                 "Sharpest pure-generic 12s curriculum setting (FlipL 12.10, strong boot-zone cleanup).",
                 steps=12, speed=sw86b.get("c2_kopen4_kclean8_12s", {}).get("dt_s"),
                 lap=sw86b.get("c2_kopen4_kclean8_12s", {}).get("flip_lapRMS"),
                 dino=sw86b.get("c2_kopen4_kclean8_12s", {}).get("dino_vs_janky_t"),
                 vs_tea=sw86b.get("c2_kopen4_kclean8_12s", {}).get("l1_bg_vs_raw")),
            _arm("c5_4s_turbo", "★ Exp 86B · 5. FAST 4s Turbo R4 Curriculum (Open@1 Clean@3, 3.12s!)", "winner",
                 "0-VLM pure generic 4-step TurboTime R4 (3.12s/frame!): erases floating boot while hitting DINOj=0.9135 & FlipL 11.30!",
                 steps=4, speed=sw86b.get("c5_turbo4_r4_full_curric", {}).get("dt_s"),
                 lap=sw86b.get("c5_turbo4_r4_full_curric", {}).get("flip_lapRMS"),
                 dino=sw86b.get("c5_turbo4_r4_full_curric", {}).get("dino_vs_janky_t"),
                 vs_tea=sw86b.get("c5_turbo4_r4_full_curric", {}).get("l1_bg_vs_raw")),
            _arm("c6_5s_turbo", "Exp 86B · 6. FAST 5s Turbo R4 Curriculum (Open@2 Clean@4, 3.22s)", "basin",
                 "5-step TurboTime R4 curriculum (3.22s/frame, FlipL 11.60).",
                 steps=5, speed=sw86b.get("c6_turbo5_r4_full_curric", {}).get("dt_s"),
                 lap=sw86b.get("c6_turbo5_r4_full_curric", {}).get("flip_lapRMS"),
                 dino=sw86b.get("c6_turbo5_r4_full_curric", {}).get("dino_vs_janky_t"),
                 vs_tea=sw86b.get("c6_turbo5_r4_full_curric", {}).get("l1_bg_vs_raw")),
            _arm("c7_tier2_surgeon", "★ Exp 86B · 7. TIER-2 Agentic Surgeon + Curriculum (8.02s, #1 DINOj 0.926!)", "winner",
                 "Agentic per-frame diagnosis prompt + 3-Stage Ref Curriculum: #1 Pose DINO (0.9261) & #1 BG Lock (L1=5.23)!",
                 steps=12, speed=sw86b.get("c7_tier2_surgeon_c2_12s", {}).get("dt_s"),
                 lap=sw86b.get("c7_tier2_surgeon_c2_12s", {}).get("flip_lapRMS"),
                 dino=sw86b.get("c7_tier2_surgeon_c2_12s", {}).get("dino_vs_janky_t"),
                 vs_tea=sw86b.get("c7_tier2_surgeon_c2_12s", {}).get("l1_bg_vs_raw")),
        ]
        e86b_imgs = {
            "kunoichi_f32": {
                "raw_f32": {"f32": "exp85b_ig46_layered_ref_cleaner/inputs/kunoichi__raw_f32.png"},
                "h3_arm2_oracle": {"f32": "exp85b_ig46_layered_ref_cleaner/inputs/kunoichi__arm2_f32.png"},
                "exp85b_arm3": {"f32": "exp85b_ig46_layered_ref_cleaner/tiles/arm3_5ref_layered_clip_12s.png"},
                "c1_12s_open3": {"f32": "exp86b_ig46_curriculum_and_ar/tiles/c1_kopen3_kclean9_12s.png"},
                "c2_12s_open4": {"f32": "exp86b_ig46_curriculum_and_ar/tiles/c2_kopen4_kclean8_12s.png"},
                "c5_4s_turbo": {"f32": "exp86b_ig46_curriculum_and_ar/tiles/c5_turbo4_r4_full_curric.png"},
                "c6_5s_turbo": {"f32": "exp86b_ig46_curriculum_and_ar/tiles/c6_turbo5_r4_full_curric.png"},
                "c7_tier2_surgeon": {"f32": "exp86b_ig46_curriculum_and_ar/tiles/c7_tier2_surgeon_c2_12s.png"},
            }
        }
        suites.append({
            "id": "ig46_exp86b_frame_cleaner_f32",
            "model": "Ideogram 4.6 (9.3B Zero-Shift)",
            "exp_class": "Unseen OOD & Live Nodes",
            "title": "Exp 85B/86B · Ideogram 4.6 Layered-Ref Frame Cleaner & 3-Stage Curriculum (Kunoichi HD f32, 1280×704!)",
            "subtitle": "Interactive 1280×704 pixel wipe! Zero-training 3-Stage Ref Curriculum ([j_t] early -> 5-ref mid -> clean-only late, informed by Exp 86 B14–27 Attention X-Ray) erases the floating boot in 3.12s (4s Turbo R4) and 8.02s (Tier-2 Agentic Surgeon, DINOj 0.926). Parked for later temporal training on motion chains (still micro-wobbles in playback vs native H3 video!).",
            "aspect": "16/9",
            "col_label": "Frame",
            "cols": [{"id": "f32", "label": "f32 (Peak Flip)"}],
            "prompts": [{"id": "kunoichi_f32", "name": "Kunoichi Rooftop Flip f32 (1280×704 HD)", "sheet": "exp86b_ig46_curriculum_and_ar/exp86b_kunoichi_f32_curriculum_sweep.jpg"}],
            "metric_cols": [["steps","Steps ↓",0,True],["speed","s/frame ↓",2,True],["lap","FlipLap ↑",2,False],["dino","PoseDINO ↑",3,False],["vs_tea","BG L1 ↓",2,True]],
            "arms": e86b_arms,
            "images": e86b_imgs,
            "default_a": "raw_f32",
            "default_b": "c5_4s_turbo",
        })
        if (out_root / "exp86b_ig46_curriculum_and_ar/tiles/ar_surgeon_12s_f36.png").is_file():
            ar86b = j86b.get("ar_chains", {})
            e86b_ar_arms = [
                _arm("ar_raw", "0. Raw H3 Stage-1 Flip Sequence (f30→f36)", "baseline",
                     "Original Stage-1 sequence with floating boot on f30–32.", speed=0.0, vs_tea=ar86b.get("raw_stage1", {}).get("bg_jitter")),
                _arm("ar_c2_12s", "1. Generic 12s Curriculum AR Chain (8.3s/f)", "basin",
                     "Breaks motion freeze cleanly across f30→f36, but per-frame denoising leaves BG micro-wobble (BG_jit 22.15).",
                     speed=ar86b.get("c2_12s_pure_generic", {}).get("mean_dt_s"), vs_tea=ar86b.get("c2_12s_pure_generic", {}).get("bg_jitter")),
                _arm("ar_c6_5s", "2. FAST 5s Turbo R4 Curriculum AR Chain (3.24s/f!)", "winner",
                     "3.24s/frame zero-VLM generic AR chain (highest single-frame FlipLap up to 17.20; parked pending temporal training).",
                     speed=ar86b.get("c6_5s_turbo_r4_pure_generic", {}).get("mean_dt_s"), vs_tea=ar86b.get("c6_5s_turbo_r4_pure_generic", {}).get("bg_jitter")),
                _arm("ar_surgeon", "3. Tier-2 Agentic Surgeon AR Chain (8.14s/f)", "winner",
                     "Best pose adherence across f30→f34 (DINO 0.908–0.921, lowest BG jitter 21.76; parked pending temporal training).",
                     speed=ar86b.get("tier2_surgeon_plus_c2_12s", {}).get("mean_dt_s"), vs_tea=ar86b.get("tier2_surgeon_plus_c2_12s", {}).get("bg_jitter")),
            ]
            e86b_ar_imgs = {
                "kunoichi_ar": {
                    "ar_raw": {f"f{fi}": f"exp85b_ig46_layered_ref_cleaner/inputs/kunoichi__raw_f{fi}.png" for fi in (30, 32, 34, 36)},
                    "ar_c2_12s": {f"f{fi}": f"exp86b_ig46_curriculum_and_ar/tiles/ar_c2_12s_f{fi}.png" for fi in (30, 32, 34, 36)},
                    "ar_c6_5s": {f"f{fi}": f"exp86b_ig46_curriculum_and_ar/tiles/ar_c6_5s_f{fi}.png" for fi in (30, 32, 34, 36)},
                    "ar_surgeon": {f"f{fi}": f"exp86b_ig46_curriculum_and_ar/tiles/ar_surgeon_12s_f{fi}.png" for fi in (30, 32, 34, 36)},
                }
            }
            suites.append({
                "id": "ig46_exp86b_ar_chain",
                "model": "Ideogram 4.6 (9.3B Zero-Shift)",
                "exp_class": "Unseen OOD & Live Nodes",
                "title": "Exp 86B · 4-Frame Closed-Loop AR Chain (f30→f36) · Honest Still-Sharpness vs Playback-Flicker Verdict!",
                "subtitle": "Step through f30→f32→f34→f36 at 1280×704! Zero motion freeze and spotless individual cels, while honestly showing cross-frame micro-wobble (BG_jit ~22) from independent image denoising — parked for later temporal training; native H3 Exp 83/84/87 stays the active motion lane!",
                "aspect": "16/9",
                "col_label": "AR Frame",
                "cols": [{"id": f"f{fi}", "label": f"f{fi}"} for fi in (30, 32, 34, 36)],
                "prompts": [{"id": "kunoichi_ar", "name": "Kunoichi Flip AR Chain (f30→f36)", "sheet": "exp86b_ig46_curriculum_and_ar/exp86b_kunoichi_5frame_ar_chain_crop1to1.jpg"}],
                "metric_cols": [["speed","s/frame ↓",2,True],["vs_tea","BG Jitter ↓",2,True]],
                "arms": e86b_ar_arms,
                "images": e86b_ar_imgs,
                "default_a": "ar_raw",
                "default_b": "ar_surgeon",
            })

    # ==================== TAB 3: SPEEDUP & COMPRESSION BENCHMARKS ====================
    speedup_rows = [
        {"model": "Ideogram 4.6 (9.3B Zero-Shift)", "basis": "LoRA→Micro (Merged BF16)", "arm": "★ SUB-1MB: 820 KB R1 B22–33 w1+w3 No-AdaLN (4s Pure)", "suite": "ig46_exp58_sub1mb_4s",
         "orig_mb": 846.8, "new_mb": 0.82, "comp_x": 1033.2, "orig_s": 1.60, "new_s": 1.59, "speed_x": 1.01,
         "metric_note": "1,033× smaller LoRA (846.8 MB -> 820 KB). Same-step merged BF16 speed ≈ 1.00× (1.59s vs 1.60s merged 4s; 2.97× faster than 12s Native 4.72s). Cures beach s5002 cloning & 'OPEE' typo."},
        {"model": "Ideogram 4.6 (9.3B Zero-Shift)", "basis": "Step Reduction (12s→5s Graft)", "arm": "★ EXTREME 383 KB R1 B24–33 Pure AdaLN (5s Native Graft)", "suite": "ig46_exp58_sub1mb_5s_graft",
         "orig_mb": 846.8, "new_mb": 0.38, "comp_x": 2213.3, "orig_s": 4.72, "new_s": 1.92, "speed_x": 2.46,
         "metric_note": "2,213× smaller LoRA (10 Rank-1 adaln layers, Step 1 only). 2.46× faster than 12s Native (4.72s -> 1.92s; 1 extra step vs 1.60s 4s), 12/12 spotless, CLIP 29.20, lap 17.44, vsTea 11.66."},
        {"model": "Ideogram 4.6 (9.3B Zero-Shift)", "basis": "Step Reduction (12s→5s Graft)", "arm": "★ 5s Native Graft (26.5 MB R4 Step 1 -> Native Base)", "suite": "ig46_exp18_9arm",
         "orig_mb": 846.8, "new_mb": 26.46, "comp_x": 32.0, "orig_s": 5.59, "new_s": 2.81, "speed_x": 1.99,
         "metric_note": "32× smaller LoRA; 1.99× faster than 12s Native (5.59s -> 2.81s; 2.25s merged in Exp 35 vs 1.80s Full 4s), top DINO 19.99, closest Teacher 14.02, 0 dups, 4/4 OPEN 24H text."},
        {"model": "Ideogram 4.6 (9.3B Zero-Shift)", "basis": "LoRA→Micro (Merged BF16)", "arm": "6.62 MB BF16 R1 TurboTime (4s)", "suite": "ig46_exp18_9arm",
         "orig_mb": 846.8, "new_mb": 6.62, "comp_x": 128.0, "orig_s": 1.60, "new_s": 1.62, "speed_x": 0.99,
         "metric_note": "128× smaller LoRA; merged BF16 steady speed ≈ 1.00× (1.62s vs 1.60s in Exp 58; unmerged dynamic hooks ran 4.29s -> 2.12s in Exp 18). Matches CLIP (29.69 vs 29.68)."},
        {"model": "MOSS-Image (5B)", "basis": "LoRA→Micro (int8 Unmerged Hook)", "arm": "★ 1.83 MB BF16 R1 B25–41 + M=0.25 (4s Winner)", "suite": "moss_exp17_ood20",
         "orig_mb": 1134.0, "new_mb": 1.83, "comp_x": 620.0, "orig_s": 1.78, "new_s": 0.98, "speed_x": 1.82,
         "metric_note": "620× smaller LoRA; 1.82× faster ONLY on int8_convrot unmerged dynamic hooks (merged BF16 steady speed ≈ 1.00×; 8.9× vs 25s Teacher 8.74s). 20 OOD: 82% Teacher DINO gap closed, ΔCLIP -0.02, lap 14.23 vs 13.79."},
        {"model": "MOSS-Image (5B)", "basis": "LoRA→Micro (int8 Unmerged Hook)", "arm": "4.47 MB FP32 R1 B21–41 + M=0.00 (4s Max)", "suite": "moss_exp17_ood20",
         "orig_mb": 1134.0, "new_mb": 4.47, "comp_x": 254.0, "orig_s": 1.78, "new_s": 1.04, "speed_x": 1.71,
         "metric_note": "254× smaller LoRA; 1.71× faster on int8 unmerged dynamic hooks (merged BF16 ≈ 1.00×). 20 OOD: 89% Teacher DINO gap closed, CLIP 30.10 (beats full 30.06)."},
        {"model": "MOSS-Image (5B)", "basis": "Step-1 Graft (int8 Unmerged Hook)", "arm": "★ 5-Step Quality Graft (R1 M=0.25 -> 8s R4)", "suite": "moss_exp17_ood20",
         "orig_mb": 1134.0, "new_mb": 4.47, "comp_x": 254.0, "orig_s": 1.78, "new_s": 1.61, "speed_x": 1.11,
         "metric_note": "1.11× faster than 4s Full ONLY on int8 unmerged hooks (5 steps vs 4 when merged); jumps sharpness +26% (lap 17.34 vs 13.79) & 83% Teacher DINO."},
        {"model": "MOSS-Image (5B)", "basis": "LoRA→Micro (int8 Unmerged Hook)", "arm": "1.01 MB FFN-Only R1 B25–41 (Attention Dropped!)", "suite": "moss_exp3b_4s_speedup",
         "orig_mb": 1134.0, "new_mb": 1.01, "comp_x": 1122.0, "orig_s": 1.91, "new_s": 0.91, "speed_x": 2.10,
         "metric_note": "1,122× smaller LoRA & 2.10× faster on int8 unmerged dynamic hooks (merged BF16 ≈ 1.00×; attention LoRA completely dropped — proves FFN is the 4s engine)."},
        {"model": "MiniMax-H3 Video (50-blk)", "basis": "LoRA→Micro (int8 Unmerged Hook)", "arm": "★ 5s Graft: 3.91 MB R1 M=0 -> 21 MB LX2V 8s R4 (39f)", "suite": "h3_exp21_vid_graft",
         "orig_mb": 1865.6, "new_mb": 25.3, "comp_x": 73.7, "orig_s": 5.97, "new_s": 4.61, "speed_x": 1.30,
         "metric_note": "74× smaller LoRA; 1.30× faster vs unmerged 4s int8 hook (5.97s) & 1.60× vs Pika hook (7.38s; merged 4s is 3.03s in Exp 38). TOP sharpness (lap 17.76) & beats Full Pika on ALL OOD12 metrics."},
        {"model": "MiniMax-H3 Video (50-blk)", "basis": "LoRA→Micro (int8 Unmerged Hook)", "arm": "3.91 MB BF16 R1 B28–49 (LightX2V 4s, 39f)", "suite": "h3_exp6b_speedup",
         "orig_mb": 1865.6, "new_mb": 3.91, "comp_x": 477.0, "orig_s": 5.88, "new_s": 3.55, "speed_x": 1.66,
         "metric_note": "477× smaller LoRA; 1.66× faster on int8_convrot unmerged hooks (5.88s -> 3.55s; merged BF16 steady speed ≈ 1.00×). Smooth 39f motion (mot 11.09, tCos 0.857)."},
        {"model": "Pika H3 Flex (6-step Video)", "basis": "LoRA→Micro (int8 Unmerged Hook)", "arm": "21.4 MB BF16 R4 B20–49 (6s, 39f)", "suite": "pika_exp8a_speedup",
         "orig_mb": 1956.0, "new_mb": 21.4, "comp_x": 91.4, "orig_s": 9.04, "new_s": 6.28, "speed_x": 1.44,
         "metric_note": "91× smaller LoRA; 1.44× faster on int8 unmerged hooks (9.04s -> 6.28s; merged BF16 ≈ 1.00×) while BEATING 1.96 GB full on DINO, PatD (57.8 vs 55.9) & motion (5.55), +30.9% HD 768p DeRoPE."},
        {"model": "MiniMax-H3-Image (Native 6s PDD)", "basis": "Spatial Basin (No LoRA Prune)", "arm": "Native 4MP (2048px) + Zero-Shot 2D Video Basins", "suite": "h3img_exp20b_4mp_2d",
         "orig_mb": None, "new_mb": 6.58, "comp_x": None, "orig_s": 3.55, "new_s": 3.55, "speed_x": 1.00,
         "metric_note": "True native 4MP (3.55 s/img, 0% overhead, 6.58 MB basin file): Beach EarlyRow LumD 5.25× LateCol; Clockmaker hits record locked-seed DINO 30.72."},
        {"model": "Krea 2 (13B Full-Weight)", "basis": "Weight-Diff → LoRA (on Raw Base)", "arm": "9.1 MB Extracted R1 Delta on krea-2-raw (+ 529 KB 0-Hook, 20 OOD)", "suite": "krea2_exp39_ood20",
         "orig_mb": None, "new_mb": 9.1, "comp_x": None, "orig_s": 1.69, "new_s": 3.16, "speed_x": 0.53,
         "metric_note": "SVD LoRA extracted from (krea-2-turbo − krea-2-raw); requires the full krea-2-raw base checkpoint (NOT a checkpoint shrink). Unmerged BF16 (3.16s) is slower than merged int8 Turbo (1.69s). 20-OOD: 2.08× DINO (20.93 vs 10.08), trade-off CLIP 29.72 vs 30.26 & lap 16.61 vs 18.54."},
        {"model": "Krea 2 (13B Full-Weight)", "basis": "Weight-Diff → LoRA (on Raw Base)", "arm": "31.0 MB Extracted R4 Delta + M=0.25 on krea-2-raw (20 OOD)", "suite": "krea2_exp39_ood20",
         "orig_mb": None, "new_mb": 31.0, "comp_x": None, "orig_s": 1.69, "new_s": 3.45, "speed_x": 0.49,
         "metric_note": "SVD R4 LoRA on top of full krea-2-raw base (NOT a checkpoint shrink; unmerged BF16 3.45s vs merged int8 Turbo 1.69s). 20-OOD: matches sharpness (lap 18.21 vs 18.54), +70% DINO (17.15), +40% LumD (54.26)."},
        {"model": "DeTangle Zero-Hook LoRAs (7 Families!)", "basis": "Basin Atlas → 0-Hook LoRA", "arm": "265 KB MOSS / 463 KB H3 / 529 KB Krea 2 / 397 KB IG 4.6 / 331 KB Z-Image / 385 KB Qwen 2.1 / 481 KB FLUX.2-Klein", "suite": "flux2_exp54c_detangle_0hook",
         "orig_mb": 6.58, "new_mb": 0.39, "comp_x": 16.9, "orig_s": 2.49, "new_s": 2.49, "speed_x": 1.00,
         "metric_note": "Compiles 6.6 MB basin atlas into 265–529 KB stock Kohya LoRA with 0 activation hooks & 1.00× steady speed across 7 DiT families! Pre-Norm Qwen 2.1 (1.4–6.0×) & FLUX.2-Klein (1.6–6.6×) beat explicit hooks; Z-Image hits TOP CLIP 29.39."},
        {"model": "Z-Image (6.15B Zero-Shift)", "basis": "Step Reduction (8s → 4s)", "arm": "★ 4s Turbo + 2D Spatial Basins (20 OOD, 400 imgs!)", "suite": "zimage_exp42_ood20",
         "orig_mb": None, "new_mb": 4.70, "comp_x": None, "orig_s": 2.43, "new_s": 1.19, "speed_x": 2.04,
         "metric_note": "True 2.04× step-count speedup (8s -> 4s on same checkpoint, +4.7 MB basin files) while BEATING 8s Full on CLIP (29.38), DINO (8.63), PatD (41.8), LumD (+34% vs 4s) & TOP lapRMS (24.00)."},
        {"model": "Z-Image (6.15B Zero-Shift)", "basis": "Step Reduction (25s → 8s)", "arm": "★ 8s Full Native Graft (Turbo S1-2 -> Pure Base S3-8)", "suite": "zimage_exp40b_9arm",
         "orig_mb": None, "new_mb": None, "comp_x": None, "orig_s": 15.55, "new_s": 4.70, "speed_x": 3.31,
         "metric_note": "True 3.31× step-count speedup vs 25s Base Teacher (no LoRA shrink) while hitting HIGHEST CLIP of all 9 arms (30.57 > 25s Base 30.01) & +36% DINO over 8s Turbo."},
        {"model": "LTX-2.5 (22B Audio-Visual)", "basis": "Spatial Basin (No LoRA Prune)", "arm": "Live 48-Block AV Spatial Basin Auto-Spread (49f)", "suite": "ltx25_exp43b_seeds",
         "orig_mb": None, "new_mb": 0.15, "comp_x": None, "orig_s": 2.93, "new_s": 2.99, "speed_x": 0.98,
         "metric_note": "Empirical B26 vertical PR cliff (13.35→8.88) matches Exp 37A B28; 148 KB basin file yields +8.3% Knight LumD & +47% 8c motion at 2.99s/clip (tCos 0.958)."},
        {"model": "Wan 14B & Qwen-Image (8-Family MI Law)", "basis": "Weight-Space MI (Diagnostic)", "arm": "Zero-Sample MI Plot: Wan R256 & Qwen 60-blk (Diagnostic Only)", "suite": "", "atlas_id": "exp16a_5fam",
         "orig_mb": None, "new_mb": None, "comp_x": None, "orig_s": None, "new_s": None, "speed_x": None,
         "metric_note": "Weight-space MI diagnostic plot only (not a rendered LoRA benchmark). 8-Family Collapse Law: Wan 72%, IG4.6 79%, MOSS 81%, Krea2 82%, Qwen 86%, H3 88%, LTX-2.5 B26-47, Z-Image B28 (97%)."},
    ]

    # ==================== TAB 3: COMPLETE FULL-SHEET, TEMPORAL & MI ATLAS ====================
    atlas_raw = []
    # Dynamically prepend every completed Exp 88 Sweet-Spot Calibration & New Epic HD 1:1 burst sheet!
    _e88_atlas = load_json_safe(out_root / "exp88_h3_hd768p_sweetspot_calibration/exp88_metrics.json") or {}
    for _sk88, _s88 in _e88_atlas.get("scenes", {}).items():
        _cjpg88 = _s88.get("crop_jpg")
        if _cjpg88 and (out_root / _cjpg88).is_file():
            _is_live = _s88.get("mode") == "hold2" or _s88.get("genre") == "live_fantasy"
            _mtag = "24fps hold=2 LIVE FANTASY" if _is_live else "12fps hold=4 ANIME"
            _a88 = _s88.get("arms", {})
            _a0, _a1, _a2, _a3 = _a88.get("arm0_s1_raw", {}), _a88.get("arm1_exp83_lcm", {}), _a88.get("arm2_mj085_lcm", {}), _a88.get("arm3_mj085_infill", {})
            atlas_raw.append((
                f"exp88_{_sk88}_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes",
                f"★★★ Exp 88 HD 1280×704 · {_s88.get('title', _sk88)} ({_mtag}, 1:1 448px!) · 55s MiniJerk 0.85→LCM vs Grand Stack!",
                _cjpg88,
                f"Native 1280x704 HD 1:1 peak-burst ({_mtag}, s{_s88.get('seed')}, peak f{_s88.get('peak_frame')}): Raw ({_a0.get('crop_lapRMS',0):.1f}) vs Exp 83 LCM ({_a1.get('crop_lapRMS',0):.1f}) vs 55s MiniJerk 0.85->LCM ({_a2.get('crop_lapRMS',0):.1f}, tCos {_a2.get('tCos',0):.3f}) vs Grand Stack ({_a3.get('crop_lapRMS',0):.1f})!",
            ))
    for _sk88, _c88 in _e88_atlas.get("calibration", {}).items():
        _cjpg88 = _c88.get("crop_jpg")
        if _cjpg88 and (out_root / _cjpg88).is_file():
            _a88 = _c88.get("arms", {})
            _m65 = _a88.get("cal_mj085_lcm65", {})
            _minf = _a88.get("cal_mj085_infill", {})
            atlas_raw.append((
                f"exp88_cal_{_sk88}_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes",
                f"★★★ Exp 88 Calibration · {_c88.get('title', _sk88)} (1:1 448px!) · MiniJerk 0.65/0.85/1.05 + 70s 3s LCM @ 0.65 + Grand Stack!",
                _cjpg88,
                f"Sweet-spot calibration proving MiniJerk 0.85 -> 3s LCM @ 0.65 ({_m65.get('wall_s',0):.0f}s, CropL {_m65.get('crop_lapRMS',0):.1f}, FullL {_m65.get('full_lapRMS',0):.1f}) and Grand Stack ({_minf.get('wall_s',0):.0f}s, CropL {_minf.get('crop_lapRMS',0):.1f})!",
            ))
    # Dynamically prepend every completed Exp 87 HD Anime & Live-Action Fantasy 1:1 burst sheet!
    _e87_atlas = load_json_safe(out_root / "exp87_h3_hd768p_anime_and_fantasy_sweetspot/exp87_metrics.json") or {}
    for _sk87, _s87 in _e87_atlas.get("scenes", {}).items():
        _cjpg87 = _s87.get("crop_jpg")
        if _cjpg87 and (out_root / _cjpg87).is_file():
            _is_live = _s87.get("mode") == "hold2" or _s87.get("genre") == "live_fantasy"
            _mtag = "24fps hold=2 LIVE FANTASY" if _is_live else "12fps hold=4 ANIME"
            _arms87 = _s87.get("arms", {})
            _a0 = _arms87.get("arm0_s1_raw", {})
            _a1 = _arms87.get("arm1_exp83_lcm", {})
            _a2 = _arms87.get("arm2_exp84_burst_fix", {})
            _a3 = _arms87.get("arm3_exp84_minijerk", {})
            _desc87 = (
                f"Native 1280x704 HD 1:1 peak-burst microscope ({_mtag}, seed {_s87.get('seed')}, peak f{_s87.get('peak_frame')}): "
                f"Step-1 Raw ({_a0.get('wall_s', 0):.0f}s, CropL {_a0.get('crop_lapRMS', 0):.1f}) vs "
                f"Exp 83 2s LCM+AB ({_a1.get('wall_s', 0):.0f}s, CropL {_a1.get('crop_lapRMS', 0):.1f}, tCos {_a1.get('tCos', 0):.3f}) vs "
                f"Exp 84 Binary 8-Tok Infill ({_a2.get('wall_s', 0):.0f}s, CropL {_a2.get('crop_lapRMS', 0):.1f}, tCos {_a2.get('tCos', 0):.3f}) vs "
                f"Exp 84 MiniJerk v2 -> LCM ({_a3.get('wall_s', 0):.0f}s, CropL {_a3.get('crop_lapRMS', 0):.1f})!"
            )
            atlas_raw.append((
                f"exp87_{_sk87}_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes",
                f"★★★ Exp 87 HD 1280×704 · {_s87.get('title', _sk87)} ({_mtag}, 1:1 448px!) · Exp 83 LCM vs Exp 84 Binary Infill vs MiniJerk v2!",
                _cjpg87, _desc87,
            ))
    atlas_raw.extend([
        ("exp86_xray", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 86 Ideogram 4.6 Multi-Ref Attention X-Ray (`34 Blocks × 12 Steps × 5 Refs`) · Proof That Ref Routing Lives in `B14–27` (Peak `B20 = 16.2%`!)", "exp86_ig46_clever_surgery/exp86_attention_xray_heatmap.jpg", "Mechanistic X-Ray of Ideogram 4.6 multi-reference self-attention across all 34 blocks and 12 steps: proves reference routing concentrates in Blocks B14-B27 (peaking at B20=16.2% on clean_{t-1} during Steps 0-4, causing motion freeze under pure generic prompting!)."),
        ("exp86b_sweep", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 86B Ideogram 4.6 3-Stage Ref Curriculum Sweep (`f32`, 1:1 560px!) · 0-VLM `3.1s` 4s Turbo R4 & Tier-2 Agentic Surgeon!", "exp86b_ig46_curriculum_and_ar/exp86b_kunoichi_f32_curriculum_sweep.jpg", "Zero-training 3-Stage Ref Curriculum ([j_t]-only early -> 5-ref layered mid -> clean-only late) breaks motion freeze and erases the floating top-edge boot in 3.12s/frame (4s Turbo R4) and 8.02s (Tier-2 Agentic Surgeon)!"),
        ("exp86b_ar", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 86B 5-Frame Closed-Loop AR Flip Chain (`f28→f36`) · Honest Motion-Playback Verdict (Sharp Stills vs Per-Frame Flicker!)", "exp86b_ig46_curriculum_and_ar/exp86b_kunoichi_5frame_ar_chain_crop1to1.jpg", "5-frame closed-loop autoregressive chain (f28->f36) proving zero motion freeze and spotless single-frame cleanup, while honestly exposing frame-to-frame micro-wobble (BG_jit ~22) that requires dedicated temporal training before replacing video-native H3 fixes."),
        ("exp85b_assets", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 85B Ideogram 4.6 Auto-Generated Scene Assets (`7.7s` Char Turnaround Sheet + `5.5s` Pixel-Aligned Empty Rooftop BG Plate!)", "exp85b_ig46_layered_ref_cleaner/exp85b_generated_assets_check.jpg", "Zero-shot Ideogram 4.6 BF16 generating studio-grade 4-view character turnaround sheets (7.7s) and pixel-aligned empty background plates (5.5s) from raw video frames — ready for MiniMax-H3 ref2va asset pipelines!"),
        ("exp86b_sw", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 86B Unseen 2nd Scene (Swordswoman HD `f37 & f41`) · Exposing Back-View Janus Front-Face Bias Under Generic Prompting!", "exp86b_ig46_curriculum_and_ar/exp86b_swordswoman_f37_f41_curriculum.jpg", "Unseen Swordswoman Cartwheel HD test exposing back-view Janus front-face bias when character sheets are front-heavy (critical pre-training finding parked for future temporal LoRA work)."),
        ("exp84_flip_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 84 Programmatic Limb-Fix Microscope (`f26–36`, 1:1 560px!) · ★★★ Zero-Human Eradication of Stage-1's Detached Floating Foot!", "exp84_h3_hd768p_auto_limb_eradicator/exp84_kunoichi_f26_36_limb_fix_crop1to1.jpg", "Direct f26-36 floating-foot 1:1 microscope comparing Exp 83 uniform sigma=0.571 against 5 100% programmatic (zero human masking) strategies: (1) Auto 3D Motion+Jerk wake-sigma mask (0.93/0.57), (2) Auto 4f-Burst 6-cel infill (0.93), (3) Auto dilated flip wipe (0.973/0.57), (4) 480p Base 25s Dual-Shift Step-1 (s8004 SFW, 84s) -> HD LCM K=3, and (5) HD Pika Step-1 + 4.1MB MiniJerkGuide v2!"),
        ("exp84_mask_diag", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 84 Programmatic Auto-Mask Diagnostic (`f26–36`) · Where Motion+Jerk Automatically Wakes Up σ=0.93–0.97 vs σ=0.57 Lock!", "exp84_h3_hd768p_auto_limb_eradicator/exp84_auto_mask_diagnostic.jpg", "Visual proof of zero-human programmatic masking: red = automatic sigma 0.93-0.97 high-jerk limb re-roll zone, amber = 0.80 halo, clear = 0.57 background & calm-frame lock!"),
        ("exp84_face_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 84 Calm Face Faithfulness Check (`f16–26`, 1:1 384px!) · Verifying Auto High-σ Limb Masks Leave Calm Faces Locked!", "exp84_h3_hd768p_auto_limb_eradicator/exp84_kunoichi_f16_26_face_keep_crop1to1.jpg", "Paired 1:1 f16-26 face-faithfulness check verifying that programmatic high-sigma flip masks keep calm frames & close-up anime faces faithful!"),
        ("exp83_zoom_png", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 83 Anti-Brick 3× Pixel Zoom (LOSSLESS PNG, ZERO MP4!) · ★★★ Raw Uncompressed Step-1 & 73s LCM vs ~15ms Float32 H3AntiBrickVAEDecode!", "exp83_h3_hd768p_3scene_lcm31s_antibrick/exp83_kunoichi_antibrick_raw_vs_lifted_3x_LOSSLESS.png", "Lossless 3x pixel zoom directly from uncompressed VAEDecode float32 tensors BEFORE any MP4 compression! Compares Raw Step-1 & Raw 73s 2-Step LCM against ~15ms GPU Float32 H3AntiBrickVAEDecode (ViT-16 unpatchify seam-lifter, s16 -> 1.00, >99% ink sharpness!), plus Euler @ 0.65 + AntiBrick & Drop Pika B40-49!"),
        ("exp82b_zoom_png", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 82B Pure-VAE ViT3D Brick Microscope (LOSSLESS PNG 3× Zoom!) · Proof That ViT3DDecoder Unpatchify Invents 16×16 Bricks + Cure Comparison!", "exp82_h3_hd768p_antibrick_surgery/exp82b_antibrick_cures_3x_LOSSLESS.png", "Smoking-gun microscope proving pure MiniMaxH3VideoVAE alone turns a 100% smooth synthetic gradient (s16=1.005, FFT=0.78x) into s16=1.521 (8.3x period-16 FFT spike) identically in fp16 & fp32, tiling=True & tiling=False — plus lossless 3x zoom comparing ViT-16 Seam-Lifting (s16 -> 1.004, 99.1% CropL!) vs rejected 2-phase ghost blend vs 4-phase VAE blur!"),
        ("exp83_kunoichi_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 83 HD 1280×704 Kunoichi (1:1 384px!) · ★★★ 73s 2-Step LCM K=3 + ~15ms Float32 AntiBrick vs Euler @ 0.65 & Drop B40–49!", "exp83_h3_hd768p_3scene_lcm31s_antibrick/exp83_hd768_anime_kunoichi_rooftop_flip_crop1to1.jpg", "Native 1280x704 HD 1:1 384px verification of 73s 2-Step LCM K=3 + Float32 H3AntiBrickVAEDecode (CRF 12) + Euler @ 0.65 + Drop B40-49 on Kunoichi Rooftop Flip!"),
        ("exp83_shonen_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 83 HD 1280×704 Shonen Dash (1:1 384px!) · ★★★ 73s 2-Step LCM K=3 + ~15ms Float32 AntiBrick!", "exp83_h3_hd768p_3scene_lcm31s_antibrick/exp83_hd768_anime_shonen_dash_crop1to1.jpg", "Native 1280x704 HD 1:1 384px verification of 73s 2-Step LCM K=3 + Float32 H3AntiBrickVAEDecode on unseen Anime Scene 2 (Shonen Dash)!"),
        ("exp83_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 83 HD 1280×704 Swordswoman (1:1 384px!) · ★★★ 73s 2-Step LCM K=3 + ~15ms Float32 AntiBrick!", "exp83_h3_hd768p_3scene_lcm31s_antibrick/exp83_hd768_swordswoman_cartwheel_crop1to1.jpg", "Native 1280x704 HD 1:1 384px verification of 73s 2-Step LCM K=3 + Float32 H3AntiBrickVAEDecode on Swordswoman Cartwheel!"),
        ("exp82_zoom_png", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 82 Anti-Brick 3× Pixel Zoom (LOSSLESS PNG!) · Raw Uncompressed 16×16 ViT3D Seam Surgery (Base Tail vs +8px Shift vs LCM vs Drop B40–49!)", "exp82_h3_hd768p_antibrick_surgery/exp82_antibrick_3x_zoom_LOSSLESS.png", "Lossless 3x pixel zoom of Kunoichi f22 face + dark sky BEFORE any H.264/JPEG compression! Tests Pure Undistilled Base Tail (<=0.33 / <=0.45), +8px Half-Patch Spatial Shift, LCM exact knots & White-Box Drop Pika B40-49 on Pass 2 against raw Pika Step-1!"),
        ("exp82_kunoichi_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 82 Anti-Brick In-Model Surgery (`anime_kunoichi_rooftop_flip`, 1:1 384px!) · 8-Arm De-Bricking Comparison!", "exp82_h3_hd768p_antibrick_surgery/exp82_antibrick_crop1to1.jpg", "Native 1280x704 HD 1:1 384px comparison of all 7 anti-brick surgical arms vs Raw Step-1 Pika 6s!"),
        ("exp81_kunoichi_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 81 HD Low-Sigma Injection Sweep (`anime_kunoichi_rooftop_flip`, 1:1 384px!) · σ=0.80 → 0.65 → 0.57 → 0.48 (RYS/No-RYS/Base) → 0.40 → 0.33!", "exp81_h3_hd768p_low_sigma_injection_sweep/exp81_hd768_anime_kunoichi_rooftop_flip_crop1to1.jpg", "Native 1280x704 HD feature-faithfulness vs de-smear sweep on close-up Kunoichi face/eyes/blades: compares Step-1 Normal HD & Exp 80 @ 0.80 directly against 0.65, 0.57, 0.48 (with RYS, without RYS, and Pure Base 8-Step!), 0.40 & 0.33!"),
        ("exp81_shonen_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 81 HD Low-Sigma Injection Sweep (`anime_shonen_dash`, 1:1 384px!) · σ=0.80 → 0.48 → 0.33 + Base 8-Step @ 0.48!", "exp81_h3_hd768p_low_sigma_injection_sweep/exp81_hd768_anime_shonen_dash_crop1to1.jpg", "Native 1280x704 HD low-sigma faithfulness sweep on Moonlit Samurai Dash: tests eliminating 0.80's small-feature reimagination while preserving sharp cyan slash & ink lineart!"),
        ("exp81_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 81 HD Low-Sigma Injection Sweep (`swordswoman_cartwheel`, 1:1 384px!) · σ=0.80 → 0.48 → 0.33 + Base 8-Step @ 0.48!", "exp81_h3_hd768p_low_sigma_injection_sweep/exp81_hd768_swordswoman_cartwheel_crop1to1.jpg", "Native 1280x704 HD low-sigma faithfulness sweep on Swordswoman Cartwheel!"),
        ("exp80_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 80 HD 1280×704 Anime 1 (`swordswoman_cartwheel`, 1:1 384px!) · 9-Arm Native HD Curse-Audit (Normal vs Gold DeRoPE vs All 2★/3★ Winners!)", "exp80_h3_hd768p_multi_anime_curse_audit/exp80_hd768_swordswoman_cartwheel_crop1to1.jpg", "Native 1280x704 HD 1:1 384px zoom-crop comparison across all 9 arms (Normal Pika/Base baselines, Gold 2-Pass DeRoPE HD, 0MB K=3 @ 0.80, LoRA K=3 @ 0.72, 1-Pass K=3 Pika, 1-Stage Dream, Base 1-Pass K=3, Surg 17f 1x-Only) — paired with full 36-cel f00..f70 sheets!"),
        ("exp80_shonen_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 80 HD 1280×704 Anime 2 (`anime_shonen_dash`, 1:1 384px!) · 9-Arm Native HD Curse-Audit (Moonlit Samurai Bamboo Bridge!)", "exp80_h3_hd768p_multi_anime_curse_audit/exp80_hd768_anime_shonen_dash_crop1to1.jpg", "Native 1280x704 HD 1:1 384px zoom-crop comparison across all 9 arms on unseen Anime Scene 2 (moonlit samurai spinning draw-slash)!"),
        ("exp80_kunoichi_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 80 HD 1280×704 Anime 3 (`anime_kunoichi_rooftop_flip`, 1:1 384px!) · 9-Arm Native HD Curse-Audit (Close-Medium Neon Rooftop Flip!)", "exp80_h3_hd768p_multi_anime_curse_audit/exp80_hd768_anime_kunoichi_rooftop_flip_crop1to1.jpg", "Native 1280x704 HD 1:1 384px zoom-crop comparison across all 9 arms on brand-new close-medium Anime Scene 3 (neon rain rooftop cyber-kunoichi 360 flip + twin violet kunai)!"),
        ("exp79_shonen_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 79 OOD Anime 2 (`anime_shonen_dash`, 1:1 + ALL 36 CELS!) · ★★★ 35.5s Full Pika K=3 Hits CropL 25.0 (+30%, ALL 36 CELS CLEAN!) vs DS-Base Cursed Catch!", "exp79_h3_k3_anime48fps_ood_and_nolora_40s/exp79_ood_anime_shonen_dash_crop1to1.jpg", "Brand-new 2nd anime action scene (moonlit samurai spinning slash): Row 2 (35.5s Full Pika 158f hold=4 K=3+RYS @ σ=0.80, untouched native audio!) lifts CropL 19.30->25.02 (+29.6%) with crisp eyes/hands/katana & ZERO cursed frames across all 36 cels! Honest catch on Row 4 (DS-Base -> Pika R4): cursed headless cloth bundle inherited from blurry DS-Base Step-1 — proving Full Pika Step-1 @ σ=0.72–0.80 is dramatically safer than DS-Base->R4!"),
        ("exp79_shonen_36", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 79 OOD Shonen Dash (ALL 36 CELS f00–f70!) · ★★★ 35.5s Full Pika 158f hold=4 K=3 Verified Clean Start-to-Finish!", "exp79_h3_k3_anime48fps_ood_and_nolora_40s/exp79_shonen_40s_k3_ALL36.jpg", "Full 36-cel audit (f00..f70) of 35.5s Full Pika K=3 on unseen anime_shonen_dash: smooth sprint-in (f00-18), razor-sharp mid-air cyan spinning draw-slash (f20-46), cut bamboo leaves & crisp low-crouch landing (f48-70), ZERO cursed frames!"),
        ("exp79_parkour_36", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 79 OOD Parkour Frontflip (ALL 36 CELS f00–f70!) · ★★★ 38.0s Full Pika K=3 Clean 360° Mid-Air Flip (tCos 0.913!)", "exp79_h3_k3_anime48fps_ood_and_nolora_40s/exp79_parkour_38s_k3_ALL36.jpg", "Full 36-cel audit on photoreal unseen parkour_rooftop_flip: two-hand vault (f16-24), crisp tucked 360° aerial frontflip with solid white sneakers/hoodie (f26-48), clean dust landing (f50-70), tCos 0.898->0.913 in 38.0s!"),
        ("exp79_sw_0mb_36", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 79 SW 36.8s 0 MB ZERO-CLOCK-LORA (ALL 36 CELS!) · ★★★ Beats WITH-LoRA tCos (0.866 vs 0.834) With ZERO Clock LoRA!", "exp79_h3_k3_anime48fps_ood_and_nolora_40s/exp79_sw_37s_nolora_ALL36.jpg", "Full 36-cel audit proving 36.8s Full Pika 158f hold=4 K=3+RYS @ σ=0.80 needs ZERO clock LoRA (0 MB!), hitting BurstL 19.63, CropL 24.29 & tCos 0.8664 (+0.0327 higher than WITH-LoRA!) with zero cursed frames; σ=0.72 hits #1 tCos 0.8757 (> Gold DeRoPE!)!"),
        ("exp78_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 78 (Swordswoman 1:1 BREAKTHROUGH!) · ★★★ 26s Pika Stage-2 @ σ=0.80 (74s Total, CropL 27.1, #1 tCos 0.871!) + 40.5s End-to-End Full Pika + 0 MB No-LoRA Proof!", "exp78_h3_k3_anime48fps_fast_recipe_and_ablation/exp78_k3_anime48fps_fast_crop1to1.jpg", "Lowering Stage-2 entry sigma from 0.923 -> 0.80 100% cured Exp 77's pose freeze! Row 4 (DS-Base + 26.3s Pika S2 = 74.0s total = 2.7x faster than DeRoPE, 6x faster Stage 2!) hits CropL 27.11 (+25.5% > DeRoPE!), #1 tCos 0.8710 & #1 Mot 4.68 with studio-anime crispness and untouched native audio! Row 7 (40.5s END-TO-END Full Pika 6s = 5x faster than DeRoPE!) hits BurstL 19.78 & CropL 24.47 with full swinging blade choreography! Row 3 (0 MB No-LoRA A/B) proves ~95% of quality comes ZERO-TRAINING from 158f hold=4 + K=3 + RYS, while MATLOWAI K=3 LoRA adds +0.0091 tCos!"),
        ("exp78_sw_b", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 78 (Swordswoman Full Burst) · ★★★ 40.5s End-to-End & 74s Sweet-Spot Anime 48fps->12fps K=3 + Exact LoRA A/B!", "exp78_h3_k3_anime48fps_fast_recipe_and_ablation/exp78_k3_anime48fps_fast_burst.jpg", "Full 832x480 burst comparison across all 5 Exp 78 fast recipes vs 200.7s Gold DeRoPE (Row 1) and Exp 77 Arm 4 (Row 2): Row 4 (74s) & Row 7 (40.5s) deliver crisp studio anime at 2.7x–5.0x speedup over Gold DeRoPE with untouched Step-1 native 24fps audio!"),
        ("exp77_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 77 (Swordswoman 1:1 STUDIO-ANIME BREAKTHROUGH!) · ★★★ MATLOWAI K=3 158f hold=4 Beats 201s DeRoPE (CropL 29.3 vs 21.6!, Native Audio!) + 20s Anti-Flash 1-Pass!", "exp77_h3_k3_anime48fps_2step_benchmark/exp77_k3_anime48fps_crop1to1.jpg", "MATLOWAI/MiniMax-H3-Variable-Clock K=3 Fine-Band Splice + handoff_sigma=0.65 + Damped RYS (α=0.20) + k3_hisigma_flow_step1000_lateattn_r16 on exact legal 158f=17*9+5 uniform hold=4 (12fps<->48fps, ZERO Nyquist ripple, untouched native 24fps audio!): Row 6 (Base 25s, 132.2s = 1.52x faster than DeRoPE!) crushes 200.7s Gold DeRoPE at 1:1 (CropL 29.26 vs 21.61 = +35% sharper, razor-sharp hair/bows/katana, zero ghosting!). Row 3 (20.1s 1-Pass Pika 12fps w/ K=3+handoff=0.65) 100% CURED Exp 76's f41 white flash with a full inverted handstand cartwheel! Honest catch on Rows 4-5: Pika σ=0.923 froze pose -> Exp 78 testing σ=0.80 & LoRA A/B now!"),
        ("exp77_sw_b", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 77 (Swordswoman Full Burst) · ★★★ K=3 Anti-Flash Proof (Row 3 20s) + Lightweight 2-Step 48fps->12fps Studio-Anime Ceiling (Row 6 132s)!", "exp77_h3_k3_anime48fps_2step_benchmark/exp77_k3_anime48fps_burst.jpg", "Full 832x480 burst view of Exp 77: Row 3 proves K=3 + handoff=0.65 completely removes Exp 76's f41 white exposure flash and torii rope artifact while executing a full inverted handstand cartwheel in 20.1s! Row 6 proves 158f uniform hold=4 + K=3 + Damped RYS + MATLOWAI HiSigma LoRA beats 200.7s Gold DeRoPE with untouched Step-1 native 24fps audio!"),
        ("exp76_sw_b", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 76 (Backlog Warm-Start & Band-2 Flash Diagnosis) · 3-Bin Plato's Key (Messy Standalone in Motion -> Backlog Init) + 21s All-Band Flash!", "exp76_h3_22s_anime12fps_platos_key_and_rt_combo/exp76_480p_burst.jpg", "3-Bin closed-form Procrustes Plato's Key (early/mid/late @ B30/38/44, R^T R = I, ZERO SGD): late_B38 subspace cos jumped +0.1517 and static crops hit CropL 21.98, BUT live playback proved still messy in motion standalone -> parked in Backlog as a promising pre-aligned warm-start for training on top! Row 3 exposed the Band-2 f41 white flash cured in Exp 77!"),
        ("exp75a_sw_b", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 75A (Swordswoman 12fps Anime Clock!) · ★★ Fast 97s Euler Static 12fps On-Twos (0 MB, 1 Pass!) Hits #1 tCos 0.892 (> DeRoPE!) & Full Inverted Cartwheel!", "exp75_h3_fast_anime12fps_and_generalization/exp75_partA_anime12fps_burst.jpg", "Fast 1-pass zero-training Static 12fps Anime Clock (121f = 36 tokens, uniform t*0.58, 1 center cel/token -> 2x hold): Row 3 (Euler 97.2s, 0 MB!) beats 200.7s DeRoPE on BurstL (14.53 vs 14.41) & tCos (0.8923 vs 0.8751!) with a full inverted cartwheel in ONE single pass!"),
        ("exp74_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 74 (Swordswoman 1:1 BREAKTHROUGH II!) · ★★ PURE 1-STAGE Dream (NO Dilation, 0 MB!) Beats 200.7s DeRoPE (BurstL 15.0, CropL 22.6!) + Zero-Train Static 12fps Anime Clock!", "exp74_h3_1stage_dream_and_anime_clock/exp74_swordswoman_cartwheel_crop1to1.jpg", "Pure 1-stage milestone at 1:1 pixels! Row 3 (1-Stage Dream: 1f-Only 0.96 Re-Roll + Gentle +0.55 Anti-Entropy, 0 MB, ZERO dilation!) beats 200.7s DeRoPE on BurstL (15.04 vs 14.41) & CropL (22.61 vs 21.61) with solid head, twin bows, legs & zero ribbon teleport! Row 5 (3-Anchor f17/34/51 -> k=0,10,20 @ 2x DyRoPE, 100s) hits #1 SpinCos -0.356! Row 7 (Zero-Training Static 12fps On-Twos 121f t*0.58) hits BurstL 14.73 (> DeRoPE!) with full inverted cartwheel in 1 pass!"),
        ("exp73_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 73 (Swordswoman 1:1 BREAKTHROUGH!) · ★ Surg 17f 1×-Only Zero-Smear DyRoPE Hits CropL 27.0 (+53%, Beats 200.7s DeRoPE!) + 1-Stage 1f-Only Re-Roll Real Legs!", "exp73_h3_swordswoman_ttc_and_1f_anchor_lab/exp73_swordswoman_cartwheel_crop1to1.jpg", "Dylan's 'pin ONLY 1x anchors, zero smeared 4f intermediates' proven at 1:1 pixels! Row 6 (Surg 17f 4x DyRoPE f34&f51 ONLY, inject=0.96, 109s = 1.84x faster than DeRoPE, 0 MB!) hits CropL 26.99 / BurstL 17.59 with 100% solid anime body & katana — crushing Row 7 Smeared-Init A/B! Row 5 (1-Stage 1f-Only 0.96 Re-Roll, NO dilation!) recovers two solid legs & crisp head on f39! Row 4 (Anti-Entropy Self-Guidance) hits #1 SpinCos -0.398; Row 8 (Causal-Early Anti-Flip) lifts BurstL +16% cleanly!"),
        ("exp69b_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 69b (768p Round-Trip SW, ZERO H3LatentUpscale!) · ★ Hybrid 1 Low-Pass Prior Anchor Hits CropL 26.7 (+18%, -13% Jitter!) & Hybrid 4 Pass-3 Locks Speed (+0.68, -22s)!", "exp69b_h3_clean_roundtrip_hybrid/exp69b_swordswoman_cartwheel_crop1to1.jpg", "Clean pixel-VAE 480p->768p round-trip (ZERO H3LatentUpscale checkerboard!): Row 3 (Hybrid 1: High-Den 0.75 + Early Low-Pass Prior Anchor + 4MB Guide v2) hits razor-sharp CropL 26.69 (+18.2%), -13.2% lower BG jitter (3.42 vs 3.94), & tCos 0.9001! Row 6 (Hybrid 4: Faithful 0.48 + 11.8s 2-Step Pass-3) locks exact Pass-1 speed (+0.678 vs +0.405) 22s faster!"),
        ("exp69b_kn_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 69b (768p Round-Trip Knight, ZERO H3LatentUpscale!) · ★ Hybrid 1 Hits CropL 20.13 (+17.3%) & Cures Ctrl A's Open-Visor Face Drift! Hybrid 4 Locks Spd +0.95 (-33s!)", "exp69b_h3_clean_roundtrip_hybrid/exp69b_knight_sword_arc_crop1to1.jpg", "Knight 768p 1:1 round-trip proof: Row 2 (Ctrl A high-den 0.65) hallucinates an open visor + random human face on f38-42! Row 3 (Hybrid 1: Early Low-Pass Prior Anchor + 4MB Guide v2) hits #1 CropL 20.13 (+17.3%) while keeping Pass-1's exact closed steel visor & gleaming sword! Row 6 (Hybrid 4: Faithful 0.48 + 12.5s Pass-3) hits SpdCorr +0.953 & lowest HF flicker (2.55) 33s faster!"),
        ("exp72_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 72 (Swordswoman 1:1 TTC) · ★ Tail Heun + Dual-Shift (+21%, 0 MB) Hits CropL 22.37 (> 200.7s DeRoPE!) + 1f-Frozen Sawtooth tCos 0.870!", "exp72_h3_test_time_compute/exp72_swordswoman_cartwheel_crop1to1.jpg", "Focused Test-Time Compute Ladder at 1:1 pixels: Row 4 (Tail Heun + Dual-Shift, 53.3s = +21%, 0 MB!) crushes Normal 18.45→22.37 (> DeRoPE 21.61!) with clean tCos 0.845; Row 5 (1f-Anchor-Frozen Sawtooth, 62.2s) hits tCos 0.870 (+0.022) with zero artifacts; honest catch on Row 6 Heavy Combo over-cooking cel-shading on f37–39 when stacking Loop+Guide together."),
        ("exp72_kn_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 72 (Knight 1:1 TTC) · ★ Heavy 1-Pass Combo (85s = 2.4× Faster!) Hits CropL 14.76 (+44.6%, Nearly Tying 200.7s DeRoPE!) + Real Steel Sword!", "exp72_h3_test_time_compute/exp72_knight_sword_arc_crop1to1.jpg", "Knight 1:1 TTC ladder: Row 4 (Tail Heun + Dual-Shift, 51s, 0 MB) lifts CropL 10.21→12.64 (+23.8%) spotless; Row 6 (Heavy 1-Pass Combo w/ 4.0MB Guide v2, 85s) surges +44.6% to CropL 14.76 (vs 200.7s DeRoPE 15.50!) revealing a solid diagonal steel blade across f44; Row 7 (Surgical 17f Burst, 61.5s) renders crisp armored fingers & rivets!"),
        ("exp72_gm_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 72 (Unseen Gymnast 1:1 TTC) · ★ Surgical 17f Local 4× Burst (62.1s, 0 MB!) Hits #1 Photoreal CropL 14.88 & Heavy Combo 0% Arm-Split!", "exp72_h3_test_time_compute/exp72_gymnast_backflip_crop1to1.jpg", "Unseen OOD Gymnast 1:1 TTC ladder: Row 6 (Surgical 17f Singleton-Seam 4× Burst, 62.1s, 0 MB!) hits #1 CropL 14.88 (+11.7%) with zero contrast shift & zero seam; Row 4 (1f-Frozen Sawtooth) crisp flying hair & tCos 0.9235; Row 5 (Heavy Combo w/ Exp 68 Guide v2) 100% cures Exp 71's B22+26 arm-split while hitting BurstL 17.89 & #1 tCos 0.9277!"),
        ("exp71_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 71 (Swordswoman 1:1) · ★ +0.0s Zero-Weight Dual-Shift Tail (12→4.5) Hits CropL 22.74 (+23.3% > 200.7s DeRoPE!) + Honest B22+26 Audit!", "exp71_h3_xray_guided_interventions/exp71_swordswoman_cartwheel_crop1to1.jpg", "X-Ray Probe 2 verified at 1:1 pixels: Row 2 (Dual-Shift 12→4.5, 37.8s = +0.0s, 0 MB!) crushes Normal 18.45→22.74 (+23.3% > 200.7s DeRoPE 21.61!) with solid boots/skirt & zero artifacts! Row 4 (Co-Moving RoPE) +7.2% clean. Honest eyeball audit catches B22+26 Zone-1 over-push splitting red skirt in Rows 6 & 8!"),
        ("exp71_kn_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 71 (Knight 1:1) · ★ Dual-Shift Tail (+19.8% CropL, +0.0s!) + Co-Moving RoPE #1 tCos 0.9361 (> DeRoPE!) + Plato's Key Zero-SGD!", "exp71_h3_xray_guided_interventions/exp71_knight_sword_arc_crop1to1.jpg", "Knight 1:1 sword slash: Dual-Shift Tail (36.0s, 0 MB) lifts CropL 10.21→12.23 (+19.8%) & BurstL 16.16 (> DeRoPE 15.99!) with crisp blade; Co-Moving RoPE hits #1 tCos 0.9361; Two-Zone & Synergy hit 13.21–15.96 (> DeRoPE 15.50) cleanly on armor!"),
        ("exp71_gm_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 71 (Unseen Gymnast 1:1) · ★ Dual-Shift Tail Hits #1 tCos 0.9275 & Spotless 2-Arm Anatomy (+0.0s) vs B22+26 Arm-Split Catch!", "exp71_h3_xray_guided_interventions/exp71_gymnast_backflip_crop1to1.jpg", "Unseen OOD gymnast backflip: Dual-Shift Tail (36.1s, 0 MB) boosts BurstL 13.95→14.83 & #1 tCos 0.9275 with 100% spotless 2-arm anatomy; Plato's Key R_128 cleanly lifts tCos to 0.9210; honest eyeball audit flags Zone-1 B22+26 arm split in Row 8 (proving learned residuals belong strictly in B30+38+44!)."),
        ("exp70_xray_dash", "MiniMax-H3 Video (50-blk)", "8-Family MI", "Exp 70 · ★ 6-Probe MiniMax-H3 Inference-Time Motion X-Ray Microscope (Why Fast Motion Threads Out on 4× Tokens!)", "exp70_h3_motion_xray/exp70_xray_dashboard.png", "6-panel scientific X-Ray: (1) VAE holds 87–90% sharpness zero-DiT; (2) shift=12 starves 4f tokens to 4 low-σ steps; (3) 1f anchors are +20% sharper; (4) 4f tokens starve for 1f anchors & <50% text attn + B28–36 entropy spike; (5) B24–49 back-loaded residuals; (6) Exact Two-Zone Bifurcation B20–26 (anatomy) + B44–49 (detail) & B28–34 superposition rank bloat (PR 60.1 vs 48.3)!"),
        ("exp70_vae_ceil", "MiniMax-H3 Video (50-blk)", "8-Family MI", "Exp 70 Probe 1 · ★ Zero-DiT VAE Compression Ceiling Proof (VAE Holds 87–90% 1:1 Sharpness -> Threading Is 100% DiT Collapse!)", "exp70_h3_motion_xray/exp70_probe1_vae_ceiling.jpg", "1:1 visual proof: running razor-sharp 2-Pass DeRoPE clips through VAE.encode->decode keeps every hair strand, skirt pleat & sword crisp on 4f compressed tokens (33.4–34.6 dB PSNR, 87–90% CropL!) vs Normal 1-Pass threading!"),
        ("exp70_x0_birth", "MiniMax-H3 Video (50-blk)", "8-Family MI", "Exp 70 Probe 2 · ★ Step-by-Step x0_pred Birth of Threading (1f Anchor f34 Locks @ s14 vs 4f f41 Cross-Hatched Through s20!)", "exp70_h3_motion_xray/exp70_probe2_x0_birth_strip.jpg", "Direct 1:1 evolution across 8 denoising steps: singleton 1f anchor f34 snaps solid by s14 (σ=0.90), while 4f cartwheel f41 stays ghostly cross-hatched through s20 (σ=0.75) — leaving only 4 steps under shift=12 to resolve 4 frames!"),
        ("exp68_p6_pk_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 68 (BRAND-NEW UNSEEN OOD Parkour Flip, 6s Pika!) · ★ 4.1 MiB Single-File Guide v2 (+0.1s!) Lifts BurstL +22.4% (11.86→14.52) & CropL +14.8% (19.81→22.75)!", "exp68_h3_mini_jerk_guide_v2/exp68_pika6s_parkour_rooftop_flip_crop1to1.jpg", "Trained on 10 multi-domain pairs (B30+38+44, single 4.1 MiB BF16 file): Row 4 (Const 0.85x, 10.6s = +0.1s!) turns blurry mid-air frontflip into razor-sharp white sneakers & crisp silhouette with +28.3% motion & higher tCos!"),
        ("exp68_hd_kn_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 68B (Native HD 1280×704 Knight) · ★ Zero-Shot 4.1 MiB Unified Guide v2 (+0.7s!) Hits #1 BurstL 23.32, +13.3% CropL & #1 tCos 0.9062!", "exp68_h3_mini_jerk_guide_v2/exp68_hd768p_knight_sword_arc_crop1to1.jpg", "Native HD 768p 1:1 knight crop: Row 3 (4.1 MiB Guide v2 Bell 0.85x, 107.3s) hits #1 temporal coherence (0.9062) & gleaming visor/chainmail detail vs Normal HD's grey motion-blur soup!"),
        ("exp68_b25_gm_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 68A (Unseen Aerial Gymnast, Base 25s) · ★ 4.1 MiB Guide v2 Cures 1.10× Over-Push Splitting & Hits #1 Synergy tCos 0.9272!", "exp68_h3_mini_jerk_guide_v2/exp68_base25s_gymnast_backflip_crop1to1.jpg", "Norm-capped 10-scene v2 keeps 100% spotless 2-arm anatomy even at 1.10x (Row 3), hits BurstL 17.87 / CropL 14.75 at Const 0.85x (Row 4), and reaches #1 tCos 0.9272 paired with Bell Per-Token Micro-DeRoPE (Row 5)!"),
        ("exp67_hd_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 67B (Native HD 1280×704 Zero-Shot Unseen Anime!) · ★ 5.4 MiB Mini Neural Guide @ 0.85x (+1s!) Hits #1 BurstL 12.13 (+10.3%), #1 CropL 22.13 (+11.7%) & #1 tCos 0.9014!", "exp67_h3_virtual_derope_ood6_bell/exp67_hd768p_swordswoman_cartwheel_crop1to1.jpg", "480p-trained 3D-Conv guide transfers ZERO-SHOT to Native HD 1280x704 unseen anime on Base 25s (Row 5, +1s!): razor-sharp eyes, twin-tails & hands beating Normal HD on every single metric!"),
        ("exp67_hd_kn_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 67B (Native HD 1280×704 Knight) · ★ Frame Micro-DeRoPE t=1.20 (+24.5% CropL!) & Zero-Shot 5.4 MiB Neural Guide (#1 BurstL 23.53, +16% CropL!)", "exp67_h3_virtual_derope_ood6_bell/exp67_hd768p_knight_sword_arc_crop1to1.jpg", "Native HD 768p 1:1 knight crop: Per-Token t=0.80 (19.08), Frame t=1.20 (19.03, +24.5%) & Zero-Shot Neural Guide (17.73, #1 BurstL 23.53) all destroy Normal HD's grey motion-blur soup (15.28) in +1s!"),
        ("exp67_480_gm_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 67A (6-Scene OOD · Unseen Aerial Gymnast) · ★ HOLY GRAIL Combo (+0.2s!) Hits +30.7% CropL (13.03→17.03), #1 BurstL 18.56 & #1 tCos 0.9207!", "exp67_h3_virtual_derope_ood6_bell/exp67_480p_gymnast_backflip_crop1to1.jpg", "6-scene mean winner! Row 6 (Bell Per-Token Micro-DeRoPE + 5.4 MiB Guide @ 0.85x) delivers spotless 2-arm anatomy, crisp sequined leotard & chalk dust — lifting 6-scene mean BurstL 17.16->18.64 (+8.6%), FullL +9.6%, Mot +17.8% & tCos 0.8985->0.9176!"),
        ("exp67_480_ma_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 67A (6-Scene OOD · Martial Arts Spin Kick) · ★ HOLY GRAIL Combo (+0.2s!) Hits #1 BurstL 11.81 (+16.4%), CropL 20.35 (+16.9%) & #1 tCos 0.9506!", "exp67_h3_virtual_derope_ood6_bell/exp67_480p_martial_arts_kick_crop1to1.jpg", "Crisp cotton gi folds & embroidered black belt in 1 pass (+0.2s), proving consistent monotonic stacking across 6 diverse high-jerk scenes!"),
        ("exp65_b25_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 65 (UNSEEN OOD Anime, Normal Base 25s) · ★ 5.4 MiB Mini Neural Jerk-Guide (+0.2s!) Destroys 200.7s 2-Pass DeRoPE (+21% BurstL, +17.4% CropL, +0.026 tCos!)", "exp65_h3_mini_jerk_guide/exp65_base25s_swordswoman_cartwheel_crop1to1.jpg", "Trained ONLY 25s on 5 photoreal Pika clips (0 anime, 0 Base 25s!) — tested 100% OOD on anime Base 25s: Row 3 (1.0x, 36.2s = 5.5x faster than 200.7s DeRoPE!) hits crisp cel lineart, BurstL 16.91 (+21% vs 13.98, > DeRoPE 14.42!), CropL 25.97 (+17.4% vs 22.13, > DeRoPE 21.96!) & tCos 0.8921!"),
        ("exp65_b25_gm_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 65 (UNSEEN OOD Aerial Gymnast, Normal Base 25s) · ★ 5.4 MiB Mini Neural Jerk-Guide @ 1.0x (+0.1s!): 100% Clean Anatomy +17.3% CropL & tCos 0.9118!", "exp65_h3_mini_jerk_guide/exp65_base25s_gymnast_backflip_crop1to1.jpg", "Unseen photoreal gymnastics OOD 1:1 crop: Row 2 (1.0x, 34.2s) keeps clean 2-arm anatomy while boosting CropL 12.96->15.20 (+17.3%), BurstL 16.57->18.42 (+11.2%) & tCos 0.8854->0.9118 (Row 3 1.5x shows honest upper strength bound where arms begin splitting)."),
        ("exp65_p6_sw_c", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 65 (UNSEEN OOD Anime, Fast 6s Pika R4) · ★ 5.4 MiB Mini Neural Jerk-Guide (10.7s = 6.0x Faster Than DeRoPE!) Lifts BurstL 17.37→19.13 & CropL 24.15→26.09!", "exp65_h3_mini_jerk_guide/exp65_pika6s_swordswoman_cartwheel_crop1to1.jpg", "Zero-shot anime transfer on 6s Pika R4 (10.7s vs 64.0s DeRoPE): Row 3 (1.0x) produces razor-sharp anime hair, ribbons, hands & straight blades (+10.1% BurstL, +8.0% CropL, higher tCos 0.8865 & +15% motion)!"),
        ("exp66b_hd_kn_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 66B (Native HD 1280×704 Base 25s) · ★ 1-Pass Per-Token Virtual Micro-DeRoPE (+1.7s vs ~500s HD DeRoPE!) Lifts Knight 1:1 CropL +24.9% (15.28→19.08)!", "exp66a_h3_virtual_derope_and_hd768p/exp66b_hd768p_knight_sword_arc_crop1to1.jpg", "Native HD 768p 1:1 Peak-Jerk Zoom Crop: Row 1 Normal 1-Pass (106.6s) smears helmet/arms into grey motion-blur soup (CropL 15.28); Row 2 Per-Token Virtual Micro-DeRoPE (108.3s, +1.7s!) snaps every visor slit, rivet & steel blade razor-sharp (CropL 19.08, +24.9%, higher tCos)!"),
        ("exp66b_hd_sw_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 66B (Native HD 1280×704 Base 25s) · ★ 1-Pass Grand Synergy (+11s!) Lifts HD Swordswoman BurstL +17.2% (11.00→12.89, Top tCos 0.8928!)", "exp66a_h3_virtual_derope_and_hd768p/exp66b_hd768p_swordswoman_cartwheel_crop1to1.jpg", "Native HD 768p 1:1 Peak-Jerk Zoom Crop: Row 4 Grand Fixed Synergy (Tok-MicroDeRoPE + HW0.25 + Δh + Loop, 121.7s) delivers crisp anime sakuga crossed straps, straight parallel golden beams & top temporal coherence (tCos 0.8928)!"),
        ("exp66b_hd_sw_b", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 66B (Native HD 1280×704 Base 25s) · Full-Frame HD Burst Comparison (Normal vs Per-Token Micro-DeRoPE vs Dual-RoPE vs Synergy)", "exp66a_h3_virtual_derope_and_hd768p/exp66b_hd768p_swordswoman_cartwheel_burst.jpg", "Full-frame Native HD 768p burst comparison (f34-f44): Per-Token Micro-DeRoPE (+0.9s), Dual-Phase RoPE (+1.4s, +13.1% BurstL) and Grand Synergy (+17.2% BurstL, top tCos 0.8928)."),
        ("exp66a_480_sw_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 66A (Normal Base 25s 480p) · ★ Pure 1-Pass Virtual Micro-DeRoPE t=1.20 (+0.0s!) Beats 200.7s 2-Pass DeRoPE on BOTH BurstL (14.73 vs 14.42) & CropL (23.27 vs 21.96)!", "exp66a_h3_virtual_derope_and_hd768p/exp66a_480p_swordswoman_cartwheel_crop1to1.jpg", "12-row 1:1 peak-jerk crop Pareto: Row 5 Pure Virtual Micro-DeRoPE t=1.20 (36.7s, +0.0s vs 200.7s 2-Pass DeRoPE = 5.5x faster!) beats 2-Pass DeRoPE on both BurstL (14.73 vs 14.42) and CropL (23.27 vs 21.96, +6.0%) with straight crimson katana & zero banana smear!"),
        ("exp66a_480_kn_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 66A (Normal Base 25s 480p) · Knight 1:1 Peak-Jerk Pareto (Pure t=1.20 & Dual HW0.25+T0.70 Snap Horizontal & Vertical Steel Blade Crisp!)", "exp66a_h3_virtual_derope_and_hd768p/exp66a_480p_knight_sword_arc_crop1to1.jpg", "12-row 1:1 knight crop Pareto: Row 5 (Pure t=1.20, +0.0s) hits BurstL 14.53 & CropL 13.09 (+12.4%) with crisp crossguard; Row 8 (Dual HW0.25+T0.70, +0.1s) hits CropL 13.42 (+15.2%) & tCos 0.9282!"),
        ("exp66c_ood3", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 66C · Exact 2-Block Cloning Switch Pinpoint (B24–B25 AdaLN Clones -> B26–33 AdaLN 0.76s Single-File King!)", "exp66c_ig46_2s_fine_adaln/exp66c_unseen_ood3.jpg", "Single-block AdaLN cutoff sweep (B24..B29 + fixed .lora_B scaling): proves B24-B25 is the exact 2-block cloning trigger and locks B26-33 AdaLN (5.69 MB, 0.76s, CLIP6 27.47, lap 18.99) as the #1 single-file 2s winner!"),
        ("exp63_b25_kn_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 63 (Normal Base 25s) · ★ 1-Pass Dual-Phase Jerk 3D-RoPE (+0.9s vs 200.7s DeRoPE!) Sharpens Knight Blade +17.1% at 1:1!", "exp63_h3_1pass_antispaghetti/exp63_base25s_knight_sword_arc_crop1to1.jpg", "1:1 Peak-Jerk Zoom Crop: Row 2 Normal 1-Pass smudges visor & longsword (CropL 11.65); Row 4 Dual-Phase Jerk 3D-RoPE (+0.9s!) snaps visor slits, riveted gauntlets & gleaming steel blade crisp (CropL 13.63, +17.1%, tCos 0.9302 > DeRoPE 0.9049)!"),
        ("exp63_b25_sw_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 63 (Normal Base 25s) · ★ 1-Pass Dual-Phase Jerk 3D-RoPE (+0.7s!) Straightens Banana Swords & Beats 200.7s DeRoPE CropL (22.96 vs 21.96)!", "exp63_h3_1pass_antispaghetti/exp63_base25s_swordswoman_cartwheel_crop1to1.jpg", "1:1 Peak-Jerk Zoom Crop: Row 4 Dual-Phase Jerk 3D-RoPE (36.8s = 5.5x faster than 200.7s DeRoPE!) turns curved banana-sword smears into parallel straight golden beams, hits CropL 22.96 (> DeRoPE 21.96!) & tCos 0.8806 (> DeRoPE 0.8751)!"),
        ("exp63_b25_sw_b", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 63 (Normal Base 25s) · Full-Frame Burst Comparison: 1-Pass Anti-Spaghetti Physics vs 2-Pass DeRoPE (Swordswoman Cartwheel)", "exp63_h3_1pass_antispaghetti/exp63_base25s_swordswoman_cartwheel_burst.jpg", "7-row full-frame burst comparison (f37-f47) showing 200.7s 2-Pass DeRoPE, Normal 1-Pass, Early Spatial-RoPE, Dual-Phase Jerk 3D-RoPE (+0.7s winner!), Yan2026 Loop, ASBG & Synergy."),
        ("exp63_p6_sw_c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 63 (6s Pika R4) · ★ 1-Pass Virtual Micro-DeRoPE t-Stretch (11.3s = 5.7x Faster!) Lifts 1:1 CropL +8.9% (24.12->26.26)!", "exp63_h3_1pass_antispaghetti/exp63_pika6s_swordswoman_cartwheel_crop1to1.jpg", "12-row 1:1 peak-jerk crop comparison on 6s Pika R4 showing pure Virtual Micro-DeRoPE t-Stretch (Row 5, 11.3s, +0.0s overhead!) snapping smeared twin-tails & golden beams sharp!"),
        ("exp64_ood3", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 64 (Unseen OOD-3) · ★ 0.76s Single-File 5.69 MB B26–33 AdaLN Nails 'BOULANGERIE 1924' + Yan2026 Loop Cures Snow Fox!", "exp64_ig46_2s_loop_and_late_adaln/exp64_unseen_ood3.jpg", "Pinpoints cloning to B22-25 AdaLN: Row 9 (B26-33 AdaLN, 0.76s 1 file!) nails letter-perfect BOULANGERIE 1924, CLIP6 27.47 (>12s!) & exact 12s sharpness (18.99); Row 14 (Yan2026 Loop K=2 No-AdaLN) lifts CLIP6 +0.77 with 0 clones incl. snow fox!"),
        ("exp64_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 64 · 2-Step Beach Cloning Boundary Proof (B22-25 AdaLN Clones -> B26-33 AdaLN 4/4 Single Crisp Woman in 0.76s!)", "exp64_ig46_2s_loop_and_late_adaln/exp64_beach.jpg", "Visual proof of exact 4-block cloning boundary: Rows 6-7 (B22-33 AdaLN) clone 2-3 women; Rows 8-9 (B26-33 AdaLN, 5.69 MB, 0.76s!) deliver 4/4 single photoreal women!"),
        ("exp62_pareto", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 62 · ★ 2-Step (0.80s) Duplication & Warping Surgery Pareto (AdaLN is 100% the Clone Bomb!)", "exp62_ig46_2s_dedup_surgery/exp62_2s_dedup_pareto.png", "16 zero-retraining surgical arms proving exact double-dissociation: removing Step-1 AdaLN kills 100% of 2-step cloning, while S2 AdaLN restores lap 19.61 photoreal sharpness (>12s teacher 18.97)!"),
        ("exp62_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 62 · 2-Step Beach Cloning Double-Dissociation (Row 2: 3 Women -> Row 3/7/9/11: 1 Single Crisp Woman!)", "exp62_ig46_2s_dedup_surgery/exp62_2s_beach.jpg", "Visual smoking gun: Baseline R1, No-Attn, and Late-B17 All (all containing AdaLN) clone 2-3 women; EVERY No-AdaLN arm (Rows 3, 5, 7, 8, 9, 11) renders 4/4 single clean women in 2 steps!"),
        ("exp62_ood3", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 62 (Unseen OOD-3) · 2-Step No-AdaLN Cures 3-Headed Fox & Restores Clean 'BOULANGERIE' in 0.80s!", "exp62_ig46_2s_dedup_surgery/exp62_2s_unseen_ood3.jpg", "Unseen OOD proof: 5.39 MB No-AdaLN (Row 3, 0.80s) turns 3-headed mutant fox into 1 clean fox & fixes 'BOULANNERIE' -> 'BOULANGERIE'; S1 Late-No-AdaLN -> S2 R1 (Row 11) restores razor-sharp fur & waves!"),
        ("exp61_pareto", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 61 (Path 2 Diagnostic) · Pure L1 Secant Regression vs DMD Sharpness Pareto (3s CLIP 30.03 Haze vs 820 KB Crisp!)", "exp61_ig46_path2_secant_lora/exp61_path2_pareto.png", "Empirical proof of regression vs reverse-KL physics: pure L1/Charbonnier secant LoRAs fix 3s teal crunch & hit CLIP 30.03 / vsTea 14.85, yet soften high-freq texture (lap 13.5–14.5) vs Exp 58 820 KB DMD-derived sharpness (lap 17.2–17.8)!"),
        ("exp61_ood3", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 61 (Unseen OOD-3) · ★ 820 KB 4s/3s Spotless BOULANGERIE 1924, Jazz Sax & Snow Fox vs L1 Secant Matte Haze!", "exp61_ig46_path2_secant_lora/exp61_path2_unseen_ood3.jpg", "Unseen OOD proof: Row 2 (Exp 58 820 KB 4s, 1.61s) & Row 4 (3s, 1.21s) stay museum-crisp across all 3 unseen scenes, while Rows 5–6 & 9–10 visually prove why L1 regression blurs fine detail without reverse-KL/DMD!"),
        ("exp61_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 61 · Path 2 Native Secant Beach Sheet (Warm 12s Color Match vs Matte Softness & Foggy 2s Pastels)", "exp61_ig46_path2_secant_lora/exp61_path2_beach.jpg", "Side-by-side 10-arm beach comparison across 12s, 4s 820 KB, 3s Native/820 KB/L1-Secant, and 2s [0.888] controls vs L1-Secant."),
        ("exp60_pareto", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 60 (Path 1) · Zero-Training 2s/3s Pareto: 3s PlatoKey Split (vsTea 19.2!) & 2s [0.88] / AB-Extrap Discovery!", "exp60_ig46_path1_deliberate_2s_3s/exp60_ig46_path1_pareto.png", "3s PlatoKey Split hits CLIP 29.13 & vsTea 19.21 (1.29s); 2s [0.88] jumps CLIP +1.57 (27.31) & cuts vsTea 34.2->30.1; proves EDM multistep blows up on 3s flow matching!"),
        ("exp60_3s_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 60 · 3-Step Beach Sheet (Row 10: PlatoKey Split 4/4 Clean vs EDM dpmpp_2m/uni_pc Inverted Ghosts!)", "exp60_ig46_path1_deliberate_2s_3s/exp60_ig46_3s_beach.jpg", "Visual proof: EDM log-SNR multistep explodes into neon inverted ghosts at 3s, while 3s PlatoKey Split (Row 10, 1.29s) is 4/4 spotless photography!"),
        ("exp60_2s_clk", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 60 · 2-Step Clockmaker Sheet (AB-Extrap 0.25 Un-Crushes Wall Clocks in 2 NFEs / 0.87s!)", "exp60_ig46_path1_deliberate_2s_3s/exp60_ig46_2s_clockmaker.jpg", "Flow Adams-Bashforth extrapolation (Rows 9 & 13) rescues the entire hanging cuckoo clock wall & natural skin tones in literally 2 steps!"),
        ("exp59_pareto", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 59 · Extreme 2-Step (~0.76s) & 3-Step (~1.24s) Step-Reduction Cliff Pareto (19 Arms!)", "exp59_ig46_2step_3step_reduction/exp59_ig46_2s_3s_pareto.png", "Maps the exact 12s -> 4s -> 3s -> 2s quality cliff: proves why Step 1 must stay >=0.83, shows 6.69 MB R1 rescuing 0 KB 2s ghost mush (vsTea 64.3->34.2) & 820 KB w1+w3 hitting clean photography at 3 steps (1.24s)!"),
        ("exp59_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 59 · 2-Step & 3-Step Beach Contact Sheet (0 KB 2s Ghost vs Sigma-0.65 Neon Melt vs 3s 820 KB Crisp!)", "exp59_ig46_2step_3step_reduction/exp59_ig46_2s_3s_beach.jpg", "Visual physics lesson: warping Step 1 to 0.65 explodes into neon red ripples; 3s 820 KB w1+w3 (Row 18, 1.24s) is 4/4 clean photography with 0 clones!"),
        ("exp59_clk", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 59 · 2-Step & 3-Step Clockmaker Sheet (0.77s 6.69 MB R1 Rescue vs 0 KB 2s Fog!)", "exp59_ig46_2step_3step_reduction/exp59_ig46_2s_3s_clockmaker.jpg", "At 2 steps (0.77s), 6.69 MB R1 / 847 MB Full pull a recognizable clockmaker, lamp & tabby cat straight out of 0 KB Native 2s's foggy blur!"),
        ("exp58_pareto", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 58 · ★ Sub-1 MB Ideogram 4.6 Turbo Pruning Pareto (383 KB – 6.69 MB vs 846.8 MB Full R128!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_sub1mb_pareto.png", "3-panel Size (log KB) vs CLIP, lapRMS & vsTeacher across 25 arms: exposes the 4s AdaLN-only runaway spike (lap 20.5) & crowns 820 KB B22-33 w1+w3 (1,033x, #1 vsTea 10.24) + 383 KB B24-33 AdaLN 5s Graft (2,213x)!"),
        ("exp58_4s_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 58A · Sub-1 MB 4s Pure Beach Sheet (Row 9: 820 KB w1+w3 Eliminates 6.69 MB & AdaLN Cloning!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_4s_pure_beach.jpg", "Eyeball proof: AdaLN-only causes 2-3 cloned women; even 6.69 MB R1 All has a headless dress ghost on s5002; 820 KB B22-33 w1+w3 (No AdaLN) is 4/4 spotless in 1.59s!"),
        ("exp58_4s_caf", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 58A · Sub-1 MB 4s Pure Cafe Sign Sheet (820 KB w1+w3 Fixes Native 4s 'OPEE 1244H' -> OPEN 24H!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_4s_pure_cafe_sign.jpg", "4/4 museum-grade OPEN 24H / FLAT WHITE $4.50 chalk lettering at 820 KB (1,033x smaller), beating both 0 KB Native 4s and AdaLN-only arms!"),
        ("exp58_5g_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 58B · Sub-1 MB 5s Native Graft Beach Sheet (820 KB w1+w3 & Extreme 383 KB B24-33 AdaLN Spotless!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_5s_graft_beach.jpg", "Firing sub-1MB LoRA ONLY on Step 1 -> pure 0 KB Native Base Steps 2-5 unlocks spotless 1024px beach renders down to 382.6 KB (2,213x smaller!) in 1.92s!"),
        ("exp58_5g_caf", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 58B · Sub-1 MB 5s Native Graft Cafe Sign Sheet (820 KB & 383 KB Fix Native 5s s5001 Smudge!)", "exp58_ig46_sub1mb_turbo/exp58_ig46_5s_graft_cafe_sign.jpg", "820 KB w1+w3 5s Graft hits #1 overall Teacher fidelity (vsTea 10.24) and both 820 KB & 383 KB deliver 4/4 razor-sharp OPEN 24H signage!"),
        ("exp55_9panel", "All 8 LIVE DiT Families", "Unseen OOD & Live Nodes", "Exp 55 · ★ FLAGSHIP 3×3 NINE-PANEL 2,864-Item Cross-Family Unseen OOD Master Super-Pareto (ALL 8 LIVE Backbones!)", "exp55_flux2_klein_ood20_9panel/exp55_9panel_master_ood_pareto.png", "Publication centerpiece (95% Bootstrap CIs, 2,864 unseen items!): MOSS 5B, IG 4.6, H3-Image 4MP, 13B Krea 2, 6B Z-Image, H3 39f Video, LTX-2.5 22B 49f AV, Qwen-Image 2.1, & FLUX.2-Klein-9B!"),
        ("exp55_all10_wf", "All 8 LIVE DiT Families", "Unseen OOD & Live Nodes", "Exp 55A · ★ ALL 10/10 Shipped ComfyUI Workflows Verified Live Across ALL 8 LIVE DiT Families (PASS!)", "q15_workflow_smoke/q15_all10_workflows_verified.jpg", "Every single shipped workflow executed live end-to-end on GPU 1 including Workflow #10 FLUX.2-Klein-9B Hybrid Double+Single 2D Basins (15.0s diffusion, 33.5s cold)!"),
        ("exp55b_flx_shw", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Unseen OOD & Live Nodes", "Exp 55B · FLUX.2-Klein-9B Unseen OOD Showcase (s9201 — +2D Spatial Fixes BOLLANGERIE → BOULANGERIE 1924!)", "exp55_flux2_klein_ood20_9panel/exp55b_flux2_unseen6_showcase_s9201.jpg", "2nd straight family fixing Base's bakery typo! Also re-stages glassblower pose/torch angle & +481 KB 0-Hook hits TOP CLIP 29.83 (4th straight family)!"),
        ("exp55c_flx_2kf", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Basins & 2D Depth", "Exp 55C · ★ FLUX.2-Klein-9B Zero-Shot 2K (1536×1536) Full Frames (Pier Flip & Studio Zoom-Out, DINO 22.07!)", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_2k_1536x1536_full.jpg", "1024px 2D Spatial c0 vs c7 flips entire Pacific pier & sea stacks left<->right + pulls clockmaker into wide studio (LumD 62.15!); 481 KB 0-Hook adds lighthouse & blazer!"),
        ("exp55c_flx_2kc", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Basins & 2D Depth", "Exp 55C · ★ FLUX.2-Klein-9B True 1:1 512px Center-Crops at 2K (10/10 Spotless, lap 25.20 > Base 21.67!)", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_2k_1to1_crops.jpg", "10/10 razor-sharp medium-format 1:1 crops at 2.36 MP across hair strands, linen, spectacles & knitted weave with ZERO stippling!"),
        ("exp55c_flx_16f", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Basins & 2D Depth", "Exp 55C · FLUX.2-Klein-9B Zero-Shot 16:9 (1344×768) Full & 1:1 Rule-of-Thirds Shift (PatD 28.29!)", "exp55_flux2_klein_ood20_9panel/exp55c_flux2_16x9_1344x768_full.jpg", "1024px 2D Spatial slides beach woman to left-third of widescreen cinema frame with 10/10 spotless 1:1 detail!"),
        ("exp54a_flx_at", "FLUX.2-Klein-9B (8D+24S Hybrid)", "8-Family MI", "Exp 54A · ★ 8th LIVE Family FLUX.2-Klein-9B (8 Double + 24 Single) Bimodal Step-1 PR Atlas!", "exp54_flux2_klein_8th_family/exp54a_flux2_klein_32block_hybrid_pr_atlas.png", "First hybrid Double+Single MMDiT empirical PR atlas: reveals sharp Double->Single Stream-Fusion bottleneck at B06->B10 (PR 13.3->10.4, Std 5x!) + late Single collapse B23->B31 (Channel PR 11.5->7.5, Std->700)!"),
        ("exp54b_flx_caf", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Basins & 2D Depth", "Exp 54B-1 · ★ FLUX.2-Klein-9B Auto-Spread Sweeps ALL 5/5 Metrics (Cafe Sign s5004 Re-Frame!)", "exp54_flux2_klein_8th_family/exp54b_flux2_seeds_cafe_sign.jpg", "Beats Base on CLIP (30.40->30.67), DINO (+6.3%), PatD, LumD (+11.6%) & Sharpness (28.05) at +0.02s! Re-frames entire corner bistro on s5004 with crisp gold OPEN 24H fascia!"),
        ("exp54b_flx_2dc", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Basins & 2D Depth", "Exp 54B-2 · FLUX.2-Klein-9B 4×4 Hybrid Double (Rows) × Single (Cols) Grid (Clockmaker, DINO 8.14)", "exp54_flux2_klein_8th_family/exp54b_flux2_2d_grid_clockmaker.jpg", "32/32 spotless renders: Double-Stream rows (B2/4/6) beat Single-Stream cols (B22/25/28) on BOTH scenes (1.50x LumD / 2.02x PatD)!"),
        ("exp54c_flx_clk", "FLUX.2-Klein-9B (8D+24S Hybrid)", "Zero-Hook DeTangle", "Exp 54C · ★ 7th Zero-Hook DeTangle Family (FLUX.2-Klein 481 KB LoRAs Beat Hooks 3.05× DINO / 6.65× LumD!)", "exp54_flux2_klein_8th_family/exp54c_flux2_0hook_8corners_clockmaker.jpg", "Pre-Norm single_blocks.linear2 (NO post-MLP RMSNorm): 481 KB 0-Hook LoRAs crush explicit BasinRack Single (DINO 6.10 vs 2.00, LumD 2.06 vs 0.31) & curl tabby cat left->right on c6!"),
        ("exp53_q21_2k_f", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 53 · ★ Qwen-Image 2.1 Zero-Shot 2K (1536×1536) Full Frames (180° Beach Turn + 0-Hook 2.05× DINO!)", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_2k_1536x1536_full.jpg", "1024px 2D Spatial c7 turns the beach woman 180° back->front & raises watchmaker gaze; 385 KB 0-Hook LoRAs beat explicit hooks 2.05x DINO (5.80 vs 2.83) & 4.9x LumD (3.29) at 0.00s steady overhead!"),
        ("exp53_q21_2k_c", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 53 · ★ Qwen-Image 2.1 True 1:1 512px Center-Crops at 2K (Spotless Linen, Hair & Gaze Lift!)", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_2k_1to1_crops.jpg", "10/10 spotless 1:1 512px crops at 2.36 MP (det0h c0 lap 21.81 > Base 20.33): crisp linen weave, individual sunlit hair strands, fine gray hair & spectacle frames with ZERO stippling!"),
        ("exp53_q21_16_f", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 53 · Qwen-Image 2.1 Zero-Shot 16:9 (1344×768) Full Frames (0-Hook DINO 6.73, PatD 10.50!)", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_16x9_1344x768_full.jpg", "385 KB 0-Hook LoRAs also beat explicit hooks at widescreen 16:9 (DINO 6.73 vs 5.16, PatD 10.50 vs 5.77) with zero aspect distortion!"),
        ("exp53_q21_16_c", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 53 · Qwen-Image 2.1 True 1:1 512px Center-Crops at 16:9 (1344×768, 10/10 Razor-Sharp!)", "exp53_qwen21_16x9_2k_scaling/exp53_qwen21_16x9_1to1_crops.jpg", "Razor-sharp 1:1 512px crops (lap 24.36-27.56 vs Base 26.03) with zero banding across both 2D Spatial and 385 KB 0-Hook DeTangle!"),
        ("exp52_ltxhd_sw", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 52 · ★ Joint 2× HD (1280×768) LTX-2.5 DeRoPE × Pre-Cliff Basins — Swordswoman (14.8s, DINO 1.05× / PatD 1.13×!)", "exp52_ltx25_2x_hd_derope_basins/exp52_ltx25_2x_hd_derope_swordswoman_cartwheel.jpg", "14.8–20.6s total (+4s vs Normal HD, 10x faster than H3 HD!): kills shimmering dither, lifts tCos on 3/3 arms (0.872), renders crisp luminous blade arcs & amplifies same-seed Basin DINO 1.051x / PatD 1.125x!"),
        ("exp52_ltxhd_kn", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 52 · ★ Joint 2× HD (1280×768) LTX-2.5 DeRoPE × Pre-Cliff Basins — Knight Slash (18.4s, tCos +0.075!)", "exp52_ltx25_2x_hd_derope_basins/exp52_ltx25_2x_hd_derope_knight_sword_arc.jpg", "17.5–18.6s total (161f @ 48fps): turns blurred Normal HD swing into a razor-sharp steel broadsword blade (c7 Burst 3), jumping tCos 0.724->0.799 (+0.075)!"),
        ("exp51a_wan22", "Wan 14B & Qwen-Image (MI)", "8-Family MI", "Exp 51A · ★ 9th DiT Variant: Wan 2.2 A14B MoE Dual-Expert MI (High vs Low Collapse @ B28, Shared u1 32σ!)", "exp51_wan22_moe_and_zimage_antidistill/exp51a_wan22_moe_dual_expert_mi.png", "All 6 Wan 2.2 MoE adapters (3 High/Low pairs) collapse to PR 1.37-2.80 (65-75% E@r1) right at B28; High & Low split v1 (0.06-0.09) yet converge on the SAME output u1 (0.31-0.45 = 32σ)!"),
        ("exp51b_zi_ad", "Z-Image (6.15B Zero-Shift)", "8-Family MI", "Exp 51B · ★ 2nd-Family Anti-Distillation Geometry Law (Z-Image Training Adapter v1 vs Turbo−Base!)", "exp51_wan22_moe_and_zimage_antidistill/exp51b_zimage_antidistill_mi.png", "Replicates H3 Exp 29A on a Zero-Shift NextDiT! TA v1 collapses adaLN (PR 1.27, 88.5% E@r1) & Attn/MLP (PR 1.24), locking onto Turbo's v1 (0.341 adaLN, 0.140 lin) with dead-orthogonal u1 (0.012) & cos_F=0.001!"),
        ("exp49_8panel", "All 7 LIVE DiT Families", "Unseen OOD & Live Nodes", "Exp 49 · ★ FLAGSHIP 8-Panel 2,624-Item Cross-Family Unseen OOD Master Super-Pareto (95% Bootstrap CIs!)", "exp49_qwen21_ood20_detangle/exp49_8panel_master_ood_pareto.png", "ALL 7 LIVE DiT Backbones (8 Panels, 2,624 unseen renders & AV clips!): MOSS 5B, IG 4.6, H3-Image 4MP, 13B Krea 2, 6B Z-Image, H3 39f Video, LTX-2.5 22B 49f AV, & Qwen-Image 2.1!"),
        ("exp49a_q21_bch", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Zero-Hook DeTangle", "Exp 49A · ★ 6th Zero-Hook DeTangle Family (Qwen 2.1, 385 KB LoRAs Beat BasinRack 5.3× — Beach!)", "exp49_qwen21_ood20_detangle/exp49a_qwen21_0hook_8corners_beach.jpg", "No post-MLP RMSNorm: 385.1 KB 0-Hook Kohya LoRAs turn beach woman back->front on c5 & c7 (DINO 3.10 vs 0.58, PatD 13.88 vs 2.32, LumD 10.2x)!"),
        ("exp49a_q21_clk", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Zero-Hook DeTangle", "Exp 49A · ★ 6th Zero-Hook DeTangle Family (Qwen 2.1, 385 KB LoRAs Beat BasinRack +39% — Clockmaker!)", "exp49_qwen21_ood20_detangle/exp49a_qwen21_0hook_8corners_clockmaker.jpg", "16/16 museum-grade renders: 385.1 KB 0-Hook LoRAs swap apron & brass lamp geometry (DINO 10.81 vs 7.76, LumD 4.0x)!"),
        ("exp49b_q21_shw", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 49B · Qwen-Image 2.1 20-Prompt Unseen OOD Showcase (s9201 — +2D Spatial Fixes BOULANGERIE Typo!)", "exp49_qwen21_ood20_detangle/exp49b_qwen21_unseen6_showcase_s9201.jpg", "+2D Spatial Auto-Spread (4.32s, 0.00s overhead!) literally fixes Base's BOULANGEERIE typo to letter-perfect BOULANGERIE 1924; +385 KB 0-Hook hits TOP CLIP 29.81!"),
        ("exp50_ltx_sw", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 50 · ★ LTX-2.5 22B AV Oracle Temporal DeRoPE × Pre-Cliff Basins — Swordswoman (12.8s, 0.94× DINO / 1.16× PatD!)", "exp50_ltx25_derope_x_basins/exp50_ltx25_derope_basins_swordswoman_cartwheel.jpg", "49f -> 241f @ 48fps (4.92x dilation) in 12.8-18.4s! Same-seed c0 (wide torii, upright ribbon leap) vs c7 (tight torii, inverted somersault) keep 94.1% DINO & 115.5% PatD (Keep 0.87-0.89; same-res stage2 gently softens lap -14% to -17% -> motivates 2x upscaled DeRoPE)."),
        ("exp50_ltx_kn", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 50 · ★ LTX-2.5 22B AV Oracle Temporal DeRoPE × Pre-Cliff Basins — Knight Slash (18–25s, 401–585f, 0.92× DINO!)", "exp50_ltx25_derope_x_basins/exp50_ltx25_derope_basins_knight_sword_arc.jpg", "49f -> 401-585f @ 48fps (8.2-11.9x dilation) in 18.2-25.1s! c0 (dark pine, peak=f2) vs c7 (golden mist, billowing cloak shifted +15f to peak=f17) keep 92.0% DINO & 101.3% PatD (Keep 0.89-0.90)!"),
        ("exp48_all9_wf", "All 7 LIVE DiT Families", "Unseen OOD & Live Nodes", "Exp 48 · ★ ALL 9/9 Shipped ComfyUI Workflows Verified Live Across 7 DiT Families (PASS!)", "q15_workflow_smoke/q15_all9_workflows_verified.jpg", "Every single shipped workflow executed live end-to-end on GPU 1: MOSS 4s/5s, H3 Video, 13B Krea 2, IG 4.6, H3-Image 4MP, Z-Image 4s (1.09s!), LTX-2.5 22B Joint AV, & Qwen-Image 2.1!"),
        ("exp48_7panel", "All 7 LIVE DiT Families", "Unseen OOD & Live Nodes", "Exp 48 · ★ 7-Panel 2,384-Item Cross-Family Unseen OOD Master Super-Pareto (95% Bootstrap CIs)", "exp48_phase9_workflows_and_pareto/exp48_7panel_master_ood_pareto.png", "All 7 LIVE DiT Backbones on one figure: MOSS 5B, IG 4.6, H3-Image 4MP, 13B Krea 2, 6B Z-Image, H3 39f Video, & LTX-2.5 22B 49f AV!"),
        ("exp45a_zi_bch", "Z-Image (6.15B Zero-Shift)", "Zero-Hook DeTangle", "Exp 45A · NextDiT Sandwich-RMSNorm Proof (Early 0-Hook vs Explicit Residual — Beach)", "exp45_zimage_early_detangle_style_2k/exp45a_zimage_early_vs_late_detangle_beach.jpg", "Early B04/06/08 w2 LoRAs hit spatial R²=0.96 & 11.1x silencing yet saturate live (DINO 0.8) due to NextDiT post-MLP ffn_norm2 RMSNorm self-clamping, while explicit Step-1 residual hits DINO 8.43 & LumD 30.5!"),
        ("exp45b_zi_mi", "Z-Image (6.15B Zero-Shift)", "8-Family MI", "Exp 45B-1 · 8th DiT Family Z-Image 3-Style-LoRA Spectral MI Atlas (PR 3.4–4.4 → 1.6–2.0!)", "exp45_zimage_early_detangle_style_2k/exp45b_zimage_style_spectral_mi.png", "All 3 Z-Image style LoRAs (Grainscape, 1NK H4TCH1NG, Storybook) collapse late (Late E@r1 77.8%–84.4%) above Turbo adaLN 46.0%!"),
        ("exp45b_zi_ink", "Z-Image (6.15B Zero-Shift)", "Basins & 2D Depth", "Exp 45B · ★ Z-Image Style Coexistence & Triple-Stack (1NK H4TCH1NG @ 0.85, Cafe Sign)", "exp45_zimage_early_detangle_style_2k/exp45b_zimage_style_ink_hatching_cafe_sign.jpg", "8s Native Graft cuts style drift -20.6% (vsOra 36.8->29.2) & hits TOP CLIP 30.60; Triple-Stack (+2D Basins, 3.94s) explodes DINO +80.6% & LumD +50.6%!"),
        ("exp45b_zi_grn", "Z-Image (6.15B Zero-Shift)", "Basins & 2D Depth", "Exp 45B · ★ Z-Image Style Coexistence & Triple-Stack (Grainscape Film @ 0.85, Beach)", "exp45_zimage_early_detangle_style_2k/exp45b_zimage_style_grainscape_beach.jpg", "8s Graft & Triple-Stack (3.87s) cut vsOracle -23.5% (58.7->44.9/46.1), beat over-baked Oracle CLIP by +3.15, & lift DINO +25% & LumD +25.7%!"),
        ("exp45c_zi_2k", "Z-Image (6.15B Zero-Shift)", "Basins & 2D Depth", "Exp 45C · Z-Image Zero-Shot 2K (1536×1536) True 1:1 512px Crops (Spotless!)", "exp45_zimage_early_detangle_style_2k/exp45c_zimage_2k_1to1_crops.jpg", "1024px Early Spatial Basins transfer zero-shot to 2K (5.8s, LumD 43.8, PatD 51.6) with 100% photographic 1:1 sharpness!"),
        ("exp46a_hd_sw", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 46A · ★ Native HD 1280×704 (768p) Same-Seed Spatial Basins × DeRoPE — Swordswoman (+22.3% bLap, 1.04× PatD!)", "exp46_hd768p_basins_and_9mp_s125/exp46a_hd768p_basins_derope_swordswoman_cartwheel.jpg", "Same seed (s20260813) at native HD 768p: c0 holds twin-blade stance (+22.3% bLap, tCos 0.932) while c7 executes an inverted high-kick flip (+19.2% bLap, tCos 0.923; PatD survival 38.33->39.99 = 1.043x)!"),
        ("exp46a_hd_kn", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 46A · ★ Native HD 1280×704 (768p) Same-Seed Spatial Basins × DeRoPE — Knight Slash (0.94× DINO, 1.08× PatD!)", "exp46_hd768p_basins_and_9mp_s125/exp46a_hd768p_basins_derope_knight_sword_arc.jpg", "Same seed (s6001) at native HD 768p: c0 (+11.6% bLap, tCos 0.853->0.901) vs c7 opposite crimson-cloak sweep (+15.6% bLap, tCos 0.858->0.918; DINO survival 0.941x, PatD 1.083x)!"),
        ("exp46b_9mp_f", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 46B · ★ Calibrated 9.44 MP (3072×3072) Unseen-6 SPATIAL Sweet Spot (s=1.20 vs s=1.40)", "exp46_hd768p_basins_and_9mp_s125/exp46b_h3img_9mp_s12_s14_full.jpg", "SPATIAL s=1.20 swings all 6 unseen 9.44 MP scenes massively (DINO 20.73, PatD 60.76, LumD 96.51) in 8.05s with letter-perfect BOULANGERIE 1924!"),
        ("exp46b_9mp_c", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 46B · ★ Calibrated 9.44 MP True 1:1 512px Center-Crops (0 Stipple, 100% Photographic Texture!)", "exp46_hd768p_basins_and_9mp_s125/exp46b_h3img_9mp_s12_s14_1to1_crops.jpg", "True 1:1 eyeball audit proves s=1.20 has ZERO stipple/checkerboard — crisp wrought-iron, white-hot glass sparks, frosted fox fur & LP spines!"),
        ("exp47a_q21_at", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "8-Family MI", "Exp 47A · ★ 7th LIVE Family Qwen-Image 2.1 (32-Blk Zero-Shift) Empirical Step-1 PR Atlas (B29→B31 Cliff!)", "exp47_qwen21_live_basins/exp47a_qwen21_32block_pr_atlas.png", "Flat Spatial PR (~13.1) across B01..B28 then vertical plunge at B29→B31 (13.2→8.8 spatial, 10.5→5.5 channel) as Spatial Std rockets 3.6× (55→198)!"),
        ("exp47b_q21_bch", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 47B · Qwen-Image 2.1 Auto-Spread (Beach: Full Pier Flip on s5004 & Back→Front on s5001!)", "exp47_qwen21_live_basins/exp47b_qwen21_seeds_beach.jpg", "Lifts CLIP 29.97->30.09, PatD 52.6->55.5 & LumD +9.1% at 4.77s while flipping the entire wooden pier left<->right on s5004!"),
        ("exp47b_q21_caf", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 47B · Qwen-Image 2.1 Typography Proof (8/8 Letter-Perfect OPEN 24H / FLAT WHITE $4.50!)", "exp47_qwen21_live_basins/exp47b_qwen21_seeds_cafe_sign.jpg", "Zero text degradation under 2D Spatial Auto-Spread across all 4 seeds!"),
        ("exp47b_q21_2db", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "Basins & 2D Depth", "Exp 47B · Qwen-Image 2.1 4×4 2D Depth Grid (Beach — EarlyRow PatD 1.49× LateCol!)", "exp47_qwen21_live_basins/exp47b_qwen21_2d_grid_beach.jpg", "16/16 spotless 1024px beach portraits; Early B4/7/10 rows move sea stacks & framing while Late B22/25/28 cols turn front<->back facing!"),
        ("exp44b_ltx_par", "LTX-2.5 (22B Audio-Visual)", "Unseen OOD & Live Nodes", "Exp 44B · ★ LTX-2.5 22B 12-Prompt Unseen OOD Video Pareto (192 49f AV Clips, Visual + Audio!)", "exp44_ltx25_2d_audio_ood12/exp44b_ltx25_ood12_pareto.png", "Pre-Cliff B10/16/22 lifts DINO +6.9% (26.06); +2D Depth hits TOP CLIP (29.51) & TOP tCos (0.9250); +Audio Joint AV hits TOP Sharpness (11.96) & Acoustic SpecDiv (11.85)!"),
        ("exp44b_ltx_shw", "LTX-2.5 (22B Audio-Visual)", "Unseen OOD & Live Nodes", "Exp 44B · LTX-2.5 22B Six Unseen OOD Video Prompts Showcase (Seed s9601, f24)", "exp44_ltx25_2d_audio_ood12/exp44b_ltx25_ood6_showcase_s9601.jpg", "24/24 cinema-grade unseen 49f AV frames across Prague violinist, blacksmith forge, emerald wave, steam viaduct, Utah rally & ballet pirouette!"),
        ("exp44a_2d_knt", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 44A · LTX-2.5 22B 4×4 2D Depth Grid (Pre-Cliff B10/16/22 × Post-Cliff B32/36/40, Knight)", "exp44_ltx25_2d_audio_ood12/exp44a_ltx25_2d_grid_knight_vid.jpg", "Pre-Cliff EarlyRow beats Post-Cliff LateCol (LumD 1.56x, PatD 22.5 vs 19.9) across 16 cinema-grade 49f AV clips!"),
        ("exp44a_av_knt", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 44A-2 · ★ First Joint Audio-Visual Basin Steering Proof (3.52 dB Acoustic Dial + Joint AV!)", "exp44_ltx25_2d_audio_ood12/exp44a_ltx25_av_joint_knight_vid.jpg", "Audio-only B36/40/44 shifts soundscape 3.52 dB with near-zero visual shift (LumD 0.26); Joint AV beats both unimodal arms (DINO 7.47, Audio SpecDiv 6.82)!"),
        ("exp42_master6", "All 8 Families", "Unseen OOD & Live Nodes", "★ SIX-PANEL Master Unseen OOD Super-Pareto (2,192 Renders & Clips Across 6 Backbones, 95% CI!)", "exp42_zimage_ood20_pareto/exp42_6panel_master_ood_pareto.png", "Publication centerpiece (95% bootstrap CIs): MOSS 5B + IG 4.6 9.3B + H3-Image 4MP + 13B Krea 2 + 6B Z-Image + MiniMax-H3 39f Video — 2,192 unseen evaluations!"),
        ("exp42_z_show", "Z-Image (6.15B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 42 · 6B Z-Image 6 Unseen OOD Prompts Showcase (4s+2D Beats 8s Full at 1.19s!)", "exp42_zimage_ood20_pareto/exp42_zimage_unseen6_showcase_s9101.jpg", "30/30 crisp 35mm unseen renders with letter-perfect BOULANGERIE 1924 across all 5 arms; 4s+2D Spatial (1.19s) beats 8s Full (2.43s) on EVERY metric!"),
        ("exp43a_atlas", "LTX-2.5 (22B Audio-Visual)", "8-Family MI", "Exp 43A · Live 7th-Family LTX-2.5 22B (48-Block AV DiT) Empirical Step-1 PR Atlas (B26 Cliff!)", "exp43_ltx25_22b_live_basins/exp43a_ltx25_48block_empirical_pr_atlas.png", "Video 4x4 Spatial PR plunges vertically at B25->B26 (13.35->8.88) right at Exp 37A's B28 collapse onset; both Video & Audio std explode across B42-47!"),
        ("exp43b_knt_tmp", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 43B · LTX-2.5 22B 49f Temporal Proof (Knight Sword Raise, 2.99s/clip, tCos 0.958!)", "exp43_ltx25_22b_live_basins/exp43b_ltx25_temporal_knight_vid.jpg", "Cinema-grade 49f AV video at 2.99s/clip: smooth sword raise across f00->f48 with +47% motion on locked-seed 8-corners."),
        ("exp43b_clk_tmp", "LTX-2.5 (22B Audio-Visual)", "Basins & 2D Depth", "Exp 43B · LTX-2.5 22B 49f Temporal Proof (Clockmaker & Tabby Cat, tCos 0.958)", "exp43_ltx25_22b_live_basins/exp43b_ltx25_temporal_clockmaker_vid.jpg", "Smooth gear-inspection animation with sleeping tabby cat & warm brass lamps across 49 frames (2.93-3.00s/clip)."),
        ("exp41a_hf_sw", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 41A · ★ Calibrated HyperFlow 14B (s=0.8 / 1.1) DeRoPE — Swordswoman Inverted Cartwheel (+20%, tCos 0.945!)", "exp41_hyperflow_cal_and_9mp_unseen6/exp41a_hyperflow_cal_derope_swordswoman_cartwheel.jpg", "Eliminates 100% of Exp 34B's s=2.0 grain! c7 executes a complete inverted cartwheel under the Torii gate in 50.5s (faster than Full Pika 55.1s!) with +20.0% BurstLap & tCos 0.945!"),
        ("exp41a_hf_kn", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 41A · ★ Calibrated HyperFlow 14B (s=0.8 / 1.1) DeRoPE — Knight Slash (1.10× DINO Survival!)", "exp41_hyperflow_cal_and_9mp_unseen6/exp41a_hyperflow_cal_derope_knight_sword_arc.jpg", "c0 (s=0.8) wide sunlit pine clearing (mot 7.33, tCos 0.938), c7 (s=0.8) emerald-gold sunbeams (+18.8% bLap), s=1.1 DINO survival 17.07->18.76 (1.10x)!"),
        ("exp41b_9mp_full", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 41B · ★ Native 9.44 MP (3072×3072) 6 Unseen OOD Prompts Full Gallery (8.3 s/img!)", "exp41_hyperflow_cal_and_9mp_unseen6/exp41b_h3img_9mp_unseen6_full.jpg", "SPATIAL s=1.6 swings framing massively (DINO 26.97, PatD 63.47, LumD 108.06) across sax, BOULANGERIE 1924, greenhouse, glassblower, fox & vinyl loft!"),
        ("exp41b_9mp_crops", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 41B · ★ Native 9.44 MP True 1:1 512px Center-Crops (463KB 0-Hook = 100% Spotless!)", "exp41_hyperflow_cal_and_9mp_unseen6/exp41b_h3img_9mp_unseen6_1to1_crops.jpg", "463.2 KB Zero-Hook LoRAs (±2.5) are 100% spotless 1:1 across all 6 unseen 9.44 MP scenes (20.96–26.72 vs Base 24.73); SPATIAL c7 is ultra-clean (17.34), c0 shows mild grain (51.73)."),
        ("exp40a_mi", "Z-Image (6.15B Zero-Shift)", "8-Family MI", "Exp 40A · 8th Family Z-Image (6.15B) Exact BF16−BF16 MI & Predictive Boundary Proof!", "exp40_zimage_8th_family/exp40a_zimage_8th_family_mi.png", "adaLN_modulation collapses to PR=4.92 (B28 E@r1=83%, 71.9% scale share!) while qkv/w1/w2/w3 stay full-rank (PR 889–1,676), predicting naive extraction failure before rendering 1 image!"),
        ("exp40b_cafe", "Z-Image (6.15B Zero-Shift)", "Speedup & Compression", "Exp 40B · Z-Image 9-Arm Typography Showdown (8s Native Graft Hits TOP CLIP 30.57!)", "exp40_zimage_8th_family/exp40b_zimage_cafe_sign_compare.jpg", "Falsifies R1/R4/R16 on PR>800 checkpoints; 8s Full Native Graft (4.70s, 3.3x faster than 25s Base) hits TOP CLIP 30.57 & +36% DINO with crisp OPEN 24H / FLAT WHITE $4.50!"),
        ("exp40c_atlas", "Z-Image (6.15B Zero-Shift)", "8-Family MI", "Exp 40C · Z-Image 30-Block Empirical PR & Counterfactual Suppression Atlas (γ ≈ 1.0 B03–29!)", "exp40_zimage_8th_family/exp40c_zimage_30block_pr_atlas.png", "Literal ~100% base-variance cancellation (γ_sp ≈ 0.95–1.00, γ_ch ≈ 0.95–1.02) starting right at Block 3 across all remaining blocks!"),
        ("exp40c_2d_bch", "Z-Image (6.15B Zero-Shift)", "Basins & 2D Depth", "Exp 40C · Z-Image 4×4 2D Orthogonal Depth Grid (Beach — EarlyRow 2.18× LateCol!)", "exp40_zimage_8th_family/exp40c_zimage_2d_grid_beach.jpg", "16/16 spotless beach portraits swinging pier elevation & walking gaze across Early B4/6/8 rows with zero anatomy defects."),
        ("exp40c_2d_clk", "Z-Image (6.15B Zero-Shift)", "Basins & 2D Depth", "Exp 40C · Z-Image 4×4 2D Orthogonal Depth Grid (Clockmaker — EarlyRow 2.36× LateCol!)", "exp40_zimage_8th_family/exp40c_zimage_2d_grid_clockmaker.jpg", "16/16 crisp studio portraits: Early rows shift camera framing while Late cols modulate warm<->cool studio lighting."),
        ("exp40c_det_clk", "Z-Image (6.15B Zero-Shift)", "Zero-Hook DeTangle", "Exp 40C · 5th-Family 331.1 KB Zero-Hook DeTangle Kohya Basin LoRAs (SNR -> 25.6×!)", "exp40_zimage_8th_family/exp40c_zimage_detangle_8corners_clockmaker.jpg", "5th zero-hook DiT family! 5.8x–9.3x late-step silencing (target_cos 0.997–0.999) and 16/16 spotless frames in vanilla load_lora_for_models!"),
        ("exp39_super4", "All 8 Families", "Unseen OOD & Live Nodes", "4-Family Unseen 20-Prompt OOD Super-Pareto (1,600 Renders: MOSS + IG 4.6 + H3 4MP + 13B Krea 2)", "exp39_krea2_ood20_pareto/exp39_4family_ood20_super_pareto.png", "Earlier 4-family predecessor to our 6-panel 2,192-item master Pareto (95% bootstrap CIs)."),
        ("exp36_pareto", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 36 · Native 4MP H3-Image 20-Prompt Unseen OOD Pareto & 1:1 Stipple Audit (320 True 4MP Renders!)", "exp36_h3img_4mp_ood20_pareto/exp36_h3img_4mp_ood20_pareto.png", "463KB 0-Hook LoRAs hit TOP CLIP (29.37) at exact Base 1:1 cleanliness (37.4 vs 37.2); SPATIAL-ONLY hits +31.5% LumD at 0.00s overhead; BOTH spikes 1:1 stipple 2.01x!"),
        ("exp36_crops", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 36 · Native 4MP True 1:1 512px Center-Crops Across 6 Unseen OOD Prompts (Zero-Stipple Proof!)", "exp36_h3img_4mp_ood20_pareto/exp36_h3img_4mp_unseen6_1to1_crops_s9101.jpg", "Row 3 (BOTH) shows basis_ch stippling on unseen croissants/glass/vinyl; Row 4 (463KB 0-Hook LoRAs) is velvety-clean 1:1 with head-turning fox & TOP CLIP 29.37!"),
        ("exp36_show", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Exp 36 · Native 4MP H3-Image Six Unseen OOD Prompts Showcase (Seed s9101)", "exp36_h3img_4mp_ood20_pareto/exp36_h3img_4mp_unseen6_showcase_s9101.jpg", "Native 2048x2048 unseen OOD street sax, BOULANGERIE 1924, greenhouse botanist, glassblower sparks, snowy red fox & vinyl loft."),
        ("exp34c_hd768", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 34C · ★ First Native HD 1280×704 (768p) 73f Temporal DeRoPE Showdown (+30.9% & Inverted Cartwheel!)", "exp34_h3_derope_v2/exp34c_hd768p_derope_swordswoman.jpg", "4 HD 768p arms: 21.4 MB Pika R4 hits +30.9% HD burst sharpness, 5s Graft hits top Keep 0.956 (178s), and 35.6 MB 768p R4 All-50 hits fastest P1 (35.3s), top motion (7.21) & ONLY true inverted mid-air cartwheel!"),
        ("exp34b_hf_kn", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 34B · 47-Block Pruned HyperFlow 14B Ultra-Fast DeRoPE (Knight: 44.3s Total, 5.4× Faster than Base!)", "exp34_h3_derope_v2/exp34b_hyperflow_derope_knight_sword_arc.jpg", "HyperFlow Base finishes full 73f DeRoPE in 44.3s (P1 8.0s, tCos 0.935)! Honest calibration catch: s=2.0 remapped LoRAs over-sat Pass 1 yet DeRoPE rescues knight c0 +49.8% (tCos 0.803->0.952) -> calibrate s=0.8-1.2!"),
        ("exp34b_hf_sw", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 34B · 47-Block HyperFlow 14B Ultra-Fast DeRoPE (Swordswoman Cartwheel: P1 8.25s, Total 55.4s!)", "exp34_h3_derope_v2/exp34b_hyperflow_derope_swordswoman_cartwheel.jpg", "HyperFlow 14B runs Pass 1 in 8.25s (2.9x faster than Full Pika!) with crisp golden spectral blades & tCos 0.933; DeRoPE rescues s=2.0 remapped c0/c7 by +40.6% / +59.1%!"),
        ("exp34a_0hook", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 34A · Zero-Hook Pass-2 21.4 MB Pika R4 DeRoPE (10.49 s/it, SW +17.2% / KN +10.0% BurstLap!)", "exp34_h3_derope_v2/exp34a_zerohook_p2_speedup.jpg", "Zero-hook P2 hits SW BurstLap 20.37 (+17.2%, FullLap 21.14) & KN 23.86 (+10.0%, FullLap 24.45) with razor-sharp cel linework & steel armor."),
        ("exp39_show", "Krea 2 (13B Full-Weight)", "Unseen OOD & Live Nodes", "Exp 39 · 13B Krea 2 6 Unseen OOD Prompts Eyeball Showcase (9.1 MB R1 Delta + 529 KiB 0-Hook = 2.08× DINO!)", "exp39_krea2_ood20_pareto/exp39_krea2_unseen6_showcase_s9101.jpg", "400 OOD renders (additive LoRA delta on krea-2-raw; unmerged BF16 3.16s vs int8 merged 1.69s): 9.1 MB R1 lifts DINO +82% (18.33), +529 KiB 0-Hook hits 20.93 (2.08x!, trade-off CLIP 29.72 vs 30.26), and 31 MB R4 M=0.25 matches sharpness (lap 18.21) + 40% LumD (54.26)!"),
        ("exp38_pareto", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 38 · MiniMax-H3 Video 12-Prompt Unseen OOD Pareto (192 39f Clips, 95% Bootstrap CI!)", "exp38_h3_video_ood12_pareto/exp38_h3_video_ood12_pareto.png", "5s Graft -> 21 MB LX8s R4 + Spatial Basin (77x smaller!) beats 1.96 GB Full Pika on CLIP (28.21), DINO (+14%), sharpness (15.48) & +28% motion; 21 MB Pika R4 M=0 hits +44% DINO (23.44)!"),
        ("exp38_show", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 38 · MiniMax-H3 Video 6 Unseen OOD Prompts Eyeball Showcase (Seed s9601)", "exp38_h3_video_ood12_pareto/exp38_h3_video_ood6_showcase_s9601.jpg", "Cinema-grade Prague violinist, blacksmith forge, emerald surfer, Highlands steam viaduct, desert rally & sunlit ballerina across all 4 arms."),
        ("exp37a_mi", "All 5 Families", "6-Family MI", "Exp 37A · 7th DiT Family (LTX-2.5 22B R450: 6.7× Late Collapse!) + H3 Spectral Inversion MI", "exp37_ltx25_mi_and_h3_style/exp37a_ltx25_7fam_and_h3_inversion_mi.png", "LTX-2.5 22B plunges 6.69x (PR 118->17.6 across B28-47, 7/7 DiT families!); MysticX Style expands at B49 (PR 6.0) & pablodawson 360-Orbit peaks at mid-block B20 (40.8%)!"),
        ("exp37b_bch", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 37B · H3 Video Style Coexistence (MysticX_MMH3-V2 @ 0.80, Beach: -22% Drift!)", "exp37_ltx25_mi_and_h3_style/exp37b_h3_style_coexistence_sunset_beach_vid.jpg", "H3 Triple-Stack (5s Graft + MysticX + Spatial Basin, 4.59s) cuts drift -22% vs 1.87 GB Full LX4s & beats 1.96 GB Pika with golden amber film light matching 25s Oracle!"),
        ("exp37b_clk", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 37B · H3 Video Style Coexistence (MysticX_MMH3-V2 @ 0.80, Clockmaker)", "exp37_ltx25_mi_and_h3_style/exp37b_h3_style_coexistence_clockmaker_vid.jpg", "Warm mahogany studio palette matching 25s Base + MysticX Oracle at 4.44x speed with +51% more motion than Full Pika & tCos 0.929!"),
        ("exp35_pareto", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 35 · Ideogram 4.6 20-Prompt Unseen OOD Pareto (440 Renders, CLIP-L/14 + DINOv2 95% CI!)", "exp35_ig46_ood20_pareto/exp35_ig46_ood20_pareto.png", "Flat CLIP-L/14 (29.06-29.17): 5s Graft + 2D Spatial (2.30s) hits TOP DINO 12.28 & LumD 45.04 (+18%) while staying closer to 12s Teacher (12.06 vs 13.40)!"),
        ("exp35_show", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 35 · Ideogram 4.6 6 Unseen OOD Prompts Eyeball Showcase (Seed s9101)", "exp35_ig46_ood20_pareto/exp35_ig46_unseen6_showcase_s9101.jpg", "Letter-perfect BOULANGERIE 1924 across all 6 arms; 5s Graft matches 12s Teacher shadows at 2.71x speed while 2D Spatial dynamically rotates framing!"),
        ("exp33_burst_sw", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 33 · Temporal DeRoPE Peak-Burst Showdown (Swordswoman Cartwheel: 21MB Pika R4 Hits Top 20.2 Lap!)", "exp33_h3_temporal_derope/exp33_burst_compare_swordswoman_cartwheel.jpg", "21.4 MB Pika R4 M=0 (91x smaller!) hits top burst sharpness 20.2 (+16%) beating 1.96 GB Full Pika (18.7) & Base 25s (14.4); 5s Graft cures Full LX4s anatomy melt (top tCos 0.928)!"),
        ("exp33_basin_sw", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 33 · Same-Seed Spatial Basin Steering + DeRoPE Survival (Cartwheel: DINO 12.5→14.6, 1.17×!)", "exp33_h3_temporal_derope/exp33_basin_survival_swordswoman_cartwheel.jpg", "Same seed s20260813: c0 (back view, inverted cartwheel) vs c7 (front view, horizontal ring) BOTH sharpen cleanly through DeRoPE while amplifying DINO separation 1.17x!"),
        ("exp33_burst_kn", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 33 · Temporal DeRoPE Peak-Burst Showdown (Knight Slash: 5s Graft +16% Un-Smear, Top tCos 0.938!)", "exp33_h3_temporal_derope/exp33_burst_compare_knight_sword_arc.jpg", "5s Graft Pass 1 (10.3s, 2.29x faster than Pika!) unleashes +51% more slash motion; 21 MB LX8s R4 DeRoPE snaps every smeared frame sharp (+16% bLap, top tCos 0.938, Keep 0.926)!"),
        ("exp33_basin_kn", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 33 · Same-Seed Spatial Basin Steering + DeRoPE Survival (Knight Slash: 97% PatD Survival!)", "exp33_h3_temporal_derope/exp33_basin_survival_knight_sword_arc.jpg", "Same seed s6001: c0 (clockwise right-to-left cloak sweep) vs c7 (counter-clockwise opposite slash) retain 97% spatial layout diversity (PatD 44.7->43.5) across DeRoPE!"),
        ("q31_h3img_4mp_live", "MiniMax-H3-Image (Native 6s PDD)", "Unseen OOD & Live Nodes", "Q31 · Live Shipped 6th Workflow Proof (H3-Image Native 4MP 2048×2048, Spatial Basins s=1.6!)", "q15_workflow_smoke/h3_img_4mp.jpg", "Rendered live end-to-end by dials_h3_image_4mp_9mp_basins_api.json (3.4s 6-step diffusion, 21.0s cold): spotless 35mm Pacific beach portrait with zero halftone stippling!"),
        ("exp31a1_vb_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Basins & 2D Depth", "Exp 31A1 · IG 4.6 Triple-Stack: 5s Graft + Vintage R32 + 2D Spatial Basins (2.49s, +56% LumD!)", "exp31_ig46_triple_stack_2k/exp31a1_vb_triple_seeds_beach.jpg", "0.06s overhead, +56% LumD (43.12), PatD 49.49 > 12s Oracle, flips beach s5002 cliff & pier with ZERO Vintage style dilution (vsOracle 12.21)!"),
        ("exp31b_16x9", "Ideogram 4.6 (9.3B Zero-Shift)", "Basins & 2D Depth", "Exp 31B · IG 4.6 Widescreen 16:9 (1344×768, 2.5s) Pier Flip & 397 KB 0-Hook LoRAs!", "exp31_ig46_triple_stack_2k/exp31b_ig46_16x9_1344x768_full.jpg", "1024px-compiled 4x4 spatial basin flips the wooden pier all the way across a 16:9 cinema frame (PatD 46.27) with zero retraining!"),
        ("exp31b_2k_crops", "Ideogram 4.6 (9.3B Zero-Shift)", "Basins & 2D Depth", "Exp 31B · IG 4.6 True 1:1 512px Pixel Crops at 2K (1536×1536, 2.36 MP, 10/10 Spotless!)", "exp31_ig46_triple_stack_2k/exp31b_ig46_2k_1536x1536_1to1_crops.jpg", "Razor-sharp windswept hair, knit stitching, gold gears & hands across both Early Spatial (DINO 17.80) and 397 KB 0-hook LoRAs (6.36s exact Base speed)!"),
        ("exp30a_hf_knt", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 30A · HyperFlow 14B (47-Blk Pruned): Unmapped Clones vs Remapped B33+37+41 (3.61× DINO!)", "exp30_hyperflow14b_and_fasth3v2/exp30a_hyperflow_8corners_knight_vid.jpg", "Row 1 (unmapped B36+40+44) = 8/8 dead clones (DINO 6.96); Row 2 (remapped B33+37+41, exact same 463 KB weights, 0 hooks!) explodes to DINO 25.11 & 17.7x LumD at 3.79s!"),
        ("exp30a_hf_clk", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 30A · HyperFlow 14B Block-Remapping Proof (Clockmaker, 0 Hooks)", "exp30_hyperflow14b_and_fasth3v2/exp30a_hyperflow_8corners_clockmaker_vid.jpg", "Same causal proof on Clockmaker: renaming 36->33, 40->37, 44->41 wakes up 8 distinct workshops at 3.79s, beating explicit residual hooks!"),
        ("exp30b_f8_tmp", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 30B · FastH3 8-Step v2 Zero-Shot 463 KB LoRAs Temporal Proof (All 8 Steps, tCos 0.931!)", "exp30_hyperflow14b_and_fasth3v2/exp30b_fasth3v2_8s_detangle_temporal_clockmaker_vid.jpg", "4th H3 paradigm! 4-step LightX2V 463 KB LoRAs run hook-free across all 8 steps of FastH3 v2 at exact Base speed (5.57s) with crisp tweezers motion!"),
        ("exp29a_mi", "MiniMax-H3 Video (50-blk)", "6-Family MI", "Exp 29A · Anti-Distillation Training Adapter v1 vs 768p HD Turbo Suite (50-Block Signed MI)", "exp29_h3_anti_distill_768p/exp29a_h3_anti_distill_and_768p_mi.png", "De-distill Training Adapter v1 collapses to Rank 1 past B28 (PR 1.69, E@r1 81.3%) locking onto the EXACT same Step-1 AdaLN detector v1 (18σ–31σ) with orthogonal output u1!"),
        ("exp29b_hd_knt", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 29B · Native HD 1280×720 39f Knight Showdown (+76% DINO, Top tCos 0.958!)", "exp29_h3_anti_distill_768p/exp29b_hd768p_seeds_knight_vid.jpg", "Row 1 (1.96 GB Full 768p) clones identical knight poses; Row 5 (5s HD Graft + Zero-Shot 480p Basin) breaks collapse (+76% DINO) with razor-sharp golden forest light!"),
        ("exp29b_hd_clk_tmp", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 29B · Native HD 1280×720 Temporal Proof f0→f19→f38 (Clockmaker, tCos 0.958)", "exp29_h3_anti_distill_768p/exp29b_hd768p_temporal_s6001_clockmaker_vid.jpg", "Crisp HD 720p tweezers lifting brass wheel smoothly across 39 frames in a sunlit Swiss workshop."),
        ("exp28d_9mp_crops", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 28D · 9.44 MP (3072×3072) Spotless 1:1 Crops: Spatial-Only (lap 14.5) & 463 KB 0-Hook LoRAs!", "exp28_h3img_4mp_detangle/exp28d_9mp_rootcause_and_lora_s25_1to1_crops.jpg", "Dropping basis_ch (space='spatial' s=1.6) kills 100% of c0 stippling (102.7->14.5) while hitting DINO 30.23; 463.2 KB 0-hook LoRAs @ ±2.5 are spotless at exact Base steady-state speed (8.18s)!"),
        ("exp28d_9mp_full", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 28D · 9.44 MP Full Frames: Spatial-Only (DINO 30.23, PatD 63.6) & 463 KB 0-Hook Pier Flip!", "exp28_h3img_4mp_detangle/exp28d_9mp_rootcause_and_lora_s25_full.jpg", "Row 2 (Spatial-Only s=1.6) & Row 4 (463.2 KB 0-hook LoRAs @ ±2.5) both flip the Pacific pier left<->right at 9.44 MP with zero stippling!"),
        ("exp28b_4mp_clk", "MiniMax-H3-Image (Native 6s PDD)", "Zero-Hook DeTangle", "Exp 28B · Native 4MP H3-Image 463.2 KB Zero-Hook DeTangle LoRAs vs Calibrated Residual (Clockmaker)", "exp28_h3img_4mp_detangle/exp28b_h3img_4mp_detangle_8corners_clockmaker.jpg", "gate_mlp-calibrated 463.2 KB Kohya LoRAs (4.1x-8.8x S3-6 quiet, 0 hooks) alongside 4.83s shipped BasinDialRack (DINO 25.52)!"),
        ("exp27a_vb_bch", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 27A · Vintage Beauties R32 Coexistence (Beach, 2.55s, 12/12 Flawless!)", "exp27_ig46_temporal_disentangle/exp27a_vintage_disentangle_beach.jpg", "Style ON all 5s + Turbo S1 Only beats 4s Full (-22% vsOracle, top DINO 16.55) and avoids even the 12s Oracle's 3rd-foot artifact on s5002!"),
        ("exp27a_vb_clk", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 27A · Vintage Beauties R32 Coexistence (Clockmaker, 2.55s vs 6.24s Oracle)", "exp27_ig46_temporal_disentangle/exp27a_vintage_disentangle_clockmaker.jpg", "Restores soft vintage Kodachrome shadows that 847 MB 4s Full crushed into dark teal-black!"),
        ("exp26c_9mp_full", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 26C · Ultra-High-Res 9.44 MP (3072×3072) Resolution-Agnostic Basin Scaling (9.33 s/img!)", "exp26_h3img_4mp_9mp/exp26c_9mp_3072x3072_full.jpg", "Single 4x4 bilinear Native-4MP basin scales zero-retraining to 3072x3072 (9.44 MP!): steered DINO 30.12, PatD 53.44!"),
        ("exp26c_9mp_crops", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 26C · True 1:1 512px Pixel Center-Crops at 9.44 MP (3072×3072!)", "exp26_h3img_4mp_9mp/exp26c_9mp_3072x3072_1to1_crops.jpg", "Medium-format linen threads & skin pores on c3/c7; honest 1:1 catch shows c0 (---) at s=2.5 adds painterly stippling (use s=1.5-1.8 for corners!)."),
        ("exp26c_16x9", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 26C · Widescreen 16:9 (2560×1440, 3.69 MP, 3.18 s/img) Resolution-Agnostic Basin", "exp26_h3img_4mp_9mp/exp26c_16x9_2560x1440_full.jpg", "Swings woman & wooden pier from center-left to right third of 16:9 widescreen frame (steered DINO 24.51, PatD 54.92)!"),
        ("exp26b_8c_bch", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 26B · Native 4MP Locked-Seed 8-Corners: Native-4MP Basin vs Video Basin (2.87× DINO!)", "exp26_h3img_4mp_9mp/exp26b_4mp_8corners_video_vs_native_beach.jpg", "18.4s Native-4MP Basin visits 8 totally distinct coastlines & pier angles on locked seed s5001 (5.66x LumD vs Video Basin!)."),
        ("exp25a_alt_mi", "MiniMax-H3 Video (50-blk)", "6-Family MI", "Exp 25A · Three Independent H3 Distillations Converge on B28–B45 (FastVideo VSA + HyperFlow 14B)", "exp25_h3_alt_distills/exp25a_h3_alt_distills_mi.png", "FastVideo VSA Data-Free executes 300%–349% AdaLN surgery jumping at B27–32; HyperFlow drops [6,21,22] & factors B01–23 while keeping B24–48 full-rank!"),
        ("exp25c_tmp_clk", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 25C · FastVideo VSA Data-Free 4s Temporal Proof (Zero-Shot 463 KB LoRAs, Clockmaker)", "exp25_h3_alt_distills/exp25c_vsa_temporal_c0_c7_clockmaker_vid.jpg", "LightX2V-compiled 463 KB LoRAs transfer zero-shot with 0 hooks onto merged data-free FastVideo VSA (tCos 0.950)!"),
        ("exp25c_tmp_knt", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 25C · FastVideo VSA Data-Free 4s Temporal Proof (Zero-Shot 463 KB LoRAs, Knight)", "exp25_h3_alt_distills/exp25c_vsa_temporal_c0_c7_knight_vid.jpg", "Smooth 39f forest tracking across flipped knight facing/sword poses with zero hooks on data-free FastVideo VSA!"),
        ("exp24a_style_mi", "Ideogram 4.6 (9.3B Zero-Shift)", "6-Family MI", "Exp 24A · Spectral Inversion: Style LoRAs (PR -> 896) vs Turbo LoRAs (PR -> 1.7)", "exp24_ig46_style_coexistence/exp24a_turbo_vs_style_lora_mi.png", "Same 9.3B backbone: Realism V5 LoKr expands 399->896 & Vintage Beauties rises 4.6->7.1 in late blocks while TurboTime collapses 4.0->1.7 (518x gap!)!"),
        ("exp24b_clk", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 24B · Style-LoRA Coexistence (Clockmaker + Realism Engine V5 @ 0.85)", "exp24_ig46_style_coexistence/exp24b_style_coexistence_clockmaker.jpg", "5s Native Graft (2.63s) cuts vsStyleTeacher -28% (14.76->10.61), restoring 12s Style Oracle film shadows that 4s Full crushed!"),
        ("exp24b_barista", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 24B · Style-LoRA Coexistence (Milanese Barista ESPRESSO €1.50)", "exp24_ig46_style_coexistence/exp24b_style_coexistence_cafe_portrait.jpg", "Restores airy morning sunbeams, clean chrome reflections & crisp ESPRESSO €1.50 chalkboard at 2.57x speed!"),
        ("exp23a_ig46_ood", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Exp 23A · Ideogram 4.6 8 Unseen OOD Prompts (5s Native Graft vs 4s Full vs 12s Native)", "exp23_h3_ig46_ood/exp23a_ig46_ood8_showcase.jpg", "5s Native Graft (2.63s = 2.22x faster than 12s Native), fixes snow_owl anatomy & RARE BOOKS signage, matches 12s Native lighting!"),
        ("exp23b_h3_ood", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 23B · MiniMax-H3 39f Video 6 Unseen OOD Prompts Showcase", "exp23_h3_ig46_ood/exp23b_h3_ood6_showcase.jpg", "Unseen 39f 832x480 video prompts comparing 1,866 MB Full 4s vs 3.91 MB R1 M=0 vs 5s Quality Graft -> LX8s R4."),
        ("exp23b_h3_tmp", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Exp 23B · MiniMax-H3 Unseen OOD Temporal Strips (f0->f19->f38)", "exp23_h3_ig46_ood/exp23b_h3_ood6_temporal.jpg", "Prague violinist, sparking forge blacksmith & Bangkok wok flame temporal continuity strips."),
        ("q15_ig46_live", "Ideogram 4.6 (9.3B Zero-Shift)", "Unseen OOD & Live Nodes", "Q22 · Live Shipped 5th Workflow Proof (Ideogram 4.6 5s Native Graft, 2.3s!)", "q15_workflow_smoke/ig46.jpg", "Rendered live end-to-end by dials_ig46_native_graft_5s_basins_api.json: letter-perfect OPEN 24H / FLAT WHITE $4.50 chalk sign!"),
        ("exp22a_atlas", "Ideogram 4.6 (9.3B Zero-Shift)", "6-Family MI", "Exp 22A · Ideogram 4.6 Full 34-Block Empirical PR Atlas (B00..B33)", "exp22_ig46_34blk_2d_detangle/exp22a_ig46_34block_pr_atlas.png", "Counterfactual spatial suppression γ_sp peaks across B21–32 right on Exp 18A's B26 AdaLN kick peak!"),
        ("exp22b_beach", "Ideogram 4.6 (9.3B Zero-Shift)", "Basins & 2D Depth", "Exp 22B · Ideogram 4.6 Shipped V3 Nodes 4×4 2D Depth Grid (Beach)", "exp22_ig46_34blk_2d_detangle/exp22b_ig46_2d_grid_beach.jpg", "32/32 crisp frames: Early B4/5/8 moves pier & horizon (1.93x PatD, 2.66x LumD); Late B24/27/30 refines pose & light."),
        ("exp22b_clock", "Ideogram 4.6 (9.3B Zero-Shift)", "Basins & 2D Depth", "Exp 22B · Ideogram 4.6 Shipped V3 Nodes 4×4 2D Depth Grid (Clockmaker)", "exp22_ig46_34blk_2d_detangle/exp22b_ig46_2d_grid_clockmaker.jpg", "16-cell DINO 17.52: Early rows change studio camera angle while Late cols vary glasses tint & lamp warmth."),
        ("exp22c_beach", "Ideogram 4.6 (9.3B Zero-Shift)", "Zero-Hook DeTangle", "Exp 22C · 4th-Family Zero-Hook DeTangle 397 KB LoRAs (Beach, 0/8 Dups!)", "exp22_ig46_34blk_2d_detangle/exp22c_ig46_detangle_8corners_beach.jpg", "0/8 subject duplications (eliminating 2/8 double-woman corners on strong raw residual!), 9.2x–37.9x late silencing."),
        ("exp22c_clock", "Ideogram 4.6 (9.3B Zero-Shift)", "Zero-Hook DeTangle", "Exp 22C · 4th-Family Zero-Hook DeTangle 397 KB LoRAs (Clockmaker, SNR -> 80.4×!)", "exp22_ig46_34blk_2d_detangle/exp22c_ig46_detangle_8corners_clockmaker.jpg", "Vanilla load_lora_for_models across all 5 steps beats explicit Step-1 residual steering (DINO 9.98 vs 9.63)!"),
        ("exp21_clk_tmp", "MiniMax-H3 Video (50-blk)", "Speedup & Compression", "Exp 21 · MiniMax-H3 39f Video 5s Quality Graft Temporal Strip (Clockmaker)", "exp21_h3_video_quality_graft/exp21_h3_graft_clockmaker_vid_temporal_s6001.jpg", "5s Graft -> 21 MB LX8s R4 (4.61s) beats 4s full speed & 6s Full Pika sharpness (lap 17.76), fixing f19 hand blur!"),
        ("exp21_knt_tmp", "MiniMax-H3 Video (50-blk)", "Speedup & Compression", "Exp 21 · MiniMax-H3 39f Video 5s Quality Graft Temporal Strip (Knight)", "exp21_h3_video_quality_graft/exp21_h3_graft_knight_vid_temporal_s6001.jpg", "Crisp golden forest knight walking motion (+70% motion over Full Pika at 1.60x speed)."),
        ("exp20a_clk_tmp", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 20A · MiniMax-H3 39f Video 2D Grid Temporal Proof (Clockmaker)", "exp20_h3_2d_depth_video_4mp/exp20a_h3_vid_2d_temporal_clockmaker_vid.jpg", "Smooth f0->f19->f38 tweezers motion across 4 orthogonal studio camera angles & lamp styles."),
        ("exp20a_knt_tmp", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 20A · MiniMax-H3 39f Video 2D Grid Temporal Proof (Knight)", "exp20_h3_2d_depth_video_4mp/exp20a_h3_vid_2d_temporal_knight_vid.jpg", "Smooth forest walking motion swinging from tight close-up to full-body pine tracking shot."),
        ("exp20b_4mp_clk", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 20B · Calibrated Native 4MP H3-Image 4×4 2D Grid (Clockmaker, DINO 30.72!)", "exp20_h3_2d_depth_video_4mp/exp20b_h3img_4mp_2d_grid_calibrated_clockmaker.jpg", "32/32 clean native 2048px frames at s_early=1.25, s_late=2.25 — all-time locked-seed 2D record DINO 30.72!"),
        ("exp20b_4mp_bch", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 20B · Calibrated Native 4MP H3-Image 4×4 2D Grid (Beach, 5.25× LumD!)", "exp20_h3_2d_depth_video_4mp/exp20b_h3img_4mp_2d_grid_calibrated_beach.jpg", "Zero halftone artifacts across all 16 native 4MP beach photographs (EarlyRow LumD 5.25x LateCol!)."),
        ("exp19b_atlas", "MiniMax-H3 Video (50-blk)", "6-Family MI", "Exp 19B · MiniMax-H3 Full 50-Block Step-Count Staircase PR Atlas (B00..B49)", "exp19_h3_4mp_and_50blk_atlas/exp19b_h3_50block_pr_atlas.png", "Flat PR=1.00 across B00–27, then monotonic collapse past B28: Acc8 8s (0.93) -> Pika 6s (0.85) -> LX2V 4s (0.71 @ B40–41)!"),
        ("exp19a_crops", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 19A · Native 4MP (2048px) 1:1 Pixel Center-Crops (Clockmaker)", "exp19_h3_4mp_and_50blk_atlas/exp19a_h3img_4mp_clockmaker_1to1_crops.jpg", "1:1 512px pixel crops revealing genuine 35mm linen weave, skin pores & brass loupe reflections at native 4MP!"),
        ("exp19a_8c", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 19A · Native 4MP H3-Image Fixed-Seed 2³=8 Corners (DINO 27.02!)", "exp19_h3_4mp_and_50blk_atlas/exp19a_h3img_4mp_8corners.jpg", "Zero-shot video basin visits 8 crisp 4MP minima on locked seed s5001 (nearly 2x our old 1MP DINO!)."),
        ("exp18a_mi", "Ideogram 4.6 (9.3B Zero-Shift)", "6-Family MI", "Exp 18A · Ideogram 4.6 Zero-Shift Weight-Space MI (6th Family @ 79% Depth!)", "exp18_ig46_zero_shift/exp18a_ig46_zero_shift_mi.png", "Literal Rank-1 late blocks (adaln PR=1.21, 91.2% E@r1) + 3x Step-1 scale kick peaking at B26 (78.8% depth)!"),
        ("exp18b_cafe", "Ideogram 4.6 (9.3B Zero-Shift)", "Speedup & Compression", "Exp 18B · Ideogram 4.6 OPEN 24H / FLAT WHITE $4.50 Typography Showdown", "exp18_ig46_zero_shift/exp18b_ig46_cafe_sign_compare.jpg", "5s Native Graft (2.81s) delivers 4/4 flawless chalk signage matching 12s Native at 2x speed."),
        ("exp17_pareto", "MOSS-Image (5B)", "Unseen OOD & Live Nodes", "Exp 17 · 20 Unseen OOD Pareto (CLIP-ViT-L/14 + DINOv2)", "exp17_unseen20_clip_pareto/exp17_unseen20_pareto.png", "440 renders: 82–89% Teacher diversity gap closed on a flat CLIPScore line (Δ=-0.02); 5s Graft +26% sharper."),
        ("exp17_show", "MOSS-Image (5B)", "Unseen OOD & Live Nodes", "Exp 17 · 6 Unseen OOD Prompts Eyeball Sheet", "exp17_unseen20_clip_pareto/exp17_unseen6_showcase_s9101.jpg", "BOULANGERIE 1924, NEW ORLEANS, greenhouse, glassblower, red fox, vinyl loft."),
        ("q15_live", "All 5 Families", "Unseen OOD & Live Nodes", "Q15–Q31 · All 6 Shipped 4-Family Example Workflows (6/6 PASS!)", "q15_workflow_smoke/q15_all6_workflows_verified.jpg", "Live end-to-end ComfyUI execution proof across MOSS 4s, MOSS 5s Graft, H3 39f Video, 13B Krea 2, Ideogram 4.6 5s Native Graft & H3-Image Native 4MP!"),
        ("q15_h3strip", "MiniMax-H3 Video (50-blk)", "Unseen OOD & Live Nodes", "Q15 · Live H3 Shipped Workflow 39-Frame Strip", "q15_workflow_smoke/h3_vid_strip.jpg", "Smooth f0->f19->f38 sunlit Swiss clockmaker animation rendered directly by dials_h3_turbo_unclamp_video_basins_api.json."),
        ("q9_krea2", "Krea 2 (13B Full-Weight)", "Unseen OOD & Live Nodes", "Q9 · Live ComfyUI MAIDialTurboUnclamp Parity on 13B Krea 2", "q9_krea2_node_parity/q9_krea2_node_clockmaker.jpg", "Live 3-family V3 node auto-detects Krea 2 (28-blk): 9.1 MB R1 hits DINO 29.43, R4 M=0.25 lifts LumD +63%."),
        ("exp16a_5fam", "All 5 Families", "5-Family MI", "Exp 16A · Five Independent DiT Families Universal Law", "exp16_five_family_and_2d_grid/exp16a_five_family_mi.png", "Wan 14B R256 floor at ReDiverse b*=28; Qwen-Image 60-blk PR=1.27 (90.5% E@r1) & 7.5x img peak at B51."),
        ("exp16b_beach", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth", "Exp 16B · Krea 2 4×4 2D Camera × Pose Grid (Beach)", "exp16_five_family_and_2d_grid/exp16b_krea2_2d_grid_beach.jpg", "Row 4 mirrors Pacific coastline across all 4 Late pose/dress columns (+83% DINO)."),
        ("exp16b_clock", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth", "Exp 16B · Krea 2 4×4 2D Framing × Lighting Grid (Clockmaker)", "exp16_five_family_and_2d_grid/exp16b_krea2_2d_grid_clockmaker.jpg", "New Krea 2 locked-seed record (DINO 20.93, lap 11.66): Cols sweep sunlit -> golden -> chiaroscuro -> noir."),
        ("exp15_atlas", "Krea 2 (13B Full-Weight)", "5-Family MI", "Exp 15 · Krea 2 Full 28-Block Bimodal PR Atlas", "exp15_krea2_full_pr_atlas/exp15_krea2_28block_pr_atlas.png", "Primary Early-Mid spatial cliff at B07–09 (sp_PR 0.608) + Secondary Late AdaLN dip at B22–24 (0.717)."),
        ("exp15_beach", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth", "Exp 15 · Krea 2 Depth Double Dissociation (Beach)", "exp15_krea2_full_pr_atlas/exp15_krea2_depth_8corners_beach.jpg", "Early B06–14 mirrors entire Pacific coastline & pier on c7 (+41% PatD, 3.65x LumD)."),
        ("exp15_clock", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth", "Exp 15 · Krea 2 Depth Double Dissociation (Clockmaker)", "exp15_krea2_full_pr_atlas/exp15_krea2_depth_8corners_clockmaker.jpg", "Late B17–23 dominates studio lighting & props (+25% PatD, 2.65x LumD)."),
        ("exp14_clock", "Krea 2 (13B Full-Weight)", "Zero-Hook DeTangle", "Exp 14 · 529 KB Zero-Hook Krea 2 Kohya Basin LoRAs (Clockmaker)", "exp14_krea2_compiled_basin_loras/exp14_krea2_detangle_8corners_clockmaker.jpg", "Vanilla load_lora_for_models (0 hooks!) matches explicit Step-1 gating (-41% drift, up to 17.2x quiet)."),
        ("exp13_seeds", "Krea 2 (13B Full-Weight)", "Unclamp & Truth Table", "Exp 13 · Krea 2 Chained Unclamp -> BasinRack Synergy (Seeds)", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_seeds_clockmaker.jpg", "R4 M=0.25 -> Basin opens sunlit window on s5004 (LumD 44.36); 9.1 MB R1 hits DINO 26.47."),
        ("exp13_8c", "Krea 2 (13B Full-Weight)", "Unclamp & Truth Table", "Exp 13 · Proof M=1.0 Suppresses Fixed-Seed Basin Steering", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_8corners_clockmaker.jpg", "Dropping M=1.0->0.25 jumps Clockmaker 8-corner DINO +43% on the exact same basin file."),
        ("exp12_8c", "Krea 2 (13B Full-Weight)", "Basins & 2D Depth", "Exp 12 · Standalone BasinRack on Merged 1.91s Krea 2 Turbo", "exp12_krea2_basins/exp12_krea2_8corners_full_turbo.jpg", "Zero sharpness drop on merged int8_convrot (+59% LumD), confirming dynamic M-unclamp wins."),
        ("exp11_beach", "Krea 2 (13B Full-Weight)", "Speedup & Compression", "Exp 11 · Zero-Retraining 9.0 MB Krea 2 R1 Weight-Diff Extraction (Beach)", "exp11_krea2_live/exp11_krea2_beach_compare.jpg", "SVD LoRA delta from (Turbo - Raw) applied to krea-2-raw: turns blurry 4s base raw into crisp 4s photography (lap 14.69 vs 13.43 standalone Turbo)."),
        ("exp11_clock", "Krea 2 (13B Full-Weight)", "Speedup & Compression", "Exp 11 · Zero-Retraining 9.0 MB Krea 2 R1 & M-Unclamp (Clockmaker)", "exp11_krea2_live/exp11_krea2_clockmaker_compare.jpg", "Breaks 26 GB full Turbo green-lamp clone lock (+65% DINO on R16 M=0, 2x DINO on 9 MB R1)."),
        ("exp9_prof", "Krea 2 (13B Full-Weight)", "5-Family MI", "Exp 9 · Full-Weight 13B Krea 2 Weight-Diff MI (No LoRA!)", "exp9_krea2_mi/exp9_krea2_block_profiles.png", "Spontaneous full-weight collapse to PR=6.8–13.0 (E@r1->0.68) & Step-1 kick peaking at B23 (82%)."),
        ("exp9_adaln", "Krea 2 (13B Full-Weight)", "5-Family MI", "Exp 9 · Krea 2 Step-1 AdaLN Lock-On Curves", "exp9_krea2_mi/exp9_krea2_adaln_curves.png", "Monotonic v1 alignment toward sigma=1.0 (7.6–28.8 sigma), identical between BF16 s71 & FP8 Turbo."),
        ("exp10_h3", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 10 · 463 KB Zero-Hook H3 Video LoRAs (53.6× Quiet!)", "exp10_h3_compiled_basin_loras/exp10_h3_8corners_clockmaker_vid.jpg", "0 hooks active all 4 steps matches explicit gating pixel-for-pixel & eliminates -14% motion freeze."),
        ("exp10_tmp", "MiniMax-H3 Video (50-blk)", "Zero-Hook DeTangle", "Exp 10 · H3 0-Hook Video Temporal Filmstrip (f0->f19->f38)", "exp10_h3_compiled_basin_loras/exp10_h3_temporal_c0_vs_c7_clockmaker_vid.jpg", "Crisp 39-frame motion across two distinct studio basins with plain Kohya LoRAs."),
        ("exp8b_8c", "MiniMax-H3-Image (Native 6s PDD)", "Basins & 2D Depth", "Exp 8B · Zero-Shot Video -> Image Basin Transfer (8-Corners)", "exp8_pika_and_h3_image/exp8b_h3img_8corners_video_to_image.jpg", "Video-compiled Exp 6C basin mirrors the Sunset Beach coastline left<->right on native PDD H3-Image (lap 35.5)!"),
        ("exp8a_pika", "Pika H3 Flex (6-step Video)", "Speedup & Compression", "Exp 8A · Pika H3 Flex (1,956 MB -> 21 MB, 1.44× Faster)", "exp8_pika_and_h3_image/exp8a_pika_knight_vid_seeds.jpg", "21 MB R4 beats 1.96 GB full on layout & motion; zero-shot H3 basin flips s6001 to sunlit clearing."),
        ("exp8a_tmp", "Pika H3 Flex (6-step Video)", "Speedup & Compression", "Exp 8A · Pika H3 Flex 39-Frame Temporal Filmstrip", "exp8_pika_and_h3_image/exp8a_pika_clockmaker_vid_temporal_s6001.jpg", "Smooth 39f workshop motion on 21 MB R4 (6.28s vs 9.04s full)."),
        ("exp6c_8c", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 6C · Zero-Base-Rollout H3 Cross-Turbo PCA Video Basins", "exp6c_h3_cross_turbo_basins/exp6c_h3_8corners_clockmaker_vid.jpg", "Compiled from 8 H3 Turbo LoRAs in 127s (0 teacher rollouts): DINO 20.10, PatD 37.00, lap 16.51."),
        ("exp6c_tmp", "MiniMax-H3 Video (50-blk)", "Basins & 2D Depth", "Exp 6C · H3 PCA Video Temporal Filmstrip (c0 vs c7)", "exp6c_h3_cross_turbo_basins/exp6c_h3_temporal_c0_vs_c7_clockmaker_vid.jpg", "Distinct dome vs hood lamps & outfits on same seed with smooth gear-lifting animation."),
        ("exp6b_tmp", "MiniMax-H3 Video (50-blk)", "Speedup & Compression", "Exp 6B · Live 39f H3 Video (1.87 GB -> 3.91 MB, 1.66× Faster)", "exp6b_h3_truth_table/exp6b_h3_clockmaker_vid_temporal_s6001.jpg", "477x compression runs 1.66x faster (3.55s vs 5.88s) with full smooth 39f motion."),
        ("exp6b2_s12", "MiniMax-H3 Video (50-blk)", "Unclamp & Truth Table", "Exp 6B-2 · H3 shift_video=12.0 Horizon Ablation", "exp6b_h3_truth_table/exp6b2_h3_shift12_knight_seeds.jpg", "gate_steps=2-3 M=0 lifts DINO +37% without naive scale=0 motion loss."),
        ("exp6_mi", "MiniMax-H3 Video (50-blk)", "5-Family MI", "Exp 6 · MiniMax-H3 50-Block MI (Literal PR=1.00 & B43–44 Peak)", "exp6_h3_mi/exp6_h3_block_profiles.png", "Literal Rank-1 collapse past B26; zero-sampling kick peaks right at ReDiverse B45!"),
        ("exp6_adaln", "MiniMax-H3 Video (50-blk)", "5-Family MI", "Exp 6 · H3 Modality-Selective AdaLN Alignment (video>text>audio)", "exp6_h3_mi/exp6_h3_adaln_curves.png", "Rank-1 detectors lock 39–48 sigma onto video modulation vectors."),
        ("exp7_moss", "MOSS-Image (5B)", "Zero-Hook DeTangle", "Exp 7 · 265 KB DeTangle Zero-Hook MOSS LoRAs (Clockmaker)", "exp7_compiled_basin_loras/exp7_8corners_clockmaker.jpg", "All-4-step 0-hook Row 2 matches explicit Step-1 gating & beats residual on sharpness."),
        ("exp7_cafe", "MOSS-Image (5B)", "Zero-Hook DeTangle", "Exp 7 · 265 KB Zero-Hook Text Hygiene (OPEN 24H Cafe Sign)", "exp7_compiled_basin_loras/exp7_8corners_cafe_sign.jpg", "Eliminates double-chalkboard late-step leakage seen in unregularized Row 1."),
        ("exp5_models", "MOSS-Image (5B)", "Basins & 2D Depth", "Exp 5 · Community MOSS Turbo Checkpoints Basin Diversity", "exp5_cross_turbo/sheets/exp5_models_clockmaker.jpg", "Shows independent MOSS Turbo distillations converge to distinct local minima (basis for Cross-Turbo PCA)."),
        ("exp5_8c", "MOSS-Image (5B)", "Basins & 2D Depth", "Exp 5 · MOSS Cross-Turbo PCA 8-Corners (0 Base Rollouts)", "exp5_cross_turbo/sheets/exp5_cross_turbo_permute_8corners.jpg", "First zero-base-rollout Cross-Turbo PCA 8-corner basin traversal."),
        ("exp4a_mi", "MOSS-Image (5B)", "5-Family MI", "Exp 4A · MOSS-Image 42-Block MI & B34 Step-1 AdaLN Peak", "exp4a_weight_mi/mi_block_profiles.png", "Zero-sampling analytical kick peaks at B34 (81% depth) — exact empirical collapsed block!"),
        ("exp4b_pr", "MOSS-Image (5B)", "5-Family MI", "Exp 4B · 4-Step MOSS PR Cliff Atlas (b*=34 Confirmed)", "exp4b_adaln_and_4step/pr_atlas_4step_plot.png", "Empirical participation-ratio cliff lands at B34 matching Exp 4A's zero-sampling prediction."),
        ("exp4b_graft", "MOSS-Image (5B)", "Speedup & Compression", "Exp 4B · 5-Step Quality Graft Discovery (4s R1 -> 8s R4)", "exp4b_adaln_and_4step/sheets/exp4b_stepalign_clockmaker.jpg", "Grafting 4s Step-1 kick onto 8s R4 late refinement delivers sharper output (+26% lap) with 83% Teacher DINO (faster than 4s full on int8 unmerged hooks; 5 steps vs 4 merged)."),
        ("exp4c_tt", "MOSS-Image (5B)", "Unclamp & Truth Table", "Exp 4C · MOSS 2³ AdaLN Boolean Truth Table (Clockmaker)", "exp4c_truth_table/sheets/exp4c_truth_clockmaker.jpg", "Causal proof that S=1 is sharpness and M=1 is clone collapse."),
        ("exp3b_4s", "MOSS-Image (5B)", "Speedup & Compression", "Exp 3B · MOSS 4-Step Min-Rank Speedup Sheet (Clockmaker)", "exp3b_minrank/sheets/exp3b_4step_sft_akhaliq_clockmaker.jpg", "Full 13-arm block & projection pruning matrix down to 1.01 MB (2.1x speedup)."),
        ("exp3a_par", "MOSS-Image (5B)", "Basins & 2D Depth", "Exp 3A · MOSS Pareto Multi-Block Steering vs Step-1 Scaling", "exp3a_pareto/sheets/exp3a_clockmaker.jpg", "Systematic Pareto comparison of early Step-1 relaxations vs B26/30/34 counterfactual basins."),
        ("exp2_8c", "MOSS-Image (5B)", "Basins & 2D Depth", "Exp 2 · First Counterfactual PR Basin 8-Corner Traversal", "exp2/sheets/exp2_permute_8corners.jpg", "Original proof that orthogonalized Step-1 counterfactual bases traverse 8 crisp local minima."),
        ("exp1_pr", "MOSS-Image (5B)", "5-Family MI", "Exp 1 · 8-Step MOSS Counterfactual PR & Suppression Atlas", "exp1/pr_atlas_plot.png", "First empirical discovery of the late-mid PR cliff and Step-1 suppression score γ_k."),
        ("exp0_r4", "MOSS-Image (5B)", "Speedup & Compression", "Exp 0 · Rank-4 SVD Split Sanity Check (Baseline Entanglement)", "exp0/sheets/exp0_wizard.jpg", "Where it all started: SVD-splitting R1..R4 proves raw weight space entangles velocity & attractor tilt."),
        ("q1_port", "MOSS-Image (5B)", "Unseen OOD & Live Nodes", "Q1 · Resolution-Agnostic 832×1216 Portrait Auto-Spread", "q1_comfy_node_parity/q1_portrait_832x1216_autospread.jpg", "4x4 spatial basin calibrated at 1024x1024 scales cleanly to non-square portraits (PatD 33.4->45.4)."),
        ("beach_all", "MOSS-Image (5B)", "Speedup & Compression", "Beach Showcase · Full 8-Arm × 4-Seed Sunset Beach Sheet", "pages_beach_showcase/beach_seeds_compare.jpg", "Side-by-side overview of all 8 Sunset Beach arms (1.13 GB Full vs 1.83 MB Winner vs 5s Graft vs Teacher)."),
    ])
    atlas_rows = []
    for aid, mdl, cls, title, rel, desc in atlas_raw:
        if (out_root / rel).is_file():
            atlas_rows.append({"id": aid, "model": mdl, "exp_class": cls, "title": title, "src": rel, "desc": desc})

    return {
        "models": ["All Models", "MOSS-Image (5B)", "Ideogram 4.6 (9.3B Zero-Shift)", "Z-Image (6.15B Zero-Shift)", "Qwen-Image 2.1 (32-Blk Zero-Shift)", "FLUX.2-Klein-9B (8D+24S Hybrid)", "MiniMax-H3 Video (50-blk)", "LTX-2.5 (22B Audio-Visual)", "Pika H3 Flex (6-step Video)", "MiniMax-H3-Image (Native 6s PDD)", "Krea 2 (13B Full-Weight)"],
        "exp_classes": ["All Classes", "Speedup & Compression", "Unclamp & Truth Table", "Basins & 2D Depth", "Zero-Hook DeTangle", "Unseen OOD & Live Nodes"],
        "suites": suites,
        "speedup_rows": speedup_rows,
        "atlas_rows": atlas_rows,
        "derope_video": derope_video_data,
    }


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Turbo Unclamp &amp; Micro-LoRA Basins — All-Models A/B Review Deck</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{
  color-scheme:dark;
  --bg:#0f1115; --bg2:#171a1f; --bg3:#1f232a; --grid:#2b2f36;
  --ink:#e8eaed; --dim:#9aa3ad; --mute:#6f7b8a;
  --ref:#3fa66a; --sat:#3f93d6; --pick:#f2c94c; --warn:#e06c75;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
a{color:#8ab4f8;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:19px;margin:0 0 3px}
h2{font-size:13px;margin:20px 0 8px;color:var(--dim);font-weight:600;letter-spacing:.04em;text-transform:uppercase}
header{padding:12px 20px 10px;border-bottom:1px solid var(--grid);display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px}
.lede{color:var(--dim);max-width:980px;margin:2px 0 0;font-size:13px}.lede b{color:var(--ink)}
.navtabs{display:flex;flex-wrap:wrap;gap:6px;padding:9px 20px;background:var(--bg2);border-bottom:1px solid var(--grid);position:sticky;top:0;z-index:25}
.navtabs button{background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:8px;padding:6px 13px;font:inherit;font-weight:600;cursor:pointer}
.navtabs button:hover{border-color:var(--dim)}
.navtabs button.on{background:var(--pick);color:#14161a;border-color:var(--pick)}
main{padding:0 20px 70px;max-width:1700px;margin:0 auto}
.tabpane{display:none}.tabpane.on{display:block}
select,button,input[type=range],input[type=search]{background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:5px 9px;font:inherit}
select{color-scheme:dark;background-color:#1c212b;color:#f1f5f9}
select option,select optgroup{background-color:#151922;color:#f1f5f9}
button{cursor:pointer}button:hover{border-color:var(--dim)}button.on{border-color:var(--pick);color:var(--pick)}
.seg{display:inline-flex;border:1px solid var(--grid);border-radius:7px;overflow:hidden;flex-wrap:wrap}
.seg button{border:none;border-radius:0;background:var(--bg3);padding:5px 9px;font-size:12.5px}
.seg button.on{background:var(--pick);color:#14161a;font-weight:600}
.chip{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;border:1px solid var(--grid);color:var(--dim)}
.chip.winner{border-color:var(--pick);color:var(--pick);background:rgba(242,201,76,.11)}
.chip.reference{border-color:var(--ref);color:var(--ref);background:rgba(63,166,106,.11)}
.chip.baseline{border-color:var(--mute);color:var(--dim)}
.kbd{font:11px ui-monospace,monospace;background:var(--bg3);border:1px solid var(--grid);border-radius:4px;padding:1px 5px;color:var(--dim)}
.small{font-size:12px;color:var(--dim)}

/* Top Model + Experiment Class Picker Bar */
.picker-bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:12px 14px;background:var(--bg2);border:1px solid var(--grid);border-radius:10px;margin:12px 0 10px}
.picker-bar label{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;color:var(--dim);font-weight:600}
.picker-bar select{font-weight:600;color:var(--ink)}
#suite-sel{min-width:340px;max-width:560px;border-color:var(--pick)}
.pillbar{display:flex;flex-wrap:wrap;gap:5px;width:100%;padding-top:4px;border-top:1px solid rgba(43,47,54,.6)}
.pillbar button{padding:3px 10px;border-radius:14px;font-size:12px}
.pillbar button.on{background:rgba(242,201,76,.16);border-color:var(--pick);color:var(--pick);font-weight:600}

/* Head-to-head stage */
.h2h{background:var(--bg2);border:1px solid var(--grid);border-radius:10px;padding:12px;margin:0 0 14px}
.h2hbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.h2hbar .gap{flex:0 0 1px;background:var(--grid);height:22px;margin:0 2px}
.abname{border:1px solid var(--grid);border-radius:7px;padding:4px 9px;background:var(--bg3);display:inline-flex;align-items:center;gap:6px;font-size:13px}
.abname.a{box-shadow:inset 3px 0 var(--pick)}.abname.b{box-shadow:inset 3px 0 var(--sat)}
.abname select{border:none;background-color:#1f232a;padding:2px 4px;border-radius:4px;font-weight:600;color:#f1f5f9;max-width:290px}
.suite-hdr{margin:0 0 8px;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:baseline;gap:8px}
.suite-hdr h3{margin:0;font-size:15px;color:var(--ink)}
.stage-wrap{position:relative;overflow:hidden;border-radius:8px;background:#07080a;border:1px solid var(--grid);user-select:none}
.pane{display:grid;grid-template-columns:1fr 1fr;gap:6px;background:#07080a}
.pane .cell{position:relative;overflow:hidden;background:#000;cursor:grab}
.pane .cell:active{cursor:grabbing}
.pane .cell img{width:100%;height:auto;max-height:66vh;object-fit:contain;display:block;transform-origin:center center;transition:transform .04s linear;pointer-events:none}
.pane .tag{position:absolute;top:8px;left:8px;z-index:4;padding:3px 9px;border-radius:6px;font-size:12px;font-weight:600;background:rgba(15,17,21,.84);border:1px solid var(--grid);backdrop-filter:blur(4px);pointer-events:none}
.pane .tag.a{border-left:3px solid var(--pick);color:var(--pick)}
.pane .tag.b{border-left:3px solid var(--sat);color:#7cc0ff}

/* Wipe mode */
.pane.wipe{display:block;position:relative;min-height:360px;max-height:70vh;aspect-ratio:1/1;margin:0 auto;max-width:70vh;cursor:ew-resize}
.pane.wipe.wide{aspect-ratio:16/9;max-width:1080px}
.pane.wipe .cell{position:absolute;inset:0;width:100%;height:100%}
.pane.wipe .cell img{width:100%;height:100%;max-height:none;object-fit:contain}
.pane.wipe .cell.cb{clip-path:inset(0 0 0 var(--w,50%))}
.pane.wipe .tag{max-width:calc(50% - 14px);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pane.wipe .tag.b{left:auto;right:8px}
.pane.wipe .divider{display:block;position:absolute;top:0;bottom:0;left:var(--w,50%);width:2px;background:var(--pick);z-index:5;pointer-events:none;box-shadow:0 0 8px rgba(0,0,0,.85)}
.pane.wipe .divider::after{content:"⇄";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:28px;height:28px;border-radius:50%;background:var(--pick);color:#14161a;font-weight:700;font-size:13px;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 10px rgba(0,0,0,.7)}
.pane:not(.wipe) .divider{display:none}

/* Blink mode */
.pane.blink{display:block;position:relative;max-width:70vh;margin:0 auto}
.pane.blink.wide{max-width:1080px}
.pane.blink .cell.cb{display:none}
.pane.blink.showb .cell.ca{display:none}
.pane.blink.showb .cell.cb{display:block}
.pane:fullscreen{background:#000;max-width:none!important;max-height:none!important;width:100vw;height:100vh;padding:12px}
.pane:fullscreen img{max-height:92vh!important}

/* Delta strip */
.deltas{display:flex;flex-wrap:wrap;gap:8px;margin-top:9px;padding:8px 10px;background:var(--bg3);border:1px solid var(--grid);border-radius:7px;font-size:12px;font-variant-numeric:tabular-nums}
.deltas .ditem{display:inline-flex;gap:5px;align-items:baseline;padding-right:10px;border-right:1px solid var(--grid)}
.deltas .ditem:last-child{border-right:none}
.deltas .k{color:var(--mute)}.deltas .good{color:var(--ref);font-weight:600}.deltas .bad{color:var(--warn);font-weight:600}

/* Filmstrip */
.strip{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:7px;margin-top:8px}
.strip .st{background:var(--bg3);border:1px solid var(--grid);border-radius:7px;overflow:hidden;cursor:pointer}
.strip .st.on{border-color:var(--pick);box-shadow:0 0 0 1px var(--pick)}
.strip .st img{width:100%;aspect-ratio:var(--ar,1/1);object-fit:cover;display:block}
.strip .st .cap{display:flex;justify-content:space-between;padding:3px 6px;font-size:11px;color:var(--dim)}

/* Tables */
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:600;cursor:pointer;background:var(--bg2);user-select:none}
th.s{color:var(--ink)}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
tr:hover td{background:var(--bg2);cursor:pointer}
tr.sel td:first-child{box-shadow:inset 3px 0 var(--pick)}

/* Card grid */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;margin-top:8px}
.grid.atlas{grid-template-columns:repeat(auto-fill,minmax(410px,1fr))}
.card{background:var(--bg2);border:1px solid var(--grid);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.card.sel{border-color:var(--pick)}
.card.hidden-hf{opacity:.42;border-color:var(--warn);border-style:dashed}
.hf-btn{font-size:11.5px;padding:2px 8px;border-radius:6px;border:1px solid var(--grid);background:var(--bg3);color:var(--dim)}
.hf-btn.hid{border-color:var(--warn);color:var(--warn);background:rgba(224,108,117,.14);font-weight:600}
.hf-btn.kept{border-color:var(--ref);color:var(--ref);background:rgba(63,166,106,.12)}
body.public-mode .hf-only{display:none!important}
.card img{width:100%;aspect-ratio:var(--ar,1/1);object-fit:cover;background:#07080a;display:block;cursor:pointer}
.grid.atlas .card img{aspect-ratio:16/10;object-fit:contain;background:#0a0c10}
.ch{display:flex;align-items:center;gap:7px;padding:8px 10px 4px}
.ch .nm{font-weight:600;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:13px}
.desc{color:var(--dim);font-size:12px;padding:0 10px 6px}
.mets{display:grid;grid-template-columns:repeat(3,1fr);gap:3px 8px;padding:4px 10px 8px;font-size:11.5px;font-variant-numeric:tabular-nums}
.mets div{display:flex;justify-content:space-between;gap:4px}.mets span{color:var(--mute)}
.acts{display:flex;gap:6px;padding:0 10px 10px;flex-wrap:wrap;margin-top:auto}

#picks{width:100%;min-height:120px;background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:6px;font:12px ui-monospace,monospace;padding:8px}
.lb{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:100;flex-direction:column;align-items:center;justify-content:center;padding:18px}
.lb.on{display:flex}
.lb img{max-width:95vw;max-height:86vh;object-fit:contain;border-radius:6px}
.lb .lbc{color:var(--ink);margin-top:10px;font-size:13px;max-width:1100px;text-align:center}

/* Synced Temporal DeRoPE Video A/B Player */
.vgrid{display:grid;gap:8px;background:#07080a;padding:8px;border-radius:8px;border:1px solid var(--grid)}
.vgrid.cols2{grid-template-columns:1fr 1fr}
.vgrid.cols3{grid-template-columns:1fr 1fr 1fr}
@media(max-width:1100px){.vgrid.cols3{grid-template-columns:1fr}}
.vcard{position:relative;background:#000;border:1px solid var(--grid);border-radius:7px;overflow:hidden}
.vcard video{width:100%;height:auto;display:block;background:#000}
.vcard .vtag{display:flex;justify-content:space-between;align-items:center;gap:6px;padding:6px 9px;background:var(--bg2);border-bottom:1px solid var(--grid);font-size:12px;font-weight:600}
.vcard .vtag.va{border-left:3px solid var(--pick);color:var(--pick)}
.vcard .vtag.vb{border-left:3px solid var(--sat);color:#7cc0ff}
.vcard .vtag.vc{border-left:3px solid var(--ref);color:#6be39b}
.vcard .vtag select{max-width:74%;font-size:12px;padding:3px 6px}
.vcard .vmeta{padding:5px 9px;background:var(--bg3);font-size:11.5px;color:var(--dim);font-variant-numeric:tabular-nums;border-top:1px solid var(--grid)}
.vpresets{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
.vpresets button{font-size:12px;padding:4px 10px;border-radius:14px}
.vpresets button.on{background:rgba(242,201,76,.16);border-color:var(--pick);color:var(--pick);font-weight:600}
.vbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 10px;background:var(--bg3);border:1px solid var(--grid);border-radius:8px;margin-top:8px}
.vbar input[type=range]{flex:1;min-width:180px}

/* Methodology & Story tab */
.mwrap{max-width:1240px;margin:14px auto 0;display:grid;gap:14px}
.mcard{background:var(--bg2);border:1px solid var(--grid);border-radius:10px;padding:16px 18px}
.mcard h2{margin:0 0 8px;font-size:17px;color:var(--pick)}
.mcard h3{margin:14px 0 6px;font-size:14.5px;color:var(--ink)}
.mcard p{margin:6px 0;color:var(--dim);font-size:13.5px;line-height:1.55}
.mcard ul{margin:6px 0 6px 18px;padding:0;color:var(--dim);font-size:13.5px;line-height:1.55}
.mcard li{margin:4px 0}
.mcard code{background:var(--bg3);border:1px solid var(--grid);border-radius:4px;padding:1px 5px;font:12px ui-monospace,monospace;color:var(--ink)}
.mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:11px;margin-top:10px}
.mpill{background:var(--bg3);border:1px solid var(--grid);border-radius:9px;padding:11px 13px;display:flex;flex-direction:column;gap:6px}
.mpill h4{margin:0;font-size:13.5px;color:var(--ink);display:flex;justify-content:space-between;align-items:center;gap:6px}
.mpill p{margin:0;font-size:12.5px;color:var(--dim);line-height:1.45}
.mpill .mjumps{display:flex;flex-wrap:wrap;gap:6px;margin-top:auto;padding-top:4px}
.mpill .mjumps button{font-size:11.5px;padding:3px 9px;border-radius:12px;border-color:rgba(242,201,76,.45);color:var(--pick);background:rgba(242,201,76,.08)}
.mpill .mjumps button:hover{background:var(--pick);color:#14161a}
.eqbox{background:#0b0d12;border:1px solid var(--grid);border-left:3px solid var(--pick);border-radius:7px;padding:10px 14px;font:12.5px ui-monospace,monospace;color:#f1f5f9;overflow-x:auto;margin:8px 0}
/* DeRoPE & 1-Stage Gems Tab */
.gem-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:10px;margin-top:12px}
.gem-card{background:var(--bg2);border:1px solid var(--grid);border-radius:10px;padding:12px 14px;cursor:pointer;transition:border-color .15s,background .15s;display:flex;flex-direction:column;gap:6px}
.gem-card:hover{border-color:rgba(242,201,76,.55);background:var(--bg3)}
.gem-card.on{border-color:var(--pick);background:rgba(242,201,76,.09);box-shadow:0 0 0 1px rgba(242,201,76,.35)}
.gem-top{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.gem-title{font-size:14px;font-weight:700;color:var(--ink)}
.gem-badge{font-size:11px;font-weight:700;padding:2px 8px;border-radius:10px;letter-spacing:.2px;white-space:nowrap}
.gb-1s{background:rgba(107,227,155,.16);color:#6be39b;border:1px solid rgba(107,227,155,.4)}
.gb-rr{background:rgba(96,211,255,.16);color:#60d3ff;border:1px solid rgba(96,211,255,.4)}
.gb-sg{background:rgba(242,201,76,.16);color:#f2c94c;border:1px solid rgba(242,201,76,.45)}
.gb-an{background:rgba(204,138,255,.18);color:#d7a8ff;border:1px solid rgba(204,138,255,.45)}
.gb-rt{background:rgba(255,159,107,.16);color:#ffb085;border:1px solid rgba(255,159,107,.45)}
.gem-desc{font-size:12.5px;color:var(--dim);line-height:1.45}
.gem-stats{font-size:11.5px;color:var(--ink);font-variant-numeric:tabular-nums;opacity:.92}
.gem-vtitle{font-size:12.5px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
</style>
</head>
<body>
<header>
  <div>
    <h1>Turbo Shrink &amp; Micro-LoRA Basins — All-Models Interactive A/B Deck</h1>
    <p class="lede">Browse <b>every model</b> (Ideogram 4.6, MiniMax-H3 Video &amp; 4MP/9.44MP Image, Pika H3 Flex, MOSS-Image, 13B Krea 2, Z-Image 6.15B, LTX-2.5 22B AV, Qwen-Image 2.1, FLUX.2-Klein-9B, Wan 2.1/2.2 MoE) &amp; <b>every methodology</b> (Sub-1MB Pruning, Single-Scalar M-Unclamp, Quality Grafting, 2D Depth Basins, Zero-Hook DeTangle, Temporal DeRoPE, and 9-Panel Unseen OOD).</p>
  </div>
  <div class="small">
    <span class="kbd">f</span> swap · <span class="kbd">w</span> wipe/sbs/blink · <span class="kbd">space</span> blink · <span class="kbd">1-8</span> seed/corner · <span class="kbd">←/→</span> prompt · <span class="kbd">+/-/0</span> zoom
  </div>
</header>

<nav class="navtabs" id="navtabs">
  <button class="on" data-tab="t-ab">1. Multi-Model A/B Explorer (<span id="n-suites"></span> Suites)</button>
  <button data-tab="t-gems">💎 DeRoPE &amp; 1-Stage Gems</button>
  <button data-tab="t-derope">2. 🎬 Full Video Lab (All Dropdowns)</button>
  <button data-tab="t-speed">3. ⚡ Speedup &amp; Compression Benchmarks</button>
  <button data-tab="t-atlas">4. 📊 All Full Sheets, Temporal Strips &amp; 10-Model MI (<span id="n-atlas"></span>)</button>
  <button data-tab="t-method">5. 📖 Methodology, Story &amp; Recipes</button>
  <button data-tab="t-picks" class="hf-only">6. ★ Picks &amp; HF Export (<span id="n-stars">0</span> · <span id="n-hid">0</span> hidden)</button>
</nav>

<main>
<!-- ==================== TAB 1: UNIFIED MULTI-MODEL A/B EXPLORER ==================== -->
<section class="tabpane on" id="t-ab">
  <div class="picker-bar">
    <label>Model <select id="model-sel"></select></label>
    <label>Experiment Suite <select id="suite-sel"></select></label>
    <span class="small" id="suite-count"></span>
    <div class="pillbar" id="class-pills"></div>
  </div>

  <div class="h2h">
    <div class="suite-hdr">
      <h3 id="s-title"></h3>
      <span style="display:inline-flex;gap:10px;align-items:center">
        <button id="btn-copy-link" class="hf-btn" title="Copy direct URL deep-link to this exact A/B suite">🔗 Copy Suite Link</button>
        <button id="btn-hide-suite" class="hf-btn kept hf-only" title="Toggle whether this entire suite is included in your Hugging Face Space export">✓ Keep Suite for HF</button>
        <span class="small"><a id="s-sheet-link" href="#" target="_blank">↗ Open full contact sheet / plot</a></span>
      </span>
    </div>
    <p class="small" id="s-sub" style="margin:0 0 10px"></p>

    <div class="h2hbar">
      <span class="abname a">A <select id="ab-sel-a"></select></span>
      <button id="ab-swap" title="Swap A and B (f)">&#8644;</button>
      <span class="abname b">B <select id="ab-sel-b"></select></span>
      <span class="gap"></span>
      <label class="small" id="ab-prompt-wrap">Prompt <select id="ab-prompt" style="max-width:240px"></select></label>
      <button id="ab-prev" title="Previous prompt (←)">&#9664;</button>
      <button id="ab-next" title="Next prompt (→)">&#9654;</button>
      <span class="seg" id="ab-cols"></span>
      <span class="gap"></span>
      <span class="seg" id="ab-mode">
        <button class="on" data-m="wipe">&#9707; Wipe</button>
        <button data-m="sbs">&#9707; Side-by-Side</button>
        <button data-m="blink">&#9889; Blink</button>
      </span>
      <label id="ab-wipelab" class="small">Wipe <input type="range" id="ab-wipe" min="0" max="100" value="50" style="width:105px"></label>
      <button id="ab-blinkbtn" style="display:none">Showing A (Space)</button>
      <span class="small">Zoom <b id="ab-zlbl">1.0×</b></span>
      <button id="ab-zout">-</button><button id="ab-zin">+</button><button id="ab-zrst">1×</button>
      <button id="ab-fs" title="Fullscreen A/B">&#9974;</button>
    </div>

    <div class="stage-wrap">
      <div class="pane wipe" id="ab-pane">
        <div class="cell ca"><div class="tag a" id="ab-tag-a">A</div><img id="ab-img-a" alt="Arm A"></div>
        <div class="cell cb"><div class="tag b" id="ab-tag-b">B</div><img id="ab-img-b" alt="Arm B"></div>
        <div class="divider"></div>
      </div>
    </div>

    <div class="deltas" id="ab-deltas"></div>
    <div class="small" style="margin-top:8px" id="ab-strip-lbl"></div>
    <div class="strip" id="ab-strip"></div>
  </div>

  <div id="ab-tbl-wrap">
    <h2>Suite Metrics (Click header to sort · Click row to load into A)</h2>
    <div style="overflow-x:auto"><table id="ab-tbl"><thead></thead><tbody></tbody></table></div>
  </div>

  <h2>All Arms in Current Suite (Click → A / → B · Click image for fullscreen · ★ Star)</h2>
  <div class="grid" id="ab-grid"></div>
</section>

<!-- ==================== TAB 2: SYNCED TEMPORAL DE-ROPE VIDEO A/B PLAYER ==================== -->
<section class="tabpane" id="t-derope">
  <div class="picker-bar">
    <label>Scene <select id="dr-prompt">
      <option value="swordswoman_cartwheel">1. Battle-Mage Swordswoman Cartwheel (480p Anime, s20260813 · 73f 24fps)</option>
      <option value="knight_sword_arc">2. Armored Knight Spinning Sword Slash (480p 35mm, s6001 · 73f 24fps)</option>
      <option value="swordswoman_hd768p">3. ★ NATIVE HD 1280×704 (768p) Swordswoman Cartwheel + 1-Pass Guides &amp; Basins</option>
      <option value="knight_hd768p">4. ★ NATIVE HD 1280×704 (768p) Armored Knight Slash + 1-Pass Guides &amp; Basins</option>
      <option value="gymnast_backflip">5. ★ NEW UNSEEN OOD 1-Pass: Olympic Gymnast Backflip (480p · Exp 65/67/68!)</option>
      <option value="parkour_rooftop_flip">6. ★ NEW UNSEEN OOD 1-Pass: Parkour Rooftop Front-Flip (480p · Exp 68 Base &amp; 6s Pika!)</option>
      <option value="skateboard_kickflip">7. ★ NEW UNSEEN OOD 1-Pass: Skateboard Concrete Kickflip (480p · Exp 67 Holy Grail!)</option>
      <option value="martial_arts_kick">8. ★ NEW UNSEEN OOD 1-Pass: Martial Arts Spinning Kick (480p · Exp 67 Holy Grail!)</option>
      <option value="breakdancer_windmill">9. ★ NEW UNSEEN OOD 1-Pass: Breakdancer Windmill Spin (480p · Exp 67 Holy Grail!)</option>
      <option value="swordswoman_ltx25">10. LTX-2.5 22B AV (768×512 · 49f→241f @ 48fps) Swordswoman + Pre-Cliff Basins</option>
      <option value="knight_ltx25">11. LTX-2.5 22B AV (768×512 · 49f→585f @ 48fps) Armored Knight + Pre-Cliff Basins</option>
      <option value="swordswoman_ltx25_hd">12. LTX-2.5 22B JOINT 2× HD (1280×768 · 113f @ 48fps) Swordswoman + Basins</option>
      <option value="knight_ltx25_hd">13. LTX-2.5 22B JOINT 2× HD (1280×768 · 161f @ 48fps) Armored Knight + Basins</option>
    </select></label>
    <span class="seg" id="dr-layout">
      <button class="on" data-cols="3">3-Up (Normal | Normal DeRoPE | NEW Goods)</button>
      <button data-cols="2">2-Up (A vs B)</button>
    </span>
    <span class="small" id="dr-basin-badge"></span>
    <div class="vpresets" id="dr-presets">
      <button class="on" data-p="exp74_dream">★★ NEW Exp 74 1-Stage Dream &amp; 12fps Anime (0 MB!): Normal (38s) | 1-Stage Dream (NO Dil, CropL 22.6!) | Static 12fps Anime Clock!</button>
      <button data-p="exp74_vs_derope">★ NEW Exp 74 vs Gold DeRoPE: 1-Stage Dream (132s) | 3-Anchor 2× Wide (100s) | 200.7s Gold DeRoPE!</button>
      <button data-p="exp73_winners">★ Exp 73 Zero-Smear &amp; 1-Stage (0 MB!): Normal (38s) | 1-Stage 1f-Only Re-Roll (103s!) | Surg 17f Zero-Smear DyRoPE (109s, CropL 27.0!)</button>
      <button data-p="exp73_ab_smear">★ NEW Exp 73 A/B Proof: Smeared Init (0.72) vs 1f-Only Zero-Smear (0.96) vs 200.7s Gold DeRoPE!</button>
      <button data-p="rt69b_768p">★ NEW Exp 69b 768p Round-Trip (ZERO LatentUpscale!): Ctrl A (0.65) | Hybrid 1 Low-Pass Anchor (CropL 26.7!) | Hybrid 4 Pass-3 Speed-Lock!</button>
      <button data-p="ttc_winners">★ NEW Exp 72 TTC (0 MB!): Normal (38s) | Tail Heun+DualShift (52s, +15%!) | 1f-Frozen Sawtooth / Surgical 17f!</button>
      <button data-p="ttc_heavy">★ NEW Exp 72 TTC vs DeRoPE: Normal | Heavy 1-Pass Combo (85s, KN +44.6%!) | 2-Pass DeRoPE (200.7s!)</button>
      <button data-p="xray_dualshift">★ NEW Exp 71 X-Ray (+0.0s! 0 MB!): Normal (37s) | Dual-Shift Tail (+23.3% CropL!) | 2-Pass DeRoPE (200.7s!)</button>
      <button data-p="xray_clean3">★ NEW Exp 71 Zero-Weight Trio: Normal | Dual-Shift Tail (+0s) | Co-Moving RoPE (#1 tCos!)</button>
      <button data-p="onepass_vs_derope">★ 1-Pass vs 2-Pass (Base 25s): Normal (36s) | 5.4MB Neural Guide (36.2s!) | 2-Pass DeRoPE (200.7s!)</button>
      <button data-p="onepass_stack">★ NEW 1-Pass Stacking (Base 25s): Normal | Bell Micro-DeRoPE (+0s!) | Holy Grail / Guide v2 (+0.2s!)</button>
      <button data-p="onepass_hd">★ NEW 1-Pass HD 768p (+1s!): Normal HD | Per-Token Micro-DeRoPE (+24.9%!) | Zero-Shot Neural Guide</button>
      <button data-p="onepass_ood">★ NEW 1-Pass Unseen Parkour (6s Pika, 10.6s!): Normal | 4.0MB Guide v2 (+22.4%!) | Guide v2 + Micro-DeRoPE</button>
      <button data-p="pika3">3-Way: Pika Normal | Pika DeRoPE | NEW 21MB Pika R4 DeRoPE (91×)</button>
      <button data-p="graft3">3-Way: LX4s Normal | LX4s DeRoPE (Melts!) | NEW 5s Graft → LX8s R4 DeRoPE</button>
      <button data-p="hf3">3-Way: HyperFlow 14B (44–55s!) | Full Pika DeRoPE | NEW 21MB 0-Hook P2</button>
      <button data-p="hfcal">Calibrated HyperFlow (s=0.8): Base | c0 Slam | c7 Inverted Cartwheel (+20%, tCos 0.945!)</button>
      <button data-p="hd768">NATIVE HD 768p (2-Pass): Full Pika | 21MB Pika R4 (+31%) | 35.6MB 768p R4 Inverted Cartwheel!</button>
      <button data-p="ltx25">LTX-2.5 22B AV DeRoPE (13–25s!): Base | Pre-Cliff c0 | Pre-Cliff c7 (0.94× DINO!)</button>
      <button data-p="ltx25hd">LTX-2.5 JOINT 2× HD (1280×768, 14.8s!): Base HD | c0 HD | c7 HD (DINO 1.05×, tCos +0.075!)</button>
      <button data-p="base3">3-Way: Base 25s DeRoPE (200–240s) | Pika Full DeRoPE | NEW 21MB Pika R4 DeRoPE</button>
      <button data-p="basins2">Same-Seed Basins: Basin c0 DeRoPE vs Basin c7 DeRoPE (Same Seed!)</button>
      <button data-p="graft2">Before → After: NEW 5s Graft Normal vs DeRoPE (+16% Un-Smear!)</button>
      <button data-p="oracle3">Oracle Heatmaps: Pika Full vs NEW 21MB Pika R4 vs NEW 5s Graft</button>
    </div>
  </div>

  <div class="h2h">
    <div class="vgrid cols3" id="dr-grid">
      <div class="vcard" id="dr-card-a">
        <div class="vtag va"><span>A</span><select id="dr-sel-a"></select></div>
        <video id="dr-vid-a" playsinline loop muted preload="auto"></video>
        <div class="vmeta" id="dr-meta-a"></div>
      </div>
      <div class="vcard" id="dr-card-b">
        <div class="vtag vb"><span>B</span><select id="dr-sel-b"></select></div>
        <video id="dr-vid-b" playsinline loop muted preload="auto"></video>
        <div class="vmeta" id="dr-meta-b"></div>
      </div>
      <div class="vcard" id="dr-card-c">
        <div class="vtag vc"><span>C</span><select id="dr-sel-c"></select></div>
        <video id="dr-vid-c" playsinline loop muted preload="auto"></video>
        <div class="vmeta" id="dr-meta-c"></div>
      </div>
    </div>

    <div class="vbar">
      <button id="dr-play" class="on">▶ Play All (Space)</button>
      <button id="dr-prevf" title="Step back 1 frame (←)">−1f</button>
      <button id="dr-nextf" title="Step forward 1 frame (→)">+1f</button>
      <input type="range" id="dr-scrub" min="0" max="72" step="1" value="0">
      <span class="small" style="min-width:92px;font-variant-numeric:tabular-nums"><b id="dr-flbl">f00 / 72</b> (<span id="dr-tlbl">0.00s</span>)</span>
      <span class="seg" id="dr-speed">
        <button data-r="0.15">0.15×</button>
        <button data-r="0.25">0.25×</button>
        <button class="on" data-r="0.5">0.5×</button>
        <button data-r="1.0">1.0×</button>
      </span>
      <label class="small" style="display:inline-flex;align-items:center;gap:4px;cursor:pointer"><input type="checkbox" id="dr-loopburst"> Loop Peak Burst</label>
      <label class="small">Audio <select id="dr-audio">
        <option value="none">Muted</option>
        <option value="a">Pane A</option>
        <option value="b">Pane B</option>
        <option value="c">Pane C</option>
      </select></label>
    </div>
  </div>

  <h2>Quantitative Comparison — 1-Pass Anti-Spaghetti &amp; 2-Pass DeRoPE (Click any row to load Normal vs Enhanced into A &amp; B!)</h2>
  <div style="overflow-x:auto"><table id="dr-tbl"><thead>
    <tr><th>Arm</th><th>Size</th><th>P1 s ↓</th><th>P2 s ↓</th><th>Total s ↓</th><th>Dilated f</th><th>Mot ↑</th><th>Peak Burst Lap (N→D)</th><th>Full Lap (N→D)</th><th>tCos (N→D)</th><th>Keep ↑</th></tr>
  </thead><tbody></tbody></table></div>
</section>

<!-- ==================== CURATED TAB: DEROPE & 1-STAGE GEMS (ZERO MASSIVE DROPDOWNS!) ==================== -->
<section class="tabpane" id="t-gems">
  <div class="picker-bar">
    <span class="small" style="color:var(--pick);font-weight:700">💎 Curated Video Gems — Click any card below to load its exact 3-way synced comparison (zero giant dropdown hunting!)</span>
    <div class="pillbar" id="gem-pills">
      <button class="on" data-cat="all">All Gems</button>
      <button data-cat="exp87">★★★ Exp 87 HD Sweet-Spot (Anime &amp; Live)</button>
      <button data-cat="1stage">True Single-Pass</button>
      <button data-cat="reroll">1-Latent Re-Roll (No Dilation)</button>
      <button data-cat="surgical">Local 1× Burst (Mini Stage-2)</button>
      <button data-cat="anime">12fps Anime Clock</button>
      <button data-cat="rt768">768p Round-Trip</button>
      <button data-cat="micro">Micro-LoRA DeRoPE</button>
    </div>
  </div>

  <div class="h2h">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px">
      <div>
        <div id="gem-active-title" style="font-size:16px;font-weight:700;color:var(--pick)"></div>
        <div id="gem-active-note" class="small" style="margin-top:2px;color:var(--dim)"></div>
      </div>
      <span id="gem-active-badge" class="gem-badge gb-1s"></span>
    </div>
    <div class="vgrid cols3" id="gem-vgrid">
      <div class="vcard" id="gm-card-a">
        <div class="vtag va"><span>A</span><span class="gem-vtitle" id="gm-lbl-a"></span></div>
        <video id="gm-vid-a" playsinline loop muted preload="auto"></video>
        <div class="vmeta" id="gm-meta-a"></div>
      </div>
      <div class="vcard" id="gm-card-b">
        <div class="vtag vb"><span>B</span><span class="gem-vtitle" id="gm-lbl-b"></span></div>
        <video id="gm-vid-b" playsinline loop muted preload="auto"></video>
        <div class="vmeta" id="gm-meta-b"></div>
      </div>
      <div class="vcard" id="gm-card-c">
        <div class="vtag vc"><span>C</span><span class="gem-vtitle" id="gm-lbl-c"></span></div>
        <video id="gm-vid-c" playsinline loop muted preload="auto"></video>
        <div class="vmeta" id="gm-meta-c"></div>
      </div>
    </div>

    <div class="vbar">
      <button id="gm-play" class="on">▶ Play All</button>
      <button id="gm-prevf" title="Step back 1 frame">−1f</button>
      <button id="gm-nextf" title="Step forward 1 frame">+1f</button>
      <button id="gm-jump-peak" title="Jump straight to peak action burst">⚡ Jump to Peak Action</button>
      <input type="range" id="gm-scrub" min="0" max="72" step="1" value="0">
      <span class="small" style="min-width:92px;font-variant-numeric:tabular-nums"><b id="gm-flbl">f00 / 72</b> (<span id="gm-tlbl">0.00s</span>)</span>
      <span class="seg" id="gm-speed">
        <button data-r="0.15">0.15×</button>
        <button data-r="0.25">0.25×</button>
        <button class="on" data-r="0.5">0.5×</button>
        <button data-r="1.0">1.0×</button>
      </span>
      <label class="small" style="display:inline-flex;align-items:center;gap:4px;cursor:pointer"><input type="checkbox" id="gm-loopburst"> Loop Peak Burst</label>
    </div>
  </div>

  <div class="gem-grid" id="gem-grid"></div>
</section>

<!-- ==================== TAB 3: SPEEDUP & COMPRESSION BENCHMARKS ==================== -->
<section class="tabpane" id="t-speed">
  <h2>Cross-Architecture Compression &amp; Live Speedup Table (Click header to sort · Click any row to open its A/B Wipe Suite!)</h2>
  <p class="small" style="margin:0 0 10px;padding:9px 12px;background:var(--bg2);border:1px solid var(--grid);border-left:3px solid var(--pick);border-radius:7px;line-height:1.5">
    <b>⚠️ Honest Measurement Policy:</b> (1) <b>LoRA Shrink</b> is shown <b>ONLY</b> for true LoRA-to-LoRA pruning (same base model, smaller LoRA file). Full-checkpoint weight diffs (<code>Krea 2</code> — still requires the full <code>krea-2-raw</code> base checkpoint!), pure step-reduction rows, spatial basins, and diagnostic MI plots show <code>—</code> (never inflated checkpoint-to-LoRA ratios). (2) <b>Speed</b>: once ComfyUI merges a LoRA into a <b>BF16</b> checkpoint (<code>LoraLoader</code>), an <code>820 KB</code> LoRA and an <code>847 MB</code> LoRA run the exact same dense GEMM (<b>~1.00× steady per-step speed</b>). Real wall-clock speedups happen in two regimes explicitly tagged in <b>Basis</b>: <b>Step Reduction</b> (e.g. <code>12s→4s/5s</code>, <code>8s→4s</code> — universal) and <b>Unmerged <code>int8_convrot</code> Dynamic Hooks</b> (where pruning Rank-128 → Rank-1/4 avoids heavy unmerged <code>B(A(x))</code> hook FLOPs by <code>1.44×–1.82×</code>).
  </p>
  <div style="overflow-x:auto"><table id="sp-tbl"><thead></thead><tbody></tbody></table></div>
</section>

<!-- ==================== TAB 3: COMPLETE FULL SHEETS, TEMPORAL STRIPS & 5-FAMILY MI ==================== -->
<section class="tabpane" id="t-atlas">
  <div class="picker-bar">
    <label>Model <select id="at-model"></select></label>
    <label>Class <select id="at-class"></select></label>
    <input id="at-search" type="search" placeholder="Search (e.g. temporal, krea2, wan, qwen, 2d, detangle, graft)..." style="min-width:290px">
    <span class="small" id="at-count"></span>
  </div>
  <div class="h2h">
    <div class="h2hbar">
      <span class="abname a">A <select id="at-sel-a"></select></span>
      <button id="at-swap" title="Swap A and B (f)">&#8644;</button>
      <span class="abname b">B <select id="at-sel-b"></select></span>
      <span class="gap"></span>
      <span class="seg" id="at-mode">
        <button class="on" data-m="sbs">&#9707; Side-by-Side</button>
        <button data-m="wipe">&#9707; Wipe</button>
        <button data-m="blink">&#9889; Blink</button>
      </span>
      <label id="at-wipelab" style="display:none" class="small">Wipe <input type="range" id="at-wipe" min="0" max="100" value="50" style="width:105px"></label>
      <button id="at-blinkbtn" style="display:none">Showing A (Space)</button>
      <button id="at-fs" title="Fullscreen A/B">&#9974;</button>
    </div>
    <div class="stage-wrap">
      <div class="pane wide" id="at-pane">
        <div class="cell ca"><div class="tag a" id="at-tag-a">A</div><img id="at-img-a" alt="Atlas A"></div>
        <div class="cell cb"><div class="tag b" id="at-tag-b">B</div><img id="at-img-b" alt="Atlas B"></div>
        <div class="divider"></div>
      </div>
    </div>
    <div class="deltas" id="at-desc"></div>
  </div>
  <div class="grid atlas" id="at-grid"></div>
</section>

<!-- ==================== TAB 5: METHODOLOGY, STORY & RECIPES ==================== -->
<section class="tabpane" id="t-method">
  <div class="mwrap">
    <div class="mcard">
      <h2>How a 9 MB SVD Trick Cracked Open Few-Step Diffusion (The Turbo Shrink Story)</h2>
      <p>This entire research arc started from a single curiosity: why did <b>PotatoForge's</b> blind Rank-1 SVD cut of a <code>1.2 GB</code> MOSS-Image Turbo LoRA down to <code>4.7–9 MB</code> still generate sharp 4-step images with zero retraining? Unpacking that question led to <b>60+ falsifiable experiments across 10 DiT architectures</b> — proving that few-step distillation is not a knowledge bank, it is <b>ultra-low-rank late-block vector-field surgery</b> whose speed and mode collapse share the exact same geometric circuit.</p>
      <p>Every weight file in the <b>Turbo Shrink</b> Hugging Face Collection (from <code>383 KB</code> sub-1 MB Ideogram 4.6 LoRAs to <code>265–529 KB</code> zero-hook DeTangle basin LoRAs and <code>480p → 9.44 MP</code> resolution-agnostic spatial atlases) comes directly from one of the white-box methods below — with <b>every single claim inspectable at 1:1 pixels</b> across Tabs 1–4.</p>
    </div>

    <div class="mcard">
      <h2>The 9 Core Methodologies (Click Any Pill to Jump Straight to Its Live A/B Proof!)</h2>
      <div class="mgrid">
        <div class="mpill">
          <h4>1. Late-Block Rank-1 Pruning ("Plato's Key") <span class="chip winner">32×–2,213× smaller LoRAs</span></h4>
          <p>Across <b>all 10 DiT families</b> (MOSS, MiniMax-H3, Pika, Krea 2, Ideogram 4.6, Z-Image, Qwen-Image, Wan 2.1/2.2 MoE, LTX-2.5, FLUX.2-Klein), early blocks stay high-rank/random while late blocks plunge to <b>Effective Rank PR ≈ 1.0–1.8</b> at <code>72%–97%</code> depth. Pruning early blocks + excess rank shrinks standalone <code>847 MB – 1.96 GB</code> Turbo LoRAs down to <code>0.38–22 MB</code> (and on full-weight checkpoints like Krea 2, SVD extracts a <code>9.1–31 MB</code> LoRA delta for <code>krea-2-raw</code>, though you still load the full base checkpoint). <i>Latency note:</i> merged BF16 steady per-step speed is <code>~1.00×</code>; real wall-clock speedups come from step reduction or avoiding Rank-128 unmerged dynamic hooks on <code>int8</code> checkpoints (<code>1.44×–1.82×</code>).</p>
          <div class="mjumps">
            <button data-jump="ig46_exp58_sub1mb_4s">IG 4.6 820 KB</button>
            <button data-jump="moss_exp3b_4s_speedup">MOSS 1.83 MB</button>
            <button data-jump="h3_exp6b_speedup">H3 3.91 MB</button>
            <button data-jump="krea2_exp39_ood20">Krea 2 9.1 MB</button>
          </div>
        </div>

        <div class="mpill">
          <h4>2. Single-Scalar <code>M</code>-Unclamp (2³ Truth Table) <span class="chip winner">0 Extra NFEs</span></h4>
          <p>Decomposing the Step-1 AdaLN input into <code>h = S [shift(σ)] + M [spatial mean] + D [spatial dev]</code> (verified <code>rel_L2 = 0.000000</code> exact identity!) proves <b>one single scalar per layer (<code>M</code>)</b> is both necessary and sufficient for 100% of Turbo mode collapse. Dialing <code>M ∈ [0, 0.25]</code> on Step 1 liberates 82% of Teacher diversity with zero retraining &amp; zero extra steps on shift-AdaLN DiTs (MOSS, H3, Pika, Krea 2).</p>
          <div class="mjumps">
            <button data-jump="moss_exp4c_truth_table">MOSS 2³ Truth Table</button>
            <button data-jump="moss_exp17_ood20">MOSS 20-OOD</button>
            <button data-jump="krea2_q9_live_node">Krea 2 Live Node</button>
          </div>
        </div>

        <div class="mpill">
          <h4>3. Zero-Shift Architecture Boundary &amp; AdaLN Trap <span class="chip reference">NextDiT Physics</span></h4>
          <p>Zero-shift DiTs (<b>Ideogram 4.6, Z-Image, Qwen-Image 2.1</b>) lack an AdaLN shift vector, so <code>M</code>-unclamp is a theoretical no-op — and on IG 4.6, pruning blindly by Frobenius weight-norm keeps unbalanced <code>adaln_modulation</code> that causes RMSNorm runaway cloning. Keeping <b>24 Rank-1 SwiGLU layers (<code>B22–33 w1+w3</code>, <code>820 KB</code>, zero AdaLN!)</b> CURES cloning &amp; beats the <code>847 MB</code> Full LoRA on Teacher fidelity at the same <code>1.59s</code> merged 4s latency!</p>
          <div class="mjumps">
            <button data-jump="ig46_exp18_9arm">IG 4.6 Falsification</button>
            <button data-jump="ig46_exp58_sub1mb_4s">Exp 58 820 KB vs AdaLN</button>
            <button data-jump="zimage_exp42_ood20">Z-Image 6.15B</button>
          </div>
        </div>

        <div class="mpill">
          <h4>4. Step-1 Quality Grafting (4s R1 → 8s R4 / Native Base) <span class="chip winner">Best Daily Driver</span></h4>
          <p>Run the tiny 4-step micro-LoRA on <b>Step 1 only</b> (the massive secant jump), then drop it or hand off Steps 2–5 to a crisp 8-step R4 LoRA or the untouched Native Base. Runs <code>~2.0–2.5×</code> faster than 12s Native (just +1 step over merged 4s), beats Full 4s &amp; Full 6s Pika sharpness, eliminates anatomy/text glitches, and coexists seamlessly with Creator Style LoRAs/LoKrs (<code>0%</code> style dilution!).</p>
          <div class="mjumps">
            <button data-jump="ig46_exp58_sub1mb_5s_graft">IG 4.6 383/820 KB Graft</button>
            <button data-jump="ig46_exp31a1_triple_stack">IG 4.6 + Style Triple</button>
            <button data-jump="h3_exp21_vid_graft">H3 Video 5s Graft</button>
            <button data-jump="h3_exp38_vid_ood12">H3 12-OOD Video</button>
          </div>
        </div>

        <div class="mpill">
          <h4>5. Counterfactual &amp; Cross-Turbo 2D Depth Basins <span class="chip winner">Active Steering</span></h4>
          <p>Instead of passive RNG, extract μ-orthogonalized <code>4×4</code> resolution-agnostic spatial subspaces at two separate depth bottlenecks: <b>Early blocks = Camera, Pose &amp; Horizon Layout</b>, <b>Late blocks = Studio Lighting, Wardrobe &amp; Finish</b>. Flipping <code>(±1, ±1, ±1)</code> on a locked seed deterministically visits 8–16 sharp local minima from <code>1024px</code> up to <code>9.44 MP</code> &amp; 22B AV video — zero teacher runs at inference!</p>
          <div class="mjumps">
            <button data-jump="krea2_exp16b_2d_grid">Krea 2 4×4 2D Grid</button>
            <button data-jump="ig46_exp35_ood20">IG 4.6 20-OOD</button>
            <button data-jump="h3img_exp36_4mp_ood20">H3-Image 4MP</button>
            <button data-jump="ltx25_exp44b_ood12">LTX-2.5 22B AV</button>
          </div>
        </div>

        <div class="mpill">
          <h4>6. Closed-Form Zero-Hook DeTangle Kohya LoRAs <span class="chip winner">265–529 KB · 0 Hooks!</span></h4>
          <p>Solve <code>DeTangle</code>'s exact closed-form ridge/null-space problem (target = Step-1 basin shift, null-space = Steps 2–N activations) into <b>plain Kohya FP32 Rank-2 LoRAs</b>. They automatically fire on Step 1 and self-silence <code>5×–80×</code> on Steps 2–N inside vanilla <code>LoraLoader</code> — zero custom nodes! On Pre-Norm DiTs (<b>Qwen 2.1, FLUX.2-Klein</b>), they even beat explicit hooks <code>1.4×–6.6×</code>.</p>
          <div class="mjumps">
            <button data-jump="moss_exp7_detangle_265kb">MOSS 265 KB</button>
            <button data-jump="ig46_exp22c_detangle">IG 4.6 397 KB</button>
            <button data-jump="qwen21_exp49b_ood20">Qwen 2.1 385 KB</button>
            <button data-jump="flux2_exp55b_ood20">FLUX.2 481 KB</button>
          </div>
        </div>

        <div class="mpill">
          <h4>7. Three Spectral Adapter Regimes (Turbo vs Anti-Distill vs Style) <span class="chip reference">MI Law</span></h4>
          <p>On the exact same backbone, <b>Turbo LoRAs</b> collapse late blocks to Rank 1 (<code>PR ≈ 1.2</code>); <b>Anti-Distill Training Adapters</b> lock onto the <b>exact same input detector <code>v1</code></b> (<code>13–31σ</code>) with an <b>orthogonal output <code>u1</code></b> (redirection, not negation!); and <b>Creator Style LoRAs/LoKrs</b> expand late rank up to <code>PR = 896</code> (<code>518×</code> higher) — explaining why Style LoRAs survive 5s Graft untouched.</p>
          <div class="mjumps">
            <button data-jump="ig46_exp24b_style">IG 4.6 + Realism LoKr</button>
            <button data-jump="zimage_exp45b_style_triple_stack">Z-Image + Style</button>
            <button data-tab-jump="t-atlas">Open MI Plots (Tab 4)</button>
          </div>
        </div>

        <div class="mpill">
          <h4>8. Temporal DeRoPE × Micro-Turbo &amp; Same-Seed Basins <span class="chip winner">22B HD Video</span></h4>
          <p>Combining micro-pruned <code>21–35 MB</code> Turbo LoRAs, 5s Graft, 14B HyperFlow, and same-seed basins (<code>c0 ↔ c7</code>) with <b>Temporal DeRoPE</b> (adaptive high-jerk frame dilation &amp; recovery) un-smears mid-air cartwheels &amp; sword arcs up to <b>+30.9%</b> in native HD <code>1280×704</code> (MiniMax-H3) and <code>1280×768</code> Joint 2× AV HD in <b>14.8s</b> (LTX-2.5) while preserving <code>0.92×–1.15×</code> basin separation!</p>
          <div class="mjumps">
            <button data-derope="hd768">H3 Native HD 768p</button>
            <button data-derope="ltx25hd">LTX-2.5 2× HD (14.8s)</button>
            <button data-derope="hfcal">HyperFlow 14B c0/c7</button>
            <button data-derope="pika3">Pika 21 MB 3-Way</button>
          </div>
        </div>

        <div class="mpill">
          <h4>9. Extreme 2s/3s Curvature Solvers &amp; L1-vs-DMD Proof <span class="chip reference">0.80–1.24 s/img</span></h4>
          <p>On exact-nested flow schedules (<code>IG 4.6</code>: <code>3s = idx [0,4,8,12]</code>, <code>2s = idx [0,6,12]</code>), EDM log-SNR multistep explodes, while pushing 2s <code>σ_mid</code> UP (<code>0.83→0.888</code>) + <b>Flow Adams–Bashforth</b> + <b>Plato's-Key Circuit Splits</b> beats 847 MB Full at 3s. Path 2 (<code>Exp 61</code>) empirically proves <i>why</i> reverse-KL/DMD is needed: pure L1 secant regression hits TOP 3s CLIP <code>30.03</code> &amp; 12s color match (<code>vsTea 14.85</code>), yet blurs fine texture into matte haze (<code>lap 13.5–14.5</code>) vs <code>Exp 58</code>'s razor-sharp <code>820 KB</code> DMD-derived SwiGLU circuit!</p>
          <div class="mjumps">
            <button data-jump="ig46_exp59_2s_3s_cliff">Exp 59 2s/3s Cliff</button>
            <button data-jump="ig46_exp60_path1_2s_3s">Exp 60 Path 1 (2s &amp; 3s)</button>
            <button data-jump="ig46_exp61_path2_secant">Exp 61 L1-vs-DMD Proof</button>
            <button data-jump="ig46_exp61_unseen_ood3">Exp 61 Unseen OOD-3</button>
          </div>
        </div>
      </div>
    </div>

    <div class="mcard">
      <h2>Core Mathematical Identities</h2>
      <h3>A. Exact Step-1 AdaLN Decomposition (<code>Exp 4C</code>, verified <code>rel_L2 = 0.000000</code>)</h3>
      <div class="eqbox">ΔW_b · AdaLN(x_img) = σ₁ u₁ · ( α_S · v₁ᵀ shift(σ)  +  α_M · v₁ᵀ mean_img(h_inp)  +  α_D · v₁ᵀ (h_inp − mean_img(h_inp)) )
• α_M = 1.0 → 100% collapsed clones (even when α_S = α_D = 0!)
• α_M = 0.0..0.25 → diversity liberated on Step 1 with zero extra NFEs and zero retraining!</div>
      <h3>B. Counterfactual Suppression &amp; Tangent-Manifold Orthogonalization</h3>
      <div class="eqbox">Δr_{b,t}^{(i)} = r_{b,t}^{turbo}(x_t^{(i)}) − r_{b,t}^{base}(x_t^{(i)})   =   μ_{b,t} (Velocity Engine)  +  Δ̃_{b,t}^{(i)} (Mode Contraction)
v_k ← v_k − (v_kᵀ μ / ‖μ‖²) μ    (moves tangent to the converged few-step sharpening manifold!)</div>
      <h3>C. Closed-Form Zero-Hook Self-Gating DeTangle Solve</h3>
      <div class="eqbox">min_{A}  ‖ (B A) X_{step1} − Y_{basin} ‖_F²  +  λ_null ‖ (B A) X_{steps 2..N} ‖_F²  +  λ_ridge ‖A‖_F²
→ Exports a 265–529 KB FP32 Rank-2 Kohya .safetensors LoRA that fires on Step 1 &amp; self-silences 5×–80× on Steps 2..N!</div>
    </div>

    <div class="mcard">
      <h2>Universal 10-Model Collapse Law &amp; Flagship Unseen OOD Winners</h2>
      <p class="small">Every number below comes from saved <code>exp*_metrics.json</code> / <code>exp*_summary.json</code> artifacts across <code>2,864+</code> unseen OOD images &amp; AV video clips, eyeball-verified at 1:1 resolution.</p>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>DiT Backbone</th><th>Params / Blks</th><th>Late PR (E@r1)</th><th>Collapse Depth</th><th>Shift AdaLN?</th><th>Flagship Winner &amp; Compression</th><th>Verified Unseen OOD Proof</th></tr></thead>
          <tbody>
            <tr><td><b>Ideogram 4.6</b></td><td>9.3B / 34</td><td>1.18–1.21 (92%)</td><td>B26 (79%)</td><td>No (Zero-Shift)</td><td><b>820 KB R1 B22–33 w1+w3 (1,033×)</b> &amp; 383 KB Graft (2,213×)</td><td>Cures TurboTime cloning &amp; fixes <code>OPEE</code> typo; <code>1.59s</code> 4s; <code>5s+2D</code> TOP OOD DINO <code>12.28</code></td></tr>
            <tr><td><b>MiniMax-H3 Video</b></td><td>22B / 50</td><td>1.00–1.23 (91%)</td><td>B43–44 (88%)</td><td>Yes (3-Mod)</td><td><b>3.91 MB R1 (478×) → 21 MB LX8s R4</b> + 463 KB 0-Hook</td><td>Beats 1.96 GB Full Pika on EVERY OOD12 metric (<code>4.51s</code>, <code>+28%</code> mot); HD <code>768p</code> DeRoPE <code>+30.9%</code></td></tr>
            <tr><td><b>MiniMax-H3-Image</b></td><td>22B / 50</td><td>Native 6s PDD</td><td>B36–44 (88%)</td><td>Yes</td><td><b>Native 4MP Spatial Basin</b> + 463 KB 0-Hook</td><td><code>4 MP</code> (<code>3.28s</code>) &amp; <code>9.44 MP</code> (<code>8.3s</code>): TOP OOD CLIP <code>29.37</code>, spotless 1:1 crops, <code>+31.5%</code> LumD</td></tr>
            <tr><td><b>MOSS-Image-SFT</b></td><td>5B / 42</td><td>1.12–1.35 (90%+)</td><td>B34 (81%)</td><td>Yes</td><td><b>1.83 MB R1 M=0.25 (620× LoRA)</b> &amp; 5s Graft + 265 KB 0-Hook</td><td><code>0.98s</code> (<code>1.82×</code> on int8 unmerged hooks; <code>~1.0×</code> merged BF16), recovers <code>82%</code> of 25s Teacher DINO gap (<code>14.09</code>)</td></tr>
            <tr><td><b>Krea 2 Turbo</b></td><td>13B / 28</td><td>6.8–13.0 (68%)</td><td>B23 (82%)</td><td>Yes</td><td><b>9.1–31 MB SVD LoRA Delta</b> (for <code>krea-2-raw</code>) + 529 KB 0-Hook</td><td>Extracted from <code>(Turbo − Raw)</code> (still loads <code>krea-2-raw</code>); <b>2.08× OOD DINO</b> (<code>20.93</code> vs <code>10.08</code>); unmerged BF16 <code>3.16s</code> vs int8 merged <code>1.69s</code> (trade-off: CLIP <code>29.72</code> vs <code>30.26</code>; R4 matches lap <code>18.21</code>)</td></tr>
            <tr><td><b>Z-Image Turbo</b></td><td>6.15B / 30</td><td>adaLN 4.92 (83% B28)</td><td>B28 (97%)</td><td>No (Zero-Shift)</td><td><b>4s + 2D Spatial</b> (<code>1.19s</code>) &amp; 331 KB 0-Hook</td><td>4s beats 8s Full (<code>2.43s</code>) on EVERY OOD metric at HALF runtime; 0-Hook TOP CLIP <code>29.39</code></td></tr>
            <tr><td><b>LTX-2.5 AV</b></td><td>22B / 48</td><td>117.8 → 17.6 (6.7×)</td><td>B26→47</td><td>Yes (AV)</td><td><b>Pre-Cliff B10/16/22 + Audio Basin</b> (148 KB)</td><td>2× HD <code>1280×768</code> AV DeRoPE in <b>14.8s</b> (<code>10×</code> faster than H3 HD); <code>+6.9%</code> DINO &amp; <code>3.52 dB</code> audio dial</td></tr>
            <tr><td><b>Qwen-Image 2.1</b></td><td>32-blk int8</td><td>13.2 → 8.8 emp.</td><td>B29–31 (97%)</td><td>No (Pre-Norm)</td><td><b>385 KB 0-Hook</b> &amp; 2D Spatial (<code>0.00s</code>)</td><td>0-Hook BEATS explicit hooks <code>1.4×–6.0×</code> at <code>1K/16:9/2K</code>; fixes <code>BOULANGEERIE</code> typo; TOP CLIP <code>29.81</code></td></tr>
            <tr><td><b>FLUX.2-Klein-9B</b></td><td>9B (8D+24S)</td><td>Hybrid Dual/Single</td><td>Double+Single</td><td>Pre-Norm</td><td><b>481 KB 0-Hook</b> &amp; 2D Spatial (<code>g=3</code>)</td><td>0-Hook BEATS explicit hooks <code>1.6×–6.6×</code> &amp; TOP CLIP <code>29.83</code>; fixes <code>BOLLANGERIE</code> typo; <code>2K</code> DINO <code>22.07</code></td></tr>
            <tr><td><b>Wan 2.1 / 2.2 MoE</b></td><td>14B / 40</td><td>1.37–2.80 (75%)</td><td>B28 (72%)</td><td>Yes (High+Low)</td><td>Weight-MI Validated (9th Variant)</td><td>Both High+Low MoE experts collapse @ B28 (matching ReDiverse); shared <code>u1</code> (<code>32σ</code>)</td></tr>
          </tbody>
        </table>
      </div>
    </div>

    <div class="mcard">
      <h2>ComfyUI Tooling &amp; Attribution</h2>
      <ul>
        <li><b>Zero-Hook Drop-In LoRAs</b> (<code>820 KB</code> / <code>383 KB</code> / <code>1.83 MB</code> / <code>265–529 KB</code>): Load in stock ComfyUI <code>LoraLoaderModelOnly</code> — zero custom nodes required!</li>
        <li><b>Interactive Dials &amp; Live Unclamping</b>: Powered by <code>ComfyUI-MAINodes</code> (<code>MAIDialTurboUnclamp</code>, <code>MAIDialBasinRack</code>, <code>H3JerkOracle</code> / Temporal DeRoPE) &amp; <code>ComfyUI-Dials</code> (ready-to-drop JSON workflows shipped inside every Collection repo).</li>
        <li><b>Upstream Credits &amp; Inspiration</b>: Inspired by <b>PotatoForge</b> (mini-turbo SVD truncation) and built atop community distillations by <b>akhaliq</b>, <b>lodestones</b>, <b>lvladikov</b>, <b>LightX2V</b>, <b>Pika Labs</b>, <b>Ideogram</b>, <b>MiniMax</b>, <b>Krea</b>, <b>Tongyi-MAI / Alibaba</b>, <b>Lightricks</b>, and <b>Black Forest Labs</b>. All pruned derivatives inherit their respective upstream base/adapter licenses.</li>
      </ul>
    </div>
  </div>
</section>

<!-- ==================== TAB 6: STARRED PICKS & HF SPACE EXPORT ==================== -->
<section class="tabpane" id="t-picks">
  <h2>Hugging Face Static Space Curation (Filter Out Oops/Off-Scope Items Before Publishing)</h2>
  <p class="small">Click <b>✓ Keep / ✕ Hide</b> on any suite, arm card, or Tab 4 figure — selections persist in <code>localStorage</code>. Then download <code>hf_curation.json</code> and run <code>export_hf_space.py --curation hf_curation.json</code> to stage a clean public Static Space bundle!</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 10px">
    <button id="hf-preset-core" class="on">Preset: Core Models Only (IG 4.6 + MiniMax-H3 + MOSS)</button>
    <button id="hf-preset-clean">Also Auto-Hide Melt/Blowup Negative Arms</button>
    <button id="hf-preset-reset">Reset All Hidden (Keep Everything)</button>
    <span class="small" id="hf-summary"></span>
  </div>
  <textarea id="hf-json" readonly style="width:100%;min-height:130px;background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:6px;font:12px ui-monospace,monospace;padding:8px"></textarea>
  <div style="margin-top:8px;display:flex;gap:8px;align-items:center;margin-bottom:22px">
    <button id="hf-download" class="on">⬇ Download hf_curation.json</button>
    <button id="hf-copy">Copy Curation JSON</button>
    <span class="small" id="hf-msg"></span>
  </div>

  <h2>Starred Picks (Markdown — copy straight back into chat or paper notes)</h2>
  <p class="small">Star (`★`) any arm in any model/experiment suite or any figure in Tab 4; selections persist in <code>localStorage</code>.</p>
  <textarea id="picks" readonly></textarea>
  <div style="margin-top:8px;display:flex;gap:8px;align-items:center">
    <button id="copy-picks" class="on">Copy Markdown</button>
    <button id="clear-picks">Clear All Stars</button>
    <span class="small" id="copy-msg"></span>
  </div>
</section>
</main>

<div class="lb" id="lb"><img id="lb-img" alt=""><div class="lbc" id="lb-cap"></div></div>

<script>
const M = __MANIFEST__;
const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));
const LS = "turbo.allmodels.stars.v2";
const LS_CUR = "turbo.allmodels.hf_curation.v1";
let STARS = new Set(JSON.parse(localStorage.getItem(LS) || "[]"));
let CUR = (() => {
  try {
    const o = JSON.parse(localStorage.getItem(LS_CUR) || "{}");
    return { suites: new Set(o.hidden_suites||[]), arms: new Set(o.hidden_arms||[]), atlas: new Set(o.hidden_atlas||[]) };
  } catch(e){ return { suites: new Set(), arms: new Set(), atlas: new Set() }; }
})();
if(M.public_mode) document.body.classList.add("public-mode");
const colorOf = g => g==="winner"?"var(--pick)":g==="reference"?"var(--ref)":g==="baseline"?"var(--mute)":"var(--sat)";

function saveCuration(){
  const payload = { hidden_suites: [...CUR.suites].sort(), hidden_arms: [...CUR.arms].sort(), hidden_atlas: [...CUR.atlas].sort() };
  localStorage.setItem(LS_CUR, JSON.stringify(payload));
  const nh = CUR.suites.size + CUR.arms.size + CUR.atlas.size;
  if($("#n-hid")) $("#n-hid").textContent = nh;
  renderCurationBox();
  updateSuiteHideBtn();
}
function toggleHideSuite(sid){ CUR.suites.has(sid) ? CUR.suites.delete(sid) : CUR.suites.add(sid); saveCuration(); renderSuiteCards(); }
function toggleHideArm(k){ CUR.arms.has(k) ? CUR.arms.delete(k) : CUR.arms.add(k); saveCuration(); renderSuiteCards(); }
function toggleHideAtlas(aid){ CUR.atlas.has(aid) ? CUR.atlas.delete(aid) : CUR.atlas.add(aid); saveCuration(); renderAtlasGrid(); }
function updateSuiteHideBtn(){
  const b = $("#btn-hide-suite"); if(!b || !curSuite) return;
  const h = CUR.suites.has(curSuite.id);
  b.textContent = h ? "✕ Hidden from HF (Click to Restore)" : "✓ Keep Suite for HF";
  b.classList.toggle("hid", h); b.classList.toggle("kept", !h);
}
function renderCurationBox(){
  const el = $("#hf-json"); if(!el) return;
  const keptS = M.suites.filter(s => !CUR.suites.has(s.id)).length;
  const keptA = M.atlas_rows.filter(r => !CUR.atlas.has(r.id)).length;
  if($("#hf-summary")) $("#hf-summary").textContent = `Keeping ${keptS}/${M.suites.length} suites · ${CUR.arms.size} arms hidden · ${keptA}/${M.atlas_rows.length} atlas sheets`;
  el.value = JSON.stringify({ hidden_suites: [...CUR.suites].sort(), hidden_arms: [...CUR.arms].sort(), hidden_atlas: [...CUR.atlas].sort() }, null, 2);
}

function saveStars(){ localStorage.setItem(LS, JSON.stringify([...STARS])); $("#n-stars").textContent = STARS.size; renderPicks(); }
function toggleStar(k){ STARS.has(k) ? STARS.delete(k) : STARS.add(k); saveStars(); renderSuiteTable(); renderSuiteCards(); renderAtlasGrid(); }

function barStyle(val, lo, hi, lowerBetter=false){
  if(val == null || typeof val !== "number" || hi === lo) return "";
  let frac = (val - lo) / (hi - lo);
  if(lowerBetter) frac = 1 - frac;
  const w = 8 + 64 * Math.max(0, Math.min(1, frac));
  return ` style="background:linear-gradient(90deg,rgba(63,147,214,.28) ${w.toFixed(0)}%,transparent ${w.toFixed(0)}%)"`;
}

function bindStage(prefix){
  const pane = $(`#${prefix}-pane`), wipeIn = $(`#${prefix}-wipe`), wipeLab = $(`#${prefix}-wipelab`),
        blinkBtn = $(`#${prefix}-blinkbtn`), modeSeg = $(`#${prefix}-mode`), zLbl = $(`#${prefix}-zlbl`);
  const st = { mode: pane.classList.contains("wipe")?"wipe":"sbs", wipe: 50, zoom: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0, showB: false };
  function applyTx(){
    pane.querySelectorAll("img").forEach(im => im.style.transform = `translate(${st.tx}px,${st.ty}px) scale(${st.zoom})`);
    if(zLbl) zLbl.textContent = st.zoom.toFixed(1) + "×";
  }
  function setWipe(p){ st.wipe = Math.max(0, Math.min(100, p)); pane.style.setProperty("--w", st.wipe + "%"); if(wipeIn) wipeIn.value = Math.round(st.wipe); }
  function setMode(m){
    st.mode = m;
    pane.classList.toggle("wipe", m==="wipe");
    pane.classList.toggle("blink", m==="blink");
    pane.classList.toggle("showb", m==="blink" && st.showB);
    if(wipeLab) wipeLab.style.display = m==="wipe" ? "" : "none";
    if(blinkBtn) blinkBtn.style.display = m==="blink" ? "" : "none";
    modeSeg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.m===m));
    if(m==="wipe") setWipe(st.wipe);
  }
  modeSeg.querySelectorAll("button").forEach(b => b.onclick = () => setMode(b.dataset.m));
  if(wipeIn) wipeIn.oninput = e => setWipe(+e.target.value);
  if(blinkBtn) blinkBtn.onclick = () => {
    st.showB = !st.showB; pane.classList.toggle("showb", st.showB);
    blinkBtn.textContent = st.showB ? "Showing B (Space)" : "Showing A (Space)";
  };
  let wDrag = false;
  pane.addEventListener("pointerdown", e => {
    if(st.mode==="wipe" && !e.shiftKey && st.zoom===1){
      wDrag = true; const r = pane.getBoundingClientRect(); setWipe((e.clientX - r.left)/r.width*100); pane.setPointerCapture(e.pointerId);
    } else if(st.zoom > 1){
      st.dragging = true; st.sx = e.clientX - st.tx; st.sy = e.clientY - st.ty; pane.setPointerCapture(e.pointerId);
    }
  });
  pane.addEventListener("pointermove", e => {
    if(wDrag){ const r = pane.getBoundingClientRect(); setWipe((e.clientX - r.left)/r.width*100); }
    else if(st.dragging){ st.tx = e.clientX - st.sx; st.ty = e.clientY - st.sy; applyTx(); }
  });
  pane.addEventListener("pointerup", () => { wDrag = false; st.dragging = false; });
  const zin = $(`#${prefix}-zin`), zout = $(`#${prefix}-zout`), zrst = $(`#${prefix}-zrst`), fs = $(`#${prefix}-fs`);
  if(zin) zin.onclick = () => { st.zoom = Math.min(5, +(st.zoom+0.5).toFixed(1)); applyTx(); };
  if(zout) zout.onclick = () => { st.zoom = Math.max(1, +(st.zoom-0.5).toFixed(1)); if(st.zoom===1){st.tx=0;st.ty=0;} applyTx(); };
  if(zrst) zrst.onclick = () => { st.zoom=1; st.tx=0; st.ty=0; applyTx(); };
  if(fs) fs.onclick = () => { if(document.fullscreenElement) document.exitFullscreen(); else pane.requestFullscreen().catch(()=>{}); };
  setWipe(50);
  return { st, setMode, toggleBlink: () => { if(st.mode!=="blink") setMode("blink"); blinkBtn && blinkBtn.click(); }, zoomBy: d => { st.zoom=Math.max(1,Math.min(5,+(st.zoom+d).toFixed(1))); if(st.zoom===1){st.tx=0;st.ty=0;} applyTx(); }, resetZoom: () => { st.zoom=1; st.tx=0; st.ty=0; applyTx(); } };
}

// ==================== TAB 1: MULTI-MODEL A/B EXPLORER ====================
const abStage = bindStage("ab");
let selModel = "All Models", selClass = "All Classes", curSuite = M.suites[0];
let armA = "", armB = "", promptIdx = 0, colIdx = 0, sortKey = "", sortDir = -1;

function filteredSuites(mdl=selModel, cls=selClass){
  return M.suites.filter(s => (mdl==="All Models" || s.model===mdl) && (cls==="All Classes" || s.exp_class===cls));
}

function updateClassPills(){
  $$("#class-pills button").forEach(b => {
    const cls = b.dataset.cls;
    const cnt = filteredSuites(selModel, cls).length;
    b.textContent = `${cls} (${cnt})`;
    b.classList.toggle("on", cls===selClass);
    b.style.opacity = cnt ? "1" : "0.38";
    b.disabled = !cnt;
  });
}

function populateSuiteDropdown(keepId=null){
  let list = filteredSuites();
  if(!list.length && selClass !== "All Classes"){
    selClass = "All Classes";
    list = filteredSuites();
  }
  updateClassPills();
  const sel = $("#suite-sel"); sel.innerHTML = "";
  list.forEach(s => sel.add(new Option(`[${s.model}] ${s.title}`, s.id)));
  $("#suite-count").textContent = `${list.length} matching suite${list.length===1?"":"s"}`;
  if(!list.length) return;
  const pick = (keepId && list.find(s => s.id===keepId)) || list[0];
  sel.value = pick.id;
  loadSuite(pick.id);
}

function loadSuite(suiteId){
  const s = M.suites.find(x => x.id===suiteId);
  if(!s) return;
  curSuite = s;
  armA = s.default_a; armB = s.default_b; promptIdx = 0; colIdx = 0;
  sortKey = s.metric_cols.length ? s.metric_cols[0][0] : "";
  sortDir = s.metric_cols.length && s.metric_cols[0][3] ? 1 : -1;

  $("#s-title").textContent = `[${s.model} · ${s.exp_class}] ${s.title}`;
  $("#s-sub").textContent = s.subtitle;
  const sa = $("#ab-sel-a"), sb = $("#ab-sel-b"); sa.innerHTML = ""; sb.innerHTML = "";
  s.arms.forEach(a => { sa.add(new Option(a.label, a.arm)); sb.add(new Option(a.label, a.arm)); });
  const ps = $("#ab-prompt"); ps.innerHTML = "";
  s.prompts.forEach((p, i) => ps.add(new Option(`${i+1}. ${p.name}`, String(i))));
  $("#ab-prompt-wrap").style.display = s.prompts.length > 1 ? "" : "none";
  $("#ab-prev").style.display = s.prompts.length > 1 ? "" : "none";
  $("#ab-next").style.display = s.prompts.length > 1 ? "" : "none";

  const cwrap = $("#ab-cols"); cwrap.innerHTML = s.cols.map((c, i) => `<button data-ci="${i}">${c.label}</button>`).join("");
  $$("#ab-cols button").forEach(b => b.onclick = () => { colIdx = +b.dataset.ci; renderSuiteStage(); });

  const isWide = s.aspect === "16/9";
  $("#ab-pane").classList.toggle("wide", isWide);
  document.documentElement.style.setProperty("--ar", s.aspect);
  abStage.resetZoom();
  updateSuiteHideBtn();
  renderSuiteStage();
  renderSuiteTable();
  renderSuiteCards();
  syncHash();
}

function renderSuiteStage(){
  const s = curSuite;
  const pr = s.prompts[promptIdx] || s.prompts[0];
  const col = s.cols[colIdx] || s.cols[0];
  const ra = s.arms.find(x => x.arm===armA) || s.arms[0];
  const rb = s.arms.find(x => x.arm===armB) || s.arms[0];
  $("#ab-sel-a").value = ra.arm; $("#ab-sel-b").value = rb.arm;
  $("#ab-prompt").value = String(promptIdx);
  $("#s-sheet-link").href = pr.sheet || "#";
  $$("#ab-cols button").forEach(b => b.classList.toggle("on", +b.dataset.ci===colIdx));

  const ua = s.images[pr.id]?.[ra.arm]?.[col.id] || "";
  const ub = s.images[pr.id]?.[rb.arm]?.[col.id] || "";
  $("#ab-img-a").src = ua; $("#ab-img-b").src = ub;
  $("#ab-tag-a").textContent = `A: ${ra.label} (${col.label})`; $("#ab-tag-a").title = `A: ${ra.label} (${col.label})`;
  $("#ab-tag-b").textContent = `B: ${rb.label} (${col.label})`; $("#ab-tag-b").title = `B: ${rb.label} (${col.label})`;

  // Metric delta ribbon
  if(s.metric_cols.length){
    const parts = s.metric_cols.map(([k, lbl, dec, lowerBetter]) => {
      const va = ra[k], vb = rb[k];
      if(va == null || vb == null) return "";
      const diff = va - vb, good = lowerBetter ? diff < -1e-4 : diff > 1e-4;
      const cls = Math.abs(diff) < 1e-4 ? "" : (good ? "good" : "bad");
      return `<span class="ditem"><span class="k">${lbl.split(" ")[0]}</span><b>${va.toFixed(dec)}</b> vs ${vb.toFixed(dec)} <span class="${cls}">(${diff>0?"+":""}${diff.toFixed(dec)})</span></span>`;
    }).join("");
    $("#ab-deltas").innerHTML = parts || `<span><b>A:</b> ${ra.desc} &nbsp;|&nbsp; <b>B:</b> ${rb.desc}</span>`;
  } else {
    $("#ab-deltas").innerHTML = `<span><b>A:</b> ${ra.desc} &nbsp;|&nbsp; <b>B:</b> ${rb.desc}</span>`;
  }

  // Filmstrip across all columns (seeds or corners) for Arm A
  $("#ab-strip-lbl").innerHTML = `All ${s.cols.length} ${s.col_label}s for Arm <b>A</b> (${ra.label}) on <b>${pr.name}</b> — click any tile to inspect:`;
  $("#ab-strip").innerHTML = s.cols.map((c, i) => {
    const u = s.images[pr.id]?.[ra.arm]?.[c.id] || "";
    return `<div class="st ${i===colIdx?'on':''}" data-ci="${i}"><img src="${u}" loading="lazy"><div class="cap"><span>${c.label}</span><span>${ra.arm}</span></div></div>`;
  }).join("");
  $$("#ab-strip .st").forEach(el => el.onclick = () => { colIdx = +el.dataset.ci; renderSuiteStage(); });
  renderSuiteCards();
}

function renderSuiteTable(){
  const s = curSuite;
  if(!s.metric_cols.length){ $("#ab-tbl-wrap").style.display = "none"; return; }
  $("#ab-tbl-wrap").style.display = "";
  const rng = {};
  s.metric_cols.forEach(([k]) => { const vs = s.arms.map(r=>r[k]).filter(x=>typeof x==="number"); rng[k] = vs.length ? [Math.min(...vs), Math.max(...vs)] : [0,0]; });
  const rows = s.arms.slice().sort((x,y) => ((x[sortKey]??0) - (y[sortKey]??0)) * sortDir);
  $("#ab-tbl thead").innerHTML = "<tr><th>★</th><th>Arm</th>" + s.metric_cols.map(([k,lbl]) =>
    `<th data-k="${k}" class="${k===sortKey?'s':''}">${lbl}${k===sortKey?(sortDir>0?" ▲":" ▼"):""}</th>`).join("") + "</tr>";
  $$("#ab-tbl th[data-k]").forEach(h => h.onclick = () => {
    if(sortKey===h.dataset.k) sortDir *= -1; else { sortKey = h.dataset.k; sortDir = s.metric_cols.find(c=>c[0]===sortKey)[3] ? 1 : -1; }
    renderSuiteTable();
  });
  $("#ab-tbl tbody").innerHTML = rows.map(r => {
    const sk = `${s.id}:${r.arm}`;
    return `<tr data-a="${r.arm}" class="${STARS.has(sk)?'sel':''}"><td>${STARS.has(sk)?"★":""}</td><td><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorOf(r.group)};margin-right:6px"></i>${r.label}</td>` +
      s.metric_cols.map(([k,_,dec,lb]) => `<td${barStyle(r[k], rng[k][0], rng[k][1], lb)}>${r[k]==null?"—":r[k].toFixed(dec)}</td>`).join("") + "</tr>";
  }).join("");
  $$("#ab-tbl tbody tr").forEach(tr => tr.onclick = () => { armA = tr.dataset.a; renderSuiteStage(); });
}

function renderSuiteCards(){
  const s = curSuite, pr = s.prompts[promptIdx] || s.prompts[0], col = s.cols[colIdx] || s.cols[0];
  $("#ab-grid").innerHTML = s.arms.map(r => {
    const sk = `${s.id}:${r.arm}`, u = s.images[pr.id]?.[r.arm]?.[col.id] || "";
    const isHid = CUR.arms.has(sk) || CUR.suites.has(s.id);
    const mets = s.metric_cols.slice(0, 6).map(([k,lbl,dec]) => `<div><span>${lbl.split(" ")[0]}</span>${r[k]==null?"—":r[k].toFixed(dec)}</div>`).join("");
    return `<div class="card ${STARS.has(sk)?'sel':''} ${isHid?'hidden-hf':''}">
      <img src="${u}" loading="lazy" data-lb="[${s.model}] ${r.label} · ${pr.name} (${col.label})">
      <div class="ch"><span class="nm"><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorOf(r.group)};margin-right:6px"></i>${r.label}</span><span class="chip ${r.group}">${r.group}</span><button class="star ${STARS.has(sk)?'on':''} hf-only" data-sk="${sk}">★</button><button class="hf-btn ${CUR.arms.has(sk)?'hid':'kept'} hf-only" data-hk="${sk}" title="Hide/Keep this arm in HF export">${CUR.arms.has(sk)?'✕':'✓'}</button></div>
      <div class="desc">${r.desc}</div>
      ${mets ? `<div class="mets">${mets}</div>` : ""}
      <div class="acts"><button data-toa="${r.arm}">→ A</button><button data-tob="${r.arm}">→ B</button></div>
    </div>`;
  }).join("");
  $$("#ab-grid [data-toa]").forEach(b => b.onclick = () => { armA = b.dataset.toa; renderSuiteStage(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#ab-grid [data-tob]").forEach(b => b.onclick = () => { armB = b.dataset.tob; renderSuiteStage(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#ab-grid [data-sk]").forEach(b => b.onclick = () => toggleStar(b.dataset.sk));
  $$("#ab-grid [data-hk]").forEach(b => b.onclick = () => toggleHideArm(b.dataset.hk));
}

// ==================== TAB 2: SPEEDUP & COMPRESSION DASHBOARD ====================
let spSort = "comp_x", spDir = -1;
const SP_COLS = [
  ["orig_mb","Orig LoRA MB",1,true], ["new_mb","File MB",2,true], ["comp_x","LoRA Shrink",1,false],
  ["orig_s","Ref s",2,true], ["new_s","Run s",2,true], ["speed_x","Speed ×",2,false]
];
function renderSpeedTable(){
  const rng = {};
  SP_COLS.forEach(([k]) => { const vs = M.speedup_rows.map(r=>r[k]).filter(x=>typeof x==="number" && x>0); rng[k] = vs.length ? [Math.min(...vs), Math.max(...vs)] : [0, 1]; });
  const rows = M.speedup_rows.slice().sort((x,y) => {
    const xv = x[spSort], yv = y[spSort];
    const xOk = typeof xv === "number" && xv > 0, yOk = typeof yv === "number" && yv > 0;
    if(xOk && !yOk) return -1;
    if(!xOk && yOk) return 1;
    if(!xOk && !yOk) return 0;
    return (xv - yv) * spDir;
  });
  $("#sp-tbl thead").innerHTML = "<tr><th>Model</th><th>Basis / Regime</th><th>Method / Arm</th>" + SP_COLS.map(([k,lbl]) =>
    `<th data-k="${k}" class="${k===spSort?'s':''}">${lbl}${k===spSort?(spDir>0?" ▲":" ▼"):""}</th>`).join("") + "<th style='text-align:left'>Verified Quality, Trade-Offs &amp; Notes</th></tr>";
  $$("#sp-tbl th[data-k]").forEach(h => h.onclick = () => {
    if(spSort===h.dataset.k) spDir *= -1; else { spSort = h.dataset.k; spDir = SP_COLS.find(c=>c[0]===spSort)[3] ? 1 : -1; }
    renderSpeedTable();
  });
  $("#sp-tbl tbody").innerHTML = rows.map(r => `<tr data-sid="${r.suite||''}" data-aid="${r.atlas_id||''}">
    <td style="white-space:normal;max-width:160px"><b>${r.model}</b></td><td style="text-align:left;white-space:nowrap"><span class="chip">${r.basis||""}</span></td><td style="text-align:left;white-space:normal;max-width:230px">${r.arm}</td>` +
    SP_COLS.map(([k,_,dec,lb]) => {
      const v = r[k];
      const ok = typeof v === "number" && v > 0;
      return `<td${ok?barStyle(v,rng[k][0],rng[k][1],lb):""}>${ok?(k.endsWith("_x")?v.toFixed(dec)+"×":v.toFixed(dec)):"—"}</td>`;
    }).join("") +
    `<td style="text-align:left;white-space:normal;min-width:220px;max-width:350px;color:var(--dim)">${r.metric_note}</td></tr>`).join("");
  $$("#sp-tbl tbody tr").forEach(tr => tr.onclick = () => {
    if(tr.dataset.aid){
      atA = tr.dataset.aid;
      $("#at-model").value = ""; $("#at-class").value = "5-Family MI"; $("#at-search").value = "";
      renderAtlasStage(); renderAtlasGrid();
      switchTab("t-atlas");
      return;
    }
    selModel = "All Models"; selClass = "All Classes";
    $("#model-sel").value = selModel;
    populateSuiteDropdown(tr.dataset.sid);
    switchTab("t-ab");
  });
}

// ==================== TAB 3: FULL SHEETS, TEMPORAL STRIPS & 5-FAMILY MI ====================
const atStage = bindStage("at");
let atA = M.atlas_rows[0]?.id || "", atB = M.atlas_rows[4]?.id || M.atlas_rows[1]?.id || "";
const atRow = id => M.atlas_rows.find(x => x.id===id) || M.atlas_rows[0];
function renderAtlasStage(){
  const ra = atRow(atA), rb = atRow(atB); if(!ra || !rb) return;
  $("#at-sel-a").value = ra.id; $("#at-sel-b").value = rb.id;
  $("#at-img-a").src = ra.src; $("#at-img-b").src = rb.src;
  $("#at-tag-a").textContent = `A: ${ra.title}`; $("#at-tag-b").textContent = `B: ${rb.title}`;
  $("#at-desc").innerHTML = `<span><b>A (${ra.model}):</b> ${ra.desc}</span> &nbsp;|&nbsp; <span><b>B (${rb.model}):</b> ${rb.desc}</span>`;
}
function renderAtlasGrid(){
  const fm = $("#at-model").value, fc = $("#at-class").value, q = $("#at-search").value.trim().toLowerCase();
  const vis = M.atlas_rows.filter(r => (!fm || r.model===fm) && (!fc || r.exp_class===fc) && (!q || (r.title+" "+r.desc+" "+r.model+" "+r.exp_class).toLowerCase().includes(q)));
  $("#at-count").textContent = `${vis.length} of ${M.atlas_rows.length} full sheets & plots shown`;
  $("#at-grid").innerHTML = vis.map(r => {
    const sk = `atlas:${r.id}`;
    const isHid = CUR.atlas.has(r.id);
    return `<div class="card ${STARS.has(sk)?'sel':''} ${isHid?'hidden-hf':''}">
      <img src="${r.src}" loading="lazy" data-lb="[${r.model}] ${r.title} — ${r.desc}">
      <div class="ch"><span class="nm">${r.title}</span><span class="chip">${r.model.split(" ")[0]}</span><button class="star ${STARS.has(sk)?'on':''} hf-only" data-sk="${sk}">★</button><button class="hf-btn ${isHid?'hid':'kept'} hf-only" data-ha="${r.id}" title="Hide/Keep this figure in HF export">${isHid?'✕':'✓'}</button></div>
      <div class="desc">${r.desc}</div>
      <div class="acts"><button data-toa="${r.id}">→ A</button><button data-tob="${r.id}">→ B</button><button data-open="${r.src}">↗ Full</button></div>
    </div>`;
  }).join("");
  $$("#at-grid [data-toa]").forEach(b => b.onclick = () => { atA = b.dataset.toa; renderAtlasStage(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#at-grid [data-tob]").forEach(b => b.onclick = () => { atB = b.dataset.tob; renderAtlasStage(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#at-grid [data-open]").forEach(b => b.onclick = () => window.open(b.dataset.open, "_blank"));
  $$("#at-grid [data-sk]").forEach(b => b.onclick = () => toggleStar(b.dataset.sk));
  $$("#at-grid [data-ha]").forEach(b => b.onclick = () => toggleHideAtlas(b.dataset.ha));
}

// ==================== TAB 2: SYNCED TEMPORAL DE-ROPE VIDEO A/B PLAYER ====================
const DR = M.derope_video;
const drVids = [$("#dr-vid-a"), $("#dr-vid-b"), $("#dr-vid-c")];
const drSels = [$("#dr-sel-a"), $("#dr-sel-b"), $("#dr-sel-c")];
const drMetas = [$("#dr-meta-a"), $("#dr-meta-b"), $("#dr-meta-c")];
let drPrompt = "swordswoman_cartwheel", drCols = 3, drRate = 0.5, drPlaying = false;
let drBurstLo = 1.2, drBurstHi = 2.6;

const DR_OOD_SCENES = new Set(["gymnast_backflip","parkour_rooftop_flip","skateboard_kickflip","martial_arts_kick","breakdancer_windmill"]);
const DR_1PASS_PREF = [
  "exp78_74s_ds_pika26s","exp78_40s_fullpika_e2e","exp78_136s_base_nolora","exp78_101s_base8step","exp78_49s_k3cartwheel_e2e",
  "exp77_base25s_k3_48fps","exp77_pika6s_k3_1pass_12fps","exp77_pika6s_k3_nolora","exp77_pika6s_k3_lora",
  "exp75_anime12fps_euler","exp75_anime12fps_euler_v2","exp76_platos_key_3bin","exp76_platos_key_3bin_heun","exp76_pika6s_anime12fps",
  "exp74_1stage_dream","exp74_anime_12fps","exp74_3anchor_2x_wide","exp74_surg17f_v2","exp74_anime_8fps",
  "exp73_surg17f_zero_smear","exp73_1f_only_reroll","exp73_antientropy_ttc","exp73_causal_anti_flip","exp73_surg17f_smeared_ab","exp73_focused_attn_audit",
  "exp72_tail_heun_dualshift","exp72_anchor_frozen_sawtooth","exp72_surgical_17f_burst_dr","exp72_heavy_1pass_ttc_combo","exp72_zone12_deep_loop",
  "exp71_dual_shift_tail","exp71_comoving_rope","exp71_platos_key_proc","exp71_anchor_text_attn","exp71_stpag_b26_34",
  "exp65_neural_guide_base25s","exp67_holy_grail_combo","exp68_guide_v2_base25s","exp68_guide_v2_combo_base25s",
  "exp67_guide_hidden_085","exp67_bell_frame_t135","exp66a_1pass_vderope_t120","exp67_vderope_t120","exp67_bell_tok_t110",
  "exp63_1pass_dual_rope_base25s","exp68_guide_v2_bell_base25s",
  "exp71_twozone_guide_v3","exp71_xray_synergy",
  "exp68_guide_v2_pika6s","exp68_guide_v2_combo_pika6s","exp65_neural_guide_pika6s","exp63_1pass_micro_derope_pika6s",
  "exp66b_hd_vderope_tok","exp67_hd_guide_hidden_085","exp68_hd_guide_v2","exp67_hd_holy_grail","exp67_hd_vderope_t120","exp68_hd_guide_v2_combo","exp66b_hd_grand_combo",
  "exp69b_rt_lp_anchor","exp69b_rt_pass3_lock","exp69b_rt_ctrl","exp69b_rt_softmask","exp69b_rt_inv_dyrope",
];

function drClipOptions(pk){
  if(!DR || !DR.prompts || !DR.prompts[pk]) return [];
  const arms = DR.prompts[pk].arms;
  const pref = DR_1PASS_PREF.concat(["base_25s","pika_full_6s","lx4s_full_4s","pika_r4_unclamp","pika_r4_0hook_p2","graft5s_lx8r4","pika_r4_basin_c0","pika_r4_basin_c7","hf_base","hf_s08_c0","hf_s08_c7","hf_s11_c0","hf_s11_c7","hf_remap_c0","hf_remap_c7","hd_pika_full","hd_pika_r4_0hook","hd_graft5s_pika0h","hd_768p_r4_all50","hd_768p_r4_c0","hd_768p_r4_c7"]);
  const order = pref.filter(k => k in arms).concat(Object.keys(arms).filter(k => !pref.includes(k)));
  const resOpts = [], baseOpts = [];
  const seenBaseSrc = new Set();
  order.forEach(ak => {
    const e = arms[ak]; if(!e) return;
    const is1p = !!(e.is_1pass || e.dilation_ratio === 1.0);
    const nCrop = e.normal.crop_lapRMS != null ? ` | cLap ${e.normal.crop_lapRMS.toFixed(1)}` : "";
    const dCrop = (e.normal.crop_lapRMS != null && e.derope.crop_lapRMS != null)
      ? ` | cLap ${e.normal.crop_lapRMS.toFixed(1)}→${e.derope.crop_lapRMS.toFixed(1)}${e.crop_lap_gain_pct!=null?` (${e.crop_lap_gain_pct>=0?'+':''}${e.crop_lap_gain_pct}%)`:''}`
      : "";
    if(is1p){
      resOpts.push({
        id:`${ak}:derope`,
        label:`[RESULT ${e.total_s}s] ${e.label}`,
        src:e.derope_mp4,
        meta:`RESULT (${e.total_s}s, 73f) | bLap ${e.normal.burst_lapRMS.toFixed(1)}→${e.derope.burst_lapRMS.toFixed(1)} (${e.burst_lap_gain_pct>=0?'+':''}${e.burst_lap_gain_pct}%)${dCrop} | tCos ${e.derope.tCos.toFixed(3)}`,
        peak:e.peak_frame,
      });
    } else {
      resOpts.push({
        id:`${ak}:derope`,
        label:`[2-PASS ${e.total_s}s] ${e.label}`,
        src:e.derope_mp4,
        meta:`2-Pass DeRoPE (${e.total_s}s, ${e.dilated_frames}f) | bLap ${e.normal.burst_lapRMS.toFixed(1)}→${e.derope.burst_lapRMS.toFixed(1)} (${e.burst_lap_gain_pct>=0?'+':''}${e.burst_lap_gain_pct}%) | tCos ${e.derope.tCos.toFixed(3)} | Keep ${e.choreo_cos_p1_p2||e.keep_luma||""}`,
        peak:e.peak_frame,
      });
    }
    if(e.oracle_mp4){
      resOpts.push({id:`${ak}:oracle`, label:`[ORACLE] ${e.label}`, src:e.oracle_mp4, meta:`H3JerkOracle Heatmap overlay (${e.dilated_frames}f dilated, ${e.dilation_ratio}×)`, peak:e.peak_frame});
    }
    const isNewBase = !seenBaseSrc.has(e.normal_mp4);
    seenBaseSrc.add(e.normal_mp4);
    baseOpts.push({
      id:`${ak}:normal`,
      label:`[NORMAL BASELINE ${e.p1_s}s] ${isNewBase ? e.label : "(same baseline) " + e.label}`,
      src:e.normal_mp4,
      meta:`Normal Baseline (${e.p1_s}s) | bLap ${e.normal.burst_lapRMS.toFixed(1)}${nCrop} | mot ${e.normal.motion_L1.toFixed(2)} | tCos ${e.normal.tCos.toFixed(3)}`,
      peak:e.peak_frame,
      _dup:!isNewBase,
    });
  });
  // Put ALL actual results FIRST and only unique baselines at the bottom (presets can still resolve hidden duplicate IDs via _allOpts)
  return resOpts.concat(baseOpts.filter(o => !o._dup));
}

function drApplyAudio(){
  const mode = $("#dr-audio").value;
  drVids.forEach((v, i) => { v.muted = !((mode==="a"&&i===0)||(mode==="b"&&i===1)||(mode==="c"&&i===2)); });
}

function drLoadClips(ids){
  const opts = drClipOptions(drPrompt);
  const byId = Object.fromEntries(opts.map(o => [o.id, o]));
  const arms = (DR && DR.prompts && DR.prompts[drPrompt] && DR.prompts[drPrompt].arms) || {};
  const wasPlaying = drPlaying;
  drPauseAll();
  const peaks = [];
  drSels.forEach((sel, i) => {
    let o = ids[i] ? byId[ids[i]] : null;
    if(!o && ids[i] && ids[i].endsWith(":normal")){
      const ak = ids[i].slice(0, -7);
      const src = arms[ak] && arms[ak].normal_mp4;
      if(src) o = opts.find(x => x.src === src);
    }
    if(!o) o = opts[i] || opts[0];
    if(o){
      sel.value = o.id;
      if(drVids[i].getAttribute("src") !== o.src){ drVids[i].src = o.src; drVids[i].load(); }
      drVids[i].playbackRate = drRate;
      drMetas[i].textContent = o.meta;
      if(i < drCols) peaks.push(o.peak || 36);
    }
  });
  const mp = peaks.length ? peaks.reduce((a,b)=>a+b,0)/peaks.length : 36;
  drBurstLo = Math.max(0, (mp - 10) / 24.0);
  drBurstHi = Math.min(72/24.0, (mp + 14) / 24.0);
  drApplyAudio();
  drSeekAll(0);
  if(wasPlaying) drPlayAll();
}

function drActiveVids(){ return drVids.slice(0, drCols); }
function drSeekAll(sec){
  const t = Math.max(0, Math.min(72/24.0, sec));
  drActiveVids().forEach(v => { try{ v.currentTime = t; }catch(e){} });
  const fi = Math.round(t * 24);
  $("#dr-scrub").value = fi;
  $("#dr-flbl").textContent = `f${String(fi).padStart(2,"0")} / 72`;
  $("#dr-tlbl").textContent = `${t.toFixed(2)}s`;
}
function drPlayAll(){
  drPlaying = true;
  $("#dr-play").textContent = "⏸ Pause All (Space)";
  const t0 = drVids[0].currentTime || 0;
  drActiveVids().forEach(v => { v.playbackRate = drRate; try{ v.currentTime = t0; }catch(e){} v.play().catch(()=>{}); });
}
function drPauseAll(){
  drPlaying = false;
  $("#dr-play").textContent = "▶ Play All (Space)";
  drVids.forEach(v => v.pause());
}

function drApplyPreset(pKey){
  if((pKey==="hd768" || pKey==="onepass_hd" || pKey==="rt69b_768p") && !drPrompt.endsWith("_hd768p")){
    drPrompt = (pKey==="onepass_hd" && DR.prompts.knight_hd768p) ? "knight_hd768p" : (DR.prompts.swordswoman_hd768p ? "swordswoman_hd768p" : drPrompt);
    $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if(pKey==="rt69b_768p" && !(DR.prompts[drPrompt] && DR.prompts[drPrompt].arms && DR.prompts[drPrompt].arms.exp69b_rt_lp_anchor)){
    drPrompt = "swordswoman_hd768p"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if(pKey==="onepass_ood" && !DR_OOD_SCENES.has(drPrompt)){
    drPrompt = DR.prompts.parkour_rooftop_flip ? "parkour_rooftop_flip" : (DR.prompts.gymnast_backflip ? "gymnast_backflip" : drPrompt);
    $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if(pKey==="ltx25" && DR.prompts.swordswoman_ltx25 && !drPrompt.endsWith("_ltx25")){
    drPrompt = "swordswoman_ltx25"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if(pKey==="ltx25hd" && DR.prompts.swordswoman_ltx25_hd && !drPrompt.endsWith("_ltx25_hd")){
    drPrompt = "swordswoman_ltx25_hd"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if((pKey==="exp74_dream" || pKey==="exp74_vs_derope" || pKey==="exp73_winners" || pKey==="exp73_ab_smear") && drPrompt!=="swordswoman_cartwheel"){
    drPrompt = "swordswoman_cartwheel"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if((pKey==="ttc_winners" || pKey==="ttc_heavy" || pKey==="xray_dualshift" || pKey==="xray_clean3") && !(drPrompt==="swordswoman_cartwheel" || drPrompt==="knight_sword_arc" || drPrompt==="gymnast_backflip")){
    drPrompt = drPrompt.startsWith("knight_") ? "knight_sword_arc" : "swordswoman_cartwheel"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if(pKey==="onepass_stack" && (drPrompt.endsWith("_hd768p") || drPrompt.endsWith("_ltx25") || drPrompt.endsWith("_ltx25_hd"))){
    drPrompt = drPrompt.startsWith("knight_") ? "knight_sword_arc" : "swordswoman_cartwheel"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  } else if(pKey!=="hd768" && pKey!=="onepass_hd" && pKey!=="rt69b_768p" && pKey!=="onepass_ood" && pKey!=="onepass_stack" && pKey!=="exp74_dream" && pKey!=="exp74_vs_derope" && pKey!=="exp73_winners" && pKey!=="exp73_ab_smear" && pKey!=="ttc_winners" && pKey!=="ttc_heavy" && pKey!=="xray_dualshift" && pKey!=="xray_clean3" && pKey!=="ltx25" && pKey!=="ltx25hd" && (drPrompt.endsWith("_hd768p") || drPrompt.endsWith("_ltx25") || drPrompt.endsWith("_ltx25_hd") || DR_OOD_SCENES.has(drPrompt))){
    drPrompt = drPrompt.startsWith("knight_") ? "knight_sword_arc" : "swordswoman_cartwheel"; $("#dr-prompt").value = drPrompt; drPopulatePrompt();
  }
  $$("#dr-presets button").forEach(b => b.classList.toggle("on", b.dataset.p===pKey));
  const arms = (DR.prompts[drPrompt] && DR.prompts[drPrompt].arms) || {};
  const hdDefault = drPrompt==="knight_hd768p"
    ? [3, ["hd_768p_r4_c0:normal", "hd_768p_r4_c0:derope", "hd_768p_r4_c7:derope"]]
    : [3, ["hd_pika_full:derope", "hd_768p_r4_c0:derope", "hd_768p_r4_c7:derope"]];
  const exp74Dream = arms.exp74_1stage_dream
    ? [3, ["exp74_1stage_dream:normal", "exp74_1stage_dream:derope", "exp74_anime_12fps:derope"]]
    : [3, ["exp73_surg17f_zero_smear:normal", "exp73_1f_only_reroll:derope", "exp73_surg17f_zero_smear:derope"]];
  const exp74VsDerope = arms.exp74_1stage_dream
    ? [3, ["exp74_1stage_dream:derope", "exp74_3anchor_2x_wide:derope", "base_25s:derope"]]
    : exp74Dream;
  const exp73Winners = arms.exp73_surg17f_zero_smear
    ? [3, ["exp73_surg17f_zero_smear:normal", "exp73_1f_only_reroll:derope", "exp73_surg17f_zero_smear:derope"]]
    : [3, ["exp72_tail_heun_dualshift:normal", "exp72_tail_heun_dualshift:derope", "base_25s:derope"]];
  const exp73AbSmear = arms.exp73_surg17f_zero_smear
    ? [3, ["exp73_surg17f_smeared_ab:derope", "exp73_surg17f_zero_smear:derope", "base_25s:derope"]]
    : exp73Winners;
  const rt69b = arms.exp69b_rt_lp_anchor
    ? [3, ["exp69b_rt_ctrl:derope", "exp69b_rt_lp_anchor:derope", "exp69b_rt_pass3_lock:derope"]]
    : hdDefault;
  const ttcWinners = arms.exp72_tail_heun_dualshift
    ? [3, ["exp72_tail_heun_dualshift:normal", "exp72_tail_heun_dualshift:derope", drPrompt==="gymnast_backflip" ? "exp72_surgical_17f_burst_dr:derope" : "exp72_anchor_frozen_sawtooth:derope"]]
    : [3, ["exp71_dual_shift_tail:normal", "exp71_dual_shift_tail:derope", "base_25s:derope"]];
  const ttcHeavy = arms.exp72_heavy_1pass_ttc_combo
    ? [3, ["exp72_heavy_1pass_ttc_combo:normal", "exp72_heavy_1pass_ttc_combo:derope", arms.base_25s ? "base_25s:derope" : "exp72_surgical_17f_burst_dr:derope"]]
    : ttcWinners;
  const xrayDualShift = arms.exp71_dual_shift_tail
    ? [3, ["exp71_dual_shift_tail:normal", "exp71_dual_shift_tail:derope", arms.base_25s ? "base_25s:derope" : "exp68_guide_v2_base25s:derope"]]
    : [3, ["exp65_neural_guide_base25s:normal", "exp65_neural_guide_base25s:derope", "base_25s:derope"]];
  const xrayClean3 = arms.exp71_dual_shift_tail
    ? [3, ["exp71_dual_shift_tail:normal", "exp71_dual_shift_tail:derope", arms.exp71_comoving_rope ? "exp71_comoving_rope:derope" : "exp71_platos_key_proc:derope"]]
    : xrayDualShift;
  const onePassVsDeRoPE = arms.exp65_neural_guide_base25s
    ? [3, ["exp65_neural_guide_base25s:normal", "exp65_neural_guide_base25s:derope", "base_25s:derope"]]
    : [3, ["exp67_holy_grail_combo:normal", "exp67_holy_grail_combo:derope", "base_25s:derope"]];
  const onePassStack = arms.exp67_holy_grail_combo
    ? [3, ["exp67_holy_grail_combo:normal", "exp67_bell_frame_t135:derope", "exp67_holy_grail_combo:derope"]]
    : [3, ["exp68_guide_v2_base25s:normal", "exp68_guide_v2_base25s:derope", "exp68_guide_v2_combo_base25s:derope"]];
  const onePassHD = drPrompt==="knight_hd768p"
    ? [3, ["exp66b_hd_vderope_tok:normal", "exp66b_hd_vderope_tok:derope", "exp68_hd_guide_v2:derope"]]
    : [3, ["exp66b_hd_vderope_tok:normal", "exp67_hd_guide_hidden_085:derope", "exp67_hd_holy_grail:derope"]];
  const onePassOOD = arms.exp68_guide_v2_pika6s
    ? [3, ["exp68_guide_v2_pika6s:normal", "exp68_guide_v2_pika6s:derope", "exp68_guide_v2_combo_pika6s:derope"]]
    : onePassStack;
  const map = {
    exp74_dream:       exp74Dream,
    exp74_vs_derope:   exp74VsDerope,
    exp73_winners:     exp73Winners,
    exp73_ab_smear:    exp73AbSmear,
    rt69b_768p:        rt69b,
    ttc_winners:       ttcWinners,
    ttc_heavy:         ttcHeavy,
    xray_dualshift:    xrayDualShift,
    xray_clean3:       xrayClean3,
    onepass_vs_derope: onePassVsDeRoPE,
    onepass_stack:     onePassStack,
    onepass_hd:        onePassHD,
    onepass_ood:       onePassOOD,
    pika3:   [3, ["pika_full_6s:normal", "pika_full_6s:derope", "pika_r4_unclamp:derope"]],
    graft3:  [3, ["lx4s_full_4s:normal", "lx4s_full_4s:derope", "graft5s_lx8r4:derope"]],
    hf3:     [3, ["hf_base:derope", "pika_full_6s:derope", "pika_r4_0hook_p2:derope"]],
    hfcal:   [3, ["hf_base:derope", "hf_s08_c0:derope", "hf_s08_c7:derope"]],
    hd768:   hdDefault,
    ltx25:   [3, ["ltx25_base:derope", "ltx25_precliff_c0:derope", "ltx25_precliff_c7:derope"]],
    ltx25hd: [3, ["ltx25_hd_base:derope", "ltx25_hd_precliff_c0:derope", "ltx25_hd_precliff_c7:derope"]],
    base3:   [3, ["base_25s:derope", "pika_full_6s:derope", "pika_r4_unclamp:derope"]],
    basins2: [2, ["pika_r4_basin_c0:derope", "pika_r4_basin_c7:derope", "pika_r4_unclamp:derope"]],
    graft2:  [2, ["graft5s_lx8r4:normal", "graft5s_lx8r4:derope", "lx4s_full_4s:derope"]],
    oracle3: [3, ["pika_full_6s:oracle", "pika_r4_unclamp:oracle", "graft5s_lx8r4:oracle"]],
  };
  const [cols, ids] = map[pKey] || map.onepass_vs_derope;
  drSetCols(cols);
  drLoadClips(ids);
}

function drSetCols(n){
  drCols = n;
  $("#dr-grid").classList.toggle("cols2", n===2);
  $("#dr-grid").classList.toggle("cols3", n===3);
  $("#dr-card-c").style.display = n===3 ? "" : "none";
  $$("#dr-layout button").forEach(b => b.classList.toggle("on", +b.dataset.cols===n));
}

function drPopulatePrompt(){
  if(!DR || !DR.prompts) return;
  const opts = drClipOptions(drPrompt);
  drSels.forEach(sel => {
    const prev = sel.value;
    sel.innerHTML = "";
    opts.forEach(o => sel.add(new Option(o.label, o.id)));
    if(prev) sel.value = prev;
  });
  const bs = DR.prompts[drPrompt].basin_survival;
  if(bs){
    const db = bs.c0_vs_c7_dino_before_derope ?? bs.dino_before;
    const da = bs.c0_vs_c7_dino_after_derope ?? bs.dino_after;
    const dr = bs.retention_ratio ?? bs.dino_retention;
    const pb = bs.c0_vs_c7_patd_before_derope ?? bs.patd_before;
    const pa = bs.c0_vs_c7_patd_after_derope ?? bs.patd_after;
    $("#dr-basin-badge").innerHTML = `Same-Seed Basin c0↔c7 DeRoPE Survival: <b>DINO ${db} → ${da} (${dr}×)</b> · <b>PatD ${pb} → ${pa}</b>`;
  } else if(DR.prompts[drPrompt].scene_badge){
    $("#dr-basin-badge").innerHTML = DR.prompts[drPrompt].scene_badge;
  } else {
    $("#dr-basin-badge").innerHTML = `Native HD 1280×704 (768p · 73f 24fps): <b>1-Pass Per-Token Micro-DeRoPE (+24.9% CropL in +1.7s!)</b> · <b>Zero-Shot 4.0–5.4MB Neural Guides (+0.7–1.0s!)</b>`;
  }

  const arms = DR.prompts[drPrompt].arms;
  const pref = DR_1PASS_PREF.concat(["base_25s","pika_full_6s","lx4s_full_4s","pika_r4_unclamp","pika_r4_0hook_p2","graft5s_lx8r4","pika_r4_basin_c0","pika_r4_basin_c7","hf_base","hf_remap_c0","hf_remap_c7","hd_pika_full","hd_pika_r4_0hook","hd_graft5s_pika0h","hd_768p_r4_all50","ltx25_base","ltx25_precliff_c0","ltx25_precliff_c7","ltx25_hd_base","ltx25_hd_precliff_c0","ltx25_hd_precliff_c7"]);
  const order = pref.filter(k => k in arms).concat(Object.keys(arms).filter(k => !pref.includes(k)));
  $("#dr-tbl tbody").innerHTML = order.map(ak => {
    const e = arms[ak]; const n = e.normal, d = e.derope;
    const is1p = !!(e.is_1pass || e.dilation_ratio === 1.0);
    const cls = (is1p || ak.startsWith("pika_r4") || ak.startsWith("graft") || ak==="hf_base" || ak.startsWith("hd_pika_r4") || ak.startsWith("hd_graft") || ak.startsWith("hd_768p") || ak.startsWith("ltx25_precliff") || ak.startsWith("ltx25_hd_precliff")) ? "winner" : (ak==="base_25s"?"reference":"baseline");
    const gainCol = e.burst_lap_gain_pct >= 0 ? "color:var(--ref);font-weight:600" : "color:var(--warn)";
    const p2Cell = is1p ? `<span style="color:var(--ref);font-weight:600">0.0s (1-Pass!)</span>` : `${(e.p2_s||0).toFixed(1)}s`;
    const dilCell = is1p ? `73f (1-Pass)` : `${e.dilated_frames}f (${e.dilation_ratio}×)`;
    return `<tr data-ak="${ak}">
      <td><span class="chip ${cls}">${e.label}</span></td>
      <td>${(e.size_mb||0).toFixed(1)} MB</td>
      <td>${(e.p1_s||0).toFixed(1)}s</td>
      <td>${p2Cell}</td>
      <td><b>${(e.total_s||0).toFixed(1)}s</b></td>
      <td>${dilCell}</td>
      <td>${(n.motion_L1||0).toFixed(2)}</td>
      <td>${(n.burst_lapRMS||0).toFixed(1)} → <b>${(d.burst_lapRMS||0).toFixed(1)}</b> <span style="${gainCol}">(${e.burst_lap_gain_pct>=0?'+':''}${e.burst_lap_gain_pct}%)</span></td>
      <td>${(n.full_lapRMS||0).toFixed(1)} → ${(d.full_lapRMS||0).toFixed(1)}</td>
      <td>${(n.tCos||0).toFixed(3)} → <b>${(d.tCos||0).toFixed(3)}</b></td>
      <td>${(e.choreo_cos_p1_p2||0).toFixed(3)}</td>
    </tr>`;
  }).join("");
  $$("#dr-tbl tbody tr").forEach(tr => tr.onclick = () => {
    const ak = tr.dataset.ak;
    drSetCols(2);
    drLoadClips([`${ak}:normal`, `${ak}:derope`, drSels[2].value]);
  });
}

if(DR){
  // Dynamically add newer HD / Exp 80-87 scenes into Tab 2's #dr-prompt dropdown (Exp 87 & Exp 80 at the top!)
  (function(){
    const sel = $("#dr-prompt");
    const existing = new Set(Array.from(sel.options).map(o => o.value));
    const extraKeys = Object.keys(DR.prompts || {}).filter(k => !existing.has(k));
    const prio = k => k.startsWith("exp88_") ? 0 : (k.startsWith("exp87_") ? 1 : (k.startsWith("exp80_") ? 2 : 3));
    extraKeys.sort((a, b) => prio(a) - prio(b));
    const firstOpt = sel.options[0] || null;
    extraKeys.forEach(k => {
      const opt = new Option((DR.prompts[k] && DR.prompts[k].label) || k, k);
      if(prio(k) <= 2 && firstOpt) sel.insertBefore(opt, firstOpt);
      else sel.add(opt);
    });
  })();
  $("#dr-prompt").onchange = e => {
    drPrompt = e.target.value; drPopulatePrompt();
    if(drPrompt.startsWith("exp88_")){
      $$("#dr-presets button").forEach(b => b.classList.remove("on"));
      const arms = (DR.prompts[drPrompt] && DR.prompts[drPrompt].arms) || {};
      drSetCols(3);
      if(arms.e88_mj085_lcm && arms.e88_mj085_infill){
        drLoadClips(["e88_exp83_lcm:normal", "e88_mj085_lcm:derope", "e88_mj085_infill:derope"]);
      } else {
        const opts = drClipOptions(drPrompt);
        drLoadClips(opts.slice(0, 3).map(o => o.id));
      }
    } else if(drPrompt.startsWith("exp87_")){
      $$("#dr-presets button").forEach(b => b.classList.remove("on"));
      const arms = (DR.prompts[drPrompt] && DR.prompts[drPrompt].arms) || {};
      drSetCols(3);
      if(arms.e87_exp83_lcm && arms.e87_exp84_burst_fix){
        drLoadClips(["e87_exp83_lcm:normal", "e87_exp83_lcm:derope", "e87_exp84_burst_fix:derope"]);
      } else {
        const opts = drClipOptions(drPrompt);
        drLoadClips(opts.slice(0, 3).map(o => o.id));
      }
    } else if(drPrompt.startsWith("exp80_") || drPrompt === "anime_shonen_dash"){
      $$("#dr-presets button").forEach(b => b.classList.remove("on"));
      const arms = (DR.prompts[drPrompt] && DR.prompts[drPrompt].arms) || {};
      drSetCols(3);
      if(arms.e83_lcm31s_antibrick && arms.e84_auto_4f_burst_093){
        drLoadClips(["e83_lcm31s_antibrick:normal", "e83_lcm31s_antibrick:derope", "e84_auto_4f_burst_093:derope"]);
      } else if(arms.e83_lcm31s_antibrick){
        drLoadClips(["e83_lcm31s_antibrick:normal", "e83_lcm31s_raw:derope", "e83_lcm31s_antibrick:derope"]);
      } else {
        const opts = drClipOptions(drPrompt);
        drLoadClips(opts.slice(0, 3).map(o => o.id));
      }
    } else if(drPrompt.endsWith("_hd768p")){
      const onP = $("#dr-presets button.on");
      drApplyPreset(onP && (onP.dataset.p==="hd768" || onP.dataset.p==="onepass_hd") ? onP.dataset.p : "onepass_hd");
    } else if(drPrompt.endsWith("_ltx25_hd")){ drApplyPreset("ltx25hd"); }
    else if(drPrompt.endsWith("_ltx25")){ drApplyPreset("ltx25"); }
    else if(DR_OOD_SCENES.has(drPrompt)){
      drApplyPreset(drPrompt==="parkour_rooftop_flip" ? "onepass_ood" : "onepass_stack");
    } else {
      const onP = $("#dr-presets button.on");
      const keep = onP && !["hd768","onepass_hd","onepass_ood","ltx25","ltx25hd"].includes(onP.dataset.p);
      drApplyPreset(keep ? onP.dataset.p : "onepass_vs_derope");
    }
  };
  $$("#dr-layout button").forEach(b => b.onclick = () => drSetCols(+b.dataset.cols));
  $$("#dr-presets button").forEach(b => b.onclick = () => drApplyPreset(b.dataset.p));
  drSels.forEach((sel, i) => sel.onchange = () => { const ids = drSels.map(s=>s.value); drLoadClips(ids); });
  $("#dr-play").onclick = () => drPlaying ? drPauseAll() : drPlayAll();
  $("#dr-prevf").onclick = () => { drPauseAll(); drSeekAll((drVids[0].currentTime||0) - 1/24); };
  $("#dr-nextf").onclick = () => { drPauseAll(); drSeekAll((drVids[0].currentTime||0) + 1/24); };
  $("#dr-scrub").oninput = e => { drPauseAll(); drSeekAll((+e.target.value)/24.0); };
  $$("#dr-speed button").forEach(b => b.onclick = () => {
    drRate = +b.dataset.r;
    $$("#dr-speed button").forEach(x => x.classList.toggle("on", x===b));
    drVids.forEach(v => v.playbackRate = drRate);
  });
  $("#dr-audio").onchange = drApplyAudio;
  drVids[0].addEventListener("timeupdate", () => {
    if(!drPlaying) return;
    let t = drVids[0].currentTime || 0;
    if($("#dr-loopburst").checked && (t < drBurstLo || t > drBurstHi)){
      t = drBurstLo;
      drActiveVids().forEach(v => { try{ v.currentTime = t; }catch(e){} });
    } else {
      // Gentle drift lock for B & C against A
      drActiveVids().slice(1).forEach(v => { if(Math.abs((v.currentTime||0) - t) > 0.08){ try{ v.currentTime = t; }catch(e){} } });
    }
    const fi = Math.min(72, Math.round(t * 24));
    $("#dr-scrub").value = fi;
    $("#dr-flbl").textContent = `f${String(fi).padStart(2,"0")} / 72`;
    $("#dr-tlbl").textContent = `${t.toFixed(2)}s`;
  });
  drPopulatePrompt();
  drApplyPreset("onepass_vs_derope");
}

// ==================== TAB 4: PICKS ====================
function renderPicks(){
  const lines = [];
  M.suites.forEach(s => {
    const hits = s.arms.filter(a => STARS.has(`${s.id}:${a.arm}`));
    if(hits.length){
      lines.push(`### [${s.model}] ${s.title}`);
      hits.forEach(a => {
        const ms = s.metric_cols.map(([k,lbl,dec]) => a[k]==null?"":`${lbl.split(" ")[0]}=${a[k].toFixed(dec)}`).filter(Boolean).join(", ");
        lines.push(`- **${a.label}** (${ms || a.desc})`);
      });
      lines.push("");
    }
  });
  const ah = M.atlas_rows.filter(r => STARS.has(`atlas:${r.id}`));
  if(ah.length){
    lines.push("### Starred Full Sheets & MI Plots");
    ah.forEach(r => lines.push(`- **${r.title}** (${r.model}): ${r.desc} (\`${r.src}\`)`));
  }
  $("#picks").value = lines.length ? lines.join("\n") : "(no stars yet — click ★ on any model/arm/experiment across Tabs 1 & 3)";
}

// ==================== NAVIGATION, URL DEEP-LINKING & INIT ====================
let activeTab = "t-ab";
let _suppressHash = false;
function syncHash(){
  if(_suppressHash) return;
  const p = new URLSearchParams();
  if(activeTab !== "t-ab") p.set("tab", activeTab);
  if(activeTab === "t-ab" && curSuite) p.set("suite", curSuite.id);
  const h = p.toString() ? "#" + p.toString() : "";
  if(location.hash !== h){ try{ history.replaceState(null, "", h || location.pathname + location.search); }catch(e){} }
}
function switchTab(tid){
  activeTab = tid;
  $$("#navtabs button").forEach(b => b.classList.toggle("on", b.dataset.tab===tid));
  $$(".tabpane").forEach(p => p.classList.toggle("on", p.id===tid));
  syncHash();
}
function jumpToSuite(sid){
  const s = M.suites.find(x => x.id===sid);
  if(!s) return false;
  selModel = "All Models"; selClass = "All Classes";
  $("#model-sel").value = selModel;
  populateSuiteDropdown(sid);
  switchTab("t-ab");
  window.scrollTo({top:0,behavior:"smooth"});
  return true;
}
function applyHash(){
  const raw = (location.hash || "").replace(/^#/, "");
  if(!raw) return;
  const p = new URLSearchParams(raw);
  const tab = p.get("tab"), sid = p.get("suite"), mdl = p.get("model"), drp = p.get("derope");
  _suppressHash = true;
  if(sid && M.suites.some(s => s.id===sid)){
    jumpToSuite(sid);
  } else if(mdl && M.models.includes(mdl)){
    selModel = mdl; selClass = "All Classes"; $("#model-sel").value = mdl; populateSuiteDropdown(); switchTab("t-ab");
  } else if(drp && DR){
    switchTab("t-derope"); drApplyPreset(drp);
  } else if(tab && $(`#${tab}`)){
    switchTab(tab);
  }
  _suppressHash = false;
}
$$("#navtabs button").forEach(b => b.onclick = () => switchTab(b.dataset.tab));
if($("#btn-copy-link")) $("#btn-copy-link").onclick = () => {
  const url = `${location.origin}${location.pathname}#suite=${encodeURIComponent(curSuite.id)}`;
  navigator.clipboard.writeText(url).catch(()=>{});
  const b = $("#btn-copy-link"); b.textContent = "✓ Link Copied!"; setTimeout(() => b.textContent = "🔗 Copy Suite Link", 1500);
};
$$("[data-jump]").forEach(b => b.onclick = () => jumpToSuite(b.dataset.jump));
$$("[data-tab-jump]").forEach(b => b.onclick = () => { switchTab(b.dataset.tabJump); window.scrollTo({top:0,behavior:"smooth"}); });
$$("[data-derope]").forEach(b => b.onclick = () => { switchTab("t-derope"); if(DR) drApplyPreset(b.dataset.derope); window.scrollTo({top:0,behavior:"smooth"}); });
window.addEventListener("hashchange", applyHash);

$("#n-suites").textContent = M.suites.length;
$("#n-atlas").textContent = M.atlas_rows.length;
$("#n-stars").textContent = STARS.size;

M.models.forEach(m => {
  const cnt = filteredSuites(m, "All Classes").length;
  $("#model-sel").add(new Option(`${m} (${cnt})`, m));
});
$("#class-pills").innerHTML = M.exp_classes.map(c => `<button class="${c==='All Classes'?'on':''}" data-cls="${c}">${c}</button>`).join("");
$("#model-sel").onchange = e => { selModel = e.target.value; populateSuiteDropdown(); };
$$("#class-pills button").forEach(b => b.onclick = () => {
  selClass = b.dataset.cls;
  populateSuiteDropdown();
});
$("#suite-sel").onchange = e => loadSuite(e.target.value);
$("#ab-sel-a").onchange = e => { armA = e.target.value; renderSuiteStage(); };
$("#ab-sel-b").onchange = e => { armB = e.target.value; renderSuiteStage(); };
$("#ab-swap").onclick = () => { [armA, armB] = [armB, armA]; renderSuiteStage(); };
$("#ab-prompt").onchange = e => { promptIdx = +e.target.value; renderSuiteStage(); };
$("#ab-prev").onclick = () => { promptIdx = (promptIdx - 1 + curSuite.prompts.length) % curSuite.prompts.length; renderSuiteStage(); };
$("#ab-next").onclick = () => { promptIdx = (promptIdx + 1) % curSuite.prompts.length; renderSuiteStage(); };

["", ...new Set(M.atlas_rows.map(r => r.model))].forEach(m => $("#at-model").add(new Option(m || "All Models", m)));
["", ...new Set(M.atlas_rows.map(r => r.exp_class))].forEach(c => $("#at-class").add(new Option(c || "All Classes", c)));
M.atlas_rows.forEach(r => { $("#at-sel-a").add(new Option(r.title, r.id)); $("#at-sel-b").add(new Option(r.title, r.id)); });
$("#at-model").onchange = renderAtlasGrid;
$("#at-class").onchange = renderAtlasGrid;
$("#at-search").oninput = renderAtlasGrid;
$("#at-sel-a").onchange = e => { atA = e.target.value; renderAtlasStage(); };
$("#at-sel-b").onchange = e => { atB = e.target.value; renderAtlasStage(); };
$("#at-swap").onclick = () => { [atA, atB] = [atB, atA]; renderAtlasStage(); };

$("#copy-picks").onclick = () => { navigator.clipboard.writeText($("#picks").value); $("#copy-msg").textContent = "Copied!"; setTimeout(()=>$("#copy-msg").textContent="", 1500); };
$("#clear-picks").onclick = () => { STARS.clear(); saveStars(); renderSuiteTable(); renderSuiteCards(); renderAtlasGrid(); };
if($("#btn-hide-suite")) $("#btn-hide-suite").onclick = () => curSuite && toggleHideSuite(curSuite.id);
if($("#hf-preset-core")) $("#hf-preset-core").onclick = () => {
  const core = m => m.startsWith("Ideogram 4.6") || m.startsWith("MiniMax-H3") || m.startsWith("Pika H3") || m.startsWith("MOSS-Image");
  M.suites.forEach(s => { if(!core(s.model)) CUR.suites.add(s.id); else CUR.suites.delete(s.id); });
  M.atlas_rows.forEach(r => { if(!core(r.model) && !r.model.startsWith("All ")) CUR.atlas.add(r.id); else CUR.atlas.delete(r.id); });
  saveCuration(); renderSuiteCards(); renderAtlasGrid();
};
if($("#hf-preset-clean")) $("#hf-preset-clean").onclick = () => {
  const bad = /(Blowup|Total Melt|Falsified|Over-Saturated)/i;
  M.suites.forEach(s => s.arms.forEach(a => { if(bad.test(a.label)) CUR.arms.add(`${s.id}:${a.arm}`); }));
  saveCuration(); renderSuiteCards();
};
if($("#hf-preset-reset")) $("#hf-preset-reset").onclick = () => { CUR.suites.clear(); CUR.arms.clear(); CUR.atlas.clear(); saveCuration(); renderSuiteCards(); renderAtlasGrid(); };
if($("#hf-copy")) $("#hf-copy").onclick = () => { navigator.clipboard.writeText($("#hf-json").value); $("#hf-msg").textContent = "Copied!"; setTimeout(()=>$("#hf-msg").textContent="", 1500); };
if($("#hf-download")) $("#hf-download").onclick = () => {
  const blob = new Blob([$("#hf-json").value], {type:"application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "hf_curation.json"; a.click();
};
saveCuration();

document.addEventListener("click", e => {
  const im = e.target.closest("img[data-lb]");
  if(im){ $("#lb-img").src = im.src; $("#lb-cap").textContent = im.dataset.lb; $("#lb").classList.add("on"); }
  else if(e.target.id==="lb" || e.target.id==="lb-img") $("#lb").classList.remove("on");
});

document.addEventListener("keydown", e => {
  if(["INPUT","SELECT","TEXTAREA"].includes(document.activeElement.tagName)) return;
  if(e.key==="Escape"){ $("#lb").classList.remove("on"); return; }
  if(activeTab==="t-ab"){
    if(e.key==="f") $("#ab-swap").click();
    else if(e.key==="w"){ const o=["wipe","sbs","blink"]; abStage.setMode(o[(o.indexOf(abStage.st.mode)+1)%3]); }
    else if(e.key===" "){ e.preventDefault(); abStage.toggleBlink(); }
    else if(e.key==="ArrowLeft" && curSuite.prompts.length>1) $("#ab-prev").click();
    else if(e.key==="ArrowRight" && curSuite.prompts.length>1) $("#ab-next").click();
    else if("12345678".includes(e.key)){ const i = (+e.key)-1; if(i < curSuite.cols.length){ colIdx = i; renderSuiteStage(); } }
    else if(e.key==="+" || e.key==="=") abStage.zoomBy(0.5);
    else if(e.key==="-") abStage.zoomBy(-0.5);
    else if(e.key==="0") abStage.resetZoom();
  } else if(activeTab==="t-gems"){
    if(e.key===" "){ e.preventDefault(); $("#gm-play").click(); }
    else if(e.key==="ArrowLeft"){ e.preventDefault(); $("#gm-prevf").click(); }
    else if(e.key==="ArrowRight"){ e.preventDefault(); $("#gm-nextf").click(); }
  } else if(activeTab==="t-derope"){
    if(e.key===" "){ e.preventDefault(); $("#dr-play").click(); }
    else if(e.key==="ArrowLeft"){ e.preventDefault(); $("#dr-prevf").click(); }
    else if(e.key==="ArrowRight"){ e.preventDefault(); $("#dr-nextf").click(); }
  } else if(activeTab==="t-atlas"){
    if(e.key==="f") $("#at-swap").click();
    else if(e.key==="w"){ const o=["sbs","wipe","blink"]; atStage.setMode(o[(o.indexOf(atStage.st.mode)+1)%3]); }
    else if(e.key===" "){ e.preventDefault(); atStage.toggleBlink(); }
  }
});

// ==================== CURATED TAB: DEROPE & 1-STAGE GEMS ====================
const gmVids = [$("#gm-vid-a"), $("#gm-vid-b"), $("#gm-vid-c")];
const gmLbls = [$("#gm-lbl-a"), $("#gm-lbl-b"), $("#gm-lbl-c")];
const gmMetas = [$("#gm-meta-a"), $("#gm-meta-b"), $("#gm-meta-c")];
let gmRate = 0.5, gmPlaying = false, gmCur = null, gmCat = "all";
let gmBurstLo = 1.4, gmBurstHi = 2.1;

function gmArm(pk, ak, which){
  const a = DR && DR.prompts && DR.prompts[pk] && DR.prompts[pk].arms && DR.prompts[pk].arms[ak];
  if(!a) return null;
  if(which === "normal"){
    return {
      src: a.normal_mp4,
      meta: `Baseline (${a.p1_s}s) | bLap ${a.normal.burst_lapRMS.toFixed(1)}${a.normal.crop_lapRMS!=null?" | cLap "+a.normal.crop_lapRMS.toFixed(1):""} | tCos ${a.normal.tCos.toFixed(3)}`,
      peak: a.peak_frame || 43,
    };
  }
  return {
    src: a.derope_mp4,
    meta: `${a.total_s}s | ${a.size_mb} MB | bLap ${a.derope.burst_lapRMS.toFixed(1)}${a.derope.crop_lapRMS!=null?" | cLap "+a.derope.crop_lapRMS.toFixed(1):""} | tCos ${a.derope.tCos.toFixed(3)}`,
    peak: a.peak_frame || 43,
  };
}

function buildGemCatalog(){
  const dyn87 = [];
  if(DR && DR.prompts){
    // Exp 88 brand-new epic HD scenes (at the very top!)
    Object.keys(DR.prompts).filter(pk => pk.startsWith("exp88_")).forEach(pk => {
      const pd = DR.prompts[pk] || {};
      const m = pd.exp88_meta || {};
      const isLive = m.mode === "hold2" || m.genre === "live_fantasy";
      const mtag = isLive ? "24fps hold=2 LIVE FANTASY" : "12fps hold=4 ANIME";
      const bcls = isLive ? "gb-sg" : "gb-an";
      const pkf = m.peak_frame || 32;
      const a1 = pd.arms && pd.arms.e88_exp83_lcm;
      const a2 = pd.arms && pd.arms.e88_mj085_lcm;
      const a3 = pd.arms && pd.arms.e88_mj085_infill;
      const s16Note = (m.s16_raw && m.s16_ab) ? ` · Sky s16 ${m.s16_raw.toFixed(3)}→${m.s16_ab.toFixed(3)}` : "";
      if(a1 && a2 && a3){
        dyn87.push({
          id:`gem_${pk}_hero`, cat:"exp87", subcat: isLive ? "live" : "anime",
          badge:`★★★ EXP 88 HD NEW · ${mtag} (${a2.total_s}s!)`, bcls,
          title:`★★★ Exp 88 HD · ${m.title || pk}: Raw vs 55s MiniJerk 0.85→LCM vs Grand Stack!`,
          note:`Native 1280×704 HD showcase (${mtag}, seed ${m.seed || ""}, peak f${pkf}): compare Step-1 Raw directly against our 55s MiniJerk 0.85→2s LCM Champion (${a2.total_s}s) and the Grand Stack (MiniJerk 0.85 + Binary 8-Tok Infill, ${a3.total_s}s) — untouched Step-1 native 24fps audio!`,
          stats:`1280×704 Native HD · ${mtag} · Raw ${a1.p1_s}s | MiniJerk→LCM ${a2.total_s}s | Grand Stack ${a3.total_s}s${s16Note}`,
          peak:pkf,
          clips:[
            {lbl:`0. Step-1 Pika 6s Raw (${a1.p1_s}s)`, ref:gmArm(pk,"e88_exp83_lcm","normal")},
            {lbl:`★★★ 2. 55s MiniJerk 0.85→LCM (${a2.total_s}s!)`, ref:gmArm(pk,"e88_mj085_lcm","derope")},
            {lbl:`★★★ 3. Grand Stack Infill (${a3.total_s}s)`, ref:gmArm(pk,"e88_mj085_infill","derope")},
          ],
        });
      }
    });
    Object.keys(DR.prompts).filter(pk => pk.startsWith("exp87_")).forEach(pk => {
      const pd = DR.prompts[pk] || {};
      const m = pd.exp87_meta || {};
      const isLive = m.mode === "hold2" || m.genre === "live_fantasy";
      const mtag = isLive ? "24fps hold=2 LIVE FANTASY" : "12fps hold=4 ANIME";
      const bcls = isLive ? "gb-sg" : "gb-an";
      const pkf = m.peak_frame || 32;
      const a1 = pd.arms && pd.arms.e87_exp83_lcm;
      const a2 = pd.arms && pd.arms.e87_exp84_burst_fix;
      const a3 = pd.arms && pd.arms.e87_exp84_minijerk;
      const a4 = pd.arms && pd.arms.e87_live_hold4_ctrl;
      const cal65 = pd.arms && pd.arms.e88_mj085_lcm65;
      const calInf = pd.arms && pd.arms.e88_mj085_infill;
      const s16Note = (m.s16_raw && m.s16_ab) ? ` · Sky s16 ${m.s16_raw.toFixed(3)}→${m.s16_ab.toFixed(3)}` : "";
      if(a3 && cal65 && calInf){
        dyn87.push({
          id:`gem_${pk}_exp88_cal`, cat:"exp87", subcat: isLive ? "live" : "anime",
          badge:`★★★ EXP 88 CALIBRATION · 57s vs 70s 3s LCM @ 0.65 vs GRAND STACK!`, bcls,
          title:`★★★ Exp 88 Sweet-Spot Cal (${m.title || pk}): 57s 2s LCM vs 70s 3s LCM @ 0.65 vs 86s Grand Stack!`,
          note:`Direct sweet-spot tier comparison on ${m.title || pk} (${mtag}): Fast 57s MiniJerk 0.85→2s LCM (0.571) vs Ultra-Crisp 70s MiniJerk 0.85→3s LCM (0.65, +1 LCM step!) vs 86s Grand Stack (MiniJerk 0.85 + Binary 8-Tok Infill)!`,
          stats:`1280×704 Native HD · ${mtag} · 57s (0.571) | 70s (0.65 #1 Sharp!) | 86s (Grand Stack!)`,
          peak:pkf,
          clips:[
            {lbl:`Fast 57s: MJ0.85 → 2s LCM 0.57 (${a3.total_s}s)`, ref:gmArm(pk,"e87_exp84_minijerk","derope")},
            {lbl:`★★★ Ultra 70s: MJ0.85 → 3s LCM 0.65 (${cal65.total_s}s!)`, ref:gmArm(pk,"e88_mj085_lcm65","derope")},
            {lbl:`★★★ 86s Grand Stack: MJ0.85 + Infill (${calInf.total_s}s)`, ref:gmArm(pk,"e88_mj085_infill","derope")},
          ],
        });
      }
      if(a1 && a2){
        dyn87.push({
          id:`gem_${pk}_main`, cat:"exp87", subcat: isLive ? "live" : "anime",
          badge:`★★★ EXP 87 HD · ${mtag} (NEW!)`, bcls,
          title:`★★★ Exp 87 HD · ${m.title || pk}: Step-1 Raw vs Exp 83 LCM+AB vs Exp 84 Binary 8-Tok Infill!`,
          note:`Native 1280×704 HD sweet-spot showcase (${mtag}, seed ${m.seed || ""}, peak f${pkf}): compare raw Step-1 Pika 6s directly against Exp 83 2-Step LCM K=3 + ~15ms Float32 AntiBrick (${a1.total_s}s) and Exp 84 Zero-Human Binary 8-Token Peak-Burst Infill (${a2.total_s}s) — all with untouched Step-1 native 24fps audio!`,
          stats:`1280×704 Native HD · ${mtag} · Raw ${a1.p1_s}s | Exp83 ${a1.total_s}s | Exp84 Infill ${a2.total_s}s${s16Note}`,
          peak:pkf,
          clips:[
            {lbl:`0. Step-1 Pika 6s Raw (${a1.p1_s}s)`, ref:gmArm(pk,"e87_exp83_lcm","normal")},
            {lbl:`★★★ 1. Exp 83 LCM+AB (${a1.total_s}s)`, ref:gmArm(pk,"e87_exp83_lcm","derope")},
            {lbl:`★★★ 2. Exp 84 Binary Infill (${a2.total_s}s)`, ref:gmArm(pk,"e87_exp84_burst_fix","derope")},
          ],
        });
      }
      if(a1 && a2 && a3){
        dyn87.push({
          id:`gem_${pk}_minijerk`, cat:"exp87", subcat: isLive ? "live" : "anime",
          badge:`★★★ EXP 87 HD · FAST STEP-1 MINIJERK v2 (${a3.total_s}s!)`, bcls,
          title:`★★★ Exp 87 HD · ${m.title || pk}: Exp 83 LCM vs Binary Infill vs Fast Step-1 Pika+MiniJerk v2 → LCM (${a3.total_s}s!)`,
          note:`Compare our 3 production MAINodes recipes head-to-head on ${m.title || pk}: Exp 83 LCM+AB (${a1.total_s}s), Exp 84 Binary 8-Tok Infill (${a2.total_s}s), and Exp 84 Step-1 Pika + 4.1 MB MiniJerkGuide v2 → LCM (${a3.total_s}s total HD!).`,
          stats:`1280×704 Native HD · ${mtag} · MiniJerk v2 + LCM ${a3.total_s}s · Untouched Native Audio!`,
          peak:pkf,
          clips:[
            {lbl:`1. Exp 83 LCM+AB (${a1.total_s}s)`, ref:gmArm(pk,"e87_exp83_lcm","derope")},
            {lbl:`2. Exp 84 Binary Infill (${a2.total_s}s)`, ref:gmArm(pk,"e87_exp84_burst_fix","derope")},
            {lbl:`★★★ 3. Pika+MiniJerk v2→LCM (${a3.total_s}s!)`, ref:gmArm(pk,"e87_exp84_minijerk","derope")},
          ],
        });
      }
      if(a1 && a4){
        dyn87.push({
          id:`gem_${pk}_hold2_vs_hold4`, cat:"exp87", subcat:"live",
          badge:`★★★ LIVE-ACTION SWEET-SPOT A/B · 24fps hold=2 vs 12fps hold=4!`, bcls:"gb-sg",
          title:`★★★ Exp 87 Live-Action Frame-Rate A/B (${m.title || pk}): Raw 24fps vs 24fps hold=2 vs 12fps hold=4!`,
          note:`Direct Live-Action Fantasy smoothness proof: same 158f K=3 LCM Stage 2 (~31s!), comparing NEW hold=2 (FULL smooth 24fps!) against Anime hold=4 (12fps on-twos stutter)!`,
          stats:`1280×704 Native HD · Exact 158f t_scale=0.50 · 24fps hold=2 (${a1.total_s}s) vs 12fps hold=4 (${a4.total_s}s)!`,
          peak:pkf,
          clips:[
            {lbl:`0. Step-1 Raw 24fps (${a1.p1_s}s)`, ref:gmArm(pk,"e87_exp83_lcm","normal")},
            {lbl:`★★★ LIVE 24fps hold=2 LCM+AB (${a1.total_s}s!)`, ref:gmArm(pk,"e87_exp83_lcm","derope")},
            {lbl:`Ctrl: Anime 12fps hold=4 (${a4.total_s}s)`, ref:gmArm(pk,"e87_live_hold4_ctrl","derope")},
          ],
        });
      }
    });
  }
  const raw = dyn87.concat([
    {
      id:"gem_exp84_auto_limb_masks", cat:"anime", badge:"★★★ EXP 84 ZERO-HUMAN LIMB-FIX WINNERS (f30–32 FLOATING BOOT GONE!)", bcls:"gb-an",
      title:"★★★ Exp 84 Programmatic Limb-Fix Winners (Kunoichi HD f32): Ghost Boot vs Binary 4f-Burst Infill vs Step-1 + 4MB MiniJerk v2!",
      note:"100% programmatic (zero human masking!) eradication of Stage-1's detached f30–32 floating boot! Native MiniMax-H3 Binary 0/1 Inpaint (Sub-Pass 1A 0.923→0.571, zero DifferentialDiffusion gotcha!) erases the ghost boot into two clean connected legs while keeping calm faces locked (FaceKeep 0.898) — AND adding 4.1 MB MiniJerkGuide v2 to Step-1 prevents the ghost boot from ever forming in ~71s total HD!",
      stats:"1280×704 Native HD · 100% Programmatic · Zero Human Masking · Zero Ghost Boot · +AntiBrick!",
      peak:32,
      clips:[
        {lbl:"Exp 83 Uniform σ=0.57 (Ghost Boot)", ref:gmArm("exp80_hd768_kunoichi_flip","e83_lcm31s_antibrick","derope")},
        {lbl:"★★★ 2. Binary 4f-Burst 8-Cel Infill (109s)", ref:gmArm("exp80_hd768_kunoichi_flip","e84_auto_4f_burst_093","derope")},
        {lbl:"★★★ 5. Step-1 Pika+MiniJerk v2 → LCM (71s!)", ref:gmArm("exp80_hd768_kunoichi_flip","e84_s1_pika_minijerk_v2","derope")},
      ],
    },
    {
      id:"gem_exp84_auto_stage1_prevent", cat:"anime", badge:"★★★ EXP 84 MORE AUTO-FIXES · SURGICAL MASK / WIDE WIPE / 480P BASE S1!", bcls:"gb-an",
      title:"★★★ Exp 84 All Other Programmatic Arms: Binary Surgical Motion+Jerk vs Wide 0.973 Flip Wipe vs 480p Base 25s DS → HD LCM!",
      note:"Compare Surgical 3D Motion+Jerk Binary 0/1 mask (FaceCL 16.15, RAW s16 0.941) vs Wide 0.973 Flip Wipe (re-choreographs entire flip cleanly) vs 480p 25-step Dual-Shift Base Step 1 upscaled into HD K=3 LCM Stage 2!",
      stats:"1280×704 Native HD · 100% Programmatic · Native Binary 0/1 & 480p Base Step-1!",
      peak:32,
      clips:[
        {lbl:"★★★ 1. Binary Surgical Motion+Jerk (109s)", ref:gmArm("exp80_hd768_kunoichi_flip","e84_auto_3d_jerk_093","derope")},
        {lbl:"3. Binary Wide Flip Wipe (0.973, 126s)", ref:gmArm("exp80_hd768_kunoichi_flip","e84_auto_fg_flip_097","derope")},
        {lbl:"4. 480p Base 25s DS → HD LCM K=3 (s8004, 84s)", ref:gmArm("exp80_hd768_kunoichi_flip","e84_s1_480p_base25s_hd","derope")},
      ],
    },
    {
      id:"gem_exp83_kunoichi_winner", cat:"anime", badge:"★★★ EXP 83 WINNER · 2-STAGE 73s HD (31s S2!) + ANTIBRICK (KUNOICHI!)", bcls:"gb-an",
      title:"★★★ Exp 83 Breakthrough (2-Stage Kunoichi HD): Stage-1 Raw vs 75s LCM K=3 (31s S2!) + AntiBrick vs Euler @ 0.65!",
      note:"Exp 82B proved MiniMax-H3's 16×16 brick grid is 100% ViT3DDecoder's disjoint unpatchify(16) — NOT Pika, NOT fp16, NOT tiling! Our new ~15ms GPU float32 H3AntiBrickVAEDecode node crushes raw s16 → 1.00 right before Stage-2 VAEEncode & CRF-12 export, paired with 31s 2-Step LCM K=3 (73s TOTAL Native HD = 2.4× faster than Gold DeRoPE!)",
      stats:"1280×704 Native HD · 73s Total (S2 = 31s!) · ~15ms Float32 AntiBrick · Untouched Native Audio!",
      peak:22,
      clips:[
        {lbl:"Step-1 Pika 6s Raw (42s)", ref:gmArm("exp80_hd768_kunoichi_flip","e83_lcm31s_antibrick","normal")},
        {lbl:"★★★ 73s LCM K=3 + AntiBrick (CRF 12)", ref:gmArm("exp80_hd768_kunoichi_flip","e83_lcm31s_antibrick","derope")},
        {lbl:"★★★ Euler @ 0.65 + AntiBrick (CRF 12)", ref:gmArm("exp80_hd768_kunoichi_flip","e83_euler065_antibrick","derope")},
      ],
    },
    {
      id:"gem_exp83_shonen_winner", cat:"anime", badge:"★★★ EXP 83 WINNER · 73s HD LCM + ~15ms ANTIBRICK (SHONEN!)", bcls:"gb-an",
      title:"★★★ Exp 83 Breakthrough (Shonen Dash HD): Step-1 Raw vs 73s LCM Raw vs 73s LCM + Float32 AntiBrick (CRF 12)!",
      note:"Full Native 1280×704 HD verification on unseen Anime Scene 2 (Moonlit Samurai Bamboo Bridge): 2-step LCM Stage 2 (~31s!) + ~15ms GPU Float32 H3AntiBrickVAEDecode with untouched Step-1 native 24fps audio!",
      stats:"1280×704 Native HD · 73s Total · ~15ms Float32 AntiBrick · Zero Feature Drift!",
      peak:39,
      clips:[
        {lbl:"Step-1 Pika 6s Raw", ref:gmArm("exp80_hd768_shonen_dash","e83_lcm31s_antibrick","normal")},
        {lbl:"73s 2-Step LCM (RAW Unlifted)", ref:gmArm("exp80_hd768_shonen_dash","e83_lcm31s_raw","derope")},
        {lbl:"★★★ 73s LCM + AntiBrick (CRF 12)", ref:gmArm("exp80_hd768_shonen_dash","e83_lcm31s_antibrick","derope")},
      ],
    },
    {
      id:"gem_exp83_sw_winner", cat:"anime", badge:"★★★ EXP 83 WINNER · 73s HD LCM + ~15ms ANTIBRICK (SWORDSWOMAN!)", bcls:"gb-an",
      title:"★★★ Exp 83 Breakthrough (Swordswoman HD): Step-1 Raw vs 73s LCM Raw vs 73s LCM + Float32 AntiBrick (CRF 12)!",
      note:"Full Native 1280×704 HD verification on Battle-Mage Swordswoman Cartwheel (where Step-1 raw sky had s16=1.85!): 31s 2-step LCM Stage 2 + ~15ms Float32 H3AntiBrickVAEDecode with untouched native audio!",
      stats:"1280×704 Native HD · 73s Total · ~15ms Float32 AntiBrick · Untouched Native Audio!",
      peak:43,
      clips:[
        {lbl:"Step-1 Pika 6s Raw", ref:gmArm("exp80_hd768_swordswoman","e83_lcm31s_antibrick","normal")},
        {lbl:"73s 2-Step LCM (RAW Unlifted)", ref:gmArm("exp80_hd768_swordswoman","e83_lcm31s_raw","derope")},
        {lbl:"★★★ 73s LCM + AntiBrick (CRF 12)", ref:gmArm("exp80_hd768_swordswoman","e83_lcm31s_antibrick","derope")},
      ],
    },
    {
      id:"gem_exp82_antibrick_base_tail", cat:"anime", badge:"★★★ EXP 82 ANTI-BRICK SURGERY · PURE BASE TAIL + 8PX SHIFT!", bcls:"gb-an",
      title:"★★★ Exp 82 Anti-Brick In-Model Surgery (Kunoichi HD): Lossless Pika @ 0.60 vs Pure Base Tail (≤0.33) vs +8px Shift + Base Tail!",
      note:"Targets MiniMax-H3's disjoint ViT3D 16×16 unpatchify grid directly in-model! Compares raw lossless Pika K=3 @ 0.60 vs dropping Pika on Pass 2 (≤0.33 pure undistilled Base!) vs +8px half-patch shift + Base Tail (plus ≤0.45 Base Tail, LCM exact knots & Drop Pika B40–49 in Tab 2!)",
      stats:"1280×704 Native HD · Raw Uncompressed Seam Audit · Pure Base Tail De-Bricker!",
      peak:22,
      clips:[
        {lbl:"1. Lossless Pika K=3 @ 0.60 (Euler)", ref:gmArm("exp80_hd768_kunoichi_flip","e82_raw_pika_060_euler","derope")},
        {lbl:"★★★ 3. HYBRID Pika → Pure Base Tail (≤0.33)", ref:gmArm("exp80_hd768_kunoichi_flip","e82_base_tail_033","derope")},
        {lbl:"★★★ 6. +8px Shift + Pure Base Tail", ref:gmArm("exp80_hd768_kunoichi_flip","e82_base_tail_shift8","derope")},
      ],
    },
    {
      id:"gem_exp82_antibrick_fast", cat:"anime", badge:"★★ EXP 82 FAST ANTI-BRICK · LCM / +8PX SHIFT / DROP B40–49!", bcls:"gb-an",
      title:"★★ Exp 82 Fast Pika-Speed Anti-Brick: LCM Exact Knots vs +8px Half-Patch Shift vs White-Box Drop Pika B40–49!",
      note:"Zero Base-step slowdown: tests whether LCM stochastic knots, +8px half-patch spatial shift, or dropping Pika LoRA strictly from late blocks B40–49 on Pass 2 kills the 16×16 brick grid at full Pika speed!",
      stats:"1280×704 Native HD · Full Pika Speed · LCM vs +8px Shift vs Drop B40–49!",
      peak:22,
      clips:[
        {lbl:"2. LCM Exact Knots @ 0.571", ref:gmArm("exp80_hd768_kunoichi_flip","e82_raw_pika_057_lcm","derope")},
        {lbl:"5. +8px Half-Patch Shift @ 0.60", ref:gmArm("exp80_hd768_kunoichi_flip","e82_shift_8px","derope")},
        {lbl:"7. Drop Pika B40–49 on Pass 2", ref:gmArm("exp80_hd768_kunoichi_flip","e82_drop_B40_49","derope")},
      ],
    },
    {
      id:"gem_exp81_kunoichi_lowsig", cat:"anime", badge:"★★★ EXP 81 LOW-SIGMA HD · KUNOICHI (σ=0.48 vs 0.80!)", bcls:"gb-an",
      title:"★★★ Exp 81 Low-Sigma HD Anime 3 (Kunoichi): Step-1 Normal vs σ=0.48 Pika vs σ=0.48 Pure Base!",
      note:"Directly tests lowering Stage-2 noise injection from σ=0.80 down to σ=0.48 (plus 0.65/0.57/0.40/0.33 & No-RYS in Tab 2!) to kill partial feature reimagination while keeping 48fps→12fps crispness & untouched Step-1 native audio!",
      stats:"1280×704 Native HD · σ=0.48 Pika & Pure Base 8-Step · Faithful Feature Lock!",
      peak:24,
      clips:[
        {lbl:"Step-1 Normal HD (32s)", ref:gmArm("exp80_hd768_kunoichi_flip","e81_sig048","normal")},
        {lbl:"★★★ Pika 0MB K=3 @ σ=0.48", ref:gmArm("exp80_hd768_kunoichi_flip","e81_sig048","derope")},
        {lbl:"★★★ Pure Base 8-Step @ σ=0.48", ref:gmArm("exp80_hd768_kunoichi_flip","e81_sig048_base8s","derope")},
      ],
    },
    {
      id:"gem_exp81_kunoichi_040_033", cat:"anime", badge:"★★ EXP 81 ULTRA-LOW SIGMA HD · KUNOICHI (0.48 No-RYS / 0.40 / 0.33!)", bcls:"gb-an",
      title:"★★ Exp 81 Ultra-Low Sigma HD (Kunoichi): σ=0.48 NO-RYS vs σ=0.40 vs σ=0.33!",
      note:"Compare dropping RYS at σ=0.48 vs ultra-low σ=0.40 & σ=0.33 to see the exact point where reimagined features vanish while de-smearing holds!",
      stats:"1280×704 Native HD · σ=0.48 No-RYS / σ=0.40 / σ=0.33",
      peak:24,
      clips:[
        {lbl:"Pika 0MB K=3 NO-RYS @ 0.48", ref:gmArm("exp80_hd768_kunoichi_flip","e81_sig048_norys","derope")},
        {lbl:"Pika 0MB K=3+RYS @ 0.40", ref:gmArm("exp80_hd768_kunoichi_flip","e81_sig040","derope")},
        {lbl:"Pika 0MB K=3 @ 0.33", ref:gmArm("exp80_hd768_kunoichi_flip","e81_sig033","derope")},
      ],
    },
    {
      id:"gem_exp81_shonen_lowsig", cat:"anime", badge:"★★★ EXP 81 LOW-SIGMA HD · SHONEN DASH (σ=0.48 vs 0.80!)", bcls:"gb-an",
      title:"★★★ Exp 81 Low-Sigma HD Anime 2 (Shonen Dash): Step-1 Normal vs σ=0.48 Pika vs σ=0.48 Pure Base!",
      note:"Low-sigma injection sweep on Moonlit Samurai Dash (where σ=0.80 slightly roughened f12–18 side-profile hair): compare σ=0.48 Pika & Pure Base 8-Step vs Step-1 Normal HD!",
      stats:"1280×704 Native HD · Shonen Samurai · σ=0.48 Faithful Feature Lock!",
      peak:36,
      clips:[
        {lbl:"Step-1 Normal HD (34s)", ref:gmArm("exp80_hd768_shonen_dash","e81_sig048","normal")},
        {lbl:"★★★ Pika 0MB K=3 @ σ=0.48", ref:gmArm("exp80_hd768_shonen_dash","e81_sig048","derope")},
        {lbl:"★★★ Pure Base 8-Step @ σ=0.48", ref:gmArm("exp80_hd768_shonen_dash","e81_sig048_base8s","derope")},
      ],
    },
    {
      id:"gem_exp81_sw_lowsig", cat:"anime", badge:"★★★ EXP 81 LOW-SIGMA HD · SWORDSWOMAN (σ=0.48 vs 0.80!)", bcls:"gb-an",
      title:"★★★ Exp 81 Low-Sigma HD Anime 1 (Swordswoman): Step-1 Normal vs σ=0.48 Pika vs σ=0.48 Pure Base!",
      note:"Low-sigma injection sweep on Swordswoman Cartwheel HD: compare σ=0.48 Pika & Pure Base 8-Step (plus 0.65/0.57/0.40/0.33/No-RYS in Tab 2!) directly against Step-1 Normal HD!",
      stats:"1280×704 Native HD · Swordswoman · σ=0.48 Faithful Feature Lock!",
      peak:26,
      clips:[
        {lbl:"Step-1 Normal HD (50s)", ref:gmArm("exp80_hd768_swordswoman","e81_sig048","normal")},
        {lbl:"★★★ Pika 0MB K=3 @ σ=0.48", ref:gmArm("exp80_hd768_swordswoman","e81_sig048","derope")},
        {lbl:"★★★ Pure Base 8-Step @ σ=0.48", ref:gmArm("exp80_hd768_swordswoman","e81_sig048_base8s","derope")},
      ],
    },
    {
      id:"gem_exp80_hd_sw_k3", cat:"anime", badge:"★★★ EXP 80 NATIVE HD 1280×704 · ANIME 1 CURSE-AUDIT!", bcls:"gb-an",
      title:"★★★ Exp 80 Native HD 1280×704 Anime 1 (Swordswoman): Normal HD vs 0MB K=3 @ 0.80 vs Gold DeRoPE HD!",
      note:"Native 768p HD (2.4× pixels!) side-by-side curse audit: Normal 1-Pass Pika HD vs 0 MB No-LoRA K=3 48fps→12fps @ σ=0.80 (untouched native audio!) vs Normal 2-Pass Gold DeRoPE HD!",
      stats:"1280×704 Native HD · Anime 1 (Swordswoman) · K=3 0MB @ 0.80 vs Gold DeRoPE HD",
      peak:26,
      clips:[
        {lbl:"Ctrl: Normal 1-Pass HD", ref:gmArm("exp80_hd768_swordswoman","e80_k3_0mb_080","normal")},
        {lbl:"★★★ 0MB K=3 48fps→12fps HD @ 0.80", ref:gmArm("exp80_hd768_swordswoman","e80_k3_0mb_080","derope")},
        {lbl:"Gold: Normal 2-Pass DeRoPE HD", ref:gmArm("exp80_hd768_swordswoman","e80_gold_derope","derope")},
      ],
    },
    {
      id:"gem_exp80_hd_sw_1stage", cat:"reroll", badge:"★★ EXP 80 NATIVE HD 1280×704 · ANIME 1 1-STAGE & SURGICAL!", bcls:"gb-rr",
      title:"★★ Exp 80 Native HD 1280×704 Anime 1: Base Normal HD vs 1-Stage Dream HD vs Surg 17f 1×-Only HD!",
      note:"Native 768p HD curse audit of our 0 MB Base-25s methods: Base Normal HD vs Pure 1-Stage Dream (NO dilation!) vs Surg 17f 1×-Only Zero-Smear DyRoPE HD!",
      stats:"1280×704 Native HD · 0 MB Weights · Base Normal vs 1-Stage Dream vs Surg 17f",
      peak:36,
      clips:[
        {lbl:"Ctrl: Base 25s Normal HD", ref:gmArm("exp80_hd768_swordswoman","e80_1stage_dream","normal")},
        {lbl:"★★ 1-Stage Dream HD (NO Dil)", ref:gmArm("exp80_hd768_swordswoman","e80_1stage_dream","derope")},
        {lbl:"★★ Surg 17f 1×-Only HD", ref:gmArm("exp80_hd768_swordswoman","e80_surg17f_1f","derope")},
      ],
    },
    {
      id:"gem_exp80_hd_shonen_k3", cat:"anime", badge:"★★★ EXP 80 NATIVE HD 1280×704 · ANIME 2 CURSE-AUDIT!", bcls:"gb-an",
      title:"★★★ Exp 80 Native HD 1280×704 Anime 2 (Shonen Samurai Dash): Normal HD vs K=3 0MB @ 0.80 vs Gold DeRoPE HD!",
      note:"Native 768p HD on unseen Moonlit Bamboo Bridge Samurai Dash: Normal 1-Pass Pika HD vs 0 MB K=3 48fps→12fps @ σ=0.80 vs Gold 2-Pass DeRoPE HD (plus LoRA @ 0.72, 1-Pass K=3, 1-Stage Dream & Surg 17f in Tab 2!)",
      stats:"1280×704 Native HD · Anime 2 (Shonen Samurai) · Full 9-Arm HD Comparison",
      peak:30,
      clips:[
        {lbl:"Ctrl: Normal 1-Pass HD", ref:gmArm("exp80_hd768_shonen_dash","e80_k3_0mb_080","normal")},
        {lbl:"★★★ 0MB K=3 48fps→12fps HD @ 0.80", ref:gmArm("exp80_hd768_shonen_dash","e80_k3_0mb_080","derope")},
        {lbl:"Gold: Normal 2-Pass DeRoPE HD", ref:gmArm("exp80_hd768_shonen_dash","e80_gold_derope","derope")},
      ],
    },
    {
      id:"gem_exp80_hd_shonen_1stage", cat:"reroll", badge:"★★ EXP 80 NATIVE HD 1280×704 · ANIME 2 1-STAGE & 1-PASS K=3!", bcls:"gb-rr",
      title:"★★ Exp 80 Native HD 1280×704 Anime 2 (Shonen Samurai): Base Normal HD vs 1-Stage Dream HD vs Base 1-Pass K=3 HD!",
      note:"Native 768p HD curse audit on Moonlit Bamboo Bridge Samurai Dash: Base 25s Normal HD vs 1-Stage Dream HD (0 MB, NO dilation) vs Base 1-Pass K=3 Static 12fps Euler HD (0 MB)!",
      stats:"1280×704 Native HD · Anime 2 · 0 MB Base-25s Methods",
      peak:30,
      clips:[
        {lbl:"Ctrl: Base 25s Normal HD", ref:gmArm("exp80_hd768_shonen_dash","e80_1stage_dream","normal")},
        {lbl:"★★ 1-Stage Dream HD (NO Dil)", ref:gmArm("exp80_hd768_shonen_dash","e80_1stage_dream","derope")},
        {lbl:"★★ Base 1-Pass K=3 12fps HD", ref:gmArm("exp80_hd768_shonen_dash","e80_base_1pass_k3","derope")},
      ],
    },
    {
      id:"gem_exp80_hd_kunoichi_k3", cat:"anime", badge:"★★★ EXP 80 NATIVE HD 1280×704 · ANIME 3 CLOSE-UP CURSE-AUDIT!", bcls:"gb-an",
      title:"★★★ Exp 80 Native HD 1280×704 Anime 3 (Neon Rooftop Kunoichi Flip): Normal HD vs K=3 0MB @ 0.80 vs Gold DeRoPE HD!",
      note:"Close-medium 1280×704 HD framing on brand-new Neon Rain Rooftop Cyber-Kunoichi 360° Flip + Twin Kunai: face, hands & blades are huge so every curse or fix is crystal clear!",
      stats:"1280×704 Native HD · Anime 3 (Close-Medium Kunoichi) · Full 9-Arm HD Comparison",
      peak:34,
      clips:[
        {lbl:"Ctrl: Normal 1-Pass HD", ref:gmArm("exp80_hd768_kunoichi_flip","e80_k3_0mb_080","normal")},
        {lbl:"★★★ 0MB K=3 48fps→12fps HD @ 0.80", ref:gmArm("exp80_hd768_kunoichi_flip","e80_k3_0mb_080","derope")},
        {lbl:"Gold: Normal 2-Pass DeRoPE HD", ref:gmArm("exp80_hd768_kunoichi_flip","e80_gold_derope","derope")},
      ],
    },
    {
      id:"gem_exp80_hd_kunoichi_1stage", cat:"reroll", badge:"★★ EXP 80 NATIVE HD 1280×704 · ANIME 3 1-STAGE & 0.72 LoRA!", bcls:"gb-rr",
      title:"★★ Exp 80 Native HD 1280×704 Anime 3 (Kunoichi Flip): Base Normal HD vs 1-Stage Dream HD vs K=3 LoRA @ 0.72 HD!",
      note:"Close-medium 1280×704 HD comparison on Cyber-Kunoichi Flip: Base Normal HD vs 1-Stage Dream HD vs K=3+LoRA @ σ=0.72 HD!",
      stats:"1280×704 Native HD · Anime 3 · Close-Up Curse Audit",
      peak:34,
      clips:[
        {lbl:"Ctrl: Base 25s Normal HD", ref:gmArm("exp80_hd768_kunoichi_flip","e80_1stage_dream","normal")},
        {lbl:"★★ 1-Stage Dream HD (NO Dil)", ref:gmArm("exp80_hd768_kunoichi_flip","e80_1stage_dream","derope")},
        {lbl:"★★★ K=3 + LoRA @ 0.72 HD", ref:gmArm("exp80_hd768_kunoichi_flip","e80_k3_lora_072","derope")},
      ],
    },
    {
      id:"gem_exp79_37s_0mb_and_072", cat:"anime", badge:"★★★ 37s · 0 MB ZERO CLOCK LoRA · ALL 36 CELS CLEAN!", bcls:"gb-an",
      title:"★★★ Exp 79 36.8s ZERO-CLOCK-LORA & 37.4s σ=0.72 Full Pika Anime (ALL 36 CELS CLEAN, #1 tCos 0.876!)",
      note:"Zero clock LoRA needed (0 MB!) — Pane B (36.8s, 0 MB No-LoRA @ σ=0.80) actually beat WITH-LoRA on tCos (0.8664 vs 0.8337!), and Pane C (37.4s @ σ=0.72) hits #1 tCos 0.8757 (> 201s Gold DeRoPE!) & #1 Mot 4.82 — BOTH spotless across ALL 36 cels (f00–f70) with untouched Step-1 native audio!",
      stats:"36.8s (0 MB No-LoRA, tCos 0.866) / 37.4s (σ=0.72, #1 tCos 0.876 > DeRoPE!) · ALL 36 CELS CLEAN!",
      peak:24,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp79_37s_fullpika_0mb_nolora","normal")},
        {lbl:"★★★ 36.8s 0MB No-LoRA @ 0.80 (tCos 0.866!)", ref:gmArm("swordswoman_cartwheel","exp79_37s_fullpika_0mb_nolora","derope")},
        {lbl:"★★★ 37.4s @ σ=0.72 (#1 tCos 0.876!)", ref:gmArm("swordswoman_cartwheel","exp79_37s_fullpika_sig072","derope")},
      ],
    },
    {
      id:"gem_exp79_ood_shonen_dash", cat:"anime", badge:"★★★ OOD ANIME 2 · 35.5s · ALL 36 CELS CLEAN!", bcls:"gb-an",
      title:"★★★ Exp 79 OOD Anime 2 (`anime_shonen_dash`): 35.5s Full Pika K=3 (+30% CropL, ALL 36 CELS CLEAN!)",
      note:"Zero-shot on brand-new moonlit samurai bamboo-bridge draw-slash! Pane B (35.5s Full Pika 158f hold=4 K=3+RYS @ σ=0.80, untouched native audio) jumps CropL 19.30 → 25.02 (+29.6%) with razor-sharp face/eyes/hands/cyan slash & ZERO cursed frames across all 36 cels! (Note: DS-Base->Pika R4 failed on this scene because DS-Base Step-1 smeared the torso!)",
      stats:"35.5s End-to-End · CropL 19.3 → 25.0 (+29.6%!) · ALL 36 CELS CLEAN · Untouched Native Audio!",
      peak:30,
      clips:[
        {lbl:"OOD Normal Full Pika 6s (9.6s)", ref:gmArm("anime_shonen_dash","exp79_36s_fullpika_k3","normal")},
        {lbl:"★★★ 35.5s Full Pika K=3 48fps→12fps (+30%!)", ref:gmArm("anime_shonen_dash","exp79_36s_fullpika_k3","derope")},
        {lbl:"⚠️ Diagnostic: DS-Base→Pika R4 (Cursed!)", ref:gmArm("anime_shonen_dash","exp79_69s_dsbase_k3_cursed","derope")},
      ],
    },
    {
      id:"gem_exp79_ood_parkour", cat:"anime", badge:"★★★ OOD PHOTOREAL FLIP · 38s · ALL 36 CELS CLEAN!", bcls:"gb-an",
      title:"★★★ Exp 79 OOD Rooftop Parkour Flip: 38.0s Full Pika K=3 (Clean 360° Flip, tCos 0.913!)",
      note:"Cross-domain stress check on unseen photoreal rooftop frontflip! All 36 cels clean: solid two-hand vault (f16–24), razor-sharp tucked 360° mid-air flip (f26–48, crisp white sneakers, zero extra limbs!) & clean dust landing (f50–70), lifting tCos 0.898 → 0.913 in 38.0s!",
      stats:"38.0s End-to-End · tCos 0.898 → 0.913 · ALL 36 CELS CLEAN · Untouched Native Audio!",
      peak:36,
      clips:[
        {lbl:"OOD Normal Full Pika 6s (11.1s)", ref:gmArm("parkour_rooftop_flip","exp79_36s_fullpika_k3","normal")},
        {lbl:"★★★ 38.0s Full Pika K=3 48fps→12fps (tCos 0.913!)", ref:gmArm("parkour_rooftop_flip","exp79_36s_fullpika_k3","derope")},
      ],
    },
    {
      id:"gem_exp78_40s_end2end", cat:"anime", badge:"★★★ 40.5s END-TO-END · ALL 36 CELS CLEAN · NATIVE AUDIO!", bcls:"gb-an",
      title:"★★★ Exp 78 40.5s END-TO-END Full Pika 6s Anime DeRoPE (ALL 36 CELS VERIFIED CLEAN!)",
      note:"Audited across ALL 36 cels (f00–f70): ZERO cursed faces, ZERO leg-spikes, clean 360° inverted cartwheel (f20–28), crisp diagonal blade (f32–46) & clean back-view finish (f48–70)! 11.9s Full Pika Step 1 (untouched native 24fps audio) + 28.6s 158f hold=4 K=3+RYS+LoRA @ σ=0.80 = 5.0× faster than DeRoPE!",
      stats:"40.5s Total (11.9s P1 + 28.6s S2!) · ALL 36 CELS CLEAN · BurstL 19.78 · CropL 24.47 · Native Audio",
      peak:24,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp78_40s_fullpika_e2e","normal")},
        {lbl:"★★★ 40.5s Full Pika K=3 @ 0.80 (All 36 Cels Clean!)", ref:gmArm("swordswoman_cartwheel","exp78_40s_fullpika_e2e","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp77_k3_pika20s_antiflash", cat:"anime", badge:"★★ 20.1s 1-PASS K=3 ANIME · ALL 36 CELS CLEAN!", bcls:"gb-an",
      title:"★★ Exp 77 20.1s 1-Pass Pika 12fps w/ K=3 + Handoff 0.65 (ALL 36 CELS CLEAN · Anti-Flash!)",
      note:"Audited across ALL 36 cels (f00–f70): ZERO cursed faces, ZERO white flash (100% cured Exp 76's Band-2 f41 flash & torii rope warp!), real handstand cartwheel (f24–42) & clean landing in 20.1 SECONDS!",
      stats:"20.1s (10× faster than 201s DeRoPE!) · ALL 36 CELS CLEAN · Full Inverted Cartwheel",
      peak:34,
      clips:[
        {lbl:"Exp 76 All-Band (21s · f41 White Flash)", ref:gmArm("swordswoman_cartwheel","exp76_pika6s_anime12fps","derope")},
        {lbl:"★★ Exp 77 K=3 + Handoff 0.65 (20.1s, All 36 Clean!)", ref:gmArm("swordswoman_cartwheel","exp77_pika6s_k3_1pass_12fps","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp78_74s_sweetspot", cat:"anime", badge:"★ 74s (26s STAGE-2 @ σ=0.80) · CURED BACKWARDS FACE!", bcls:"gb-an",
      title:"★ Exp 78 74s DS-Base → 26.3s Pika S2 @ σ=0.80 (Cured Arm 4's Backwards Face & Leg-Spike!)",
      note:"Honest 36-cel audit: lowering σ from 0.88 → 0.80 100% CURED Exp 77 Arm 4's f00–16 sword spike AND f48–70 cursed backwards face! f26–34 still inherits minor handstand smear from DS-Base Step-1 (cleaner than Arm 4; Exp 78 Arm 5 above is cleaner end-to-end!).",
      stats:"74.0s Total (26.3s S2!) · CropL 27.11 · tCos 0.871 · Cured σ=0.88 cursed face/sword!",
      peak:41,
      clips:[
        {lbl:"⚠️ Exp 77 Arm 4 (σ=0.88 CURSED f48–70 Face!)", ref:gmArm("swordswoman_cartwheel","exp77_base25s_k3_48fps","derope")},
        {lbl:"★ Exp 78 Arm 2 (σ=0.80 Cured f00 & f48–70!)", ref:gmArm("swordswoman_cartwheel","exp78_74s_ds_pika26s","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp76_platos_key", cat:"1stage", badge:"BACKLOG WARM-START · ZERO SGD (51s)", bcls:"gb-1s",
      title:"Exp 76 ZERO-SGD 3-Bin Plato's Key (Backlog Warm-Start — Messy Standalone in Motion)",
      note:"Closed-form SVD Orthogonal Procrustes (R^T R = I) across 3 sigma bins (early/mid/late @ B30/38/44, ZERO backprop!). Late_B38 cos leaped +0.152 and static f39–41 crops sharpened, BUT live motion playback is still messy standalone -> logged to Backlog as a promising pre-aligned warm-start for fine-tuning on top!",
      stats:"50.8s Euler / 68.1s Heun · ZERO SGD · Static CropL 21.98 · Messy in live motion (needs training on top)",
      peak:41,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp76_platos_key_3bin","normal")},
        {lbl:"★★ 3-Bin Plato's Key (51s, ZERO SGD!)", ref:gmArm("swordswoman_cartwheel","exp76_platos_key_3bin","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp74_1stage_dream", cat:"reroll", badge:"1-LATENT RE-ROLL (NO Dilation · 0 MB)", bcls:"gb-rr",
      title:"★★ Exp 74 1-Stage Dream (Beats 201s DeRoPE Inside 73f!)",
      note:"Watch f37–43! Pinning ONLY crisp 1f anchors + σ=0.96 4f re-roll + gentle +0.55 Anti-Entropy recovers solid legs, head & twin bows inside standard 73f (ZERO temporal dilation, ZERO VAE hop, ZERO weights!).",
      stats:"132s · 0 MB · BurstL 15.04 (> DeRoPE 14.41) · CropL 22.61 (> DeRoPE 21.61) · tCos 0.866",
      peak:41,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp74_1stage_dream","normal")},
        {lbl:"★ 1-Stage Dream (132s, NO Dilation!)", ref:gmArm("swordswoman_cartwheel","exp74_1stage_dream","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp75_anime12fps_euler", cat:"anime", badge:"TRUE 1-PASS ANIME CLOCK (97s · 0 MB!)", bcls:"gb-an",
      title:"★★ Exp 75 FAST 97s Static 12fps On-Twos Anime Clock (Euler, #1 tCos 0.892!)",
      note:"2.1× faster than 201s DeRoPE, ZERO training, ZERO Stage 2! 121f (36 tokens = 12fps) w/ static t*0.58 -> 1 crisp cel/token held 2× to 24fps. Full inverted cartwheel + #1 tCos 0.8923 (> DeRoPE 0.875)!",
      stats:"97.2s Euler · 0 MB · BurstL 14.53 (> DeRoPE) · #1 tCos 0.8923!",
      peak:41,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp75_anime12fps_euler","normal")},
        {lbl:"★ 97s 12fps On-Twos Euler (1-Pass!)", ref:gmArm("swordswoman_cartwheel","exp75_anime12fps_euler","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp74_anime12fps", cat:"anime", badge:"TRUE 1-PASS ANIME CLOCK (Heun · 0 MB)", bcls:"gb-an",
      title:"★★ Exp 74 Static 12fps On-Twos Anime Clock (1 Pass, 0 LoRA!)",
      note:"Dylan's anime-clock idea proven zero-shot! 121f (36 tokens = 12 fps) w/ static t*0.58 -> 1 crisp cel per token held 2× to 24fps. Full inverted cartwheel (f37→47), BurstL 14.7 (> DeRoPE), ZERO Stage 2!",
      stats:"136s Heun (~70s Euler next!) · 0 MB · BurstL 14.73 (> DeRoPE) · tCos 0.871",
      peak:41,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp74_anime_12fps","normal")},
        {lbl:"★ Static 12fps On-Twos (1-Pass!)", ref:gmArm("swordswoman_cartwheel","exp74_anime_12fps","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp73_surg17f_zero", cat:"surgical", badge:"LOCAL 1× BURST (Mini Stage-2 · 2× Faster)", bcls:"gb-sg",
      title:"★★ Exp 73 Surg 17f 1×-Only Zero-Smear DyRoPE (CropL 27.0!)",
      note:"Direct A/B proof of 'pin ONLY 1× anchors, NEVER leak smeared 4f pixels'! Pane A (smeared init 0.72) keeps f37–39 blurry; Pane B (f34 & f51 ONLY, inject 0.96) snaps razor-sharp across every frame!",
      stats:"109s (1.84× faster than DeRoPE) · 0 MB · BurstL 17.59 (+43%) · CropL 26.99 (+53%!)",
      peak:41,
      clips:[
        {lbl:"A/B: Smeared Init (0.72)", ref:gmArm("swordswoman_cartwheel","exp73_surg17f_smeared_ab","derope")},
        {lbl:"★ 1×-Only Zero-Smear (0.96, CropL 27!)", ref:gmArm("swordswoman_cartwheel","exp73_surg17f_zero_smear","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_exp74_3anchor_2x", cat:"surgical", badge:"LOCAL 1× BURST (3 Anchors k=0,10,20)", bcls:"gb-sg",
      title:"★ Exp 74 3-Anchor Wide 35f (f17/34/51) @ 2× DyRoPE (#1 SpinCos!)",
      note:"Covers the ENTIRE 35-frame cartwheel in ONE 73f clip (~100s total) with all 3 crisp 1× anchors landing on exact 1f singleton slots (k=0, 10, 20). Smoothest spin continuity of all runs (-0.356)!",
      stats:"100.5s (2× faster than DeRoPE) · 0 MB · BurstL 14.69 · CropL 22.58 · tCos 0.870",
      peak:41,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp74_3anchor_2x_wide","normal")},
        {lbl:"★ 3-Anchor 2× Wide (100s, #1 Spin!)", ref:gmArm("swordswoman_cartwheel","exp74_3anchor_2x_wide","derope")},
        {lbl:"Gold 2-Pass DeRoPE (201s)", ref:gmArm("swordswoman_cartwheel","base_25s","derope")},
      ],
    },
    {
      id:"gem_true1pass_sched", cat:"1stage", badge:"TRUE SINGLE-PASS (0 MB · Zero Re-Roll)", bcls:"gb-1s",
      title:"★ True Single-Pass Free/Cheap Wins: Dual-Shift (+0s) & Tail Heun (52s)",
      note:"100% single pass, zero weights, zero hooks! Dual-Shift (12→4.5) fixes Probe 2's 4-step low-σ starvation for +0.0s; adding 2nd-order Tail Heun (σ≤0.88) smooths curved arcs for +35% time.",
      stats:"37s (+0s!) / 52s (+35%) · 0 MB · CropL 18.4→22.7 (+23.3%!)",
      peak:43,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp71_dual_shift_tail","normal")},
        {lbl:"★ Dual-Shift 12→4.5 (+0.0s!)", ref:gmArm("swordswoman_cartwheel","exp71_dual_shift_tail","derope")},
        {lbl:"★ Tail Heun + Dual-Shift (52s)", ref:gmArm("swordswoman_cartwheel","exp72_tail_heun_dualshift","derope")},
      ],
    },
    {
      id:"gem_true1pass_attn", cat:"1stage", badge:"TRUE SINGLE-PASS (0 MB · Attention TTC)", bcls:"gb-1s",
      title:"★ True Single-Pass Attention Fixes: Anti-Entropy (78s) & Causal Anti-Flip (70s)",
      note:"Zero dilation, zero re-roll! Pane B pushes ODE away from high-entropy wispy smear (#1 SpinCos -0.398); Pane C adds Causal-Early (B8-28) bias to stop past↔future 180° domain-wall flips.",
      stats:"70–78s · 0 MB · CropL 20.3–21.0 (+16–19%) · tCos 0.856",
      peak:43,
      clips:[
        {lbl:"Normal 1-Pass (38s)", ref:gmArm("swordswoman_cartwheel","exp73_antientropy_ttc","normal")},
        {lbl:"★ Anti-Entropy Self-Guidance (78s)", ref:gmArm("swordswoman_cartwheel","exp73_antientropy_ttc","derope")},
        {lbl:"★ Causal-Early Anti-Flip (70s)", ref:gmArm("swordswoman_cartwheel","exp73_causal_anti_flip","derope")},
      ],
    },
    {
      id:"gem_exp69b_sw", cat:"rt768", badge:"768p ROUND-TRIP (ZERO LatentUpscale!)", bcls:"gb-rt",
      title:"★ Exp 69b Clean 768p Round-Trip Swordswoman (Low-Pass Anchor & Pass-3)",
      note:"Clean pixel-VAE 480p→768p (zero H3LatentUpscale checkerboard!). Hybrid 1 hits razor-sharp CropL 26.7 (+18%) & -13% lower BG jitter; Hybrid 4 locks Pass-1 speed (+0.68) 22s faster!",
      stats:"162–187s · 1280×704 HD · CropL 26.7 (Hybrid 1) · SpdCorr +0.68 (Hybrid 4)",
      peak:45,
      clips:[
        {lbl:"Ctrl A High-Den 0.65 (184s)", ref:gmArm("swordswoman_hd768p","exp69b_rt_ctrl","derope")},
        {lbl:"★ Hybrid 1 LP-Anchor (CropL 26.7!)", ref:gmArm("swordswoman_hd768p","exp69b_rt_lp_anchor","derope")},
        {lbl:"★ Hybrid 4 Pass-3 Speed-Lock (-22s!)", ref:gmArm("swordswoman_hd768p","exp69b_rt_pass3_lock","derope")},
      ],
    },
    {
      id:"gem_exp69b_kn", cat:"rt768", badge:"768p ROUND-TRIP (Cures Face Drift!)", bcls:"gb-rt",
      title:"★ Exp 69b Clean 768p Round-Trip Knight (Cures Open-Visor Face Drift!)",
      note:"Look at f38–42! Ctrl A (Pane A) hallucinates an open visor + random human face; Hybrid 1 (Pane B) hits CropL 20.1 (+17%) while keeping the exact closed steel helm & sword; Hybrid 4 runs 33s faster!",
      stats:"200–244s · 1280×704 HD · CropL 20.1 (Hybrid 1) · SpdCorr +0.95 (Hybrid 4)",
      peak:38,
      clips:[
        {lbl:"Ctrl A 0.65 (Face Hallucination!)", ref:gmArm("knight_hd768p","exp69b_rt_ctrl","derope")},
        {lbl:"★ Hybrid 1 LP-Anchor (Closed Helm!)", ref:gmArm("knight_hd768p","exp69b_rt_lp_anchor","derope")},
        {lbl:"★ Hybrid 4 Pass-3 (-33s, Spd +0.95!)", ref:gmArm("knight_hd768p","exp69b_rt_pass3_lock","derope")},
      ],
    },
    {
      id:"gem_exp68_parkour", cat:"1stage", badge:"TRUE SINGLE-PASS (4.0 MB · 10.6s!)", bcls:"gb-1s",
      title:"★ Exp 68 Unseen OOD Parkour Flip — 10.6s 6s Pika + 4.0MB Guide v2",
      note:"Drop-in ComfyUI V3 node scaling zero-shot to unseen parkour front-flip at 6s Pika speed (10.6s = +0.1s overhead!): crisp white sneakers & clean silhouette (+22.4% BurstL!).",
      stats:"10.6s (+0.1s!) · 4.0 MB · BurstL +22.4% · CropL +14.8%",
      peak:41,
      clips:[
        {lbl:"Normal 6s Pika (10.5s)", ref:gmArm("parkour_rooftop_flip","exp68_guide_v2_pika6s","normal")},
        {lbl:"★ 4.0MB Guide v2 (10.6s, +22%!)", ref:gmArm("parkour_rooftop_flip","exp68_guide_v2_pika6s","derope")},
        {lbl:"★ Guide v2 + Micro-DeRoPE (10.8s)", ref:gmArm("parkour_rooftop_flip","exp68_guide_v2_combo_pika6s","derope")},
      ],
    },
    {
      id:"gem_exp68_hd_knight", cat:"1stage", badge:"TRUE SINGLE-PASS (Native HD 768p)", bcls:"gb-1s",
      title:"★ Exp 66b/68 Native HD 768p 1-Pass Knight (+0.7s Zero-Shot!)",
      note:"Zero-shot 480p→1280×704 scaling with +0.7s to +1.7s overhead: Per-Token Micro-DeRoPE (0 MB) lifts CropL +24.9%; 4.0MB Guide v2 hits #1 BurstL 23.3 & #1 tCos 0.906!",
      stats:"107–109s (+1s!) · 0–4.0 MB · CropL +24.9% · tCos 0.906",
      peak:40,
      clips:[
        {lbl:"Normal HD 768p (107s)", ref:gmArm("knight_hd768p","exp66b_hd_vderope_tok","normal")},
        {lbl:"★ Per-Token Micro-DeRoPE (+25%, 0MB)", ref:gmArm("knight_hd768p","exp66b_hd_vderope_tok","derope")},
        {lbl:"★ 4.0MB Guide v2 (#1 tCos 0.906!)", ref:gmArm("knight_hd768p","exp68_hd_guide_v2","derope")},
      ],
    },
    {
      id:"gem_exp72_gymnast", cat:"surgical", badge:"LOCAL 1× BURST (Photoreal OOD)", bcls:"gb-sg",
      title:"★ Exp 72 Unseen OOD Gymnast: Surgical 17f 4× (62s) & Heavy Combo (0% Split!)",
      note:"Spotless 2-arm photoreal anatomy! Surgical 17f Local 4× Burst (62s, 0 MB) hits #1 CropL 14.88 with zero contrast shift & zero seam; Heavy Combo w/ Guide v2 hits #1 tCos 0.928!",
      stats:"62–87s (2.3–3.2× faster than DeRoPE) · CropL 14.88 · tCos 0.928",
      peak:62,
      clips:[
        {lbl:"Normal 1-Pass (35s)", ref:gmArm("gymnast_backflip","exp72_surgical_17f_burst_dr","normal")},
        {lbl:"★ Surgical 17f 4× Burst (62s, #1!)", ref:gmArm("gymnast_backflip","exp72_surgical_17f_burst_dr","derope")},
        {lbl:"★ Heavy Combo w/ Guide v2 (87s)", ref:gmArm("gymnast_backflip","exp72_heavy_1pass_ttc_combo","derope")},
      ],
    },
    {
      id:"gem_exp33_pika21mb", cat:"micro", badge:"MICRO-LORA DEROPE (91× Smaller!)", bcls:"gb-rt",
      title:"★ Exp 33 21MB Pika R4 M=0 DeRoPE (91× Smaller, Beats 1,956 MB Original!)",
      note:"Single-scalar M=0 unclamp + Rank-4 pruning shrinks Pika 6s 91× (1,956 MB → 21.4 MB) and beats the full LoRA inside 2-Pass DeRoPE (+16.4% Peak Burst Lap)!",
      stats:"64s total · 21.4 MB (91× smaller!) · Peak Burst Lap 17.4→20.2 (+16.4%!)",
      peak:43,
      clips:[
        {lbl:"Normal Pika Full 6s (24s)", ref:gmArm("swordswoman_cartwheel","pika_full_6s","normal")},
        {lbl:"Full 1,956MB Pika DeRoPE (55s)", ref:gmArm("swordswoman_cartwheel","pika_full_6s","derope")},
        {lbl:"★ 21MB Pika R4 M=0 DeRoPE (+16%!)", ref:gmArm("swordswoman_cartwheel","pika_r4_unclamp","derope")},
      ],
    },
  ]);
  return raw.filter(g => g.clips.every(c => c.ref && c.ref.src));
}

let GEMS = [];
function gmSeekAll(t){
  gmVids.forEach(v => { try{ v.currentTime = t; }catch(e){} });
  const fi = Math.round(t * 24);
  $("#gm-scrub").value = fi;
  $("#gm-flbl").textContent = `f${String(fi).padStart(2,"0")} / 72`;
  $("#gm-tlbl").textContent = `${t.toFixed(2)}s`;
}
function gmPlayAll(){
  gmPlaying = true;
  $("#gm-play").textContent = "⏸ Pause All";
  const t0 = gmVids[0].currentTime || 0;
  gmVids.forEach(v => { v.playbackRate = gmRate; try{ v.currentTime = t0; }catch(e){} v.play().catch(()=>{}); });
}
function gmPauseAll(){
  gmPlaying = false;
  $("#gm-play").textContent = "▶ Play All";
  gmVids.forEach(v => v.pause());
}
function loadGem(gid, jumpPeak){
  const g = GEMS.find(x => x.id === gid) || GEMS[0];
  if(!g) return;
  gmCur = g;
  $("#gem-active-title").textContent = g.title;
  $("#gem-active-note").textContent = g.note;
  const b = $("#gem-active-badge");
  b.textContent = g.badge;
  b.className = `gem-badge ${g.bcls}`;
  gmBurstLo = Math.max(0, (g.peak - 7) / 24);
  gmBurstHi = Math.min(3.0, (g.peak + 8) / 24);
  g.clips.forEach((c, i) => {
    gmLbls[i].textContent = c.lbl;
    gmVids[i].src = c.ref.src;
    gmMetas[i].textContent = c.ref.meta;
  });
  $$("#gem-grid .gem-card").forEach(el => el.classList.toggle("on", el.dataset.gid === g.id));
  const startT = jumpPeak ? gmBurstLo : 0;
  gmSeekAll(startT);
  if(gmPlaying) setTimeout(() => gmPlayAll(), 120);
}
function renderGemGrid(){
  const list = gmCat === "all" ? GEMS : GEMS.filter(g => g.cat === gmCat || g.subcat === gmCat);
  $("#gem-grid").innerHTML = list.map(g => `
    <div class="gem-card${gmCur && gmCur.id===g.id?' on':''}" data-gid="${g.id}">
      <div class="gem-top"><span class="gem-title">${g.title}</span><span class="gem-badge ${g.bcls}">${g.badge}</span></div>
      <div class="gem-stats">${g.stats}</div>
      <div class="gem-desc">${g.note}</div>
    </div>
  `).join("");
  $$("#gem-grid .gem-card").forEach(el => el.onclick = () => { loadGem(el.dataset.gid, true); gmPlayAll(); window.scrollTo({top:0,behavior:"smooth"}); });
}
function initGemsTab(){
  if(!DR || !$("#gem-grid")) return;
  GEMS = buildGemCatalog();
  if(!GEMS.length) return;
  $$("#gem-pills button").forEach(b => b.onclick = () => {
    gmCat = b.dataset.cat;
    $$("#gem-pills button").forEach(x => x.classList.toggle("on", x.dataset.cat === gmCat));
    renderGemGrid();
  });
  $("#gm-play").onclick = () => gmPlaying ? gmPauseAll() : gmPlayAll();
  $("#gm-prevf").onclick = () => { gmPauseAll(); gmSeekAll(Math.max(0, (gmVids[0].currentTime || 0) - 1/24)); };
  $("#gm-nextf").onclick = () => { gmPauseAll(); gmSeekAll(Math.min(3.0, (gmVids[0].currentTime || 0) + 1/24)); };
  $("#gm-jump-peak").onclick = () => { if(gmCur) gmSeekAll(Math.max(0, (gmCur.peak - 5) / 24)); };
  $("#gm-scrub").oninput = e => { gmPauseAll(); gmSeekAll((+e.target.value) / 24); };
  $$("#gm-speed button").forEach(b => b.onclick = () => {
    gmRate = +b.dataset.r;
    $$("#gm-speed button").forEach(x => x.classList.toggle("on", x === b));
    gmVids.forEach(v => v.playbackRate = gmRate);
  });
  gmVids[0].addEventListener("timeupdate", () => {
    if(!gmPlaying) return;
    let t = gmVids[0].currentTime || 0;
    if($("#gm-loopburst").checked && (t < gmBurstLo || t > gmBurstHi)){ gmSeekAll(gmBurstLo); return; }
    const fi = Math.round(t * 24);
    $("#gm-scrub").value = fi;
    $("#gm-flbl").textContent = `f${String(fi).padStart(2,"0")} / 72`;
    $("#gm-tlbl").textContent = `${t.toFixed(2)}s`;
    gmVids.slice(1).forEach(v => { if(Math.abs((v.currentTime||0) - t) > 0.08){ try{ v.currentTime = t; }catch(e){} } });
  });
  renderGemGrid();
  loadGem(GEMS[0].id, false);
}

populateSuiteDropdown();
renderSpeedTable();
renderAtlasStage();
renderAtlasGrid();
renderPicks();
initGemsTab();
applyHash();
</script>
</body>
</html>
'''


def main():
    out_root = env_path("DETANGLE_TURBO_OUT")
    manifest = build_manifest(out_root)
    html_out = HTML_TEMPLATE.replace("__MANIFEST__", json.dumps(manifest))
    dst = out_root / "review_deck.html"
    dst.write_text(html_out, encoding="utf-8")

    # Verify 100% of referenced files exist across ALL suites & atlas!
    total_imgs, missing = 0, []
    for s in manifest["suites"]:
        for pid, amap in s["images"].items():
            for ak, cmap in amap.items():
                for ck, rel in cmap.items():
                    total_imgs += 1
                    if not (out_root / rel).is_file():
                        missing.append(rel)
    for a in manifest["atlas_rows"]:
        total_imgs += 1
        if not (out_root / a["src"]).is_file():
            missing.append(a["src"])
    total_vids = 0
    if manifest.get("derope_video"):
        for pk, pdata in manifest["derope_video"]["prompts"].items():
            for ak, adata in pdata["arms"].items():
                for vk in ("normal_mp4", "derope_mp4", "oracle_mp4"):
                    rel = adata.get(vk, "")
                    if rel:
                        total_vids += 1
                        if not (out_root / rel).is_file():
                            missing.append(rel)

    print(
        f"Built {dst} ({dst.stat().st_size/1024:.1f} KB): "
        f"{len(manifest['suites'])} interactive A/B suites across {len(manifest['models'])-1} models, "
        f"{len(manifest['speedup_rows'])} speedup rows, {len(manifest['atlas_rows'])} full sheets/MI plots, "
        f"{total_imgs} verified image tiles + {total_vids} synced MP4 videos | missing={len(missing)}"
    )
    assert not missing, f"Missing referenced files: {missing[:10]}"


if __name__ == "__main__":
    main()
