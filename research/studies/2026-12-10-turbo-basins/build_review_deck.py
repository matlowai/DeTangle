#!/usr/bin/env python3
"""Build a self-contained local interactive A/B review deck (`review_deck.html`) for all Turbo Basins experiments.

Modeled directly on the house `a6-review` / `compare_deck` dark-slate review UI (`ComfyUI-MAINodes/tools/compare_deck`):
  - Head-to-head A/B stage with interactive Wipe slider (drag directly on image or range input),
    Side-by-Side, and Spacebar Blink toggle, plus synced 1x-4x pan/zoom and fullscreen A/B
  - Tab 1: 20 Completely Unseen OOD Prompts (`Exp 17`, 440 full-res 1024x1024 renders, CLIP-ViT-L/14 + DINOv2)
  - Tab 2: Sunset Beach Woman 8-Arm Showdown + Fixed-Seed 2^3=8 Corner Permuter
  - Tab 3: All 18 Experiments & 5 DiT Families Atlas (`Exp 0`-`Exp 17`, `Q1`, `Q9`, `Q15`) with group filters
  - Sortable metric tables with inline visual bars (`a6-review` style), `-> A` / `-> B` buttons on every card,
    localStorage-persisted starred picks, and one-click Markdown export.

Media stays untouched under `$DETANGLE_TURBO_OUT` (nothing copied into code repos). Serve `$DETANGLE_TURBO_OUT`
locally with `python3 -m http.server 8780 --bind 127.0.0.1` and open `http://127.0.0.1:8780/review_deck.html`.
"""
from __future__ import annotations

import json
from pathlib import Path

from moss_turbo_pipe import env_path


UNSEEN_PROMPTS = [
    ("street_sax", "New Orleans Jazz Sax", "Candid 35mm street photo of a jazz saxophonist under wet sodium streetlights outside a brick theater after rain."),
    ("snow_owl", "Arctic Snowy Owl", "Snowy owl mid-flight over windswept Arctic tundra at blue hour, crisp feathers catching pale gold light."),
    ("kyoto_garden", "Kyoto Autumn Moss Garden", "Traditional Japanese moss garden in autumn rain with crimson maple leaves on a dark koi pond & wooden bridge."),
    ("bakery_sign", "Parisian Bakery ('BOULANGERIE 1924')", "Sunlit Parisian artisan bakery storefront with golden croissants, sourdough loaves, and gold 'BOULANGERIE 1924' lettering."),
    ("desert_rover", "Utah Sandstone Arch Rover", "Expedition Land Rover parked beside red sandstone arches at twilight with campfire glow & canvas tent."),
    ("ramen_macro", "Tonkotsu Ramen Macro", "Overhead editorial food photo of steaming tonkotsu ramen with soft-boiled egg, charred chashu, scallions & nori."),
    ("opera_hall", "Baroque Opera House", "Wide architectural photo of a grand baroque opera house with crimson velvet balconies, frescoes & chandelier."),
    ("surfer_barrel", "Emerald Ocean Barrel Surfer", "Action water photo of a surfer tucked inside a translucent emerald barrel wave with backlit sparkling spray."),
    ("botanist_greenhouse", "Victorian Orchid Greenhouse", "Young botanist tending rare orchids inside a misty Victorian glass conservatory in dappled morning sun."),
    ("steam_train", "Scottish Highlands Steam Train", "Vintage black steam locomotive puffing white smoke across a high stone viaduct through misty Highland hills."),
    ("neon_arcade", "1980s Neon Tokyo Arcade", "Nostalgic 1980s Japanese arcade alley glowing with CRT cabinets, magenta/cyan neon & vinyl floor reflections."),
    ("glassblower", "Molten Glassblower Studio", "Master glassblower shaping glowing molten orange glass with sparks & radiant heat inside a dim brick studio."),
    ("alpine_lake", "Dolomites Glacial Lake", "Turquoise glacial lake ringed by snow-dusted Dolomite peaks and a timber boathouse mirrored in still water."),
    ("vintage_librarian", "Mahogany Library Room", "Sunlit university library reading room with towering mahogany shelves, brass lamps, ladders & leather volumes."),
    ("red_fox", "Frosted Meadow Red Fox", "Curious red fox sitting alert in frost-covered meadow grass at sunrise with visible breath plume."),
    ("harbor_dusk", "Mediterranean Harbor Dusk", "Fishing harbor at dusk with colorful wooden boats beside pastel cliffside stucco houses & calm reflections."),
    ("ceramic_studio", "Pottery Wheel Stoneware", "Close-up documentary photo of clay-covered hands throwing a tall stoneware vase on a spinning wheel."),
    ("cyclist_alps", "French Alps Switchback Cyclist", "Road cyclist climbing a misty Alpine hairpin switchback at golden sunrise with long shadows."),
    ("astronaut_crater", "Lunar Crater Astronaut", "Lone astronaut on a shadowed lunar crater rim looking at a luminous crescent Earth in pitch black space."),
    ("jazz_vinyl", "Brooklyn Loft Vinyl Room", "Cozy sunlit Brooklyn loft with floor-to-ceiling vinyl records, leather chair, spinning turntable & monstera."),
]


def load_json_safe(p: Path) -> dict:
    return json.loads(p.read_text()) if p.is_file() else {}


def build_manifest(out_root: Path) -> dict:
    exp17 = load_json_safe(out_root / "exp17_unseen20_clip_pareto" / "exp17_metrics.json")
    beach_m = load_json_safe(out_root / "pages_beach_showcase" / "beach_metrics.json")

    # Tab 1: Exp 17 Unseen 20 OOD Arms
    exp17_arms_meta = [
        ("full_1134MB", "baseline", 1134.0, 4, "Original 1.13 GB Rank-128 4-step Turbo (M=1.0). Tight clone lock across seeds."),
        ("micro_1.8MB_M025", "winner", 1.83, 4, "4-Step Daily Driver Winner: 621x smaller, 1.82x faster, closes 82% of DINO gap at ΔCLIP=-0.02, zero anatomy defects."),
        ("micro_4MB_M000", "unclamp", 4.47, 4, "Max 4-Step Spread: closes 89% of DINO gap & beats full on CLIP (30.10). Rare double-head on botanist_greenhouse s9101."),
        ("micro_1.8MB_M025_basin", "basin", 2.98, 4, "Zero-shot OOD BasinRack Auto-Spread on 20 unseen prompts: ΔCLIP=-0.01, cleanest DeBand (1.130) of all 6 arms."),
        ("graft_5s_M025", "winner", 4.47, 5, "5-Step Quality Graft Overall Winner: still faster than 4s full (1.61s vs 1.78s), +26% sharper (lap 17.34), crisp text."),
        ("teacher_25s", "reference", 0.0, 25, "25-Step Base Teacher Oracle (CFG 3.0, 50 NFEs, 8.74 s/img; rendered on seeds s9101-s9102)."),
    ]
    exp17_rows = []
    for arm_id, grp, mb, steps, desc in exp17_arms_meta:
        m = exp17.get("arms", {}).get(arm_id, {})
        seeds = [9101, 9102] if arm_id == "teacher_25s" else [9101, 9102, 9103, 9104]
        exp17_rows.append({
            "arm": arm_id,
            "label": m.get("label", arm_id),
            "group": grp,
            "desc": desc,
            "size_mb": mb,
            "steps": steps,
            "seeds": seeds,
            "s_per_img": m.get("s_per_img"),
            "clip": m.get("clip_score"),
            "clip_ci": m.get("clip_score_ci95"),
            "dino": m.get("dino_div"),
            "pat": m.get("patch_div"),
            "lum": m.get("lum_div"),
            "lap": m.get("lap_rms"),
            "band": m.get("band"),
            "vs_tea": m.get("vs_teacher"),
            "img_tpl": f"exp17_unseen20_clip_pareto/img_cache/{arm_id}/{{prompt}}_s{{seed}}.jpg",
        })

    # Tab 2: Sunset Beach Woman 8-Arm Showdown + Fixed-Seed 2^3=8 Corners
    beach_meta = [
        ("full_1134MB_M100", "1,134 MB Full Turbo (M=1.0)", "baseline", 1134.0, 4, "Stiff dead-center clone lock across seeds (PatD 32.77) and softest output (lap 6.53)."),
        ("micro_1.8MB_M025", "1.83 MB BF16 R1 + M=0.25", "winner", 1.83, 4, "4s Daily Driver Winner (ultra-tiny): 621x smaller, 1.87x faster (1.02s), sharpest 4s (lap 8.09), candid strides."),
        ("micro_4MB_M025", "4.47 MB FP32 R1 + M=0.25", "winner", 4.47, 4, "4s Daily Driver Winner (FP32): highest semantic DINO diversity (15.00), stays closest to teacher (9.35)."),
        ("micro_4MB_M000", "4.47 MB FP32 R1 + M=0.00", "unclamp", 4.47, 4, "Max 4s pose freedom (PatD 43.64, closes 66% of teacher gap): candid sideways splashing stride on s5002."),
        ("micro_4MB_M100", "4.47 MB FP32 R1 + M=1.00 (clamped control)", "control", 4.47, 4, "4.47 MB R1 with M still clamped at 1.0 — proves pruning alone speeds up 1.7x while M=0.25 is what breaks the clones."),
        ("micro_4MB_M025_autospread", "4.47 MB R1 + Basin Auto-Spread", "basin", 9.27, 4, "Adds deterministic per-seed 4x4 spatial + channel Basin steering at zero speed cost (1.09s, PatD 41.20)."),
        ("graft_5s_M025", "5-Step Quality Graft (R1->8s R4)", "winner", 4.47, 5, "Overall Quality + Diversity Winner: faster than 4s full (1.68s vs 1.91s), cleanest DeBand (1.113), crisp pier & gulls."),
        ("teacher_25s", "25-Step Base Teacher (CFG 3.0)", "reference", 0.0, 25, "50-NFE Teacher Oracle (9.01 s/img): widest layout spread (PatD 49.01) and sharpest detail (lap 18.04)."),
    ]
    beach_rows = []
    b_arms = beach_m.get("arms", {})
    for key, lbl, grp, mb, steps, desc in beach_meta:
        m = b_arms.get(key, {})
        beach_rows.append({
            "arm": key,
            "label": lbl,
            "group": grp,
            "desc": desc,
            "size_mb": mb,
            "steps": steps,
            "s_per_img": m.get("s_per_img"),
            "dino": m.get("dino_div"),
            "pat": m.get("patch_div"),
            "lum": m.get("lum_div"),
            "lap": m.get("lap_rms"),
            "band": m.get("band"),
            "vs_tea": m.get("vs_teacher"),
            "img_tpl": f"pages_beach_showcase/tiles/beach_{key}_s{{seed}}.jpg",
        })

    beach_corners = [
        {
            "key": "cross_turbo_b34",
            "label": "Cross-Turbo PCA B34 (1.15 MB, 0 teacher rollouts)",
            "tpl": "pages_beach_showcase/tiles/beach_corner_cross_turbo_b34_c{c}.jpg",
            "desc": "Zero-base-rollout Cross-Turbo PCA steering via MAIDialBasinRack on locked seed s5001 (PatD 18.90, band 1.036).",
        },
        {
            "key": "detangle_265kb_0hooks",
            "label": "DeTangle 265 KB x3 Zero-Hook Kohya LoRAs (all 4 steps)",
            "tpl": "pages_beach_showcase/tiles/beach_corner_detangle_265kb_0hooks_c{c}.jpg",
            "desc": "Standard Kohya LoRAs active on ALL 4 steps with ZERO activation hooks (5x-10x quieter on Steps 2-4, lap 7.90).",
        },
    ]

    # Tab 3: Complete Experiment Atlas across all 5 DiT Families (verified paths only!)
    atlas_candidates = [
        ("exp17_pareto", "MOSS-Image", "Exp 17 · 20 Unseen OOD Pareto (CLIP + DINO)", "exp17_unseen20_clip_pareto/exp17_unseen20_pareto.png",
         "440 unseen renders: 1.83 MB R1 M=0.25 closes 82% of DINO gap at ΔCLIP=-0.02; 5s Graft jumps +26% sharper."),
        ("exp17_showcase", "MOSS-Image", "Exp 17 · 6 Unseen OOD Prompts Eyeball Check", "exp17_unseen20_clip_pareto/exp17_unseen6_showcase_s9101.jpg",
         "BOULANGERIE 1924, NEW ORLEANS, Victorian greenhouse, glassblower, red fox, Brooklyn loft (shows why M=0.25 beats M=0.00)."),
        ("q15_workflows", "ComfyUI Live", "Q15 · All 4 Shipped 3-Family Workflows (4/4 PASS)", "q15_workflow_smoke/q15_all4_workflows_verified.jpg",
         "Live end-to-end ComfyUI execution proof: MOSS 4s (1.18s), MOSS 5s Graft (1.35s), MiniMax-H3 39f (3.40s), Krea 2 Dual Basins (3.20s)."),
        ("exp16a_5fam", "5-Family MI", "Exp 16A · Five Independent DiT Families Universal Law", "exp16_five_family_and_2d_grid/exp16a_five_family_mi.png",
         "Wan 14B R256 hits floor at ReDiverse b*=28; Qwen-Image 60-blk plunges to PR=1.27 (E@r1=90.5%) with 7.5x img peak at B51 (86% depth)."),
        ("exp16b_2d_beach", "13B Krea 2", "Exp 16B · Krea 2 4x4 2D Camera x Pose Grid (Beach)", "exp16_five_family_and_2d_grid/exp16b_krea2_2d_grid_beach.jpg",
         "Locked seed s5001: Row 4 (Early B06-14 c7) mirrors the Pacific coastline across all 4 Late columns while Columns turn pose & gaze (+83% DINO)."),
        ("exp16b_2d_clock", "13B Krea 2", "Exp 16B · Krea 2 4x4 2D Framing x Lighting Grid (Clockmaker)", "exp16_five_family_and_2d_grid/exp16b_krea2_2d_grid_clockmaker.jpg",
         "New Krea 2 locked-seed record (DINO 20.93, lap 11.66): Columns sweep sunlit ivory -> golden -> chiaroscuro -> noir (3.5x Row LumD)."),
        ("exp15_atlas", "13B Krea 2", "Exp 15 · Krea 2 Full 28-Block Bimodal PR Atlas", "exp15_krea2_full_pr_atlas/exp15_krea2_28block_pr_atlas.png",
         "Uncovers bimodal collapse: Primary Early-Mid spatial cliff at B07-09 (sp_PR 0.608) + Secondary Late AdaLN dip at B22-24 (0.717)."),
        ("exp15_beach", "13B Krea 2", "Exp 15 · Krea 2 Depth Double Dissociation (Beach)", "exp15_krea2_full_pr_atlas/exp15_krea2_depth_8corners_beach.jpg",
         "Early-Mid B06+10+14 boosts Beach PatD +41% and LumD 3.65x — c7 (+++) literally mirrors coastline & pier left-to-right!"),
        ("exp15_clock", "13B Krea 2", "Exp 15 · Krea 2 Depth Double Dissociation (Clockmaker)", "exp15_krea2_full_pr_atlas/exp15_krea2_depth_8corners_clockmaker.jpg",
         "Exact mirror opposite: Late B17+20+23 boosts Clockmaker PatD +25% and LumD 2.65x (sunlit <-> chiaroscuro & lamp swaps)."),
        ("exp14_clock", "13B Krea 2", "Exp 14 · 529 KB DeTangle Zero-Hook Krea 2 LoRAs (Clockmaker)", "exp14_krea2_compiled_basin_loras/exp14_krea2_detangle_8corners_clockmaker.jpg",
         "Up to 17.2x quieter on Steps 2-4 (SNR 31.1x). Vanilla load_lora_for_models (Row 2, 0 hooks!) matches explicit Step-1 gating (-41% drift)."),
        ("exp13_seeds", "13B Krea 2", "Exp 13 · Krea 2 Chained Unclamp -> BasinRack Synergy", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_seeds_clockmaker.jpg",
         "R4 M=0.25 -> Basin opens sunlit window on s5004 (LumD 44.36, +184% vs full); 9.1 MB R1 -> Basin hits top DINO 26.47."),
        ("exp13_8c", "13B Krea 2", "Exp 13 · Proof M=1.0 Suppresses Fixed-Seed Basin Steering", "exp13_krea2_unclamp_basin_synergy/exp13_krea2_synergy_8corners_clockmaker.jpg",
         "On the exact same basin file & seed s5001, dropping M=1.0->0.25 jumps Clockmaker 8-corner DINO +43% (13.10 -> 18.67)."),
        ("exp11_beach", "13B Krea 2", "Exp 11 · Zero-Retraining 9.0 MB Krea 2 R1 Extraction (Beach)", "exp11_krea2_live/exp11_krea2_beach_compare.jpg",
         "2,915x smaller than 26.28 GB BF16 diff: turns blurry base raw into crisp 4-step photography (lap 14.69 vs 13.43 full) + 2x DINO."),
        ("exp11_clock", "13B Krea 2", "Exp 11 · Zero-Retraining 9.0 MB Krea 2 R1 & M-Unclamp (Clockmaker)", "exp11_krea2_live/exp11_krea2_clockmaker_compare.jpg",
         "Breaks 26 GB full Turbo green-lamp clone lock (+65% DINO on R16 M=0, 2x DINO on 9 MB R1) on a 3rd DiT family."),
        ("exp9_prof", "5-Family MI", "Exp 9 · Full-Weight 13B Krea 2 Weight-Diff MI (No LoRA!)", "exp9_krea2_mi/exp9_krea2_block_profiles.png",
         "Out of max rank 6,144, unconstrained full-weight distill spontaneously collapses late blocks to PR=6.8-13.0 (E@r1->0.68) & spikes at B23 (82%)."),
        ("exp10_h3", "MiniMax-H3", "Exp 10 · 463 KB DeTangle Zero-Hook H3 Video LoRAs (53.6x Quiet!)", "exp10_h3_compiled_basin_loras/exp10_h3_8corners_clockmaker_vid.jpg",
         "53.6x quieter on Steps 3-4 (SNR 51.15x). Row 2 (0 hooks, all 4 steps) matches explicit gating pixel-for-pixel & fixes -14% motion freeze."),
        ("exp10_h3_tmp", "MiniMax-H3", "Exp 10 · H3 0-Hook Video Temporal Check (f0 -> f19 -> f38)", "exp10_h3_compiled_basin_loras/exp10_h3_temporal_c0_vs_c7_clockmaker_vid.jpg",
         "Two distinct studio basins on locked seed s6001 rendered with plain Kohya LoRAs & zero activation hooks, smooth 39-frame motion."),
        ("exp8b_vid2img", "MiniMax-H3", "Exp 8B · Zero-Shot Video -> Image Basin Transfer (MiniMax-H3-Image)", "exp8_pika_and_h3_image/exp8b_h3img_8corners_video_to_image.jpg",
         "Video-compiled Exp 6C basin steers native 6-step PDD H3-Image zero-shot (1.07 s/img, lap 35.50) — PC1 mirrors the beach coastline!"),
        ("exp8a_pika", "MiniMax-H3", "Exp 8A · Pika H3 Flex (1,956 MB -> 21 MB, 1.44x Faster)", "exp8_pika_and_h3_image/exp8a_pika_knight_vid_seeds.jpg",
         "21 MB Rank-4 B20-49 (93x smaller) runs 1.44x faster (6.28s vs 9.04s) while beating 1.96 GB full on PatD & motion; zero-shot H3 basin hits PatD 58.7."),
        ("exp6c_h3", "MiniMax-H3", "Exp 6C · Zero-Base-Rollout H3 Cross-Turbo PCA Video Basins", "exp6c_h3_cross_turbo_basins/exp6c_h3_8corners_clockmaker_vid.jpg",
         "Compiled from 8 H3 Turbo LoRAs in 127s (0 teacher rollouts; B44 ch PC1+2=73.6%). Locked seed s6001 hits DINO 20.10, PatD 37.00, lap 16.51."),
        ("exp6b_h3_tmp", "MiniMax-H3", "Exp 6B · Live 39f H3 Video (1.87 GB -> 3.91 MB, 1.66x Faster)", "exp6b_h3_truth_table/exp6b_h3_clockmaker_vid_temporal_s6001.jpg",
         "477x compression (3.91 MB R1 B28-49) runs 1.66x faster (3.55s vs 5.88s) with smooth 39-frame gear-lifting motion."),
        ("exp6_h3_mi", "5-Family MI", "Exp 6 · MiniMax-H3 50-Block MI (Literal PR=1.00 & B43-44 Peak)", "exp6_h3_mi/exp6_h3_block_profiles.png",
         "6 of 8 H3 LoRAs collapse to literal PR=1.00 past B26; zero-sampling Step-1 kick peaks at B43-44 (within 1 block of ReDiverse B45!)."),
        ("exp7_moss", "MOSS-Image", "Exp 7 · 265 KB DeTangle Zero-Hook MOSS LoRAs (Clockmaker)", "exp7_compiled_basin_loras/exp7_8corners_clockmaker.jpg",
         "5x-10x quieter on Steps 2-4 (SNR 15.5x). All-4-step 0-hook Row 2 matches explicit Step-1 gating and beats residual steering on sharpness."),
        ("exp7_cafe", "MOSS-Image", "Exp 7 · 265 KB Zero-Hook Text Hygiene (OPEN 24H Cafe Sign)", "exp7_compiled_basin_loras/exp7_8corners_cafe_sign.jpg",
         "Null-space silencing removes double-chalkboard late-step leakage seen in unregularized Row 1 while keeping crisp signage across 8 corners."),
        ("q1_moss_node", "ComfyUI Live", "Q1 · Live ComfyUI MAIDialTurboUnclamp & 5s Graft Parity", "q1_comfy_node_parity/q1_unclamp_clockmaker.jpg",
         "Shipped ComfyUI V3 node live on MOSS: M=1.0 -> 0.25 -> 0.00 lifts DINO 12.82 -> 19.03 -> 23.68 at 0.92 s/img; 5s Graft hits lap 11.79."),
        ("q1_portrait", "ComfyUI Live", "Q1 · Resolution-Agnostic 832x1216 Portrait Auto-Spread", "q1_comfy_node_parity/q1_portrait_832x1216_autospread.jpg",
         "4x4 spatial basin calibrated at 1024x1024 bilinearly scales to non-square 832x1216 portrait (PatD 33.4 -> 45.4, LumD 9.5 -> 19.9)."),
        ("exp4a_moss_mi", "5-Family MI", "Exp 4A · MOSS-Image 42-Block MI & Step-1 AdaLN Lock-On", "exp4a_weight_mi/mi_block_profiles.png",
         "Late blocks collapse to PR=1.67-2.02 and zero-sampling Step-1 AdaLN kick peaks at B34 (81% depth) — exact empirical collapsed block b*!"),
    ]
    atlas_rows = []
    for aid, grp, title, rel, desc in atlas_candidates:
        if (out_root / rel).is_file():
            atlas_rows.append({"id": aid, "group": grp, "title": title, "src": rel, "desc": desc})

    return {
        "unseen_prompts": [{"id": pid, "name": nm, "desc": ds} for pid, nm, ds in UNSEEN_PROMPTS],
        "exp17_rows": exp17_rows,
        "beach_rows": beach_rows,
        "beach_corners": beach_corners,
        "atlas_rows": atlas_rows,
    }


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Turbo Unclamp &amp; Micro-LoRA Basins — Interactive A/B Review Deck</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{
  --bg:#0f1115; --bg2:#171a1f; --bg3:#1f232a; --grid:#2b2f36;
  --ink:#e8eaed; --dim:#9aa3ad; --mute:#6f7b8a;
  --ref:#3fa66a; --sat:#3f93d6; --pick:#f2c94c; --warn:#e06c75; --bar:#3f93d6;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
a{color:#8ab4f8;text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:20px;margin:0 0 4px}
h2{font-size:14px;margin:20px 0 8px;color:var(--dim);font-weight:600;letter-spacing:.03em;text-transform:uppercase}
header{padding:14px 20px 10px;border-bottom:1px solid var(--grid);display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px}
.lede{color:var(--dim);max-width:980px;margin:3px 0 0;font-size:13px}.lede b{color:var(--ink)}
.navtabs{display:flex;flex-wrap:wrap;gap:6px;padding:10px 20px;background:var(--bg2);border-bottom:1px solid var(--grid);position:sticky;top:0;z-index:20}
.navtabs button{background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:8px;padding:7px 13px;font:inherit;font-weight:600;cursor:pointer}
.navtabs button:hover{border-color:var(--dim)}
.navtabs button.on{background:var(--pick);color:#14161a;border-color:var(--pick)}
main{padding:0 20px 70px;max-width:1680px;margin:0 auto}
.tabpane{display:none}.tabpane.on{display:block}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 0;border-bottom:1px solid var(--grid)}
select,button,input[type=range]{background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:5px 9px;font:inherit}
button{cursor:pointer}button:hover{border-color:var(--dim)}button.on{border-color:var(--pick);color:var(--pick)}
.seg{display:inline-flex;border:1px solid var(--grid);border-radius:7px;overflow:hidden}
.seg button{border:none;border-radius:0;background:var(--bg3);padding:5px 10px;font-size:13px}
.seg button.on{background:var(--pick);color:#14161a;font-weight:600}
.chip{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;border:1px solid var(--grid);color:var(--dim)}
.chip.winner{border-color:var(--pick);color:var(--pick);background:rgba(242,201,76,.1)}
.chip.reference{border-color:var(--ref);color:var(--ref);background:rgba(63,166,106,.1)}
.chip.baseline{border-color:var(--mute);color:var(--dim)}
.kbd{font:11px ui-monospace,monospace;background:var(--bg3);border:1px solid var(--grid);border-radius:4px;padding:1px 5px;color:var(--dim)}
.small{font-size:12px;color:var(--dim)}
.abname{border:1px solid var(--grid);border-radius:7px;padding:4px 10px;background:var(--bg3);display:inline-flex;align-items:center;gap:6px;font-size:13px}
.abname.a{box-shadow:inset 3px 0 var(--pick)}.abname.b{box-shadow:inset 3px 0 var(--sat)}
.abname select{border:none;background:transparent;padding:0;font-weight:600;color:var(--ink);max-width:260px}

/* Head-to-head stage (modeled on a6-review / compare_deck) */
.h2h{background:var(--bg2);border:1px solid var(--grid);border-radius:10px;padding:12px;margin:12px 0}
.h2hbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.h2hbar .gap{flex:0 0 1px;background:var(--grid);height:22px;margin:0 2px}
.stage-wrap{position:relative;overflow:hidden;border-radius:8px;background:#07080a;border:1px solid var(--grid);user-select:none}
.pane{display:grid;grid-template-columns:1fr 1fr;gap:6px;background:#07080a}
.pane .cell{position:relative;overflow:hidden;background:#000;cursor:grab}
.pane .cell:active{cursor:grabbing}
.pane .cell img{width:100%;height:auto;max-height:70vh;object-fit:contain;display:block;transform-origin:center center;transition:transform .04s linear;pointer-events:none}
.pane .tag{position:absolute;top:8px;left:8px;z-index:4;padding:3px 9px;border-radius:6px;font-size:12px;font-weight:600;background:rgba(15,17,21,.82);border:1px solid var(--grid);backdrop-filter:blur(4px);pointer-events:none}
.pane .tag.a{border-left:3px solid var(--pick);color:var(--pick)}
.pane .tag.b{border-left:3px solid var(--sat);color:#7cc0ff}

/* Wipe mode */
.pane.wipe{display:block;position:relative;min-height:420px;max-height:74vh;aspect-ratio:1/1;margin:0 auto;max-width:74vh;cursor:ew-resize}
.pane.wipe.wide{aspect-ratio:16/10;max-width:100%}
.pane.wipe .cell{position:absolute;inset:0;width:100%;height:100%}
.pane.wipe .cell img{width:100%;height:100%;max-height:none;object-fit:contain}
.pane.wipe .cell.cb{clip-path:inset(0 0 0 var(--w,50%))}
.pane.wipe .tag.b{left:auto;right:8px}
.pane.wipe .divider{display:block;position:absolute;top:0;bottom:0;left:var(--w,50%);width:2px;background:var(--pick);z-index:5;pointer-events:none;box-shadow:0 0 8px rgba(0,0,0,.85)}
.pane.wipe .divider::after{content:"⇄";position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);width:28px;height:28px;border-radius:50%;background:var(--pick);color:#14161a;font-weight:700;font-size:13px;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 10px rgba(0,0,0,.7)}
.pane:not(.wipe) .divider{display:none}

/* Blink mode */
.pane.blink{display:block;position:relative;max-width:74vh;margin:0 auto}
.pane.blink.wide{max-width:100%}
.pane.blink .cell.cb{display:none}
.pane.blink.showb .cell.ca{display:none}
.pane.blink.showb .cell.cb{display:block}
.pane:fullscreen{background:#000;max-width:none!important;max-height:none!important;width:100vw;height:100vh;padding:12px}
.pane:fullscreen img{max-height:92vh!important}

/* Delta strip */
.deltas{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;padding:8px 10px;background:var(--bg3);border:1px solid var(--grid);border-radius:7px;font-size:12px;font-variant-numeric:tabular-nums}
.deltas .ditem{display:inline-flex;gap:5px;align-items:baseline;padding-right:10px;border-right:1px solid var(--grid)}
.deltas .ditem:last-child{border-right:none}
.deltas .k{color:var(--mute)}.deltas .good{color:var(--ref);font-weight:600}.deltas .bad{color:var(--warn);font-weight:600}

/* Seed filmstrip row inside H2H */
.strip4{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:10px}
.strip4 .st{background:var(--bg3);border:1px solid var(--grid);border-radius:7px;overflow:hidden;cursor:pointer;position:relative}
.strip4 .st.on{border-color:var(--pick);box-shadow:0 0 0 1px var(--pick)}
.strip4 .st img{width:100%;aspect-ratio:1/1;object-fit:cover;display:block}
.strip4 .st .cap{display:flex;justify-content:space-between;padding:4px 7px;font-size:11px;color:var(--dim)}

/* Sortable Metric Table */
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--dim);font-weight:600;cursor:pointer;background:var(--bg2);user-select:none}
th.s{color:var(--ink)}
td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
tr:hover td{background:var(--bg2);cursor:pointer}
tr.sel td:first-child{box-shadow:inset 3px 0 var(--pick)}

/* Card grid */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px;margin-top:8px}
.grid.atlas{grid-template-columns:repeat(auto-fill,minmax(420px,1fr))}
.card{background:var(--bg2);border:1px solid var(--grid);border-radius:10px;overflow:hidden;display:flex;flex-direction:column}
.card.sel{border-color:var(--pick)}
.card.hid{display:none}
.card img{width:100%;aspect-ratio:1/1;object-fit:cover;background:#07080a;display:block;cursor:pointer}
.grid.atlas .card img{aspect-ratio:16/10;object-fit:contain;background:#0a0c10}
.ch{display:flex;align-items:center;gap:8px;padding:8px 10px 4px}
.ch .nm{font-weight:600;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.desc{color:var(--dim);font-size:12px;padding:0 10px 6px}
.mets{display:grid;grid-template-columns:repeat(3,1fr);gap:3px 10px;padding:4px 10px 8px;font-size:12px;font-variant-numeric:tabular-nums}
.mets div{display:flex;justify-content:space-between;gap:6px}.mets span{color:var(--mute)}
.acts{display:flex;gap:6px;padding:0 10px 10px;flex-wrap:wrap;margin-top:auto}

/* Picks box */
#picks{width:100%;min-height:90px;background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:6px;font:12px ui-monospace,monospace;padding:8px}

/* Fullscreen Lightbox */
.lb{display:none;position:fixed;inset:0;background:rgba(0,0,0,.92);z-index:100;flex-direction:column;align-items:center;justify-content:center;padding:18px}
.lb.on{display:flex}
.lb img{max-width:95vw;max-height:86vh;object-fit:contain;border-radius:6px}
.lb .lbc{color:var(--ink);margin-top:10px;font-size:13px;max-width:1100px;text-align:center}
</style>
</head>
<body>
<header>
  <div>
    <h1>Turbo Unclamp &amp; Micro-LoRA Basins — Interactive A/B Review Deck</h1>
    <p class="lede">Local full-resolution comparison deck (house <code>a6-review / compare_deck</code> UX) covering <b>20 unseen OOD prompts (440 1024×1024 renders)</b>, the <b>Sunset Beach Woman 8-arm &amp; 2³ corner showdown</b>, and <b>all 18 experiments across 5 DiT families</b> (MOSS-Image, MiniMax-H3, 13B Krea 2, Wan 14B, Qwen-Image).</p>
  </div>
  <div class="small">
    Keys: <span class="kbd">f</span> swap A/B · <span class="kbd">w</span> wipe/sbs/blink · <span class="kbd">space</span> blink · <span class="kbd">1-4</span> seeds · <span class="kbd">←/→</span> prev/next · <span class="kbd">+/-/0</span> zoom
  </div>
</header>

<nav class="navtabs" id="navtabs">
  <button class="on" data-tab="t-ood">1. 20 Unseen OOD Prompts (440× 1024px A/B)</button>
  <button data-tab="t-beach">2. Sunset Beach 8-Arm &amp; 2³ Corners</button>
  <button data-tab="t-atlas">3. All 18 Experiments &amp; 5-Family Atlas</button>
  <button data-tab="t-picks">4. Starred Picks &amp; Master Table</button>
</nav>

<main>
<!-- ==================== TAB 1: 20 UNSEEN OOD PROMPTS ==================== -->
<section class="tabpane on" id="t-ood">
  <div class="h2h">
    <div class="h2hbar">
      <span class="abname a">A <select id="ood-sel-a"></select></span>
      <button id="ood-swap" title="Swap A and B (f)">&#8644;</button>
      <span class="abname b">B <select id="ood-sel-b"></select></span>
      <span class="gap"></span>
      <label class="small">Prompt <select id="ood-prompt" style="max-width:260px"></select></label>
      <button id="ood-prev" title="Previous prompt (←)">&#9664;</button>
      <button id="ood-next" title="Next prompt (→)">&#9654;</button>
      <span class="seg" id="ood-seeds">
        <button class="on" data-s="9101">s9101</button>
        <button data-s="9102">s9102</button>
        <button data-s="9103">s9103</button>
        <button data-s="9104">s9104</button>
      </span>
      <span class="gap"></span>
      <span class="seg" id="ood-mode">
        <button class="on" data-m="wipe">&#9707; Wipe</button>
        <button data-m="sbs">&#9707; Side-by-Side</button>
        <button data-m="blink">&#9889; Blink</button>
      </span>
      <label id="ood-wipelab" class="small">Wipe <input type="range" id="ood-wipe" min="0" max="100" value="50" style="width:110px"></label>
      <button id="ood-blinkbtn" style="display:none">Show B (Space)</button>
      <span class="small">Zoom <b id="ood-zlbl">1.0×</b></span>
      <button id="ood-zout">-</button><button id="ood-zin">+</button><button id="ood-zrst">1×</button>
      <button id="ood-fs" title="Fullscreen A/B">&#9974;</button>
    </div>
    <p class="small" id="ood-pdesc" style="margin:0 0 8px"></p>
    <div class="stage-wrap">
      <div class="pane wipe" id="ood-pane">
        <div class="cell ca"><div class="tag a" id="ood-tag-a">A</div><img id="ood-img-a" alt="Arm A"></div>
        <div class="cell cb"><div class="tag b" id="ood-tag-b">B</div><img id="ood-img-b" alt="Arm B"></div>
        <div class="divider"></div>
      </div>
    </div>
    <div class="deltas" id="ood-deltas"></div>
    <div class="small" style="margin-top:8px">All 4 seeds for Arm <b>A</b> (click any tile to jump to that seed; notice how little 1.13 GB Full moves vs 1.83 MB R1 M=0.25):</div>
    <div class="strip4" id="ood-strip"></div>
  </div>

  <h2>20-Prompt Unseen OOD Scoreboard (Click header to sort · Click row to load into A)</h2>
  <div style="overflow-x:auto"><table id="ood-tbl"><thead></thead><tbody></tbody></table></div>

  <h2>All 6 Arms for Current Prompt &amp; Seed (Click → A / → B or ★ Star)</h2>
  <div class="grid" id="ood-grid"></div>
</section>

<!-- ==================== TAB 2: SUNSET BEACH SHOWDOWN ==================== -->
<section class="tabpane" id="t-beach">
  <div class="h2h">
    <div class="h2hbar">
      <span class="seg" id="b-submode">
        <button class="on" data-sm="arms">8-Arm Seeds (s5001–s5004)</button>
        <button data-sm="corners">Fixed-Seed s5001 2³ = 8 Corners</button>
      </span>
      <span class="gap"></span>
      <span class="abname a">A <select id="b-sel-a"></select></span>
      <button id="b-swap" title="Swap A and B (f)">&#8644;</button>
      <span class="abname b">B <select id="b-sel-b"></select></span>
      <span class="gap"></span>
      <span class="seg" id="b-seeds">
        <button class="on" data-s="5001">s5001</button>
        <button data-s="5002">s5002</button>
        <button data-s="5003">s5003</button>
        <button data-s="5004">s5004</button>
      </span>
      <span class="seg" id="b-corners-ctrl" style="display:none">
        <button class="on" data-c="0">c0 ---</button><button data-c="1">c1 +--</button>
        <button data-c="2">c2 -+-</button><button data-c="3">c3 ++-</button>
        <button data-c="4">c4 --+</button><button data-c="5">c5 +-+</button>
        <button data-c="6">c6 -++</button><button data-c="7">c7 +++</button>
      </span>
      <span class="gap"></span>
      <span class="seg" id="b-mode">
        <button class="on" data-m="wipe">&#9707; Wipe</button>
        <button data-m="sbs">&#9707; Side-by-Side</button>
        <button data-m="blink">&#9889; Blink</button>
      </span>
      <label id="b-wipelab" class="small">Wipe <input type="range" id="b-wipe" min="0" max="100" value="50" style="width:110px"></label>
      <button id="b-blinkbtn" style="display:none">Show B (Space)</button>
      <button id="b-fs" title="Fullscreen A/B">&#9974;</button>
    </div>
    <div class="stage-wrap">
      <div class="pane wipe" id="b-pane">
        <div class="cell ca"><div class="tag a" id="b-tag-a">A</div><img id="b-img-a" alt="Beach A"></div>
        <div class="cell cb"><div class="tag b" id="b-tag-b">B</div><img id="b-img-b" alt="Beach B"></div>
        <div class="divider"></div>
      </div>
    </div>
    <div class="deltas" id="b-deltas"></div>
    <div class="strip4" id="b-strip"></div>
  </div>

  <h2>Sunset Beach Woman 8-Arm Metrics (Click header to sort)</h2>
  <div style="overflow-x:auto"><table id="b-tbl"><thead></thead><tbody></tbody></table></div>

  <h2>All 8 Sunset Beach Arms (Click → A / → B or ★ Star)</h2>
  <div class="grid" id="b-grid"></div>
</section>

<!-- ==================== TAB 3: ALL 18 EXPERIMENTS & 5-FAMILY ATLAS ==================== -->
<section class="tabpane" id="t-atlas">
  <div class="bar">
    <label>Family / Group <select id="a-grp"></select></label>
    <input id="a-search" type="search" placeholder="Filter experiments (e.g. krea2, h3, 2d, detangle, wan)..." style="min-width:300px;background:var(--bg3);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:5px 9px">
    <span class="small" id="a-count"></span>
  </div>
  <div class="h2h">
    <div class="h2hbar">
      <span class="abname a">A <select id="a-sel-a"></select></span>
      <button id="a-swap" title="Swap A and B (f)">&#8644;</button>
      <span class="abname b">B <select id="a-sel-b"></select></span>
      <span class="gap"></span>
      <span class="seg" id="a-mode">
        <button class="on" data-m="sbs">&#9707; Side-by-Side</button>
        <button data-m="wipe">&#9707; Wipe</button>
        <button data-m="blink">&#9889; Blink</button>
      </span>
      <label id="a-wipelab" style="display:none" class="small">Wipe <input type="range" id="a-wipe" min="0" max="100" value="50" style="width:110px"></label>
      <button id="a-blinkbtn" style="display:none">Show B (Space)</button>
      <button id="a-fs" title="Fullscreen A/B">&#9974;</button>
    </div>
    <div class="stage-wrap">
      <div class="pane wide" id="a-pane">
        <div class="cell ca"><div class="tag a" id="a-tag-a">A</div><img id="a-img-a" alt="Atlas A"></div>
        <div class="cell cb"><div class="tag b" id="a-tag-b">B</div><img id="a-img-b" alt="Atlas B"></div>
        <div class="divider"></div>
      </div>
    </div>
    <div class="deltas" id="a-descbar"></div>
  </div>
  <div class="grid atlas" id="a-grid"></div>
</section>

<!-- ==================== TAB 4: STARRED PICKS & MASTER TABLE ==================== -->
<section class="tabpane" id="t-picks">
  <h2>Starred Picks (Markdown — copy straight back into chat or paper notes)</h2>
  <p class="small">Star any arm or experiment across Tabs 1–3 (`★`); selections persist in <code>localStorage</code>.</p>
  <textarea id="picks" readonly></textarea>
  <div style="margin-top:8px;display:flex;gap:8px">
    <button id="copy-picks" class="on">Copy Markdown</button>
    <button id="clear-picks">Clear All Stars</button>
    <span class="small" id="copy-msg"></span>
  </div>

  <h2>Master 5-Architecture Research Summary (Q1–Q16 / Exp 0–Exp 17)</h2>
  <div style="overflow-x:auto">
    <table>
      <thead>
        <tr>
          <th>Architecture</th><th>Distillation Regime</th><th>Original Size</th><th>Pruned Circuit</th>
          <th>Live Speedup</th><th>Late PR / Peak Depth</th><th>Zero-Hook DeTangle LoRA</th><th>Verified Headline</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><b>MOSS-Image (5B)</b></td><td>4s Euler DMD</td><td>1,134 MB</td><td><b>1.83 MB R1 (621×)</b></td><td><b>1.82×–1.87×</b></td><td>PR 1.67 · <b>B34 (81%)</b></td><td>265 KB (10.3× quiet)</td><td>20-prompt OOD: 82% DINO gap closed, ΔCLIP -0.02; 5s Graft +26% sharper</td></tr>
        <tr><td><b>MiniMax-H3 FL2VA</b></td><td>4s LightX2V Video</td><td>1,866 MB</td><td><b>3.91 MB R1 (477×)</b></td><td><b>1.66×</b></td><td>PR 1.00 · <b>B44 (88%)</b></td><td><b>463 KB (53.6× quiet)</b></td><td>Smooth 39f video; shift=12 gate=2 lifts DINO +37%; 0-hook eliminates motion freeze</td></tr>
        <tr><td><b>MiniMax-H3 FL2VA</b></td><td>6s Pika H3 Flex</td><td>1,956 MB</td><td><b>21.4 MB R4 (87×)</b></td><td><b>1.44×</b></td><td>PR 3.35 · Late</td><td>Zero-shot H3 basins</td><td>Beats 1.96 GB full on PatD (57.8 vs 55.9) &amp; motion (5.55 vs 5.10)</td></tr>
        <tr><td><b>MiniMax-H3-Image</b></td><td>Native 6s PDD</td><td>Built-in</td><td>6.58 MB video basin</td><td>1.07 s (0% ovh)</td><td>Zero-shot transfer</td><td>Cross-modality</td><td>Video-compiled basin mirrors Pacific beach coastline left↔right at lap 35.5</td></tr>
        <tr><td><b>Krea 2 (13B)</b></td><td>Full-Weight Diff</td><td>26,280 MB</td><td><b>9.1 MB R1 (2,888×)</b></td><td>4 NFEs live</td><td>PR 6.8 · <b>B23 (82%)</b></td><td><b>529 KB (17.2× quiet)</b></td><td>Bimodal collapse (B07-09 + B22-24) -> 2D Camera × Lighting grid (DINO 20.93)</td></tr>
        <tr><td><b>Wan 14B</b></td><td>LightX2V Rank-256</td><td>2,498 MB</td><td>MI Verified</td><td>Zero-sample MI</td><td>3× drop · <b>B28 (72%)</b></td><td>—</td><td>Cross-attn plunges 4.4×; hits low-rank floor right at ReDiverse Wan b*=28</td></tr>
        <tr><td><b>Qwen-Image</b></td><td>60-blk MMDiT 4s/8s</td><td>1,699 MB</td><td>MI Verified</td><td>Zero-sample MI</td><td><b>PR 1.27 · B51 (86%)</b></td><td>—</td><td>90.5% Rank-1 energy (4s) vs 81.2% (8s); 7.5× image-stream dominance at B51</td></tr>
      </tbody>
    </table>
  </div>
</section>
</main>

<div class="lb" id="lb"><img id="lb-img" alt=""><div class="lb-cap lbc" id="lb-cap"></div></div>

<script>
const M = __MANIFEST__;
const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));
const LS = "turbo.review.stars.v1";
let STARS = new Set(JSON.parse(localStorage.getItem(LS) || "[]"));
function saveStars(){ localStorage.setItem(LS, JSON.stringify([...STARS])); renderPicks(); }
function toggleStar(key){ STARS.has(key) ? STARS.delete(key) : STARS.add(key); saveStars(); renderOodCards(); renderBeachCards(); renderAtlasGrid(); }
const colorOf = g => g==="winner"?"var(--pick)":g==="reference"?"var(--ref)":g==="baseline"?"var(--mute)":"var(--sat)";

// Generic interactive stage controller (Wipe drag + Side-by-Side + Blink + Synced Pan/Zoom + Fullscreen)
function bindStage(prefix){
  const pane = $(`#${prefix}-pane`);
  const wipeIn = $(`#${prefix}-wipe`);
  const wipeLab = $(`#${prefix}-wipelab`);
  const blinkBtn = $(`#${prefix}-blinkbtn`);
  const modeSeg = $(`#${prefix}-mode`);
  const zLbl = $(`#${prefix}-zlbl`);
  const state = { mode: pane.classList.contains("wipe") ? "wipe" : "sbs", wipe: 50, zoom: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0, showB: false };

  function applyTransform(){
    pane.querySelectorAll("img").forEach(im => {
      im.style.transform = `translate(${state.tx}px,${state.ty}px) scale(${state.zoom})`;
    });
    if(zLbl) zLbl.textContent = state.zoom.toFixed(1) + "×";
  }
  function setWipe(pct){
    state.wipe = Math.max(0, Math.min(100, pct));
    pane.style.setProperty("--w", state.wipe + "%");
    if(wipeIn) wipeIn.value = Math.round(state.wipe);
  }
  function setMode(m){
    state.mode = m;
    pane.classList.toggle("wipe", m === "wipe");
    pane.classList.toggle("blink", m === "blink");
    pane.classList.toggle("showb", m === "blink" && state.showB);
    if(wipeLab) wipeLab.style.display = m === "wipe" ? "" : "none";
    if(blinkBtn) blinkBtn.style.display = m === "blink" ? "" : "none";
    modeSeg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.m === m));
    if(m === "wipe") setWipe(state.wipe);
  }
  modeSeg.querySelectorAll("button").forEach(b => b.onclick = () => setMode(b.dataset.m));
  if(wipeIn) wipeIn.oninput = e => setWipe(+e.target.value);
  if(blinkBtn) blinkBtn.onclick = () => {
    state.showB = !state.showB;
    pane.classList.toggle("showb", state.showB);
    blinkBtn.textContent = state.showB ? "Showing B (Space)" : "Showing A (Space)";
  };

  // Drag wipe directly on pane in wipe mode, or synced pan when zoomed!
  let wipeDrag = false;
  pane.addEventListener("pointerdown", e => {
    if(state.mode === "wipe" && !e.shiftKey && state.zoom === 1){
      wipeDrag = true;
      const r = pane.getBoundingClientRect();
      setWipe((e.clientX - r.left) / r.width * 100);
      pane.setPointerCapture(e.pointerId);
    } else if(state.zoom > 1){
      state.dragging = true; state.sx = e.clientX - state.tx; state.sy = e.clientY - state.ty;
      pane.setPointerCapture(e.pointerId);
    }
  });
  pane.addEventListener("pointermove", e => {
    if(wipeDrag){
      const r = pane.getBoundingClientRect();
      setWipe((e.clientX - r.left) / r.width * 100);
    } else if(state.dragging){
      state.tx = e.clientX - state.sx; state.ty = e.clientY - state.sy; applyTransform();
    }
  });
  pane.addEventListener("pointerup", () => { wipeDrag = false; state.dragging = false; });
  pane.addEventListener("wheel", e => {
    if(!e.ctrlKey && !e.altKey) return;
    e.preventDefault();
    state.zoom = Math.max(1, Math.min(5, state.zoom * (e.deltaY < 0 ? 1.2 : 0.83)));
    if(state.zoom === 1){ state.tx = 0; state.ty = 0; }
    applyTransform();
  }, {passive:false});

  const zin = $(`#${prefix}-zin`), zout = $(`#${prefix}-zout`), zrst = $(`#${prefix}-zrst`);
  if(zin) zin.onclick = () => { state.zoom = Math.min(5, +(state.zoom + 0.5).toFixed(1)); applyTransform(); };
  if(zout) zout.onclick = () => { state.zoom = Math.max(1, +(state.zoom - 0.5).toFixed(1)); if(state.zoom===1){state.tx=0;state.ty=0;} applyTransform(); };
  if(zrst) zrst.onclick = () => { state.zoom = 1; state.tx = 0; state.ty = 0; applyTransform(); };
  const fs = $(`#${prefix}-fs`);
  if(fs) fs.onclick = () => { if(document.fullscreenElement) document.exitFullscreen(); else pane.requestFullscreen().catch(()=>{}); };

  setWipe(50);
  return { state, setMode, setWipe, toggleBlink: () => { if(state.mode!=="blink") setMode("blink"); blinkBtn && blinkBtn.click(); }, zoomBy: d => { state.zoom = Math.max(1, Math.min(5, +(state.zoom + d).toFixed(1))); if(state.zoom===1){state.tx=0;state.ty=0;} applyTransform(); }, resetZoom: () => { state.zoom=1; state.tx=0; state.ty=0; applyTransform(); } };
}

function barStyle(val, lo, hi, invert=false){
  if(val == null || hi === lo) return "";
  let frac = (val - lo) / (hi - lo);
  if(invert) frac = 1 - frac;
  const w = 8 + 64 * Math.max(0, Math.min(1, frac));
  return ` style="background:linear-gradient(90deg,rgba(63,147,214,.28) ${w.toFixed(0)}%,transparent ${w.toFixed(0)}%)"`;
}

// ==================== TAB 1: 20 UNSEEN OOD PROMPTS ====================
const oodStage = bindStage("ood");
let oodA = "micro_1.8MB_M025", oodB = "full_1134MB", oodPromptIdx = 0, oodSeed = 9101;
let oodSort = "dino", oodSortDir = -1;
const OOD_COLS = [
  ["size_mb","Size MB",2,true], ["s_per_img","Speed s",2,true], ["clip","CLIP ↑",2,false],
  ["dino","DINO Div ↑",2,false], ["pat","PatchDiv ↑",2,false], ["lum","LumDiv ↑",2,false],
  ["lap","Sharp ↑",2,false], ["band","DeBand ↓",3,true], ["vs_tea","vsTea ↓",2,true]
];
const oodRow = k => M.exp17_rows.find(r => r.arm === k);

function oodUrl(armKey, pid, seed){
  const r = oodRow(armKey);
  const useSeed = r.seeds.includes(seed) ? seed : r.seeds[0];
  return { url: r.img_tpl.replace("{prompt}", pid).replace("{seed}", useSeed), usedSeed: useSeed };
}

function renderOod(){
  const pr = M.unseen_prompts[oodPromptIdx];
  const ra = oodRow(oodA), rb = oodRow(oodB);
  $("#ood-sel-a").value = oodA; $("#ood-sel-b").value = oodB;
  $("#ood-prompt").value = String(oodPromptIdx);
  $("#ood-pdesc").innerHTML = `<b>${pr.name}</b> — ${pr.desc}`;
  $$("#ood-seeds button").forEach(b => b.classList.toggle("on", +b.dataset.s === oodSeed));

  const ua = oodUrl(oodA, pr.id, oodSeed), ub = oodUrl(oodB, pr.id, oodSeed);
  $("#ood-img-a").src = ua.url; $("#ood-img-b").src = ub.url;
  $("#ood-tag-a").textContent = `A: ${ra.label} (s${ua.usedSeed}${ua.usedSeed!==oodSeed?" · teacher cap":""})`;
  $("#ood-tag-b").textContent = `B: ${rb.label} (s${ub.usedSeed}${ub.usedSeed!==oodSeed?" · teacher cap":""})`;

  const dHtml = (lbl, va, vb, dec, lowerBetter=false, unit="") => {
    if(va == null || vb == null) return "";
    const diff = va - vb;
    const good = lowerBetter ? diff < -1e-4 : diff > 1e-4;
    const cls = Math.abs(diff) < 1e-4 ? "" : (good ? "good" : "bad");
    const sgn = diff > 0 ? "+" : "";
    return `<span class="ditem"><span class="k">${lbl}</span><b>${va.toFixed(dec)}${unit}</b> vs ${vb.toFixed(dec)}${unit} <span class="${cls}">(${sgn}${diff.toFixed(dec)})</span></span>`;
  };
  $("#ood-deltas").innerHTML =
    dHtml("Speed", ra.s_per_img, rb.s_per_img, 2, true, "s") +
    dHtml("CLIP", ra.clip, rb.clip, 2, false) +
    dHtml("DINO Div", ra.dino, rb.dino, 2, false) +
    dHtml("PatchDiv", ra.pat, rb.pat, 2, false) +
    dHtml("LumDiv", ra.lum, rb.lum, 2, false) +
    dHtml("Sharp", ra.lap, rb.lap, 2, false) +
    dHtml("DeBand", ra.band, rb.band, 3, true);

  // 4-seed filmstrip for Arm A
  $("#ood-strip").innerHTML = ra.seeds.map(sd => {
    const u = oodUrl(oodA, pr.id, sd).url;
    return `<div class="st ${sd===oodSeed?'on':''}" data-s="${sd}"><img src="${u}" loading="lazy"><div class="cap"><span>${ra.arm}</span><span>s${sd}</span></div></div>`;
  }).join("");
  $$("#ood-strip .st").forEach(el => el.onclick = () => { oodSeed = +el.dataset.s; renderOod(); });

  renderOodTable();
  renderOodCards();
}

function renderOodTable(){
  const rng = {}; OOD_COLS.forEach(c => { const vs = M.exp17_rows.map(r=>r[c[0]]).filter(x=>typeof x==="number"); rng[c[0]] = [Math.min(...vs), Math.max(...vs)]; });
  const rows = M.exp17_rows.slice().sort((x,y) => ((x[oodSort]??0) - (y[oodSort]??0)) * oodSortDir);
  $("#ood-tbl thead").innerHTML = "<tr><th>★</th><th>Arm</th>" + OOD_COLS.map(c =>
    `<th data-k="${c[0]}" class="${c[0]===oodSort?'s':''}">${c[1]}${c[0]===oodSort?(oodSortDir>0?" ▲":" ▼"):""}</th>`).join("") + "</tr>";
  $$("#ood-tbl th[data-k]").forEach(h => h.onclick = () => {
    if(oodSort===h.dataset.k) oodSortDir *= -1; else { oodSort = h.dataset.k; oodSortDir = OOD_COLS.find(c=>c[0]===oodSort)[3] ? 1 : -1; }
    renderOodTable();
  });
  $("#ood-tbl tbody").innerHTML = rows.map(r => {
    const sk = "ood:" + r.arm;
    return `<tr data-a="${r.arm}" class="${STARS.has(sk)?'sel':''}"><td>${STARS.has(sk)?"★":""}</td><td><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorOf(r.group)};margin-right:6px"></i>${r.label}</td>` +
      OOD_COLS.map(c => `<td${barStyle(r[c[0]], rng[c[0]][0], rng[c[0]][1], c[3])}>${r[c[0]]==null?"":r[c[0]].toFixed(c[2])}</td>`).join("") + "</tr>";
  }).join("");
  $$("#ood-tbl tbody tr").forEach(tr => tr.onclick = () => { oodA = tr.dataset.a; renderOod(); });
}

function renderOodCards(){
  const pr = M.unseen_prompts[oodPromptIdx];
  $("#ood-grid").innerHTML = M.exp17_rows.map(r => {
    const sk = "ood:" + r.arm, u = oodUrl(r.arm, pr.id, oodSeed);
    return `<div class="card ${STARS.has(sk)?'sel':''}">
      <img src="${u.url}" loading="lazy" data-lb="${r.label} · ${pr.name} (s${u.usedSeed})">
      <div class="ch"><span class="nm"><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorOf(r.group)};margin-right:6px"></i>${r.label}</span><span class="chip ${r.group}">${r.group}</span><button class="star ${STARS.has(sk)?'on':''}" data-sk="${sk}">★</button></div>
      <div class="desc">${r.desc}</div>
      <div class="mets">
        <div><span>CLIP</span>${r.clip?.toFixed(2)??"—"}</div><div><span>DINO</span>${r.dino?.toFixed(2)??"—"}</div><div><span>PatD</span>${r.pat?.toFixed(2)??"—"}</div>
        <div><span>Speed</span>${r.s_per_img?.toFixed(2)??"—"}s</div><div><span>Sharp</span>${r.lap?.toFixed(2)??"—"}</div><div><span>Band</span>${r.band?.toFixed(3)??"—"}</div>
      </div>
      <div class="acts"><button data-toa="${r.arm}">→ A</button><button data-tob="${r.arm}">→ B</button></div>
    </div>`;
  }).join("");
  $$("#ood-grid [data-toa]").forEach(b => b.onclick = () => { oodA = b.dataset.toa; renderOod(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#ood-grid [data-tob]").forEach(b => b.onclick = () => { oodB = b.dataset.tob; renderOod(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#ood-grid [data-sk]").forEach(b => b.onclick = () => toggleStar(b.dataset.sk));
}

// ==================== TAB 2: SUNSET BEACH SHOWDOWN ====================
const bStage = bindStage("b");
let bSub = "arms", bA = "micro_1.8MB_M025", bB = "full_1134MB_M100", bSeed = 5001;
let bCornerA = "cross_turbo_b34", bCornerB = "detangle_265kb_0hooks", bCornerIdx = 0;
let bSort = "pat", bSortDir = -1;
const B_COLS = [
  ["size_mb","Size MB",2,true], ["s_per_img","Speed s",2,true], ["dino","DINO ↑",2,false],
  ["pat","PatchDiv ↑",2,false], ["lum","LumDiv ↑",2,false], ["lap","Sharp ↑",2,false],
  ["band","DeBand ↓",3,true], ["vs_tea","vsTea ↓",2,true]
];
const bRow = k => M.beach_rows.find(r => r.arm === k);

function populateBeachSelects(){
  const sa = $("#b-sel-a"), sb = $("#b-sel-b");
  sa.innerHTML = ""; sb.innerHTML = "";
  if(bSub === "arms"){
    M.beach_rows.forEach(r => { sa.add(new Option(r.label, r.arm)); sb.add(new Option(r.label, r.arm)); });
    sa.value = bA; sb.value = bB;
    $("#b-seeds").style.display = ""; $("#b-corners-ctrl").style.display = "none";
  } else {
    M.beach_corners.forEach(c => { sa.add(new Option(c.label, c.key)); sb.add(new Option(c.label, c.key)); });
    sa.value = bCornerA; sb.value = bCornerB;
    $("#b-seeds").style.display = "none"; $("#b-corners-ctrl").style.display = "";
  }
}

function renderBeach(){
  if(bSub === "arms"){
    const ra = bRow(bA), rb = bRow(bB);
    $("#b-sel-a").value = bA; $("#b-sel-b").value = bB;
    $$("#b-seeds button").forEach(b => b.classList.toggle("on", +b.dataset.s === bSeed));
    $("#b-img-a").src = ra.img_tpl.replace("{seed}", bSeed);
    $("#b-img-b").src = rb.img_tpl.replace("{seed}", bSeed);
    $("#b-tag-a").textContent = `A: ${ra.label} (s${bSeed})`;
    $("#b-tag-b").textContent = `B: ${rb.label} (s${bSeed})`;
    $("#b-deltas").innerHTML = `<span><b>A:</b> ${ra.desc}</span> &nbsp;|&nbsp; <span><b>B:</b> ${rb.desc}</span>`;
    $("#b-strip").innerHTML = [5001,5002,5003,5004].map(sd =>
      `<div class="st ${sd===bSeed?'on':''}" data-s="${sd}"><img src="${ra.img_tpl.replace('{seed}',sd)}" loading="lazy"><div class="cap"><span>${ra.arm}</span><span>s${sd}</span></div></div>`
    ).join("");
    $$("#b-strip .st").forEach(el => el.onclick = () => { bSeed = +el.dataset.s; renderBeach(); });
  } else {
    const ca = M.beach_corners.find(x => x.key === bCornerA);
    const cb = M.beach_corners.find(x => x.key === bCornerB);
    $("#b-sel-a").value = bCornerA; $("#b-sel-b").value = bCornerB;
    $$("#b-corners-ctrl button").forEach(b => b.classList.toggle("on", +b.dataset.c === bCornerIdx));
    $("#b-img-a").src = ca.tpl.replace("{c}", bCornerIdx);
    $("#b-img-b").src = cb.tpl.replace("{c}", bCornerIdx);
    $("#b-tag-a").textContent = `A: ${ca.label} · corner c${bCornerIdx}`;
    $("#b-tag-b").textContent = `B: ${cb.label} · corner c${bCornerIdx}`;
    $("#b-deltas").innerHTML = `<span><b>A:</b> ${ca.desc}</span> &nbsp;|&nbsp; <span><b>B:</b> ${cb.desc}</span>`;
    $("#b-strip").innerHTML = [0,1,2,3,4,5,6,7].map(c =>
      `<div class="st ${c===bCornerIdx?'on':''}" data-c="${c}"><img src="${ca.tpl.replace('{c}',c)}" loading="lazy"><div class="cap"><span>c${c}</span><span>s5001</span></div></div>`
    ).join("");
    $$("#b-strip .st").forEach(el => el.onclick = () => { bCornerIdx = +el.dataset.c; renderBeach(); });
  }
  renderBeachTable();
  renderBeachCards();
}

function renderBeachTable(){
  const rng = {}; B_COLS.forEach(c => { const vs = M.beach_rows.map(r=>r[c[0]]).filter(x=>typeof x==="number"); rng[c[0]] = [Math.min(...vs), Math.max(...vs)]; });
  const rows = M.beach_rows.slice().sort((x,y) => ((x[bSort]??0) - (y[bSort]??0)) * bSortDir);
  $("#b-tbl thead").innerHTML = "<tr><th>★</th><th>Arm</th>" + B_COLS.map(c =>
    `<th data-k="${c[0]}" class="${c[0]===bSort?'s':''}">${c[1]}${c[0]===bSort?(bSortDir>0?" ▲":" ▼"):""}</th>`).join("") + "</tr>";
  $$("#b-tbl th[data-k]").forEach(h => h.onclick = () => {
    if(bSort===h.dataset.k) bSortDir *= -1; else { bSort = h.dataset.k; bSortDir = B_COLS.find(c=>c[0]===bSort)[3] ? 1 : -1; }
    renderBeachTable();
  });
  $("#b-tbl tbody").innerHTML = rows.map(r => {
    const sk = "beach:" + r.arm;
    return `<tr data-a="${r.arm}" class="${STARS.has(sk)?'sel':''}"><td>${STARS.has(sk)?"★":""}</td><td><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorOf(r.group)};margin-right:6px"></i>${r.label}</td>` +
      B_COLS.map(c => `<td${barStyle(r[c[0]], rng[c[0]][0], rng[c[0]][1], c[3])}>${r[c[0]]==null?"":r[c[0]].toFixed(c[2])}</td>`).join("") + "</tr>";
  }).join("");
  $$("#b-tbl tbody tr").forEach(tr => tr.onclick = () => { bSub = "arms"; populateBeachSelects(); bA = tr.dataset.a; renderBeach(); });
}

function renderBeachCards(){
  $("#b-grid").innerHTML = M.beach_rows.map(r => {
    const sk = "beach:" + r.arm, u = r.img_tpl.replace("{seed}", bSeed);
    return `<div class="card ${STARS.has(sk)?'sel':''}">
      <img src="${u}" loading="lazy" data-lb="${r.label} · Sunset Beach (s${bSeed})">
      <div class="ch"><span class="nm"><i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colorOf(r.group)};margin-right:6px"></i>${r.label}</span><span class="chip ${r.group}">${r.group}</span><button class="star ${STARS.has(sk)?'on':''}" data-sk="${sk}">★</button></div>
      <div class="desc">${r.desc}</div>
      <div class="mets">
        <div><span>DINO</span>${r.dino?.toFixed(2)??"—"}</div><div><span>PatD</span>${r.pat?.toFixed(2)??"—"}</div><div><span>LumD</span>${r.lum?.toFixed(2)??"—"}</div>
        <div><span>Speed</span>${r.s_per_img?.toFixed(2)??"—"}s</div><div><span>Sharp</span>${r.lap?.toFixed(2)??"—"}</div><div><span>Band</span>${r.band?.toFixed(3)??"—"}</div>
      </div>
      <div class="acts"><button data-toa="${r.arm}">→ A</button><button data-tob="${r.arm}">→ B</button></div>
    </div>`;
  }).join("");
  $$("#b-grid [data-toa]").forEach(b => b.onclick = () => { bSub="arms"; populateBeachSelects(); bA = b.dataset.toa; renderBeach(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#b-grid [data-tob]").forEach(b => b.onclick = () => { bSub="arms"; populateBeachSelects(); bB = b.dataset.tob; renderBeach(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#b-grid [data-sk]").forEach(b => b.onclick = () => toggleStar(b.dataset.sk));
}

// ==================== TAB 3: ALL 18 EXPERIMENTS ATLAS ====================
const aStage = bindStage("a");
let aA = M.atlas_rows[0]?.id || "", aB = M.atlas_rows[3]?.id || M.atlas_rows[1]?.id || "";
const aRow = id => M.atlas_rows.find(x => x.id === id) || M.atlas_rows[0];

function renderAtlasStage(){
  const ra = aRow(aA), rb = aRow(aB);
  if(!ra || !rb) return;
  $("#a-sel-a").value = ra.id; $("#a-sel-b").value = rb.id;
  $("#a-img-a").src = ra.src; $("#a-img-b").src = rb.src;
  $("#a-tag-a").textContent = `A: ${ra.title}`;
  $("#a-tag-b").textContent = `B: ${rb.title}`;
  $("#a-descbar").innerHTML = `<span><b>A (${ra.group}):</b> ${ra.desc}</span> &nbsp;|&nbsp; <span><b>B (${rb.group}):</b> ${rb.desc}</span>`;
}

function renderAtlasGrid(){
  const grp = $("#a-grp").value, q = $("#a-search").value.trim().toLowerCase();
  const vis = M.atlas_rows.filter(r => (!grp || r.group === grp) && (!q || (r.title + " " + r.desc + " " + r.group).toLowerCase().includes(q)));
  $("#a-count").textContent = `${vis.length} of ${M.atlas_rows.length} experiment figures shown`;
  $("#a-grid").innerHTML = vis.map(r => {
    const sk = "atlas:" + r.id;
    return `<div class="card ${STARS.has(sk)?'sel':''}">
      <img src="${r.src}" loading="lazy" data-lb="${r.title} — ${r.desc}">
      <div class="ch"><span class="nm">${r.title}</span><span class="chip">${r.group}</span><button class="star ${STARS.has(sk)?'on':''}" data-sk="${sk}">★</button></div>
      <div class="desc">${r.desc}</div>
      <div class="acts"><button data-toa="${r.id}">→ A</button><button data-tob="${r.id}">→ B</button><button data-open="${r.src}">↗ Full</button></div>
    </div>`;
  }).join("");
  $$("#a-grid [data-toa]").forEach(b => b.onclick = () => { aA = b.dataset.toa; renderAtlasStage(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#a-grid [data-tob]").forEach(b => b.onclick = () => { aB = b.dataset.tob; renderAtlasStage(); window.scrollTo({top:0,behavior:"smooth"}); });
  $$("#a-grid [data-open]").forEach(b => b.onclick = () => window.open(b.dataset.open, "_blank"));
  $$("#a-grid [data-sk]").forEach(b => b.onclick = () => toggleStar(b.dataset.sk));
}

// ==================== TAB 4: PICKS ====================
function renderPicks(){
  const lines = [];
  const oodP = M.exp17_rows.filter(r => STARS.has("ood:" + r.arm));
  if(oodP.length){
    lines.push("### 20-Prompt Unseen OOD Picks", "| Arm | Size MB | Speed | CLIP | DINO Div | PatD | Sharp | DeBand |", "|---|---:|---:|---:|---:|---:|---:|---:|");
    oodP.forEach(r => lines.push(`| ${r.label} | ${r.size_mb} | ${r.s_per_img}s | ${r.clip} | ${r.dino} | ${r.pat} | ${r.lap} | ${r.band} |`));
    lines.push("");
  }
  const bP = M.beach_rows.filter(r => STARS.has("beach:" + r.arm));
  if(bP.length){
    lines.push("### Sunset Beach Picks", "| Arm | Size MB | Speed | DINO | PatD | LumD | Sharp | DeBand |", "|---|---:|---:|---:|---:|---:|---:|---:|");
    bP.forEach(r => lines.push(`| ${r.label} | ${r.size_mb} | ${r.s_per_img}s | ${r.dino} | ${r.pat} | ${r.lum} | ${r.lap} | ${r.band} |`));
    lines.push("");
  }
  const aP = M.atlas_rows.filter(r => STARS.has("atlas:" + r.id));
  if(aP.length){
    lines.push("### Starred Experiments & Figures");
    aP.forEach(r => lines.push(`- **${r.title}** (${r.group}): ${r.desc} (\`${r.src}\`)`));
  }
  $("#picks").value = lines.length ? lines.join("\n") : "(no stars yet — click ★ on any arm or experiment across Tabs 1–3)";
}

// ==================== WIRE EVENTS & INIT ====================
let activeTab = "t-ood";
$$("#navtabs button").forEach(btn => btn.onclick = () => {
  activeTab = btn.dataset.tab;
  $$("#navtabs button").forEach(b => b.classList.toggle("on", b === btn));
  $$(".tabpane").forEach(p => p.classList.toggle("on", p.id === activeTab));
});

M.exp17_rows.forEach(r => { $("#ood-sel-a").add(new Option(r.label, r.arm)); $("#ood-sel-b").add(new Option(r.label, r.arm)); });
M.unseen_prompts.forEach((p, i) => $("#ood-prompt").add(new Option(`${i+1}. ${p.name}`, String(i))));
$("#ood-sel-a").onchange = e => { oodA = e.target.value; renderOod(); };
$("#ood-sel-b").onchange = e => { oodB = e.target.value; renderOod(); };
$("#ood-swap").onclick = () => { [oodA, oodB] = [oodB, oodA]; renderOod(); };
$("#ood-prompt").onchange = e => { oodPromptIdx = +e.target.value; renderOod(); };
$("#ood-prev").onclick = () => { oodPromptIdx = (oodPromptIdx - 1 + M.unseen_prompts.length) % M.unseen_prompts.length; renderOod(); };
$("#ood-next").onclick = () => { oodPromptIdx = (oodPromptIdx + 1) % M.unseen_prompts.length; renderOod(); };
$$("#ood-seeds button").forEach(b => b.onclick = () => { oodSeed = +b.dataset.s; renderOod(); });

$$("#b-submode button").forEach(b => b.onclick = () => {
  bSub = b.dataset.sm;
  $$("#b-submode button").forEach(x => x.classList.toggle("on", x === b));
  populateBeachSelects(); renderBeach();
});
$("#b-sel-a").onchange = e => { if(bSub==="arms") bA=e.target.value; else bCornerA=e.target.value; renderBeach(); };
$("#b-sel-b").onchange = e => { if(bSub==="arms") bB=e.target.value; else bCornerB=e.target.value; renderBeach(); };
$("#b-swap").onclick = () => { if(bSub==="arms") [bA,bB]=[bB,bA]; else [bCornerA,bCornerB]=[bCornerB,bCornerA]; renderBeach(); };
$$("#b-seeds button").forEach(b => b.onclick = () => { bSeed = +b.dataset.s; renderBeach(); });
$$("#b-corners-ctrl button").forEach(b => b.onclick = () => { bCornerIdx = +b.dataset.c; renderBeach(); });

const grps = ["", ...new Set(M.atlas_rows.map(r => r.group))];
grps.forEach(g => $("#a-grp").add(new Option(g || "All families & groups", g)));
M.atlas_rows.forEach(r => { $("#a-sel-a").add(new Option(r.title, r.id)); $("#a-sel-b").add(new Option(r.title, r.id)); });
$("#a-sel-a").onchange = e => { aA = e.target.value; renderAtlasStage(); };
$("#a-sel-b").onchange = e => { aB = e.target.value; renderAtlasStage(); };
$("#a-swap").onclick = () => { [aA, aB] = [aB, aA]; renderAtlasStage(); };
$("#a-grp").onchange = renderAtlasGrid;
$("#a-search").oninput = renderAtlasGrid;

$("#copy-picks").onclick = () => { navigator.clipboard.writeText($("#picks").value); $("#copy-msg").textContent = "Copied!"; setTimeout(()=>$("#copy-msg").textContent="", 1600); };
$("#clear-picks").onclick = () => { STARS.clear(); saveStars(); renderOodTable(); renderOodCards(); renderBeachTable(); renderBeachCards(); renderAtlasGrid(); };

// Lightbox
document.addEventListener("click", e => {
  const im = e.target.closest("img[data-lb]");
  if(im){ $("#lb-img").src = im.src; $("#lb-cap").textContent = im.dataset.lb; $("#lb").classList.add("on"); }
  else if(e.target.id === "lb" || e.target.id === "lb-img") $("#lb").classList.remove("on");
});

// Keyboard shortcuts
document.addEventListener("keydown", e => {
  if(["INPUT","SELECT","TEXTAREA"].includes(document.activeElement.tagName)) return;
  if(e.key === "Escape"){ $("#lb").classList.remove("on"); return; }
  if(activeTab === "t-ood"){
    if(e.key === "f") $("#ood-swap").click();
    else if(e.key === "w"){ const o=["wipe","sbs","blink"]; oodStage.setMode(o[(o.indexOf(oodStage.state.mode)+1)%3]); }
    else if(e.key === " "){ e.preventDefault(); oodStage.toggleBlink(); }
    else if(e.key === "ArrowLeft") $("#ood-prev").click();
    else if(e.key === "ArrowRight") $("#ood-next").click();
    else if("1234".includes(e.key)){ oodSeed = 9100 + (+e.key); renderOod(); }
    else if(e.key === "+" || e.key === "=") oodStage.zoomBy(0.5);
    else if(e.key === "-") oodStage.zoomBy(-0.5);
    else if(e.key === "0") oodStage.resetZoom();
  } else if(activeTab === "t-beach"){
    if(e.key === "f") $("#b-swap").click();
    else if(e.key === "w"){ const o=["wipe","sbs","blink"]; bStage.setMode(o[(o.indexOf(bStage.state.mode)+1)%3]); }
    else if(e.key === " "){ e.preventDefault(); bStage.toggleBlink(); }
    else if(bSub==="arms" && "1234".includes(e.key)){ bSeed = 5000 + (+e.key); renderBeach(); }
    else if(bSub==="corners" && e.key === "ArrowLeft"){ bCornerIdx = (bCornerIdx + 7) % 8; renderBeach(); }
    else if(bSub==="corners" && e.key === "ArrowRight"){ bCornerIdx = (bCornerIdx + 1) % 8; renderBeach(); }
  } else if(activeTab === "t-atlas"){
    if(e.key === "f") $("#a-swap").click();
    else if(e.key === "w"){ const o=["sbs","wipe","blink"]; aStage.setMode(o[(o.indexOf(aStage.state.mode)+1)%3]); }
    else if(e.key === " "){ e.preventDefault(); aStage.toggleBlink(); }
  }
});

populateBeachSelects();
renderOod();
renderBeach();
renderAtlasStage();
renderAtlasGrid();
renderPicks();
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

    # Verify 100% of referenced static assets exist
    missing = []
    for r in manifest["exp17_rows"]:
        for p in manifest["unseen_prompts"]:
            for sd in r["seeds"]:
                rel = r["img_tpl"].replace("{prompt}", p["id"]).replace("{seed}", str(sd))
                if not (out_root / rel).is_file():
                    missing.append(rel)
    for r in manifest["beach_rows"]:
        for sd in (5001, 5002, 5003, 5004):
            rel = r["img_tpl"].replace("{seed}", str(sd))
            if not (out_root / rel).is_file():
                missing.append(rel)
    for bc in manifest["beach_corners"]:
        for c in range(8):
            rel = bc["tpl"].replace("{c}", str(c))
            if not (out_root / rel).is_file():
                missing.append(rel)
    for a in manifest["atlas_rows"]:
        if not (out_root / a["src"]).is_file():
            missing.append(a["src"])

    print(
        f"Built {dst} ({dst.stat().st_size/1024:.1f} KB): "
        f"{len(manifest['unseen_prompts'])} OOD prompts x {len(manifest['exp17_rows'])} arms, "
        f"{len(manifest['beach_rows'])} Beach arms + {len(manifest['beach_corners'])} corner banks, "
        f"{len(manifest['atlas_rows'])} experiment figures | missing={len(missing)}"
    )
    assert not missing, f"Missing referenced files: {missing[:10]}"


if __name__ == "__main__":
    main()
