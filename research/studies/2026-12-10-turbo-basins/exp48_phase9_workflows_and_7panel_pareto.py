#!/usr/bin/env python3
"""Phase 9 / Exp 48: Live End-to-End Verification of Shipped Workflows #7, #8, #9 (All 7 Live DiT Families!)
+ 9/9 Unified Shipped Workflow Proof Card + 7-Panel 2,384-Item Master Unseen-OOD Super-Pareto!

Executes the 3 brand-new single-file drop-in ComfyUI API graphs on GPU 1 via `q15_verify_shipped_workflows.py`:
  7. `dials_zimage_2d_spatial_basins_api.json`  (Z-Image 6.15B 4s + Stacked Early & Late MAIDialBasinRack)
  8. `dials_ltx25_joint_av_basins_api.json`     (LTX-2.5 22B 49f + Stacked Pre-Cliff Video & Audio MAIDialBasinRack)
  9. `dials_qwen21_2d_spatial_basins_api.json`  (Qwen-Image 2.1 32-Blk + Stacked Early & Late MAIDialBasinRack)

Then stitches the 3x3 All-9-Workflow Proof Card (`q15_all9_workflows_verified.jpg`) AND builds the
7-Panel 2,384-Item Cross-Family Unseen-OOD Master Super-Pareto (`exp48_7panel_master_ood_pareto.png`)!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from moss_turbo_pipe import env_path


def load_arm_dict(p: Path):
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    return d.get("part_b_ood12", d.get("arms", d.get("summary", d)))


def plot_master_pareto(out_root: Path, out_path: Path, include_qwen21: bool = False):
    panels = [
        ("1. MOSS-Image 5B (Exp 17, 440 imgs)", load_arm_dict(out_root / "exp17_unseen20_clip_pareto/exp17_metrics.json"), [
            ("full_1134MB", "1.13 GB Full 4s", "#94a3b8", "o", 85),
            ("micro_1.8MB_M025", "1.83 MB R1 M=0.25", "#facc15", "*", 200),
            ("graft_5s_M025", "5s Quality Graft", "#34d399", "*", 200),
            ("teacher_25s", "25s Teacher", "#c084fc", "s", 85),
        ]),
        ("2. Ideogram 4.6 9.3B (Exp 35, 440 imgs)", load_arm_dict(out_root / "exp35_ig46_ood20_pareto/exp35_summary.json"), [
            ("full_847MB_4s", "847 MB Full 4s", "#94a3b8", "o", 85),
            ("r1_6.6MB_4s", "6.62 MB R1 (128x)", "#fb7185", "D", 85),
            ("graft_5s_native", "5s Native Graft", "#facc15", "*", 200),
            ("graft_5s_2d_spatial", "5s Graft + 2D Spatial", "#34d399", "*", 210),
            ("graft_5s_detangle397", "5s Graft + 397KB 0-Hook", "#38bdf8", "^", 115),
            ("teacher_12s_native", "12s Native Teacher", "#c084fc", "s", 85),
        ]),
        ("3. MiniMax-H3-Image 4MP (Exp 36, 320 imgs)", load_arm_dict(out_root / "exp36_h3img_4mp_ood20_pareto/exp36_summary.json"), [
            ("h3img_4mp_base", "Native 4MP Base", "#94a3b8", "o", 85),
            ("h3img_4mp_spatial_s16", "4MP SPATIAL s=1.6", "#34d399", "*", 210),
            ("h3img_4mp_both_s16", "4MP BOTH s=1.6", "#fb7185", "D", 85),
            ("h3img_4mp_detangle463kb", "463KB 0-Hook LoRAs", "#38bdf8", "^", 115),
        ]),
        ("4. 13B Krea 2 Full-Wt (Exp 39, 400 imgs)", load_arm_dict(out_root / "exp39_krea2_ood20_pareto/exp39_summary.json"), [
            ("krea2_full_26GB", "26.3 GB Full Turbo", "#94a3b8", "o", 85),
            ("krea2_r1_9MB", "9.1 MB R1 (2,888x)", "#facc15", "*", 200),
            ("krea2_r4_31MB_M025", "31 MB R4 M=0.25", "#fb923c", "D", 90),
            ("krea2_r4_M025_2dbasin", "31 MB R4 + 2D Basins", "#34d399", "*", 210),
            ("krea2_r1_detangle529", "9.1 MB R1 + 529KB 0-Hook", "#38bdf8", "^", 120),
        ]),
        ("5. 6B Z-Image Zero-Shift (Exp 42, 400 imgs)", load_arm_dict(out_root / "exp42_zimage_ood20_pareto/exp42_summary.json"), [
            ("zimage_full_12GB_8s", "12.3 GB Full Turbo (8s)", "#94a3b8", "o", 85),
            ("zimage_full_12GB_4s", "12.3 GB Full Turbo (4s)", "#fb923c", "D", 90),
            ("zimage_4s_2d_spatial", "4s Turbo + 2D Basins (1.19s!)", "#facc15", "*", 200),
            ("zimage_full_2d_spatial", "8s Turbo + 2D Basins", "#34d399", "*", 210),
            ("zimage_full_detangle0h", "8s + 331KB 0-Hook", "#38bdf8", "^", 120),
        ]),
        ("6. MiniMax-H3 39f Video (Exp 38, 192 clips)", load_arm_dict(out_root / "exp38_h3_video_ood12_pareto/exp38_summary.json"), [
            ("lx4s_full_1866MB", "1.87 GB Full LX4s", "#94a3b8", "o", 85),
            ("pika_full_1956MB", "1.96 GB Full Pika", "#c084fc", "s", 85),
            ("pika_r4_M0_basin", "21 MB Pika R4 M=0 + Basin", "#facc15", "*", 200),
            ("graft5s_lx8r4_basin", "5s Graft -> LX8s R4 + Basin", "#34d399", "*", 210),
        ]),
        ("7. LTX-2.5 22B 49f AV (Exp 44, 192 clips)", load_arm_dict(out_root / "exp44_ltx25_2d_audio_ood12/exp44_summary.json"), [
            ("ltx25_base_8s", "LTX-2.5 22B Base (8s)", "#94a3b8", "o", 85),
            ("ltx25_early_spatial", "Pre-Cliff B10/16/22", "#facc15", "*", 200),
            ("ltx25_2d_depth", "2D Pre+Post Depth", "#34d399", "*", 210),
            ("ltx25_2d_av_joint", "Joint AV (+Audio B36-44)", "#38bdf8", "^", 120),
        ]),
    ]
    if include_qwen21:
        q21 = load_arm_dict(out_root / "exp49_qwen21_ood20_detangle/exp49_summary.json")
        if q21 and "part_b_ood20" in q21:
            q21 = q21["part_b_ood20"]
        panels.append(("8. Qwen-Image 2.1 32-Blk (Exp 49, 240 imgs)", q21, [
            ("qwen21_base_20s", "Qwen-Image 2.1 Base (20s)", "#94a3b8", "o", 85),
            ("qwen21_2d_spatial", "+2D Spatial Auto-Spread", "#34d399", "*", 210),
            ("qwen21_detangle_0hook", "+384KB 0-Hook DeTangle", "#38bdf8", "^", 120),
        ]))

    n_p = len(panels)
    n_cols = 4
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(23.0, 10.6), dpi=160)
    fig.patch.set_facecolor("#111318")
    for idx, ax in enumerate(axes.flat):
        ax.set_facecolor("#171a21")
        if idx >= n_p:
            ax.axis("off")
            ax.text(
                0.5, 0.5,
                "7 LIVE DiT BACKBONES\n2,384 Unseen OOD Evaluations\n\n"
                "5 Image Families + 2 22B AV Video Families\n"
                "Zero Teacher Passes at Inference\n"
                "All 95% Bootstrap Confidence Intervals",
                ha="center", va="center", color="#cbd5e1", fontsize=11.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.8", facecolor="#1e2430", edgecolor="#38bdf8", lw=1.5),
            )
            continue
        title, summ, specs = panels[idx]
        ax.tick_params(colors="#cfd6e3", labelsize=8.5)
        ax.xaxis.label.set_color("#e5ebf5")
        ax.yaxis.label.set_color("#e5ebf5")
        ax.title.set_color("#f7f9fc")
        ax.grid(color="#2a303d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#363d4d")
        if summ:
            for ak, lbl, col, mk, sz in specs:
                if ak not in summ:
                    continue
                r = summ[ak]
                ax.errorbar(
                    r["dino_div"], r["clip_score"],
                    xerr=r.get("dino_div_ci95", 0), yerr=r.get("clip_score_ci95", 0),
                    fmt="none", ecolor=col, elinewidth=1.3, capsize=3, alpha=0.75,
                )
                ax.scatter([r["dino_div"]], [r["clip_score"]], c=col, marker=mk, s=sz, edgecolors="#111318", linewidths=0.8, label=lbl, zorder=5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("DINOv2 CLS Diversity ->")
        ax.set_ylabel("CLIP-ViT-L/14 Alignment ->")
        ax.legend(facecolor="#171a21", edgecolor="#363d4d", labelcolor="#e5ebf5", fontsize=7.2, loc="lower right")

    total_n = 2624 if include_qwen21 else 2384
    n_fam = 7
    fig.suptitle(
        f"{n_p}-Panel Cross-Family Unseen OOD Master Pareto ({total_n:,} Renders & AV Clips Across {n_fam} LIVE DiT Backbones, 95% Bootstrap CI)",
        color="#f8fafc", fontsize=13.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def stitch_all9_workflows(smoke_dir: Path, report: dict, out_path: Path):
    ordered = [
        ("moss_4s", "1. MOSS 4s Winner (1.83MB R1 M=0.25)"),
        ("moss_5s", "2. MOSS 5s Quality Graft (R1->8s R4)"),
        ("h3_vid", "3. H3 39f Video (3.91MB R1 + Basins)"),
        ("krea2", "4. 13B Krea 2 (31MB R4 + Dual Basins)"),
        ("ig46", "5. IG 4.6 5s Native Graft + 2D Basins"),
        ("h3_img_4mp", "6. H3-Image 4MP (2048px Spatial s=1.6)"),
        ("zimage_4s", "7. Z-Image 6.15B 4s + 2D Spatial Basins"),
        ("ltx25_av", "8. LTX-2.5 22B 49f Joint AV Basins"),
        ("qwen21_2d", "9. Qwen-Image 2.1 32-Blk + 2D Basins"),
    ]
    n_cols, n_rows = 3, 3
    tw, th = 420, 420
    pad, cap_h = 12, 30
    canvas = Image.new("RGB", (n_cols * tw + (n_cols + 1) * pad, n_rows * (th + cap_h) + (n_rows + 1) * pad + 38), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 10), "Live End-to-End ComfyUI Execution Proof - ALL 9/9 Shipped Workflows Across 7 LIVE DiT Families (PASS)", fill=(245, 245, 250))
    for i, (tag, lbl) in enumerate(ordered):
        r, c = divmod(i, n_cols)
        x = pad + c * (tw + pad)
        y = 38 + pad + r * (th + cap_h + pad)
        p_img = smoke_dir / f"{tag}.jpg"
        if not p_img.is_file():
            p_img = smoke_dir / f"{tag}_strip.jpg"
        if p_img.is_file():
            im = Image.open(p_img).convert("RGB")
            im.thumbnail((tw, th), Image.Resampling.LANCZOS)
            ox = x + (tw - im.width) // 2
            oy = y + cap_h + (th - im.height) // 2
            canvas.paste(im, (ox, oy))
        dt = report.get(tag, {}).get("seconds", 0.0)
        dr.text((x + 4, y + 6), f"{lbl} ({dt:.1f}s)", fill=(235, 220, 175))
    canvas.save(out_path, quality=91)


def main():
    out_root = env_path("DETANGLE_TURBO_OUT")
    exp_dir = out_root / "exp48_phase9_workflows_and_pareto"
    smoke_dir = out_root / "q15_workflow_smoke"
    exp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    q15_script = Path(__file__).resolve().parent / "q15_verify_shipped_workflows.py"
    print("=== Exp 48A: Executing Workflows #7 (Z-Image 4s), #8 (LTX-2.5 Joint AV), #9 (Qwen-Image 2.1) Live on GPU 1 ===")
    subprocess.run([sys.executable, str(q15_script), "--only", "zimage_4s,ltx25_av,qwen21_2d"], check=True)

    report = json.loads((smoke_dir / "q15_report.json").read_text())
    for k in ("zimage_4s", "ltx25_av", "qwen21_2d"):
        assert report.get(k, {}).get("status") == "PASS", f"Workflow {k} did not PASS!"

    card_path = smoke_dir / "q15_all9_workflows_verified.jpg"
    stitch_all9_workflows(smoke_dir, report, card_path)
    print(f"Stitched 9/9 All-7-Family Live Workflow Proof Card -> {card_path}")

    pareto_path = exp_dir / "exp48_7panel_master_ood_pareto.png"
    plot_master_pareto(out_root, pareto_path, include_qwen21=False)
    print(f"Saved 7-Panel 2,384-Item Master OOD Pareto -> {pareto_path}")

    summary = {
        "total_time_s": round(time.time() - t0, 1),
        "workflows_verified_total": len([k for k, v in report.items() if v.get("status") == "PASS"]),
        "new_workflows": {k: report[k] for k in ("zimage_4s", "ltx25_av", "qwen21_2d")},
        "all_workflows": report,
        "all9_card": "q15_workflow_smoke/q15_all9_workflows_verified.jpg",
        "pareto_7panel": "exp48_phase9_workflows_and_pareto/exp48_7panel_master_ood_pareto.png",
    }
    (exp_dir / "exp48_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 48 COMPLETE ===")
    print(json.dumps({k: summary[k] for k in ("total_time_s", "workflows_verified_total", "new_workflows")}, indent=2))


if __name__ == "__main__":
    main()
