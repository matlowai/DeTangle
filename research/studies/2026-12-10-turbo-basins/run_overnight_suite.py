#!/usr/bin/env python3
"""Crash-isolated overnight research suite orchestrator for GPU 1.

Runs sequentially in fresh subprocesses (guaranteeing clean CUDA VRAM release between stages):
  1. exp4a_weight_mi.py            (~2 min)  : Weight-Space MI across 3/4/8-step & AdaLN curves
  2. exp3a_unclamp_pareto.py       (~25 min) : r1_scale Pareto + multi-block sp4 + ultra-detailed clockmaker
  3. exp3b_minrank_prune.py        (~35 min) : Min-size Rank-1 block/proj pruning on 8-step & 4-step
  4. exp4b_adaln_split_and_4step.py (~50 min): AdaLN Term-1/Term-2 split + 4-step PR atlas + step align/graft
  5. exp5_cross_turbo_basins.py    (~15 min) : Cross-Turbo PCA basins (zero base rollouts) on 4-step

Never aborts remaining stages if one stage fails; logs every stage output and writes live status JSON.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent

STAGES = [
    ("exp4a_weight_mi",            HERE / "exp4a_weight_mi.py"),
    ("exp3a_unclamp_pareto",       HERE / "exp3a_unclamp_pareto.py"),
    ("exp3b_minrank_prune",        HERE / "exp3b_minrank_prune.py"),
    ("exp4b_adaln_split_and_4step", HERE / "exp4b_adaln_split_and_4step.py"),
    ("exp5_cross_turbo_basins",    HERE / "exp5_cross_turbo_basins.py"),
]


def main():
    skip = set()
    if "--skip" in sys.argv:
        idx = sys.argv.index("--skip")
        skip = set(sys.argv[idx + 1].split(","))
    out_root = Path(os.environ["DETANGLE_TURBO_OUT"])
    run_dir = out_root / "overnight_suite"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"

    status = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "finished_at": None,
        "python": sys.executable,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "stages": {},
    }
    status_path.write_text(json.dumps(status, indent=2))

    t_all = time.time()
    for name, script in STAGES:
        if name in skip:
            status["stages"][name] = {"state": "skipped_already_done"}
            status_path.write_text(json.dumps(status, indent=2))
            continue
        log_path = run_dir / f"{name}.log"
        t0 = time.time()
        status["stages"][name] = {
            "state": "running",
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "log": str(log_path),
        }
        status_path.write_text(json.dumps(status, indent=2))
        print(f"\n============================================================", flush=True)
        print(f"[overnight] START {name} ({script.name}) at {datetime.now().strftime('%H:%M:%S')}", flush=True)
        print(f"============================================================", flush=True)

        rc = -1
        with open(log_path, "w", buffering=1) as lf:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(script)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                # Mirror high-level status lines cleanly to master stdout
                if line.startswith(("[exp", "===", "---", "arm", "adapter", "  ")) or "Error" in line or "Traceback" in line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            rc = proc.wait()

        elapsed = time.time() - t0
        status["stages"][name].update({
            "state": "done" if rc == 0 else "failed",
            "returncode": rc,
            "elapsed_seconds": round(elapsed, 1),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        })
        status_path.write_text(json.dumps(status, indent=2))
        print(f"[overnight] END   {name}: rc={rc} elapsed={elapsed/60:.1f} min", flush=True)

    status["finished_at"] = datetime.now().isoformat(timespec="seconds")
    status["total_elapsed_minutes"] = round((time.time() - t_all) / 60.0, 1)
    status_path.write_text(json.dumps(status, indent=2))
    print(f"\n[overnight] ALL STAGES COMPLETE in {status['total_elapsed_minutes']:.1f} min -> {status_path}", flush=True)


if __name__ == "__main__":
    main()
