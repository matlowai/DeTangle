#!/usr/bin/env python3
"""Unattended Overnight GPU 1 Master Chain: Exp 64 -> Exp 63 -> Exp 65.

Runs each experiment in a clean child process so CUDA VRAM & host RAM are 100% reclaimed
between stages, guards MemAvailable >= 16 GiB before every launch, and logs a unified status
report to `$DETANGLE_TURBO_OUT/overnight_exp64_63_65_status.json`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
from moss_turbo_pipe import env_path  # noqa: E402


STAGES = [
    ("exp64_ig46_2s_loop_and_late_adaln", STUDY_DIR / "exp64_ig46_2s_loop_and_late_adaln.py"),
    ("exp63_h3_1pass_antispaghetti", STUDY_DIR / "exp63_h3_1pass_antispaghetti.py"),
    ("exp65_h3_mini_jerk_guide", STUDY_DIR / "exp65_h3_mini_jerk_guide.py"),
]


def mem_avail_gb() -> float:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / (1024.0 * 1024.0)
    return 99.0


def main() -> None:
    turbo_out = env_path("DETANGLE_TURBO_OUT")
    status_path = turbo_out / "overnight_exp64_63_65_status.json"
    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("CUDA_VISIBLE_DEVICES", "1")
    env["OMP_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["PYTHONUNBUFFERED"] = "1"

    report: dict = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}}
    status_path.write_text(json.dumps(report, indent=2))

    for name, script in STAGES:
        avail = mem_avail_gb()
        print(f"\n{'='*78}\n[CHAIN] Stage: {name} | MemAvailable={avail:.1f} GiB | {time.strftime('%H:%M:%S')}\n{'='*78}", flush=True)
        if avail < 16.0:
            msg = f"Aborted {name}: MemAvailable={avail:.1f} GiB < 16.0 GiB safety floor!"
            print(f"[CHAIN ERROR] {msg}", flush=True)
            report["stages"][name] = {"rc": -99, "error": msg}
            status_path.write_text(json.dumps(report, indent=2))
            break

        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(script)], env=env)
        dt = time.perf_counter() - t0
        report["stages"][name] = {
            "rc": proc.returncode,
            "elapsed_s": round(dt, 1),
            "mem_avail_after_gb": round(mem_avail_gb(), 1),
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        status_path.write_text(json.dumps(report, indent=2))
        print(f"[CHAIN] Finished {name}: rc={proc.returncode} in {dt:.1f}s (MemAvailable={mem_avail_gb():.1f} GiB)", flush=True)

    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status_path.write_text(json.dumps(report, indent=2))
    print(f"\n[CHAIN COMPLETE] Status written to {status_path}", flush=True)


if __name__ == "__main__":
    main()
