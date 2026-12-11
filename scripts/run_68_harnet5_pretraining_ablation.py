"""Run matched HARNet5 scratch LOSO, validate every checkpoint, then compare pretraining."""
from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import json
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "68_harnet5_scratch_four_class_loso"


def status(stage, state, **extra):
    record = {"stage": stage, "status": state, "updated_utc": datetime.now(timezone.utc).isoformat(),
              "runner_pid": os.getpid(), **extra}
    path = OUT / "pipeline_status.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(path)
    print(json.dumps(record), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONUNBUFFERED"] = "1"
    lock = (OUT / "pipeline.lock").open("a+b")
    lock.seek(0)
    if not lock.read(1):
        lock.write(b"1")
        lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        stages = [("training", "68_harnet5_scratch_four_class_loso.py"),
                  ("independent_validation", "68b_validate_harnet5_scratch_loso.py"),
                  ("paired_pretraining_comparison", "69_compare_harnet5_pretraining_loso.py")]
        for stage, script in stages:
            with (OUT / f"{stage}.log").open("a", encoding="utf-8") as log:
                process = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts" / script)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                status(stage, "running", process_pid=process.pid, log=str(OUT / f"{stage}.log"))
                code = process.wait()
                if code:
                    raise RuntimeError(f"{stage} failed with exit code {code}; inspect {stage}.log")
        status("all", "complete", saved_final_weights=48,
               findings="69_harnet5_pretraining_loso_comparison/FINDINGS.md")
    except BaseException as exc:
        status("pipeline", "failed", error=str(exc))
        traceback.print_exc()
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        lock.close()


if __name__ == "__main__":
    main()
