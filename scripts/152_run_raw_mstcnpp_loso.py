"""Persistent controller: run independent LOSO groups and validate all results.

Starts up to three workers on the available GPU, preserving the batch size and
optimization recipe. Workers have disjoint checkpoints/status files and resume
at epoch boundaries. The manuscript and original analyses are never modified.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import msvcrt
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "149_raw_mstcnpp_four_class_loso"


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    for attempt in range(30):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(.1)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parallel-groups", type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "controller.lock").open("a+b")
    lock.write(b"0")
    lock.flush()
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    write(OUT / "launch.json", dict(controller_pid=os.getpid(), started_utc=now(), python=sys.executable,
        parallel_groups=args.parallel_groups, resume_supported=True,
        command=[sys.executable, str(Path(__file__).resolve()), "--parallel-groups", str(args.parallel_groups)]))
    plans = json.loads((OUT / "plans.json").read_text())
    by_group = {g: [p["child"] for p in plans if p["group"] == g] for g in range(5)}
    pending = [g for g in range(5) if not all((OUT / f"children/child_{c}/_COMPLETE").exists() for c in by_group[g])]
    active, finished, failed, attempts = {}, [], [], {g: 0 for g in range(5)}
    started = time.monotonic()
    limit = args.parallel_groups
    while pending or active:
        while pending and len(active) < limit:
            group = pending.pop(0)
            attempts[group] += 1
            stdout = (OUT / f"worker_group_{group}_stdout.log").open("a", encoding="utf-8")
            stderr = (OUT / f"worker_group_{group}_stderr.log").open("a", encoding="utf-8")
            command = [sys.executable, "-u", str(ROOT / "scripts/149_raw_mstcnpp_four_class_loso.py"), "--group", str(group)]
            process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            active[group] = (process, stdout, stderr)
            print(json.dumps(dict(event="worker_started", group=group, pid=process.pid, attempt=attempts[group], utc=now())), flush=True)
        for group, (process, stdout, stderr) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            stdout.close()
            stderr.close()
            del active[group]
            if code == 0 and all((OUT / f"children/child_{c}/_COMPLETE").exists() for c in by_group[group]):
                finished.append(group)
            elif attempts[group] < 2:
                # Retrying preserves checkpoints and lowers concurrency, not the recipe.
                pending.append(group)
                limit = max(1, limit-1)
            else:
                failed.append(dict(group=group, exit_code=code))
            print(json.dumps(dict(event="worker_exited", group=group, exit_code=code, utc=now())), flush=True)
        count = len(list(OUT.glob("children/child_*/_COMPLETE")))
        write(OUT / "status.json", dict(status="RUNNING", updated_utc=now(), children_complete=count,
            total_children=48, active_groups={str(g): p.pid for g, (p, _, _) in active.items()},
            pending_groups=pending, finished_groups=finished, failed_groups=failed,
            elapsed_seconds=time.monotonic()-started, current_parallel_limit=limit))
        if active:
            time.sleep(20)
    if failed:
        raise RuntimeError(f"Groups failed after retry: {failed}")
    trainer = load("raw_trainer_149_controller", ROOT / "scripts/149_raw_mstcnpp_four_class_loso.py")
    import yaml
    config = yaml.safe_load((OUT / "config_snapshot.yaml").read_text())
    trainer.aggregate(config, OUT, require_all=True)
    write(OUT / "status.json", dict(status="VALIDATING_AND_ANALYZING", updated_utc=now(), children_complete=48))
    analysis = load("raw_analysis_151_controller", ROOT / "scripts/151_analyze_raw_mstcnpp_loso.py")
    analysis.main()
    write(OUT / "status.json", dict(status="COMPLETE", updated_utc=now(), children_complete=48,
        all_final_weights_retained=True, results="analysis/RESULTS.md", validation="analysis/validation.json",
        elapsed_seconds=time.monotonic()-started))
    print("All 48 standalone LOSO fits, validation and comparison complete.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        write(OUT / "controller_error.json", dict(status="ERROR", utc=now(), traceback=traceback.format_exc()))
        raise
