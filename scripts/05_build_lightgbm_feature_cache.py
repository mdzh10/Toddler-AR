"""Build the resumable 0.5-second-grid 183-feature cache for Experiment 5."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.features import extract_features_183, feature_names  # noqa: E402


FS = 50.0
CONTEXTS = (1, 2, 3, 5, 10, 15)
PREDICTION_STEP = 25
COMMON_HALF_WINDOW = int(15 * FS / 2)
INPUT_H5 = PROJECT_ROOT / "02_timeline_50hz" / "toddler_continuous_50hz.h5"
OUTPUT_DIR = PROJECT_ROOT / "05_lightgbm_nested_context"
CACHE_H5 = OUTPUT_DIR / "feature_cache_183.h5"


def _extract_subject_context(payload: tuple[str, int]) -> dict:
    subject, context = payload
    started = time.perf_counter()
    with h5py.File(INPUT_H5, "r") as handle:
        group = handle["W1"][subject]
        accel = group["X_raw"][:].astype(np.float64)
        behavior = group["y_behavior"][:].astype(np.int8)
        transient = group["y_transient"][:].astype(np.int8)

    half = int(context * FS / 2)
    centers = np.arange(
        COMMON_HALF_WINDOW,
        len(accel) - COMMON_HALF_WINDOW,
        PREDICTION_STEP,
        dtype=np.int64,
    )
    centers = centers[behavior[centers] >= 0]
    matrix = np.empty((len(centers), 183), dtype=np.float32)
    purity = np.empty(len(centers), dtype=np.float32)
    for row, center in enumerate(centers):
        start, end = center - half, center + half
        matrix[row] = extract_features_183(accel[start:end], FS).astype(np.float32)
        center_label = behavior[center]
        purity[row] = np.mean(behavior[start:end] == center_label)
    return {
        "subject": subject,
        "context": context,
        "features": matrix,
        "center_sample": centers,
        "y_behavior": behavior[centers],
        "y_transient": transient[centers],
        "window_purity": purity,
        "elapsed_seconds": time.perf_counter() - started,
    }


def _write_result(handle: h5py.File, result: dict) -> None:
    context_group = handle.require_group(f"context_{result['context']}s")
    subject = result["subject"]
    if subject in context_group:
        del context_group[subject]
    group = context_group.create_group(subject)
    group.create_dataset("X", data=result["features"], compression="lzf", chunks=True)
    for key in ("center_sample", "y_behavior", "y_transient", "window_purity"):
        group.create_dataset(key, data=result[key], compression="lzf", chunks=True)
    group.attrs["elapsed_seconds"] = result["elapsed_seconds"]
    group.attrs["n_rows"] = len(result["center_sample"])


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = os.cpu_count() or 1
    with h5py.File(INPUT_H5, "r") as handle:
        subjects = sorted(handle["W1"].keys(), key=int)
    completed = set()
    if CACHE_H5.exists():
        with h5py.File(CACHE_H5, "r") as handle:
            for context in CONTEXTS:
                group_name = f"context_{context}s"
                if group_name in handle:
                    completed.update((subject, context) for subject in handle[group_name])
    tasks = [(subject, context) for context in CONTEXTS for subject in subjects
             if (subject, context) not in completed]
    print(f"Feature-cache tasks: {len(tasks)} pending, {len(completed)} complete; "
          f"workers={workers}", flush=True)

    wall_start = time.perf_counter()
    mode = "a" if CACHE_H5.exists() else "w"
    with h5py.File(CACHE_H5, mode) as output:
        output.attrs["sampling_hz"] = FS
        output.attrs["prediction_step_samples"] = PREDICTION_STEP
        output.attrs["prediction_step_seconds"] = PREDICTION_STEP / FS
        output.attrs["common_half_window_samples"] = COMMON_HALF_WINDOW
        output.attrs["common_edge_support_seconds"] = COMMON_HALF_WINDOW / FS
        output.attrs["contexts_seconds_json"] = json.dumps(CONTEXTS)
        output.attrs["feature_names_json"] = json.dumps(feature_names(FS))
        output.attrs["source_h5"] = str(INPUT_H5)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_extract_subject_context, task): task for task in tasks}
            for number, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                _write_result(output, result)
                output.flush()
                print(
                    f"[{number:03d}/{len(tasks):03d}] subject={result['subject']} "
                    f"context={result['context']:>2}s rows={len(result['center_sample']):>5} "
                    f"worker_s={result['elapsed_seconds']:.1f}",
                    flush=True,
                )
        output.attrs["completed_utc"] = datetime.now(timezone.utc).isoformat()

    with h5py.File(CACHE_H5, "r") as handle:
        manifest = []
        for context in CONTEXTS:
            for subject in sorted(handle[f"context_{context}s"], key=int):
                group = handle[f"context_{context}s"][subject]
                manifest.append({
                    "context_seconds": context,
                    "subject_id": int(subject),
                    "prediction_rows": int(group.attrs["n_rows"]),
                    "worker_elapsed_seconds": float(group.attrs["elapsed_seconds"]),
                })
    import pandas as pd
    pd.DataFrame(manifest).to_csv(OUTPUT_DIR / "feature_cache_manifest.csv", index=False)
    metadata = {
        "status": "complete",
        "subjects": len(subjects),
        "contexts_seconds": list(CONTEXTS),
        "features": 183,
        "prediction_grid_seconds": PREDICTION_STEP / FS,
        "common_edge_support_seconds": COMMON_HALF_WINDOW / FS,
        "workers": workers,
        "wall_seconds_this_invocation": time.perf_counter() - wall_start,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (OUTPUT_DIR / "feature_cache_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
