"""Agreement for CARRIED scored as a binary task against all other groups.

Written for the public code release; reproduces the CARRIED agreement reported in the
Results (mean Cohen's kappa and accuracy, HARNet5 + MS-TCN++ versus the other
configurations). It reads the aligned held-out predictions written by script 74.

For each child in whom CARRIED was observed, every timestamp is scored as CARRIED or not
CARRIED in the reference and in the prediction; Cohen's kappa and accuracy are computed per
child and averaged across children, with 95% child-bootstrap intervals (10,000 resamples).

    python scripts/75_carried_binary_agreement.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CARRIED = 0
SEED = 0
REPLICATES = 10000


def kappa(reference: np.ndarray, prediction: np.ndarray) -> float:
    observed = np.mean(reference == prediction)
    p_ref, p_pred = reference.mean(), prediction.mean()
    expected = p_ref * p_pred + (1 - p_ref) * (1 - p_pred)
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=ROOT, help="folder holding the experiment outputs")
    parser.add_argument("--output", type=Path, default=None, help="default: the script-74 output folder")
    args = parser.parse_args()
    folder = args.project / "74_four_class_loso_error_analysis"
    out = args.output or folder
    out.mkdir(parents=True, exist_ok=True)

    aligned = np.load(folder / "aligned_model_outputs.npz", allow_pickle=False)
    truth, subjects, predictions = aligned["truth"], aligned["subject_id"], aligned["predictions"]
    names = [str(n) for n in aligned["model_names"]]
    children = [c for c in np.unique(subjects) if np.any(truth[subjects == c] == CARRIED)]
    index = np.random.default_rng(SEED).integers(0, len(children), size=(REPLICATES, len(children)))

    rows = []
    for column, model in enumerate(names):
        kappas, accuracies = [], []
        for child in children:
            rows_child = subjects == child
            reference = (truth[rows_child] == CARRIED).astype(float)
            prediction = (predictions[rows_child, column] == CARRIED).astype(float)
            kappas.append(kappa(reference, prediction))
            accuracies.append(np.mean(reference == prediction))
        kappas, accuracies = np.asarray(kappas), np.asarray(accuracies)
        k_boot, a_boot = kappas[index].mean(1), accuracies[index].mean(1)
        rows.append({"model": model, "children": len(children),
                     "kappa": kappas.mean(), "kappa_lo": np.percentile(k_boot, 2.5), "kappa_hi": np.percentile(k_boot, 97.5),
                     "accuracy": accuracies.mean(), "accuracy_lo": np.percentile(a_boot, 2.5),
                     "accuracy_hi": np.percentile(a_boot, 97.5)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "carried_binary_agreement.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
