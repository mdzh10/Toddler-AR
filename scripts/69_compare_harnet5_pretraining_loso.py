"""Paired child-level comparison of pretrained and random-initialized HARNet5 LOSO.

Primary endpoint: present-class participant macro-F1 on the native grid.
Duration macro-MAE and the common-grid replication are secondary. All four
two-sided Wilcoxon tests share a Holm family. Bootstrap CIs are pointwise 95%.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exp69_independent_metrics", ROOT / "scripts/68b_validate_harnet5_scratch_loso.py")
validation = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = validation
spec.loader.exec_module(validation)
metrics = validation.participant_metrics
RUN = ROOT / "68_harnet5_scratch_four_class_loso"
OUT = ROOT / "69_harnet5_pretraining_loso_comparison"
KEYS = ["subject_id", "center_sample_50hz"]


def main():
    validation.driver.verify_sources()
    passed = json.loads((RUN / "independent_validation.json").read_text())
    assert passed["status"] == "PASS" and passed["children"] == 48 and passed["all_saved_weights_replayed"]
    OUT.mkdir(exist_ok=True)
    paths = {"pretrained": ROOT / "61_harnet5_four_class_loso/harnet5_loso_oof_predictions.csv",
             "scratch": RUN / "harnet5_scratch_loso_oof_predictions.csv"}
    frames = {k: pd.read_csv(p).sort_values(KEYS).reset_index(drop=True) for k, p in paths.items()}
    pd.testing.assert_frame_equal(frames["scratch"][KEYS + ["y_true", "fine_label"]],
                                  frames["pretrained"][KEYS + ["y_true", "fine_label"]])
    assert len(frames["scratch"]) == 112583
    classical_path = sorted((ROOT / "60_classical_four_class_loso/out").glob("predictions_*.parquet"))[0]
    classical = pd.read_parquet(classical_path)
    common = classical[classical.context_s == classical.selected_context_s][["subject_id", "center_sample"]].rename(
        columns={"center_sample": "center_sample_50hz"})
    assert len(common) == 110582 and not common.duplicated(KEYS).any()
    rng = np.random.default_rng(20261017)
    indices = rng.integers(0, 48, size=(10000, 48))
    all_pm, summaries, tests = [], [], []
    for grid in ("native", "common"):
        participants = {}
        for arm, frame in frames.items():
            data = frame if grid == "native" else common.merge(frame, on=KEYS, validate="one_to_one")
            assert len(data) == (112583 if grid == "native" else 110582)
            pm = metrics(data).set_index("subject_id").sort_index()
            participants[arm] = pm
            exported = pm.reset_index().assign(arm=arm, evaluation=grid)
            all_pm.append(exported)
            row = {"arm": arm, "evaluation": grid, "children": len(pm), "timestamps": len(data)}
            for metric in pm.columns:
                values = pm[metric].to_numpy()
                lo, hi = np.quantile(values[indices].mean(1), [.025, .975])
                row.update({metric: float(values.mean()), f"{metric}_lo": float(lo), f"{metric}_hi": float(hi)})
            summaries.append(row)
        assert participants["pretrained"].index.equals(participants["scratch"].index)
        for metric in ("macro_f1", "macro_mae_min"):
            delta = (participants["pretrained"][metric] - participants["scratch"][metric]).to_numpy()
            benefit = delta if metric == "macro_f1" else -delta
            lo, hi = np.quantile(benefit[indices].mean(1), [.025, .975])
            rounded = np.round(delta, 12)
            p = float(wilcoxon(rounded, zero_method="pratt", alternative="two-sided").pvalue) if np.any(rounded) else 1.0
            tests.append({"evaluation": grid, "metric": metric,
                "endpoint": "primary" if grid == "native" and metric == "macro_f1" else "secondary",
                "pretrained_minus_scratch": float(delta.mean()), "benefit_of_pretraining": float(benefit.mean()),
                "benefit_ci_lo": float(lo), "benefit_ci_hi": float(hi), "p_raw": p,
                "children_pretrained_better": int(np.sum(benefit > 1e-12)),
                "children_scratch_better": int(np.sum(benefit < -1e-12)),
                "children_tied": int(np.sum(np.abs(benefit) <= 1e-12))})
    pvals = np.array([t["p_raw"] for t in tests])
    order = np.argsort(pvals)
    adjusted = np.empty(4)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvals[order] * np.arange(4, 0, -1)))
    for test, adj in zip(tests, adjusted):
        test["p_holm"] = float(adj)
    pm = pd.concat(all_pm, ignore_index=True)
    summary, paired = pd.DataFrame(summaries), pd.DataFrame(tests)
    pm.to_csv(OUT / "participant_metrics.csv", index=False)
    summary.to_csv(OUT / "model_summary.csv", index=False)
    paired.to_csv(OUT / "paired_pretraining_tests.csv", index=False)
    native_scratch = summary.query("arm == 'scratch' and evaluation == 'native'").iloc[0]
    assert np.isclose(native_scratch.macro_f1, passed["macro_f1"], atol=1e-12, rtol=0)
    assert np.isclose(native_scratch.macro_mae_min, passed["macro_mae_min"], atol=1e-12, rtol=0)
    selections = [json.loads(p.read_text()) for p in sorted((RUN / "selection").glob("*/selection_summary.json"))]
    assert len(selections) == 5
    capped = [s["key"] for s in selections if s["stop_reason"] == "maximum_epochs"]
    config = yaml.safe_load((RUN / "config_snapshot.yaml").read_text())
    metadata = {"status": "PASS", "children": 48, "native_timestamps": 112583, "common_timestamps": 110582,
        "prediction_sha256": {arm: validation.base.sha256_file(path) for arm, path in paths.items()},
        "bootstrap_replicates": 10000, "bootstrap_seed": 20261017,
        "inference_unit": "child", "multiplicity": "Holm across 2 endpoints x 2 grids (4 tests)",
        "confidence_intervals": "pointwise paired-child bootstrap percentile 95% intervals",
        "primary_endpoint": "native participant macro-F1", "scratch_selection_capped_at_300_epochs": capped,
        "comparison_scope": "one matched training seed, fixed recipe; not an independently optimized scratch benchmark",
        "training": config["training"], "paired_tests": tests}
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2))
    lines = ["# Does HARNet5 pretraining help on four-class LOSO?", "",
        "48 identical held-out children; identical architecture, seeds, subjects, windows and training rules.",
        "Each arm selects its own epoch count and learning-rate trajectory on the same five validation splits.",
        "All 48 scratch final checkpoints were retained and replayed successfully; pretrained outputs are unchanged.", "",
        "| Evaluation | Initialization | Child macro-F1 | Duration macro-MAE (min/child) |",
        "|---|---|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['evaluation']} | {row['arm']} | {row['macro_f1']:.4f} | {row['macro_mae_min']:.4f} |")
    lines += ["", "Positive benefit below favors pretraining. Intervals are pointwise 95% paired-child bootstrap CIs.", "",
        "| Evaluation | Metric | Benefit (95% CI) | Holm p | Children favoring pretrained / scratch / tied |",
        "|---|---|---:|---:|---:|"]
    for t in tests:
        lines.append(f"| {t['evaluation']} | {t['metric']} | {t['benefit_of_pretraining']:.4f} "
            f"({t['benefit_ci_lo']:.4f}, {t['benefit_ci_hi']:.4f}) | {t['p_holm']:.4g} | "
            f"{t['children_pretrained_better']} / {t['children_scratch_better']} / {t['children_tied']} |")
    primary = tests[0]
    verdict = "improves" if primary["benefit_of_pretraining"] > 0 else "reduces"
    evidence = "statistically supported after Holm correction" if primary["p_holm"] < .05 else "not statistically resolved after Holm correction"
    lines += ["", f"Pretraining {verdict} native mean child macro-F1 by {abs(primary['benefit_of_pretraining']):.4f}; {evidence}.", "",
        "AdamW; encoder LR 1e-4, classifier LR 1e-3; batch 128; weight decay 3e-4; 5-epoch warmup;",
        "ReduceLROnPlateau patience 10, factor 0.5; early stopping patience 35, delta 0.001; cap 300 epochs.",
        "Selection uses participant macro-F1; refit replays selected learning rates on the other 47 children.",
        "Three acceleration axes, 50 Hz, 5-second windows, 50% training overlap, 0.5-second test grid; four classes.", "",
        "This is a matched fixed-recipe ablation with one seed. Child-bootstrap uncertainty does not measure training-seed variability.",
        f"Scratch selection groups reaching the epoch cap: {capped or 'none'}."]
    (OUT / "FINDINGS.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary[["arm", "evaluation", "macro_f1", "macro_mae_min"]].to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
