from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from toddler_ar.tal_adapter import (
    CLASS_NAMES,
    annotation_database_entry,
    build_tal_blocks,
    reconstruct_annotation_labels,
    sliding_window_starts,
    vectorize_xyz_windows,
)


def test_sliding_windows_include_exact_final_alignment() -> None:
    starts = sliding_window_starts(100, window=50, stride=25)
    assert starts.tolist() == [0, 25, 50]


def test_vectorization_matches_upstream_axis_major_layout() -> None:
    xyz = np.arange(150, dtype=np.float32).reshape(50, 3)
    features, starts = vectorize_xyz_windows(xyz)
    expected = xyz.T.reshape(1, 150)
    assert starts.tolist() == [0]
    np.testing.assert_array_equal(features, expected)


def test_gaps_split_sequences_and_annotations_roundtrip() -> None:
    xyz = np.arange(900, dtype=np.float32).reshape(300, 3)
    labels = np.concatenate(
        (
            np.zeros(75, dtype=np.int64),
            np.ones(75, dtype=np.int64),
            np.full(50, -1, dtype=np.int64),
            np.full(50, 2, dtype=np.int64),
            np.full(50, 4, dtype=np.int64),
        )
    )
    valid = labels >= 0
    blocks, summary = build_tal_blocks("demo", xyz, labels, valid)
    assert len(blocks) == 2
    assert summary["valid_samples"] == 250
    assert summary["exported_samples"] == 250
    assert blocks[0].source_end_exclusive == 150
    assert blocks[1].source_start == 200
    for block in blocks:
        reconstructed = reconstruct_annotation_labels(block.annotations, len(block.labels))
        np.testing.assert_array_equal(reconstructed, block.labels)
        assert block.features.shape[1] == 150


def test_activitynet_record_has_exact_timing_and_five_class_ids() -> None:
    xyz = np.zeros((100, 3), dtype=np.float32)
    labels = np.concatenate((np.zeros(40, dtype=np.int64), np.full(60, 4, dtype=np.int64)))
    blocks, _ = build_tal_blocks("demo", xyz, labels, np.ones(100, dtype=bool))
    record = annotation_database_entry(blocks[0], "Testing")
    assert record["duration"] == 2.0
    assert record["subset"] == "Testing"
    assert record["annotations"][0]["segment"] == [0.0, 0.8]
    assert record["annotations"][1]["segment"] == [0.8, 2.0]
    assert {item["label_id"] for item in record["annotations"]} <= set(range(5))
    assert [item["label"] for item in record["annotations"]] == [
        CLASS_NAMES[0],
        CLASS_NAMES[4],
    ]
