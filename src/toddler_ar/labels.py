"""Frozen fine-to-coarse and transient label definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import yaml


@dataclass(frozen=True)
class FineLabel:
    fine_id: int
    name: str
    class_id: int | None
    transient: bool
    excluded: bool = False


@dataclass(frozen=True)
class LabelSpec:
    class_names: Mapping[int, str]
    fine_labels: Mapping[int, FineLabel]

    @property
    def retained_fine_ids(self) -> set[int]:
        return {
            fine_id
            for fine_id, item in self.fine_labels.items()
            if not item.excluded and item.class_id is not None
        }

    @property
    def transient_fine_ids(self) -> set[int]:
        return {
            fine_id
            for fine_id, item in self.fine_labels.items()
            if item.transient and not item.excluded
        }


def load_label_spec(path: str | Path) -> LabelSpec:
    """Load and validate the frozen YAML label specification."""

    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    class_names = {int(key): str(value) for key, value in raw["class_names"].items()}
    fine_labels: dict[int, FineLabel] = {}
    for key, value in raw["fine_labels"].items():
        fine_id = int(key)
        class_id = value.get("class_id")
        fine_labels[fine_id] = FineLabel(
            fine_id=fine_id,
            name=str(value["name"]),
            class_id=None if class_id is None else int(class_id),
            transient=bool(value.get("transient", False)),
            excluded=bool(value.get("excluded", False)),
        )

    expected_classes = set(range(5))
    if set(class_names) != expected_classes:
        raise ValueError(f"Expected class IDs {expected_classes}, got {set(class_names)}")
    if set(fine_labels) != set(range(24)):
        raise ValueError("Fine-label specification must define IDs 0 through 23")
    for item in fine_labels.values():
        if item.class_id is not None and item.class_id not in class_names:
            raise ValueError(f"Unknown class ID {item.class_id} for {item.name}")
        if item.transient and item.excluded:
            raise ValueError(f"Excluded label cannot be transient: {item.name}")

    return LabelSpec(class_names=class_names, fine_labels=fine_labels)
