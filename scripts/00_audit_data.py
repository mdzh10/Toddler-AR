"""Generate the Phase-0 dataset and annotation audit reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from toddler_ar.audit import AuditPaths, run_audit  # noqa: E402
from toddler_ar.labels import load_label_spec  # noqa: E402


def main() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))
    label_spec = load_label_spec(PROJECT_ROOT / "configs" / "labels.yaml")
    paths = AuditPaths(
        h5_path=PROJECT_ROOT / config["h5_path"],
        demographics_path=PROJECT_ROOT / config["demographics_path"],
        output_dir=PROJECT_ROOT / config["audit_output_dir"],
        wave=config["h5_wave"],
    )
    frames = run_audit(paths, label_spec, unknown_label=int(config["unknown_label"]))
    summary = json.loads((paths.output_dir / "audit_summary.json").read_text(encoding="utf-8"))
    print(json.dumps({key: value for key, value in summary.items() if key != "label_spec"}, indent=2))
    print("\nGenerated reports:")
    for name, frame in frames.items():
        print(f"  {paths.output_dir / (name + '.csv')} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
