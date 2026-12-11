"""Build the reference folder that scripts 88, 96 and 140 check their results against.

Scripts 88, 96_analyze_rate_sensitivity and 140 compare their outputs with the values
published with the paper, and script 140 reuses the published bootstrap intervals of the
primary summary (see its canonical_primary_intervals docstring). They read

    <reference>/data/S1_Data_subject_model_metrics.csv
    <reference>/data/model_summary.csv
    <reference>/data/duration_class_summary.csv

This tool writes those three files from the supporting information published with the
article (S1_Data.csv, S4_Data.zip and S6_Data.zip):

    python tools/prepare_reference_data.py --supporting <folder with S1_Data.csv, S4_Data.zip, S6_Data.zip> \
        --output reference
    export TODDLER_AR_REFERENCE=$PWD/reference        # Windows: set TODDLER_AR_REFERENCE=%CD%\\reference
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd


def read_member(archive: Path, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as handle:
        member = next(n for n in handle.namelist() if Path(n).name == name)
        return pd.read_csv(io.BytesIO(handle.read(member)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--supporting", type=Path, required=True,
                        help="folder holding S1_Data.csv, S4_Data.zip and S6_Data.zip")
    parser.add_argument("--output", type=Path, default=Path("reference"))
    args = parser.parse_args()

    data = args.output / "data"
    data.mkdir(parents=True, exist_ok=True)

    s1 = pd.read_csv(args.supporting / "S1_Data.csv")
    s1.to_csv(data / "S1_Data_subject_model_metrics.csv", index=False)

    summary = read_member(args.supporting / "S6_Data.zip", "model_summary.csv")
    summary.insert(1, "participants", summary["children"])
    summary.to_csv(data / "model_summary.csv", index=False)

    duration = read_member(args.supporting / "S4_Data.zip", "duration_class_summary.csv")
    duration.to_csv(data / "duration_class_summary.csv", index=False)

    print(f"Wrote {len(s1)} child-level rows, {len(summary)} model summaries and "
          f"{len(duration)} duration summaries to {data}")


if __name__ == "__main__":
    main()
