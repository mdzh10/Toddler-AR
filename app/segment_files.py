"""Segment recordings from the command line (the same processing as the app).

Examples
--------
python app/segment_files.py --input recordings/ --output results/
python app/segment_files.py --input child01.gt3x child02.csv --output results/ --quick
python app/segment_files.py --input data.csv --sampling-rate 100 --columns ax ay az --output results/

For each recording, the output folder gets <name>_predictions.csv (every 0.5 s), <name>_bouts.csv,
<name>_per_minute.csv, <name>_summary.json and <name>_report.html, plus summary_all_recordings.csv
for all recordings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from toddler_segmenter import engine, readers, setup_local  # noqa: E402
from toddler_segmenter.report import Result  # noqa: E402


def collect(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files += sorted(p for p in path.iterdir() if p.suffix.lower() in readers.SUPPORTED_SUFFIXES)
        else:
            files.append(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="files and/or folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampling-rate", type=float, default=None, help="Hz, if the files do not state it")
    parser.add_argument("--columns", nargs=3, default=None, metavar=("X", "Y", "Z"), help="names of the X, Y, Z columns")
    parser.add_argument("--time-column", default=None)
    parser.add_argument("--units", choices=["auto", "g", "mg", "m/s2"], default="auto")
    parser.add_argument("--model", default=None, help="model key in app/model_config.json (default: recommended)")
    parser.add_argument("--quick", action="store_true", help="average 8 of the 48 models (about 6 times faster)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--weights", type=Path, default=engine.DEFAULT_WEIGHTS)
    parser.add_argument("--upstream", type=Path, default=engine.DEFAULT_UPSTREAM)
    args = parser.parse_args()

    files = collect(args.input)
    if not files:
        raise SystemExit("No recordings found.")
    status = setup_local.prepare(args.weights, args.upstream)
    if not all(status.values()):
        raise SystemExit("Fix the items above first (see app/README.md).")
    bank = engine.ModelBank(args.weights, args.upstream, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in files:
        print(f"{path.name}: ", end="", flush=True)
        try:
            info = readers.inspect_file(path)
            options = readers.ReadOptions(sampling_rate=args.sampling_rate,
                                          xyz_columns=tuple(args.columns) if args.columns else None,
                                          time_column=args.time_column, units=args.units)
            recording = readers.read_recording(path, info, options)
            segmentation = engine.segment(recording, bank, args.model, 8 if args.quick else None)
        except Exception as error:  # noqa: BLE001 - reported, then the next file is processed
            print(f"FAILED - {error}")
            rows.append({"file": path.name, "warnings": f"FAILED: {error}"})
            continue
        result = Result(recording, segmentation)
        stem = args.output / result.stem
        result.predictions_table().to_csv(f"{stem}_predictions.csv", index=False)
        result.bouts_table().to_csv(f"{stem}_bouts.csv", index=False)
        result.minutes_table().to_csv(f"{stem}_per_minute.csv", index=False)
        Path(f"{stem}_summary.json").write_text(json.dumps(result.details(), indent=2, default=str), encoding="utf-8")
        Path(f"{stem}_report.html").write_text(result.html_report(), encoding="utf-8")
        row = result.summary_row()
        rows.append(row)
        print(", ".join(f"{g} {row[f'{g}_min']:.1f} min" for g in engine.GROUPS))
    pd.DataFrame(rows).to_csv(args.output / "summary_all_recordings.csv", index=False)
    print(f"Results in {args.output}")


if __name__ == "__main__":
    main()
