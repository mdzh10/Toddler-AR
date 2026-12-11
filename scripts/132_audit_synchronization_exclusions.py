"""Descriptive original-collection attrition audit; never fits or scores models.

The private record file retains source IDs. Only aggregate summaries and counts
are intended for the manuscript. BORIS export spans are not verified recording
lengths or aligned model support, especially when synchronization failed.
"""
from pathlib import Path
import os
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TODDLER_AR_RAW_DATA", ROOT.parents[1] / "Data"))
OUT = ROOT / "132_exclusion_audit"
GROUPS = {
    "CARRIED": {"carried by adult", "picked up", "set down"},
    "SED": {"held by adult", "lie down", "pushed on toy", "sitting"},
    "LPA": {"kneeling", "sit down (stand to sit)", "squatting", "stand up (sit to stand)", "standing"},
    "MVPA": {"climb down", "climb up", "crawl", "jumping", "ride a ride-on toy", "roll around", "run", "slide down a surface", "slide down slide", "supported walking", "walk"},
}


def main():
    OUT.mkdir(exist_ok=True)
    included = set(pd.read_csv(ROOT / "03_subject_splits/outer_folds.csv").subject_id.astype(int))
    growth = pd.read_csv(DATA / "Annotation/Growth-Data.csv")
    growth = growth[growth.Wave == 1].set_index("Participant ID")
    sync_path = DATA / "Annotation/W1_combined.json"
    sync = json.loads(sync_path.read_text())
    print("Sync schema:", list(sync[0]))
    # Field names are normalized only after inspecting the exported record.
    id_key = "Subject"
    records = {int(r[id_key]): r for r in sync}
    assert {sid for sid, r in records.items() if r["DoInclude"] == 1} == included
    files = sorted((DATA / "Annotation/W1").glob("*.xls*"))
    ids = {int(re.match(r"(\d+)", p.name)[1]) for p in files}
    assert len(ids) == 55 and set(growth.index.astype(int)) == ids
    assert len(included) == 48 and len(ids - included) == 7
    rows, behaviors = [], set()
    for path in files:
        sid = int(re.match(r"(\d+)", path.name)[1])
        raw = pd.read_excel(path, header=None)
        header = next(i for i, r in raw.iterrows() if "Time" in r.values and "Behavior" in r.values)
        frame = raw.iloc[header + 1:].copy()
        frame.columns = raw.iloc[header].values
        if "Status" not in frame:
            frame = frame.rename(columns={"Behavior type": "Status"})
        frame = frame[pd.to_numeric(frame.Time, errors="coerce").notna()].copy()
        frame["Time"] = pd.to_numeric(frame.Time)
        frame = frame.sort_values("Time", kind="stable")
        states, intervals, errors = {}, [], []
        for _, r in frame.iterrows():
            activity, status, time = str(r.Behavior).strip(), str(r.Status).strip().upper(), float(r.Time)
            behaviors.add(activity)
            if status == "START":
                if activity in states:
                    errors.append("duplicate_start")
                states[activity] = time
            elif status == "STOP":
                if activity not in states:
                    errors.append("unpaired_stop")
                else:
                    start = states.pop(activity)
                    if time < start:
                        errors.append("negative_interval")
                    intervals.append((start, time, activity))
        errors.extend(["unclosed_start"] * len(states))
        retained = set.union(*GROUPS.values())
        activity_intervals = [x for x in intervals if x[2].lower() in retained]
        group_present = {f"{name}_present": any(b.lower() in labels and end > start for start, end, b in intervals)
                         for name, labels in GROUPS.items()}
        sync_record = records.get(sid, {})
        comment = str(sync_record.get("Comments", sync_record.get("Comment", "")))
        rows.append(dict(subject_id=sid, included=sid in included,
                         visit_age_months=growth.loc[sid, "Age at Visit (months)"],
                         exported_event_span_minutes=(frame.Time.max()-frame.Time.min())/60,
                         exported_activity_span_minutes=(max(x[1] for x in activity_intervals)-min(x[0] for x in activity_intervals))/60,
                         exported_activity_sum_minutes=sum(x[1]-x[0] for x in activity_intervals)/60,
                         exported_fps=";".join(map(str, sorted(pd.to_numeric(frame.FPS, errors="coerce").dropna().unique()))),
                         state_pairing_errors=len(errors), pairing_error_types=";".join(sorted(set(errors))),
                         sync_record_present=bool(sync_record), sync_comment=comment,
                         annotation_file=path.name, **group_present))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "private_source_records.csv", index=False)
    summary = []
    for flag, group in frame.groupby("included"):
        for metric in ["visit_age_months", "exported_event_span_minutes", "exported_activity_span_minutes"]:
            x = group[metric].dropna()
            summary.append(dict(status="Included" if flag else "Excluded", metric=metric,
                                n=len(x), mean=x.mean(), sd=x.std(ddof=1), median=x.median(),
                                q25=x.quantile(.25), q75=x.quantile(.75), minimum=x.min(), maximum=x.max()))
    presence = frame.groupby("included")[[f"{g}_present" for g in GROUPS]].sum()
    presence.index = presence.index.map({True: "Included", False: "Excluded"})
    presence.to_csv(OUT / "exclusion_activity_presence.csv", index_label="status")
    pd.DataFrame(summary).to_csv(OUT / "exclusion_group_summary.csv", index=False)
    report = dict(original_children=len(ids), included_children=len(included), excluded_children=len(ids-included),
                  excluded_sync_records_present=int(frame.loc[~frame.included, "sync_record_present"].sum()),
                  available_metadata="Wave-1 visit age and BORIS video annotation exports for all 55; synchronization records for 54",
                  all_export_state_pairing_errors=int(frame.state_pairing_errors.sum()),
                  inference="Descriptive metadata only. Exported time spans are unverified and cannot establish actual recording duration, activity comparability or selection bias.",
                  source_sha256={"sync_json":hashlib.sha256(sync_path.read_bytes()).hexdigest(),
                                 "growth_csv":hashlib.sha256((DATA/"Annotation/Growth-Data.csv").read_bytes()).hexdigest()})
    (OUT / "audit.json").write_text(json.dumps(report, indent=2))
    print(frame.loc[~frame.included].to_string(index=False))
    print(pd.DataFrame(summary).to_string(index=False))
    print("Behaviors:", sorted(behaviors))
    print(presence.to_string())


if __name__ == "__main__":
    main()
