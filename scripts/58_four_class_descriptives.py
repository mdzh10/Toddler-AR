"""Experiment 58: descriptive statistics for the four-class (SED/LPA/MVPA/CARRIED) target.

Reads only annotation-derived files (no model predictions). Outputs to 58_four_class_descriptives/.
Four-class mapping follows paper1_four_group_raw_consolidation/four_group_mapping.csv
(CARRIED = carried by adult, picked up, set down; pushed on toy -> SED; falling excluded).
"""
import json, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "58_four_class_descriptives"; OUT.mkdir(exist_ok=True)
MAP = {"carried by adult":"CARRIED","picked up":"CARRIED","set down":"CARRIED",
 "sitting":"SED","held by adult":"SED","lie down":"SED","pushed on toy":"SED",
 "standing":"LPA","kneeling":"LPA","squatting":"LPA","stand up (sit to stand)":"LPA","sit down (stand to sit)":"LPA",
 "walk":"MVPA","supported walking":"MVPA","crawl":"MVPA","climb up":"MVPA","climb down":"MVPA","roll around":"MVPA",
 "run":"MVPA","jumping":"MVPA","ride a ride-on toy":"MVPA","slide down a surface":"MVPA","slide down slide":"MVPA"}
ORDER = ["SED","LPA","MVPA","CARRIED"]
fb = pd.read_csv(ROOT/"02b_bout_statistics/fine_bouts.csv")
assert set(fb.fine_name) - set(MAP) <= {"falling"}, set(fb.fine_name) - set(MAP)
fb = fb[fb.fine_name.isin(MAP)].copy()
fb["group"] = fb.fine_name.map(MAP)
fb = fb.sort_values(["subject_id","start_sample"])
# merge contiguous same-group fine bouts into four-class bouts; any gap breaks a bout
rows = []
for sid, d in fb.groupby("subject_id"):
    cur = None
    for r in d.itertuples():
        if cur and r.group == cur["group"] and r.start_sample == cur["end"]:
            cur["end"] = r.end_sample_exclusive
        else:
            if cur: rows.append(cur)
            cur = {"subject_id":sid,"group":r.group,"start":r.start_sample,"end":r.end_sample_exclusive}
    rows.append(cur)
b = pd.DataFrame(rows); b["dur"] = (b.end-b.start)/50.0
b.to_csv(OUT/"four_class_bouts.csv", index=False)
# transitions: consecutive four-class bouts that are contiguous (no gap)
tr = 0
for sid, d in b.groupby("subject_id"):
    d = d.sort_values("start"); tr += int((d.start.values[1:] == d.end.values[:-1]).sum())
valid_min = b.dur.sum()/60
cls = []
for g in ORDER:
    d = b[b.group==g]; per = d.groupby("subject_id").dur.sum()/60
    per = per.reindex(b.subject_id.unique(), fill_value=0)
    cls.append({"class":g,"children_present":int((per>0).sum()),"minutes":d.dur.sum()/60,
      "pct":100*d.dur.sum()/b.dur.sum(),"bouts":len(d),"median_bout_s":d.dur.median(),
      "iqr_bout_s":f"{d.dur.quantile(.25):.2f}-{d.dur.quantile(.75):.2f}",
      "pct_bouts_lt5s":100*(d.dur<5).mean(),
      "child_min_median":per.median(),"child_min_q1":per.quantile(.25),"child_min_q3":per.quantile(.75),
      "child_min_min":per.min(),"child_min_max":per.max()})
cls = pd.DataFrame(cls); cls.to_csv(OUT/"four_class_summary.csv", index=False)
# per-child minutes
pc = b.pivot_table(index="subject_id",columns="group",values="dur",aggfunc="sum",fill_value=0)/60
pc["valid_minutes"] = pc.sum(axis=1); pc.to_csv(OUT/"participant_class_minutes.csv")
# fine-code support
fs = fb.groupby(["group","fine_name"]).agg(children=("subject_id","nunique"),bouts=("duration_seconds","size"),
   seconds=("duration_seconds","sum"),median_bout_s=("duration_seconds","median")).reset_index()
fs.to_csv(OUT/"fine_code_support.csv", index=False)
# 3-s context purity on a 0.5-s grid (centered context fully inside one contiguous four-class bout)
mixed = tot = 0
for sid, d in b.groupby("subject_id"):
    d = d.sort_values("start").reset_index(drop=True)
    for r in d.itertuples():
        t = np.arange(np.ceil(r.start/25)*25, r.end, 25)  # 0.5-s grid in samples
        tot += len(t)
        pure = (t-75 >= r.start) & (t+75 <= r.end)
        mixed += int((~pure).sum())
summ = {"participants": int(b.subject_id.nunique()), "valid_minutes": valid_min, "valid_hours": valid_min/60,
  "four_class_bouts": len(b), "median_bout_s": b.dur.median(), "pct_bouts_lt5s": 100*(b.dur<5).mean(),
  "transitions": tr, "transitions_per_valid_min": tr/valid_min,
  "grid_timestamps_0p5s": tot, "pct_timestamps_3s_context_not_single_bout": 100*mixed/tot,
  "fine_codes_retained": int(fs.fine_name.nunique()),
  "fine_codes_present_ge_10_children": int((fs.children>=10).sum()),
  "child_valid_minutes_median": pc.valid_minutes.median(), "child_valid_minutes_min": pc.valid_minutes.min(),
  "child_valid_minutes_max": pc.valid_minutes.max()}
json.dump(summ, open(OUT/"summary.json","w"), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float)); print(cls.round(2).to_string()); print(fs.round(1).to_string())
