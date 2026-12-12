"""Bundle one recording's results into tables and a self-contained HTML report."""

from __future__ import annotations

import html
import io
import json
import zipfile
from dataclasses import dataclass, field

import pandas as pd

from . import plots, quality, summary
from .engine import Segmentation
from .groups import COLORS, GROUPS, LABELS
from .readers import Recording


@dataclass
class Result:
    recording: Recording
    segmentation: Segmentation
    bouts: pd.DataFrame = field(init=False)
    totals: pd.DataFrame = field(init=False)
    minutes: pd.DataFrame = field(init=False)
    overview: dict = field(init=False)
    checks: list = field(init=False)

    def __post_init__(self):
        predictions = self.segmentation.predictions
        seconds = self.recording.duration_seconds
        self.bouts = summary.bouts(predictions)
        self.totals = summary.totals(predictions, self.bouts, seconds)
        self.minutes = summary.per_minute(predictions, seconds)
        self.overview = summary.overview(predictions, seconds)
        self.checks = quality.check_recording(self.recording)

    @property
    def stem(self) -> str:
        return self.recording.name.rsplit(".", 1)[0]

    # ------------------------------------------------------------------ tables for download
    def predictions_table(self) -> pd.DataFrame:
        frame = self.segmentation.predictions.round({**{f"prob_{g}": 4 for g in GROUPS}, "certainty": 4})
        return summary.add_clock_time(frame, self.recording.start_time, {"time_s": "timestamp"})

    def bouts_table(self) -> pd.DataFrame:
        frame = self.bouts.round({"mean_certainty": 3})
        return summary.add_clock_time(frame, self.recording.start_time, {"start_s": "start_time", "end_s": "end_time"})

    def minutes_table(self) -> pd.DataFrame:
        return summary.add_clock_time(self.minutes, self.recording.start_time, {"start_s": "start_time"})

    def summary_row(self) -> dict:
        row = {
            "file": self.recording.name,
            "start_time": str(self.recording.start_time) if self.recording.start_time is not None else "",
            "recording_min": round(self.overview["recording_minutes"], 2),
            "classified_min": round(self.overview["classified_minutes"], 2),
        }
        t = self.totals.set_index("group")
        for g in GROUPS:
            row[f"{g}_min"] = round(float(t.loc[g, "minutes"]), 2)
        for g in GROUPS:
            row[f"{g}_pct"] = round(float(t.loc[g, "percent_of_classified_time"]), 1)
        for g in GROUPS:
            row[f"{g}_bouts"] = int(t.loc[g, "bouts"])
        row["uncertain_pct"] = round(self.overview["uncertain_percent"], 1)
        row["model"] = self.segmentation.model_label
        row["models_averaged"] = self.segmentation.fold_count
        row["sampling_rate_hz"] = self.recording.sampling_rate
        row["warnings"] = " | ".join(c.title for c in self.checks if c.level in ("warn", "error"))
        return row

    def details(self) -> dict:
        return {
            "file": self.recording.name,
            "format": self.recording.source_format,
            "start_time": str(self.recording.start_time) if self.recording.start_time is not None else None,
            "sampling_rate_hz": self.recording.sampling_rate,
            "device": self.recording.device,
            "model": self.segmentation.model_label,
            "models_averaged": self.segmentation.fold_count,
            "overview": self.overview,
            "totals": json.loads(self.totals.to_json(orient="records")),
            "checks": [c.__dict__ for c in self.checks],
        }

    # ------------------------------------------------------------------ HTML report
    def html_report(self) -> str:
        figure = plots.segmented_signal(self.recording, self.segmentation.predictions, self.bouts)
        minute = plots.minute_chart(self.minutes, self.recording.start_time)
        t = self.totals.set_index("group")
        cards = "".join(
            f"<div class='card' style='border-top:4px solid {COLORS[g]}'><div class='code'>{g}</div>"
            f"<div class='label'>{LABELS[g]}</div><div class='value'>{t.loc[g, 'minutes']:.1f} min</div>"
            f"<div class='sub'>{t.loc[g, 'percent_of_classified_time']:.0f}% of classified time · "
            f"{int(t.loc[g, 'bouts'])} bouts</div></div>" for g in GROUPS)
        icons = {"ok": "✓", "info": "i", "warn": "!", "error": "✕"}
        checks = "".join(f"<li class='{c.level}'><b>{icons[c.level]} {html.escape(c.title)}</b> — "
                         f"{html.escape(c.detail)}</li>" for c in self.checks)
        start = self.recording.start_time
        meta = " · ".join(filter(None, [
            f"Start {start:%Y-%m-%d %H:%M:%S}" if start is not None else "Start time unknown",
            f"{self.overview['recording_minutes']:.1f} min recorded",
            f"{self.overview['classified_minutes']:.1f} min classified",
            f"{self.recording.sampling_rate:g} Hz",
            f"Model: {self.segmentation.model_label} (average of {self.segmentation.fold_count} models)",
        ]))
        return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(self.recording.name)}</title>
<style>
body{{font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:#191919;background:#f9f9f9;margin:0}}
main{{max-width:1200px;margin:0 auto;padding:24px 16px}} h1{{font-size:22px;margin:0 0 4px}}
.meta{{color:#666;margin-bottom:16px}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.card{{background:#fff;border-radius:8px;padding:12px 14px;box-shadow:0 0 0 1px rgba(11,11,11,.08)}}
.code{{font-weight:700}} .label{{color:#666;font-size:13px}} .value{{font-size:24px;font-weight:600;margin-top:6px}}
.sub{{color:#666;font-size:13px}} section{{background:#fff;border-radius:8px;padding:12px;margin-top:16px;
box-shadow:0 0 0 1px rgba(11,11,11,.08)}} ul{{padding-left:18px}} li{{margin:4px 0}} .warn b,.error b{{color:#8a3b00}}
.note{{color:#666;font-size:13px;margin-top:16px}}
</style></head><body><main>
<h1>{html.escape(self.recording.name)}</h1><div class="meta">{html.escape(meta)}</div>
<div class="cards">{cards}</div>
<section>{figure.to_html(full_html=False, include_plotlyjs=True)}</section>
<section>{minute.to_html(full_html=False, include_plotlyjs=False)}</section>
<section><h2 style="font-size:16px">Data checks</h2><ul>{checks}</ul></section>
<p class="note">Activity groups are the observation-defined categories of the Toddler-AR study. Each prediction covers
0.5 s; time in a group is the number of predictions in that group times 0.5 s. Certainty is the highest of the four
group probabilities; {self.overview['uncertain_percent']:.0f}% of classified time had certainty below
{summary.UNCERTAIN:.1f}.</p>
</main></body></html>"""


def zip_results(results: list[Result]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("summary_all_recordings.csv", pd.DataFrame([r.summary_row() for r in results]).to_csv(index=False))
        for r in results:
            archive.writestr(f"{r.stem}/{r.stem}_predictions.csv", r.predictions_table().to_csv(index=False))
            archive.writestr(f"{r.stem}/{r.stem}_bouts.csv", r.bouts_table().to_csv(index=False))
            archive.writestr(f"{r.stem}/{r.stem}_per_minute.csv", r.minutes_table().to_csv(index=False))
            archive.writestr(f"{r.stem}/{r.stem}_summary.json", json.dumps(r.details(), indent=2, default=str))
            archive.writestr(f"{r.stem}/{r.stem}_report.html", r.html_report())
    return buffer.getvalue()
