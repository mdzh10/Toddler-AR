"""Bundle one recording's results into tables and a self-contained HTML report."""

from __future__ import annotations

import html
import io
import json
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import activities, groundtruth, plots, quality, summary
from .engine import Segmentation
from .groups import COLORS, GROUPS, LABELS
from .readers import Recording


@dataclass
class Result:
    recording: Recording
    segmentation: Segmentation
    reference: groundtruth.Reference | None = None  # reference labels lined up with the recording
    reference_error: str | None = None  # why reference labels that were given could not be used
    bouts: pd.DataFrame = field(init=False)
    totals: pd.DataFrame = field(init=False)
    minutes: pd.DataFrame = field(init=False)
    overview: dict = field(init=False)
    checks: list = field(init=False)
    reference_raw: np.ndarray | None = field(init=False, default=None)  # raw reference label per prediction
    scheme: str = field(init=False, default=activities.NUMERIC_ACTIVITY)  # meaning of numeric labels
    mapping: dict = field(init=False, default_factory=dict)  # raw reference label -> group (None: not compared)
    _comparison: tuple | None = field(init=False, default=None, repr=False)

    def __post_init__(self):
        predictions = self.segmentation.predictions
        seconds = self.recording.duration_seconds
        self.bouts = summary.bouts(predictions)
        self.totals = summary.totals(predictions, self.bouts, seconds)
        self.minutes = summary.per_minute(predictions, seconds)
        self.overview = summary.overview(predictions, seconds)
        self.checks = quality.check_recording(self.recording)
        if self.reference is not None:
            self.reference_raw = self.reference.at(predictions["time_s"].to_numpy())
            self.set_scheme(None)

    # ------------------------------------------------------------------ reference labels
    @property
    def has_reference(self) -> bool:
        return self.reference_raw is not None

    @property
    def reference_values(self) -> list[str]:
        return sorted({v for v in self.reference_raw if v is not None}) if self.has_reference else []

    @property
    def numeric_labels(self) -> bool:
        return self.has_reference and activities.is_numeric(self.reference_values)

    def set_scheme(self, scheme: str | None) -> None:
        """Choose how numeric labels are read (None: guess) and reset the label-to-group assignment."""
        values = self.reference_values
        if scheme is None:
            scheme = activities.default_numeric_scheme(values) if activities.is_numeric(values) \
                else activities.NUMERIC_ACTIVITY
        self.scheme = scheme
        self.mapping = activities.default_mapping(values, scheme)

    def label_table(self) -> pd.DataFrame:
        return groundtruth.label_table(self.reference_raw, self.mapping, self.scheme)

    @property
    def comparison(self) -> groundtruth.Comparison | None:
        if not self.has_reference:
            return None
        key = tuple(sorted((k, v or "") for k, v in self.mapping.items()))
        if self._comparison is None or self._comparison[0] != key:
            self._comparison = (key, groundtruth.compare(self.segmentation.predictions, self.reference_raw,
                                                         self.mapping))
        return self._comparison[1]

    def comparison_table(self) -> pd.DataFrame:
        table = self.comparison.per_group.copy()
        return table.round({"reference_min": 2, "predicted_min": 2, "difference_min": 2, "precision": 3,
                            "recall": 3, "f1": 3})

    @property
    def stem(self) -> str:
        return self.recording.name.rsplit(".", 1)[0]

    # ------------------------------------------------------------------ tables for download
    def predictions_table(self) -> pd.DataFrame:
        frame = self.segmentation.predictions.round({**{f"prob_{g}": 4 for g in GROUPS}, "certainty": 4})
        if self.has_reference:
            frame = frame.copy()
            frame["reference_label"] = self.reference_raw
            frame["reference_group"] = self.comparison.truth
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
        if self.has_reference and self.comparison.available:
            m = self.comparison.metrics
            row["reference_compared_min"] = round(m["compared_minutes"], 2)
            for key in ("accuracy", "macro_f1", "kappa", "segment_f1_50", "edit", "minutes_mae"):
                row[f"reference_{key}"] = round(float(m[key]), 3 if key != "edit" else 1)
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
            **({"reference": self.reference_details()} if self.has_reference else {}),
            **({"reference_error": self.reference_error} if self.reference_error else {}),
        }

    def reference_details(self) -> dict:
        comparison = self.comparison
        return {
            "source": self.reference.source,
            "numeric_labels_read_as": self.scheme if self.numeric_labels else None,
            "label_to_group": {k: v for k, v in sorted(self.mapping.items())},
            "metrics": {k: (None if isinstance(v, float) and v != v else v) for k, v in comparison.metrics.items()},
            "per_group": json.loads(self.comparison_table().to_json(orient="records")),
            "confusion_reference_rows_predicted_columns_timestamps": comparison.confusion.tolist(),
        }

    # ------------------------------------------------------------------ HTML report
    def html_report(self) -> str:
        truth = self.comparison.truth if self.has_reference and self.comparison.available else None
        figure = plots.segmented_signal(self.recording, self.segmentation.predictions, self.bouts, truth=truth,
                                        height=660 if truth is not None else 620)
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
.note{{color:#666;font-size:13px;margin-top:16px}} table.t{{border-collapse:collapse;font-size:13px;margin:6px 0}}
table.t th,table.t td{{padding:4px 10px;border-bottom:1px solid #e7e7e7;text-align:right}}
table.t th:first-child,table.t td:first-child{{text-align:left}}
</style></head><body><main>
<h1>{html.escape(self.recording.name)}</h1><div class="meta">{html.escape(meta)}</div>
<div class="cards">{cards}</div>
<section>{figure.to_html(full_html=False, include_plotlyjs=True)}</section>
<section>{minute.to_html(full_html=False, include_plotlyjs=False)}</section>
{self._html_comparison()}
<section><h2 style="font-size:16px">Data checks</h2><ul>{checks}</ul></section>
<p class="note">Activity groups are the observation-defined categories of the Toddler-AR study. Each prediction covers
0.5 s; time in a group is the number of predictions in that group times 0.5 s. Certainty is the highest of the four
group probabilities; {self.overview['uncertain_percent']:.0f}% of classified time had certainty below
{summary.UNCERTAIN:.1f}.</p>
</main></body></html>"""


    def _html_comparison(self) -> str:
        if not self.has_reference:
            return ""
        comparison = self.comparison
        if not comparison.available:
            return ("<section><h2 style='font-size:16px'>Comparison with reference labels</h2><p>No prediction "
                    "timestamp had a reference label assigned to a group.</p></section>")
        m = comparison.metrics
        cells = [("Agreement", f"{100 * m['accuracy']:.1f}%"), ("Macro-F1", _format(m["macro_f1"])),
                 ("Cohen's kappa", _format(m["kappa"])), ("Segment F1@50", _format(m["segment_f1_50"])),
                 ("Edit score", _format(m["edit"], 1)), ("Time error per group", f"{m['minutes_mae']:.2f} min")]
        tiles = "".join(f"<div class='card'><div class='label'>{html.escape(k)}</div><div class='value'>{v}</div></div>"
                        for k, v in cells)
        table = self.comparison_table().to_html(index=False, na_rep="–", border=0, classes="t")
        labels = self.label_table().to_html(index=False, border=0, classes="t")
        timeline = plots.comparison_timeline(self.recording, self.segmentation.predictions, comparison.truth)
        confusion = plots.confusion_heatmap(comparison.confusion)
        return f"""<section><h2 style="font-size:16px">Comparison with reference labels</h2>
    <p class="note">Reference: {html.escape(self.reference.source)}. Compared at {m['compared_timestamps']:,} timestamps
    ({m['compared_minutes']:.1f} min, {m['compared_percent']:.0f}% of the predictions); each 0.5-s prediction is compared
    with the reference label at its centre, as in the paper. Segment F1 at 10% and 25% overlap:
    {_format(m['segment_f1_10'])} and {_format(m['segment_f1_25'])}; reference {m['reference_bouts']} bouts,
    predicted {m['predicted_bouts']} bouts.</p>
    <div class="cards">{tiles}</div>
    <h3 style="font-size:14px">Reference and predicted groups over time</h3>
    {timeline.to_html(full_html=False, include_plotlyjs=False)}
    <h3 style="font-size:14px">How each reference group was predicted (share of its reference time)</h3>
    {confusion.to_html(full_html=False, include_plotlyjs=False)}
    <h3 style="font-size:14px">Per group (compared timestamps)</h3>{table}
    <h3 style="font-size:14px">Reference labels and their groups</h3>{labels}</section>"""


def _format(value: float, digits: int = 3) -> str:
    return "–" if value is None or value != value else f"{value:.{digits}f}"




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
            if r.has_reference:
                archive.writestr(f"{r.stem}/{r.stem}_comparison_per_group.csv", r.comparison_table().to_csv(index=False))
                archive.writestr(f"{r.stem}/{r.stem}_reference_labels.csv", r.label_table().to_csv(index=False))
    return buffer.getvalue()
