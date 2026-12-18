"""A self-contained HTML drift report: one table plus a small histogram per drifted column.

No JavaScript and no external assets, so the file opens offline and can be attached to an
issue. Evidently would draw something similar, but it does not import with the pandas 3
this project locks (ADR-0016).
"""

from __future__ import annotations

import html
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import polars as pl

from fraudlens.core.drift import ColumnDrift, DriftReport, PerformanceReport

BINS = 20
WIDTH, HEIGHT = 360, 120

STYLE = """
body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2328;max-width:72rem}
table{border-collapse:collapse;margin:1rem 0;font-size:.9rem}
th,td{border:1px solid #d0d7de;padding:.3rem .6rem;text-align:right}
th:first-child,td:first-child{text-align:left}
tr.drift td{background:#fff1e5}
.alert{color:#b42318;font-weight:600}.ok{color:#1a7f37;font-weight:600}
.charts{display:flex;flex-wrap:wrap;gap:1.5rem}
figure{margin:0}figcaption{font-size:.85rem;margin-bottom:.3rem}
.ref{fill:#8c959f;opacity:.55}.cur{fill:#d1242f;opacity:.55}
"""


def render_html(
    drift: DriftReport,
    performance: PerformanceReport | None,
    reference: pl.DataFrame,
    current: pl.DataFrame,
    column_reference: Mapping[str, pl.Series] | None = None,
) -> str:
    own = dict(column_reference or {})
    verdict = (
        '<span class="alert">Drift on key features</span>'
        if drift.alert
        else '<span class="ok">No drift on key features</span>'
    )
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>FraudLens drift report</title>",
        f"<style>{STYLE}</style></head><body>",
        "<h1>FraudLens drift report</h1>",
        f"<p>{verdict}. Reference {drift.reference_rows:,} rows, current window "
        f"{drift.current_rows:,} rows. KS p-values corrected with Benjamini-Hochberg; a "
        f"column drifts when its corrected p &lt; {drift.alpha} (KS) or PSI &gt; "
        f"{drift.psi_threshold}. Only key columns raise the alert.</p>",
        _columns_table(drift.columns),
    ]
    parts += [f"<p>Note: {html.escape(note)}.</p>" for note in drift.notes]
    if drift.skipped:
        parts.append(f"<p>Skipped: {html.escape(', '.join(drift.skipped))}.</p>")

    charts = []
    for column in drift.drifted_columns:
        if column.test != "ks":
            continue
        ref_values = own[column.column] if column.column in own else reference[column.column]
        charts.append(
            _histogram(
                column.column,
                ref_values.cast(pl.Float64, strict=False).to_numpy(),
                current[column.column].cast(pl.Float64, strict=False).to_numpy(),
            )
        )
    if charts:
        parts += [
            "<h2>Drifted numeric columns</h2>",
            "<p>Grey: reference. Red: current window. Shares per bin.</p>",
            f"<div class='charts'>{''.join(charts)}</div>",
        ]
    if performance is not None:
        parts.append(_performance_table(performance))
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def _columns_table(columns: tuple[ColumnDrift, ...]) -> str:
    rows = [
        "<table><tr><th>Column</th><th>Key</th><th>Test</th><th>Statistic</th>"
        "<th>Corrected p</th><th>PSI</th><th>Mean ref</th><th>Mean now</th><th>Drifted</th></tr>"
    ]
    rows.extend(
        f"<tr class='{'drift' if c.drifted else ''}'><td>{html.escape(c.column)}</td>"
        f"<td>{'yes' if c.key else ''}</td><td>{c.test}</td><td>{c.statistic:.3f}</td>"
        f"<td>{_fmt(c.p_adjusted, '.2g')}</td><td>{c.psi:.3f}</td>"
        f"<td>{_fmt(c.reference_mean, '.4g')}</td><td>{_fmt(c.current_mean, '.4g')}</td>"
        f"<td>{'yes' if c.drifted else ''}</td></tr>"
        for c in columns
    )
    rows.append("</table>")
    return "".join(rows)


def _performance_table(performance: PerformanceReport) -> str:
    verdict = (
        f"<span class='alert'>Recall below {performance.min_recall:.0%}</span>"
        if performance.alert
        else f"<span class='ok'>Recall at or above {performance.min_recall:.0%}</span>"
    )
    rows = [
        "<h2>Label-based performance</h2>",
        f"<p>{verdict} in the latest window with at least {performance.min_frauds} frauds.</p>",
        "<table><tr><th>Window</th><th>Transactions</th><th>Frauds</th><th>Recall</th>"
        "<th>Block recall</th><th>Legit flagged</th></tr>",
    ]
    rows.extend(
        f"<tr><td>{html.escape(w.start)} to {html.escape(w.end)}</td><td>{w.transactions}</td>"
        f"<td>{w.frauds}</td><td>{_fmt(w.recall, '.1%')}</td>"
        f"<td>{_fmt(w.block_recall, '.1%')}</td><td>{w.flagged_legit}</td></tr>"
        for w in performance.windows
    )
    rows.append("</table>")
    rows += [f"<p>Note: {html.escape(note)}.</p>" for note in performance.notes]
    return "".join(rows)


def _histogram(name: str, reference: npt.ArrayLike, current: npt.ArrayLike) -> str:
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        return ""
    low, high = np.quantile(np.concatenate([ref, cur]), [0.005, 0.995])
    if not high > low:
        high = low + 1.0
    edges = np.linspace(low, high, BINS + 1)
    ref_share = np.histogram(np.clip(ref, low, high), edges)[0] / ref.size
    cur_share = np.histogram(np.clip(cur, low, high), edges)[0] / cur.size
    top = max(float(ref_share.max()), float(cur_share.max()), 1e-9)
    width = WIDTH / BINS
    bars = []
    for i, (r, c) in enumerate(zip(ref_share, cur_share, strict=True)):
        x = i * width
        for share, cls in ((r, "ref"), (c, "cur")):
            h = HEIGHT * float(share) / top
            bars.append(
                f"<rect class='{cls}' x='{x:.1f}' y='{HEIGHT - h:.1f}' "
                f"width='{width - 1:.1f}' height='{h:.1f}'/>"
            )
    return (
        f"<figure><figcaption>{html.escape(name)} ({low:.3g} to {high:.3g})</figcaption>"
        f"<svg width='{WIDTH}' height='{HEIGHT}' role='img' aria-label='{html.escape(name)}'>"
        f"{''.join(bars)}</svg></figure>"
    )


def _fmt(value: float | None, spec: str) -> str:
    return "" if value is None else format(value, spec)
