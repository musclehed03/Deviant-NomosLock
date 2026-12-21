#!/usr/bin/env python3
"""Generate verified Markdown summary tables and reconciliation checks from GTZAN CSVs."""

import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scorer import (
    AggregateMetrics,
    TrackResult,
    TrackVerdict,
    aggregate,
    aggregate_by_genre,
    load_results_csv,
    worst_disagreements,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "tools" / "benchmark" / "results"
PREPARE_REPORT = REPO_ROOT / "tools" / "benchmark" / "data" / "prepare_report.json"

SYSTEMS = [
    ("NomosLock (`tempo_decision`)", "gtzan_lumi.csv"),
    ("librosa 1.0.1", "gtzan_librosa.csv"),
    ("aubio 0.4.9", "gtzan_aubio.csv"),
]


def summarize() -> None:
    loaded: Dict[str, Tuple[List[TrackResult], AggregateMetrics, List[TrackVerdict]]] = {}
    file_sets: Dict[str, List[str]] = {}

    for label, fname in SYSTEMS:
        p = RESULTS_DIR / fname
        rows = load_results_csv(str(p))
        metrics, verdicts = aggregate(rows)
        loaded[label] = (rows, metrics, verdicts)
        file_sets[label] = [r.file for r in rows]

    # Reconciliation check
    print("=== RECONCILIATION ===")
    for label, (rows, m, _) in loaded.items():
        status_counts: Dict[str, int] = {}
        for r in rows:
            status_counts[r.status] = status_counts.get(r.status, 0) + 1
        print(
            f"{label}: rows={len(rows)} unique_files={len(set(r.file for r in rows))} "
            f"scorable={m.total_scorable} answered={m.answered} abstained={m.abstained} "
            f"statuses={status_counts}"
        )
    ref_files = list(file_sets.values())[0]
    all_identical = all(fl == ref_files for fl in file_sets.values())
    print(f"Identical file list & order across all 3 CSVs: {all_identical}")

    print("\n=== MAIN SUMMARY TABLE ===")
    print("| System | Scoring Scope | Scorable | Answered | Abstained | Acc1 (±4%) | Acc2 (±4% octave/3x) | MAPE (answered) | Median APE | Mean Runtime/Track |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, (_, m, _) in loaded.items():
        if m.abstained > 0:
            print(
                f"| {label} | **All scorable (abstentions = miss)** | {m.total_scorable} | {m.answered} | {m.abstained} | "
                f"**{m.acc1_all:.2f}%** ({m.acc1_hits}/{m.total_scorable}) | "
                f"**{m.acc2_all:.2f}%** ({m.acc2_hits}/{m.total_scorable}) | "
                f"— | — | {m.mean_runtime_s:.3f}s |"
            )
            print(
                f"| {label} | **Answered only (excl. abstentions)** | {m.total_scorable} | {m.answered} | {m.abstained} | "
                f"**{m.acc1_answered:.2f}%** ({m.acc1_hits}/{m.answered}) | "
                f"**{m.acc2_answered:.2f}%** ({m.acc2_hits}/{m.answered}) | "
                f"{m.mape_answered:.2f}% | {m.median_ape_answered:.2f}% | {m.mean_runtime_s:.3f}s |"
            )
        else:
            print(
                f"| {label} | All scorable (no abstentions) | {m.total_scorable} | {m.answered} | {m.abstained} | "
                f"**{m.acc1_all:.2f}%** ({m.acc1_hits}/{m.total_scorable}) | "
                f"**{m.acc2_all:.2f}%** ({m.acc2_hits}/{m.total_scorable}) | "
                f"{m.mape_answered:.2f}% | {m.median_ape_answered:.2f}% | {m.mean_runtime_s:.3f}s |"
            )

    print("\n=== PER-GENRE BREAKDOWN ===")
    by_genre = {label: aggregate_by_genre(rows) for label, (rows, _, _) in loaded.items()}
    genres = sorted(next(iter(by_genre.values())).keys())
    print(
        "| Genre | N | NomosLock Ans | NomosLock Acc1 (All / Ans) | NomosLock Acc2 (All / Ans) | "
        "librosa Acc1 | librosa Acc2 | aubio Acc1 (All / Ans) | aubio Acc2 (All / Ans) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    l_label, lib_label, aub_label = [s[0] for s in SYSTEMS]
    for g in genres:
        lm = by_genre[l_label][g]
        bm = by_genre[lib_label][g]
        am = by_genre[aub_label][g]
        aub_a1 = f"{am.acc1_all:.1f}%" if am.abstained == 0 else f"{am.acc1_all:.1f}% / {am.acc1_answered:.1f}%"
        aub_a2 = f"{am.acc2_all:.1f}%" if am.abstained == 0 else f"{am.acc2_all:.1f}% / {am.acc2_answered:.1f}%"
        print(
            f"| {g} | {lm.total_scorable} | {lm.answered}/{lm.total_scorable} | "
            f"{lm.acc1_all:.1f}% / {lm.acc1_answered:.1f}% | "
            f"{lm.acc2_all:.1f}% / {lm.acc2_answered:.1f}% | "
            f"{bm.acc1_all:.1f}% | {bm.acc2_all:.1f}% | "
            f"{aub_a1} | {aub_a2} |"
        )

    for label, (_, _, verdicts) in loaded.items():
        print(f"\n=== WORST-20 DISAGREEMENTS: {label} ===")
        print("| # | Track | Genre | Stated BPM | Estimated BPM | Exact Abs % Err | Acc2 Hit? | Ratio (est/ref) |")
        print("|---:|---|---|---:|---:|---:|:---:|---:|")
        for idx, v in enumerate(worst_disagreements(verdicts, 20), 1):
            assert v.estimated_bpm is not None and v.abs_pct_error is not None
            ratio = v.estimated_bpm / v.stated_bpm
            print(
                f"| {idx} | `{v.file}` | {v.genre} | {v.stated_bpm:.2f} | {v.estimated_bpm:.2f} | "
                f"{v.abs_pct_error:.1f}% | {'yes' if v.acc2 else 'no'} | {ratio:.2f}x |"
            )


if __name__ == "__main__":
    summarize()
