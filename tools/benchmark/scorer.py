#!/usr/bin/env python3
"""Gouyon et al. (2006) tempo benchmark scorer for Deviant NomosLock.

Metrics:
  - Accuracy1 (Acc1): |est - ref| / ref <= 0.04 (exact metrical level).
  - Accuracy2 (Acc2): exists m in {1, 2, 1/2, 3, 1/3} such that
    |est - m * ref| / (m * ref) <= 0.04.
  - MAPE (mean absolute percentage error) over answered tracks, at exact level.

Abstention discipline:
  - Every system is scored BOTH ways when abstentions occur:
      (a) over answered tracks only (excluding abstentions), AND
      (b) over all scorable tracks (counting abstentions as misses).
"""

import csv
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

TOLERANCE = 0.04
ACC2_FACTORS = (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0)


@dataclass(frozen=True)
class TrackResult:
    file: str
    genre: str
    stated_bpm: Optional[float]
    estimated_bpm: Optional[float]
    status: str  # "locked", "abstain", "error"
    runtime_s: float


@dataclass(frozen=True)
class TrackVerdict:
    file: str
    genre: str
    stated_bpm: float
    estimated_bpm: Optional[float]
    answered: bool
    acc1: bool
    acc2: bool
    abs_pct_error: Optional[float]
    acc2_abs_pct_error: Optional[float]


@dataclass(frozen=True)
class AggregateMetrics:
    total_rows: int
    total_scorable: int
    unannotated: int
    errored: int
    answered: int
    abstained: int
    acc1_hits: int
    acc2_hits: int
    # All-tracks scoring (abstentions counted as misses)
    acc1_all: float
    acc2_all: float
    # Answered-only scoring (excluding abstentions)
    acc1_answered: float
    acc2_answered: float
    mape_answered: float
    median_ape_answered: float
    total_runtime_s: float
    mean_runtime_s: float


def is_acc1(estimated: Optional[float], stated: float, tol: float = TOLERANCE) -> bool:
    """True iff `estimated` is within ±tol (default 4%) of `stated`."""
    if estimated is None or stated <= 0.0 or not math.isfinite(estimated):
        return False
    return abs(estimated - stated) / stated <= tol


def is_acc2(estimated: Optional[float], stated: float, tol: float = TOLERANCE) -> bool:
    """True iff `estimated` is within ±tol of m * stated for m in {1, 2, 1/2, 3, 1/3}."""
    if estimated is None or stated <= 0.0 or not math.isfinite(estimated):
        return False
    for factor in ACC2_FACTORS:
        target = stated * factor
        if abs(estimated - target) / target <= tol:
            return True
    return False


def abs_pct_error(estimated: float, stated: float) -> float:
    """Absolute percentage error (in percent, e.g. 4.0 for 4%) at exact metrical level."""
    return 100.0 * abs(estimated - stated) / stated


def min_acc2_abs_pct_error(estimated: float, stated: float) -> float:
    """Minimum absolute percentage error across Acc2 factors {1, 2, 1/2, 3, 1/3}."""
    return min(100.0 * abs(estimated - stated * f) / (stated * f) for f in ACC2_FACTORS)


def score_track(row: TrackResult, tol: float = TOLERANCE) -> Optional[TrackVerdict]:
    """Score a single track row.

    Returns None if `stated_bpm` is missing/invalid or `status == "error"`
    (e.g. corrupt/unreadable source audio). Abstentions (`status == "abstain"`)
    ARE scored (answered=False, acc1=False, acc2=False).
    """
    if row.stated_bpm is None or row.stated_bpm <= 0.0:
        return None
    if row.status == "error":
        return None
    answered = (
        row.status == "locked"
        and row.estimated_bpm is not None
        and math.isfinite(row.estimated_bpm)
        and row.estimated_bpm > 0.0
    )
    est = row.estimated_bpm if answered else None
    a1 = is_acc1(est, row.stated_bpm, tol=tol)
    a2 = is_acc2(est, row.stated_bpm, tol=tol)
    ape = abs_pct_error(est, row.stated_bpm) if est is not None else None
    a2_ape = min_acc2_abs_pct_error(est, row.stated_bpm) if est is not None else None
    return TrackVerdict(
        file=row.file,
        genre=row.genre,
        stated_bpm=row.stated_bpm,
        estimated_bpm=est,
        answered=answered,
        acc1=a1,
        acc2=a2,
        abs_pct_error=ape,
        acc2_abs_pct_error=a2_ape,
    )


def aggregate(rows: List[TrackResult], tol: float = TOLERANCE) -> Tuple[AggregateMetrics, List[TrackVerdict]]:
    """Aggregate Gouyon et al. metrics over a list of TrackResult rows."""
    verdicts: List[TrackVerdict] = []
    total_runtime = 0.0
    unannotated = 0
    errored = 0
    for r in rows:
        total_runtime += r.runtime_s
        if r.status == "error":
            errored += 1
        elif r.stated_bpm is None or r.stated_bpm <= 0.0:
            unannotated += 1
        v = score_track(r, tol=tol)
        if v is not None:
            verdicts.append(v)

    total = len(verdicts)
    answered_list = [v for v in verdicts if v.answered]
    answered = len(answered_list)
    abstained = total - answered
    acc1_hits = sum(1 for v in verdicts if v.acc1)
    acc2_hits = sum(1 for v in verdicts if v.acc2)

    acc1_all = (100.0 * acc1_hits / total) if total > 0 else 0.0
    acc2_all = (100.0 * acc2_hits / total) if total > 0 else 0.0
    acc1_ans = (100.0 * acc1_hits / answered) if answered > 0 else 0.0
    acc2_ans = (100.0 * acc2_hits / answered) if answered > 0 else 0.0

    apes = sorted(v.abs_pct_error for v in answered_list if v.abs_pct_error is not None)
    mape = (sum(apes) / len(apes)) if apes else 0.0
    med_ape = apes[len(apes) // 2] if apes else 0.0
    valid_rt_count = max(1, len(rows) - errored)
    mean_rt = (total_runtime / valid_rt_count) if rows else 0.0

    metrics = AggregateMetrics(
        total_rows=len(rows),
        total_scorable=total,
        unannotated=unannotated,
        errored=errored,
        answered=answered,
        abstained=abstained,
        acc1_hits=acc1_hits,
        acc2_hits=acc2_hits,
        acc1_all=acc1_all,
        acc2_all=acc2_all,
        acc1_answered=acc1_ans,
        acc2_answered=acc2_ans,
        mape_answered=mape,
        median_ape_answered=med_ape,
        total_runtime_s=total_runtime,
        mean_runtime_s=mean_rt,
    )
    return metrics, verdicts


def aggregate_by_genre(
    rows: List[TrackResult], tol: float = TOLERANCE
) -> Dict[str, AggregateMetrics]:
    """Compute per-genre aggregate metrics sorted alphabetically by genre."""
    grouped: Dict[str, List[TrackResult]] = {}
    for r in rows:
        grouped.setdefault(r.genre, []).append(r)
    out: Dict[str, AggregateMetrics] = {}
    for g in sorted(grouped.keys()):
        out[g], _ = aggregate(grouped[g], tol=tol)
    return out


def worst_disagreements(verdicts: List[TrackVerdict], n: int = 20) -> List[TrackVerdict]:
    """Return the `n` answered tracks with the largest exact-level abs % error."""
    answered = [v for v in verdicts if v.answered and v.abs_pct_error is not None]
    answered.sort(key=lambda v: v.abs_pct_error if v.abs_pct_error is not None else -1.0, reverse=True)
    return answered[:n]


def load_results_csv(path: str) -> List[TrackResult]:
    """Load runner output CSV (`file,genre,stated_bpm,estimated_bpm,status,runtime_s`)."""
    rows: List[TrackResult] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            stated_s = (rec.get("stated_bpm") or "").strip()
            est_s = (rec.get("estimated_bpm") or "").strip()
            rt_s = (rec.get("runtime_s") or "0").strip()
            rows.append(
                TrackResult(
                    file=rec["file"].strip(),
                    genre=rec["genre"].strip(),
                    stated_bpm=float(stated_s) if stated_s else None,
                    estimated_bpm=float(est_s) if est_s else None,
                    status=rec["status"].strip(),
                    runtime_s=float(rt_s) if rt_s else 0.0,
                )
            )
    return rows


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: scorer.py <results.csv> [<results2.csv> ...]")
        sys.exit(2)
    for csv_path in sys.argv[1:]:
        rows = load_results_csv(csv_path)
        m, _ = aggregate(rows)
        print(
            f"{csv_path}: total={m.total_scorable} answered={m.answered} "
            f"abstained={m.abstained} | "
            f"ALL: Acc1={m.acc1_all:.2f}% Acc2={m.acc2_all:.2f}% | "
            f"ANS: Acc1={m.acc1_answered:.2f}% Acc2={m.acc2_answered:.2f}% "
            f"MAPE={m.mape_answered:.2f}% | mean_rt={m.mean_runtime_s:.3f}s"
        )
