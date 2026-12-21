#!/usr/bin/env python3
"""Checkpointing, resumable GTZAN tempo benchmark runner for aubio.

Uses the exact Dec 19 cross-check call pattern:
    src = aubio.source(wav_path, 0, 512)
    o = aubio.tempo("default", 1024, 512, src.samplerate)
    ... collect beat times o.get_last_s() ...
    bpm = float(np.median(60.0 / np.diff(beats)))

Run with ~/nomoslock-venv/bin/python3:
    ~/nomoslock-venv/bin/python3 tools/benchmark/run_aubio.py --workers 8
"""

import argparse
import collections
import concurrent.futures
import csv
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Set

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "tools" / "benchmark" / "data" / "manifest.csv"
DEFAULT_OUTPUT = REPO_ROOT / "tools" / "benchmark" / "results" / "gtzan_aubio.csv"
FIELDNAMES = ["file", "genre", "stated_bpm", "estimated_bpm", "status", "runtime_s"]


def _worker_init() -> None:
    global _aubio, _np
    import aubio  # type: ignore
    import numpy as np

    _aubio = aubio
    _np = np


def eval_track(rec: Dict[str, str]) -> Dict[str, str]:
    file_id = rec["file"]
    genre = rec["genre"]
    stated_bpm = rec["stated_bpm"]
    wav_path = rec["wav_path"]
    audio_status = rec["audio_status"]

    if audio_status != "ok" or not Path(wav_path).exists():
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": "",
            "status": "error",
            "runtime_s": "0.0000",
        }

    t0 = time.perf_counter()
    try:
        hop_s = 512
        win_s = 1024
        src = _aubio.source(wav_path, 0, hop_s)
        o = _aubio.tempo("default", win_s, hop_s, src.samplerate)
        beats: List[float] = []
        while True:
            samples, read = src()
            if o(samples):
                beats.append(float(o.get_last_s()))
            if read < hop_s:
                break
        dt = time.perf_counter() - t0
        if len(beats) >= 2:
            diffs = _np.diff(beats)
            diffs = diffs[diffs > 0.0]
            if len(diffs) > 0:
                bpm = float(_np.median(60.0 / diffs))
                if math.isfinite(bpm) and bpm > 0.0:
                    return {
                        "file": file_id,
                        "genre": genre,
                        "stated_bpm": stated_bpm,
                        "estimated_bpm": f"{bpm:.4f}",
                        "status": "locked",
                        "runtime_s": f"{dt:.4f}",
                    }
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": "",
            "status": "abstain",
            "runtime_s": f"{dt:.4f}",
        }
    except Exception:
        dt = time.perf_counter() - t0
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": "",
            "status": "error",
            "runtime_s": f"{dt:.4f}",
        }


def load_completed(output_path: Path) -> Set[str]:
    if not output_path.exists():
        return set()
    completed: Set[str] = set()
    with open(output_path, "r", newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            fid = (rec.get("file") or "").strip()
            if fid:
                completed.add(fid)
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description="Run aubio tempo estimator on GTZAN manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--tracks", nargs="*", help="Optional subset of manifest `file` IDs.")
    args = parser.parse_args()

    try:
        import aubio  # type: ignore
    except ImportError as exc:
        print(f"ERROR: aubio not available in {sys.executable}: {exc}", file=sys.stderr)
        return 2

    if not args.manifest.exists():
        print(f"ERROR: Manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    with open(args.manifest, "r", newline="", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    if args.tracks:
        wanted = set(args.tracks)
        manifest_rows = [r for r in manifest_rows if r["file"] in wanted]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(args.output)
    pending = [r for r in manifest_rows if r["file"] not in completed]

    aubio_ver = getattr(aubio, "version", getattr(aubio, "__version__", "unknown"))
    print(
        f"[aubio {aubio_ver}] manifest={len(manifest_rows)} "
        f"already_done={len(completed)} pending={len(pending)} workers={args.workers}",
        flush=True,
    )
    if not pending:
        print("[aubio] Nothing to do; output already complete.")
        return 0

    write_header = not args.output.exists() or args.output.stat().st_size == 0
    done_count = 0
    t_start = time.perf_counter()

    with open(args.output, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            f.flush()

        max_in_flight = max(1, args.workers * 2)
        queue: collections.deque = collections.deque()

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=_worker_init
        ) as pool:
            it = iter(pending)
            for _ in range(max_in_flight):
                rec = next(it, None)
                if rec is None:
                    break
                queue.append(pool.submit(eval_track, rec))

            while queue:
                fut = queue.popleft()
                row = fut.result()
                writer.writerow(row)
                f.flush()
                done_count += 1
                if done_count % 100 == 0 or done_count == len(pending):
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"[aubio] {done_count}/{len(pending)} done ({elapsed:.1f}s wall)",
                        flush=True,
                    )
                nxt = next(it, None)
                if nxt is not None:
                    queue.append(pool.submit(eval_track, nxt))

    print(f"[aubio] Finished {done_count} tracks -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
