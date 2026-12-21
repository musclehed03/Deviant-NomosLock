#!/usr/bin/env python3
"""Checkpointing, resumable GTZAN tempo benchmark runner for Deviant NomosLock (`tempo_decision`).

Invokes `./target/release/examples/tempo_decision <wav_path>` on every track in
`tools/benchmark/data/manifest.csv`, writing one row per track (including
abstentions and corrupt-audio errors) to `tools/benchmark/results/gtzan_lumi.csv`.

Usage:
  python3 tools/benchmark/run_lumi.py
  python3 tools/benchmark/run_lumi.py --workers 8 --output tools/benchmark/results/gtzan_lumi.csv
  python3 tools/benchmark/run_lumi.py --tracks blues/blues.00000.wav jazz/jazz.00000.wav --output /tmp/spot.csv
"""

import argparse
import collections
import concurrent.futures
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "tools" / "benchmark" / "data" / "manifest.csv"
DEFAULT_OUTPUT = REPO_ROOT / "tools" / "benchmark" / "results" / "gtzan_lumi.csv"
DEFAULT_BEST_EFFORT_OUTPUT = (
    REPO_ROOT / "tools" / "benchmark" / "results" / "gtzan_lumi_best_effort.csv"
)
DEFAULT_FULL_TRACK_OUTPUT = (
    REPO_ROOT / "tools" / "benchmark" / "results" / "gtzan_lumi_fulltrack.csv"
)
DEFAULT_BINARY = REPO_ROOT / "target" / "release" / "examples" / "tempo_decision"

FIELDNAMES = ["file", "genre", "stated_bpm", "estimated_bpm", "status", "runtime_s"]
LOCKED_RE = re.compile(r"median locked ([0-9]+(?:\.[0-9]+)?) BPM")
BEST_EFFORT_RE = re.compile(r"best-effort ([0-9]+(?:\.[0-9]+)?) BPM")
NO_LOCK_RE = re.compile(r"NO LOCK at any point")
FULL_TRACK_LOCKED_RE = re.compile(r"full-track locked ([0-9]+(?:\.[0-9]+)?) BPM")
FULL_TRACK_NO_LOCK_RE = re.compile(r"full-track NO LOCK")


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


def eval_track(
    binary: str,
    rec: Dict[str, str],
    best_effort: bool = False,
    full_track: bool = False,
) -> Dict[str, str]:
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

    if full_track:
        cmd = [binary, "--full-track", wav_path]
    elif best_effort:
        cmd = [binary, "--best-effort", wav_path]
    else:
        cmd = [binary, wav_path]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0

    if res.returncode != 0:
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": "",
            "status": "error",
            "runtime_s": f"{dt:.4f}",
        }

    stdout = res.stdout.strip()
    if full_track:
        m_ft = FULL_TRACK_LOCKED_RE.search(stdout)
        if m_ft:
            return {
                "file": file_id,
                "genre": genre,
                "stated_bpm": stated_bpm,
                "estimated_bpm": f"{float(m_ft.group(1)):.4f}",
                "status": "locked",
                "runtime_s": f"{dt:.4f}",
            }
        if FULL_TRACK_NO_LOCK_RE.search(stdout):
            return {
                "file": file_id,
                "genre": genre,
                "stated_bpm": stated_bpm,
                "estimated_bpm": "",
                "status": "abstain",
                "runtime_s": f"{dt:.4f}",
            }
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": "",
            "status": "error",
            "runtime_s": f"{dt:.4f}",
        }

    m_lock = LOCKED_RE.search(stdout)
    if m_lock:
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": f"{float(m_lock.group(1)):.4f}",
            "status": "locked",
            "runtime_s": f"{dt:.4f}",
        }
    if best_effort:
        m_be = BEST_EFFORT_RE.search(stdout)
        if m_be:
            return {
                "file": file_id,
                "genre": genre,
                "stated_bpm": stated_bpm,
                "estimated_bpm": f"{float(m_be.group(1)):.4f}",
                "status": "locked",
                "runtime_s": f"{dt:.4f}",
            }
    if NO_LOCK_RE.search(stdout):
        return {
            "file": file_id,
            "genre": genre,
            "stated_bpm": stated_bpm,
            "estimated_bpm": "",
            "status": "abstain",
            "runtime_s": f"{dt:.4f}",
        }

    return {
        "file": file_id,
        "genre": genre,
        "stated_bpm": stated_bpm,
        "estimated_bpm": "",
        "status": "error",
        "runtime_s": f"{dt:.4f}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NomosLock tempo_decision on GTZAN manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument(
        "--best-effort",
        action="store_true",
        help="Enable tempo_decision --best-effort readout when strict abstains.",
    )
    parser.add_argument(
        "--full-track",
        action="store_true",
        help="Enable tempo_decision --full-track two-pass + full-record DP offline analysis.",
    )
    parser.add_argument("--tracks", nargs="*", help="Optional subset of manifest `file` IDs to run.")
    args = parser.parse_args()

    if args.best_effort and args.full_track:
        print("ERROR: --best-effort and --full-track are mutually exclusive.", file=sys.stderr)
        return 2

    if args.output is None:
        if args.full_track:
            args.output = DEFAULT_FULL_TRACK_OUTPUT
        elif args.best_effort:
            args.output = DEFAULT_BEST_EFFORT_OUTPUT
        else:
            args.output = DEFAULT_OUTPUT

    if not args.binary.exists():
        print(f"ERROR: NomosLock binary not found: {args.binary}", file=sys.stderr)
        print("Build it with: cargo build --release --example tempo_decision", file=sys.stderr)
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

    print(
        f"[nomoslock] manifest={len(manifest_rows)} already_done={len(completed)} "
        f"pending={len(pending)} workers={args.workers} binary={args.binary}",
        flush=True,
    )
    if not pending:
        print("[nomoslock] Nothing to do; output already complete.")
        return 0

    write_header = not args.output.exists() or args.output.stat().st_size == 0
    done_count = 0
    t_start = time.perf_counter()

    with open(args.output, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
            f.flush()

        binary_str = str(args.binary)
        max_in_flight = max(1, args.workers * 2)
        queue: collections.deque = collections.deque()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            it = iter(pending)
            # Fill initial window
            for _ in range(max_in_flight):
                rec = next(it, None)
                if rec is None:
                    break
                queue.append(
                    pool.submit(eval_track, binary_str, rec, args.best_effort, args.full_track)
                )

            while queue:
                fut = queue.popleft()
                row = fut.result()
                writer.writerow(row)
                f.flush()
                done_count += 1
                if done_count % 100 == 0 or done_count == len(pending):
                    elapsed = time.perf_counter() - t_start
                    print(
                        f"[nomoslock] {done_count}/{len(pending)} done ({elapsed:.1f}s wall)",
                        flush=True,
                    )
                nxt = next(it, None)
                if nxt is not None:
                    queue.append(
                        pool.submit(
                            eval_track, binary_str, nxt, args.best_effort, args.full_track
                        )
                    )

    print(f"[nomoslock] Finished {done_count} tracks -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
