#!/usr/bin/env python3
"""Fetch and prepare the GTZAN tempo benchmark dataset (Marchand & Peeters annotations).

Sources:
  - Audio (GTZAN 1,000 x 30s excerpts, Marsyas mirror on Hugging Face):
      https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz
  - Corrected tempo annotations (Marchand & Peeters, GTZAN-Rhythm v2):
      https://github.com/TempoBeatDownbeat/gtzan_tempo_beat/archive/refs/heads/main.zip

Disk-friendly pipeline:
  Streams the remote tar.gz archive through curl -> Python tarfile (r|gz) and
  converts each audio member on the fly to 44.1 kHz mono 16-bit PCM WAV via
  ffmpeg, never keeping both the raw archive and raw 22.05 kHz WAVs on disk.

Outputs (all under gitignored tools/benchmark/data/):
  - tools/benchmark/data/annotations/          (extracted Marchand & Peeters repo)
  - tools/benchmark/data/wav44k/<genre>/*.wav  (44.1 kHz mono 16-bit PCM WAVs)
  - tools/benchmark/data/manifest.csv          (canonical 1,000-row track manifest)
  - tools/benchmark/data/prepare_report.json   (reconciliation & orphan report)
"""

import argparse
import concurrent.futures
import csv
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

GTZAN_AUDIO_URL = (
    "https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz"
)
GTZAN_ANNOT_URL = (
    "https://github.com/TempoBeatDownbeat/gtzan_tempo_beat/archive/refs/heads/main.zip"
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "tools" / "benchmark" / "data"
ANNOT_DIR = DATA_DIR / "annotations"
WAV_DIR = DATA_DIR / "wav44k"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
REPORT_PATH = DATA_DIR / "prepare_report.json"

BPM_FILENAME_RE = re.compile(r"^gtzan_([a-z]+)_(\d{5})\.bpm$")
AUDIO_MEMBER_RE = re.compile(r"(?:^|/)([a-z]+)/([a-z]+\.\d{5})\.(wav|au)$")


def fetch_annotations(force: bool = False) -> Dict[str, Tuple[Optional[float], str]]:
    """Download and parse Marchand & Peeters .bpm tempo annotations.

    Returns mapping: track_id (e.g. 'blues/blues.00000.wav') -> (bpm_or_none, raw_text)
    """
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = ANNOT_DIR / "gtzan_tempo_beat.zip"
    extract_root = ANNOT_DIR / "gtzan_tempo_beat-main"

    if force or not (extract_root / "tempo").is_dir():
        print(f"[fetch] Downloading Marchand & Peeters annotations from {GTZAN_ANNOT_URL}")
        urllib.request.urlretrieve(GTZAN_ANNOT_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ANNOT_DIR)
        zip_path.unlink(missing_ok=True)

    tempo_dir = extract_root / "tempo"
    if not tempo_dir.is_dir():
        raise RuntimeError(f"Expected tempo/ directory under {extract_root}")

    annotations: Dict[str, Tuple[Optional[float], str]] = {}
    for bpm_file in sorted(tempo_dir.glob("*.bpm")):
        m = BPM_FILENAME_RE.match(bpm_file.name)
        if not m:
            print(f"[warn] Unrecognized annotation filename: {bpm_file.name}", file=sys.stderr)
            continue
        genre, num = m.group(1), m.group(2)
        track_id = f"{genre}/{genre}.{num}.wav"
        raw = bpm_file.read_text(encoding="utf-8").strip()
        try:
            val = float(raw.split()[0])
            bpm = val if val > 0.0 else None
        except (ValueError, IndexError):
            bpm = None
        annotations[track_id] = (bpm, raw)

    print(f"[annot] Loaded {len(annotations)} .bpm annotation files from {tempo_dir}")
    return annotations


def convert_bytes_to_wav44k(
    track_id: str, raw_bytes: bytes, ext: str, out_path: Path, force: bool = False
) -> Tuple[str, str, str]:
    """Convert raw audio bytes to 44.1 kHz mono 16-bit PCM WAV using ffmpeg.

    Returns (track_id, status, detail) where status is 'ok' or 'corrupt'.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not force and out_path.exists() and out_path.stat().st_size > 44:
        try:
            with wave.open(str(out_path), "rb") as wf:
                if wf.getframerate() == 44100 and wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getnframes() > 0:
                    return (track_id, "ok", "cached")
        except wave.Error:
            pass

    if len(raw_bytes) < 64:
        out_path.unlink(missing_ok=True)
        return (track_id, "corrupt", f"raw audio too small ({len(raw_bytes)} bytes)")

    tmp_in = None
    tmp_out = out_path.with_suffix(".tmp.wav")
    try:
        with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_in = Path(tf.name)

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_in),
            "-ar",
            "44100",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size <= 44:
            tmp_out.unlink(missing_ok=True)
            out_path.unlink(missing_ok=True)
            err = (res.stderr or "").strip().replace("\n", " | ")[:200]
            return (track_id, "corrupt", f"ffmpeg rc={res.returncode}: {err}")

        with wave.open(str(tmp_out), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nframes = wf.getnframes()
            if sr != 44100 or ch != 1 or sw != 2 or nframes == 0:
                tmp_out.unlink(missing_ok=True)
                out_path.unlink(missing_ok=True)
                return (track_id, "corrupt", f"bad wav format sr={sr} ch={ch} sw={sw} n={nframes}")

        os.replace(tmp_out, out_path)
        return (track_id, "ok", f"{nframes / sr:.2f}s")
    except Exception as exc:
        tmp_out.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
        return (track_id, "corrupt", f"exception: {exc}")
    finally:
        if tmp_in is not None:
            tmp_in.unlink(missing_ok=True)


def stream_and_convert_audio(
    workers: int = 8, force: bool = False
) -> Dict[str, Tuple[str, str]]:
    """Stream GTZAN tar.gz from Hugging Face and convert each audio file on the fly."""
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Tuple[str, str]] = {}

    # Check if already complete (999+ valid wavs and manifest present) unless forced
    if not force and MANIFEST_PATH.exists():
        existing_ok = 0
        existing_rows = 0
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                existing_rows += 1
                if rec["audio_status"] == "ok" and Path(rec["wav_path"]).exists():
                    existing_ok += 1
        if existing_rows == 1000 and existing_ok >= 999:
            print(f"[audio] Already prepared ({existing_ok}/{existing_rows} valid WAVs); skipping download. Use --force to redo.")
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                for rec in csv.DictReader(f):
                    results[rec["file"]] = (rec["audio_status"], "existing")
            return results

    print(f"[fetch] Streaming GTZAN audio archive from {GTZAN_AUDIO_URL} (workers={workers})")
    curl_cmd = ["curl", "-fSL", "--retry", "3", "--retry-delay", "2", GTZAN_AUDIO_URL]
    proc = subprocess.Popen(curl_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    futures: List[concurrent.futures.Future] = []
    max_in_flight = workers * 2
    seen = 0

    def drain_some(pending: List[concurrent.futures.Future], target_len: int) -> None:
        while len(pending) > target_len:
            done, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                pending.remove(fut)
                tid, status, detail = fut.result()
                results[tid] = (status, detail)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    m = AUDIO_MEMBER_RE.search(member.name)
                    if not m:
                        continue
                    genre, stem, ext = m.group(1), m.group(2), m.group(3)
                    track_id = f"{genre}/{stem}.wav"
                    out_path = WAV_DIR / genre / f"{stem}.wav"
                    extracted = tf.extractfile(member)
                    raw_bytes = extracted.read() if extracted is not None else b""
                    seen += 1
                    fut = pool.submit(
                        convert_bytes_to_wav44k, track_id, raw_bytes, ext, out_path, force
                    )
                    futures.append(fut)
                    if len(futures) >= max_in_flight:
                        drain_some(futures, workers)
                    if seen % 100 == 0:
                        print(f"[audio] Streamed {seen} archive files...", flush=True)
        finally:
            drain_some(futures, 0)
            proc.stdout.close()
            stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"curl failed (rc={rc}): {stderr_txt.strip()}")

    ok_count = sum(1 for st, _ in results.values() if st == "ok")
    corrupt_count = sum(1 for st, _ in results.values() if st != "ok")
    print(f"[audio] Finished streaming {seen} files: {ok_count} valid 44.1kHz WAVs, {corrupt_count} corrupt.")
    return results


def reconcile_and_write(
    annotations: Dict[str, Tuple[Optional[float], str]],
    audio_results: Dict[str, Tuple[str, str]],
) -> dict:
    """Reconcile audio files vs annotations, write manifest.csv and prepare_report.json."""
    all_tracks = sorted(set(audio_results.keys()) | set(annotations.keys()))

    audio_without_annot: List[str] = []
    annot_without_audio: List[str] = []
    corrupt_audio: List[Dict[str, str]] = []
    zero_or_invalid_annot: List[Dict[str, str]] = []
    matched_scorable = 0
    rows_out: List[dict] = []

    for tid in all_tracks:
        genre = tid.split("/")[0]
        wav_path = WAV_DIR / tid
        audio_status, audio_detail = audio_results.get(tid, ("missing", "not in archive"))
        annot_entry = annotations.get(tid)

        if tid not in annotations:
            audio_without_annot.append(tid)
            annot_status = "missing"
            stated_bpm_str = ""
        else:
            bpm_val, raw_txt = annot_entry
            if bpm_val is None:
                zero_or_invalid_annot.append({"file": tid, "raw": raw_txt})
                annot_status = "non_positive"
                stated_bpm_str = ""
            else:
                annot_status = "ok"
                stated_bpm_str = f"{bpm_val:.6f}".rstrip("0").rstrip(".")

        if tid not in audio_results:
            annot_without_audio.append(tid)
        elif audio_status != "ok":
            corrupt_audio.append({"file": tid, "status": audio_status, "detail": audio_detail})

        if audio_status == "ok" and annot_status == "ok":
            matched_scorable += 1

        rows_out.append(
            {
                "file": tid,
                "genre": genre,
                "wav_path": str(wav_path),
                "stated_bpm": stated_bpm_str,
                "audio_status": audio_status,
                "annotation_status": annot_status,
            }
        )

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file", "genre", "wav_path", "stated_bpm", "audio_status", "annotation_status"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    genre_counts: Dict[str, Dict[str, int]] = {}
    for r in rows_out:
        g = genre_counts.setdefault(r["genre"], {"total": 0, "audio_ok": 0, "scorable": 0})
        g["total"] += 1
        if r["audio_status"] == "ok":
            g["audio_ok"] += 1
        if r["audio_status"] == "ok" and r["annotation_status"] == "ok":
            g["scorable"] += 1

    report = {
        "audio_source": GTZAN_AUDIO_URL,
        "annotation_source": GTZAN_ANNOT_URL,
        "total_manifest_rows": len(rows_out),
        "total_audio_in_archive": len(audio_results),
        "valid_wav44k_count": sum(1 for st, _ in audio_results.values() if st == "ok"),
        "corrupt_audio_count": len(corrupt_audio),
        "corrupt_audio": corrupt_audio,
        "total_annotation_files": len(annotations),
        "non_positive_annotations": zero_or_invalid_annot,
        "audio_without_annotation": audio_without_annot,
        "annotation_without_audio": annot_without_audio,
        "matched_scorable_tracks": matched_scorable,
        "per_genre": genre_counts,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch & prepare GTZAN tempo benchmark data.")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--force", action="store_true", help="Re-download and re-convert everything.")
    args = parser.parse_args()

    annotations = fetch_annotations(force=args.force)
    audio_results = stream_and_convert_audio(workers=args.workers, force=args.force)
    report = reconcile_and_write(annotations, audio_results)

    print("\n=== GTZAN Preparation Summary ===")
    print(f"Manifest rows:            {report['total_manifest_rows']}")
    print(f"Archive audio files:      {report['total_audio_in_archive']}")
    print(f"Valid 44.1kHz mono WAVs:  {report['valid_wav44k_count']}")
    print(f"Corrupt audio files:      {report['corrupt_audio_count']} -> {report['corrupt_audio']}")
    print(f"Annotation .bpm files:    {report['total_annotation_files']}")
    print(f"Non-positive annotations: {len(report['non_positive_annotations'])} -> {report['non_positive_annotations']}")
    print(f"Audio w/o annotation:     {report['audio_without_annotation']}")
    print(f"Annotation w/o audio:     {report['annotation_without_audio']}")
    print(f"Matched scorable tracks:  {report['matched_scorable_tracks']}")
    print(f"Manifest written to:      {MANIFEST_PATH}")
    print(f"Report written to:        {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
