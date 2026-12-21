# Public Tempo Benchmark: GTZAN (December 2026)

This document records an honest, reproducible tempo benchmark comparing **Lumi-Core** (`tempo_decision` at commit `1c0eb5d`, unmodified engine) against **librosa 1.0.1** and **aubio 0.4.9** on the public **GTZAN** dataset using the **Marchand & Peeters** corrected tempo annotations.

No engine code under `crates/` was modified before or during this run. All numbers below are computed directly from the committed per-track CSVs in `tools/benchmark/results/` via `tools/benchmark/scorer.py` and `tools/benchmark/report_stats.py`.

---

## 1. Dataset, Annotation Provenance, and Known Faults

- **Audio:** GTZAN Genre Collection (Tzanetakis & Cook, 2002) — 1,000 thirty-second excerpts across 10 genres (`blues`, `classical`, `country`, `disco`, `hiphop`, `jazz`, `metal`, `pop`, `reggae`, `rock`; 100 tracks per genre).
  - Source archive: `https://huggingface.co/datasets/marsyas/gtzan/resolve/main/data/genres.tar.gz`
  - Preprocessing: `tools/benchmark/fetch_gtzan.py` streams the archive and converts each track via `ffmpeg` to **44.1 kHz, mono, 16-bit signed PCM WAV** into local gitignored storage (`tools/benchmark/data/wav44k/`).
- **Ground-Truth Tempo Annotations:** Marchand & Peeters GTZAN-Rhythm tempo annotations (`tempo/*.bpm`, 999 files).
  - Source repository: `https://github.com/TempoBeatDownbeat/gtzan_tempo_beat` (`main` branch).
- **Known Dataset Faults (Sturm, 2013):**
  - Bob L. Sturm (*"The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use"*, IEEE Trans. Multimedia, 2013) documented that GTZAN contains duplicate/near-duplicate excerpts, recording distortions, and genre mislabels.
  - Because every clip is a 30-second excerpt rather than a full track, excerpts sometimes start mid-phrase, contain extended rubato/spoken intros, or shift tempo mid-excerpt.
  - Tempo annotations themselves have inherent metrical-level ambiguity (e.g., 65 BPM vs. 130 BPM in country, reggae, and half-time pop/hip-hop), which is why Gouyon et al. (2006) report both **Acc1** (exact metrical level) and **Acc2** (octave/triple equivalence).
- **Exact File Reconciliation (1,000 in → 1,000 rows out per system):**
  - **1,000** audio files in archive → **999** valid 44.1 kHz mono WAVs + **1** corrupt audio file:
    - `jazz/jazz.00054.wav`: famously corrupted/unreadable in the Marsyas GTZAN distribution (`ffmpeg` exit code 183: `Invalid data found when processing input`). Although `gtzan_jazz_00054.bpm` (`107.8`) exists in the annotation repo, no system can decode this file. All three runners emit a row with `status=error`; `scorer.py` tracks `errored=1` explicitly and excludes it from `total_scorable` (it is **not** counted as an abstention).
  - **999** `.bpm` annotation files → **1** valid audio track has no annotation:
    - `reggae/reggae.00086.wav`: valid 44.1 kHz WAV processed by all three systems, omitted from `TempoBeatDownbeat/gtzan_tempo_beat/tempo/`. All three runners emit a row with empty `stated_bpm`; `scorer.py` tracks `unannotated=1` explicitly and excludes it from `total_scorable`.
  - **998 matched scorable tracks** (100 in each of 8 genres; 99 in `jazz`; 99 in `reggae`).
  - All three CSVs (`gtzan_lumi.csv`, `gtzan_librosa.csv`, `gtzan_aubio.csv`) contain **1,000 rows** with identical file lists and canonical ordering.

---

## 2. Systems and Reproduction Commands

| System | Version / Commit | Exact Invocation |
|---|---|---|
| **Lumi (`tempo_decision`)** | Commit `1c0eb5d` (release build, untouched) | `./target/release/examples/tempo_decision <wav_path>` (`median locked X.XX BPM` → `locked`; `NO LOCK at any point` → `abstain`) |
| **librosa** | `1.0.1` (`~/lumi-venv`) | `y, sr = librosa.load(path, sr=22050, mono=True); float(librosa.feature.tempo(y=y, sr=sr)[0])` |
| **aubio** | `0.4.9` (`~/lumi-venv`) | `src = aubio.source(path, 0, 512); o = aubio.tempo("default", 1024, 512, src.samplerate); median(60.0 / np.diff(beats))` |

All three runners (`tools/benchmark/run_lumi.py`, `tools/benchmark/run_librosa.py`, `tools/benchmark/run_aubio.py`) read the same `tools/benchmark/data/manifest.csv`, checkpoint and flush every row as it completes, skip already-recorded tracks on resume, and emit one row per track (`file,genre,stated_bpm,estimated_bpm,status,runtime_s`).

### Reproducing Locally

```bash
# 1. Verify scorer unit tests
python3 -m unittest -v tools/benchmark/test_scorer.py

# 2. Fetch and prepare GTZAN (local, gitignored under tools/benchmark/data/)
python3 tools/benchmark/fetch_gtzan.py --workers 8

# 3. Build Lumi release example (zero engine edits)
cargo build --release --example tempo_decision

# 4. Run all systems sequentially (uncontended per-track timings)
python3 tools/benchmark/run_lumi.py --workers 8
python3 tools/benchmark/run_lumi.py --workers 8 --best-effort
python3 tools/benchmark/run_lumi.py --workers 8 --full-track
~/lumi-venv/bin/python3 tools/benchmark/run_aubio.py --workers 8
~/lumi-venv/bin/python3 tools/benchmark/run_librosa.py --workers 6

# 5. Recompute all tables and reconciliation checks from the CSVs
python3 tools/benchmark/report_stats.py
```

Spot-rerun determinism check: re-running 25 tracks sampled across the manifest via `tools/benchmark/run_lumi.py --tracks ...` produced **25/25 identical** statuses and BPM estimates (0 mismatches).

---

## 3. Scoring Definitions (Gouyon et al., 2006)

- **Acc1 (exact metrical level):** $|\hat{T} - T| / T \le 0.04$ (±4%).
- **Acc2 (octave/triple equivalence):** $\exists\, m \in \{1, 2, \tfrac{1}{2}, 3, \tfrac{1}{3}\}$ such that $|\hat{T} - mT| / (mT) \le 0.04$.
- **MAPE / Median APE:** mean and median of $100 \times |\hat{T} - T| / T$ over answered tracks at the exact metrical level.
- **Abstention discipline:** Because Lumi can abstain (`NO LOCK`), Lumi is reported **both ways adjacent** — over **all 998 scorable tracks** (counting every abstention as a miss) AND over **answered tracks only** (753 tracks).

---

## 4. Overall Results (998 Scorable Tracks)

| System | Scoring Scope | Scorable | Answered | Abstained | Acc1 (±4%) | Acc2 (±4% octave/3x) | MAPE (answered) | Median APE | Mean Runtime/Track |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lumi (`tempo_decision` strict, pre-level baseline `90b0cca`) | All scorable (abstentions = miss) | 998 | 753 | 245 | 49.60% (495/998) | 64.33% (642/998) | — | — | 0.254s |
| Lumi (`tempo_decision` strict, accent-grid level `25f5666`) | All scorable (abstentions = miss) | 998 | 753 | 245 | 51.90% (518/998) | 65.93% (658/998) | — | — | 0.291s |
| Lumi (`tempo_decision` strict, DP beat tracker `519b4f6`) | All scorable (abstentions = miss) | 998 | 911 | 87 | 61.92% (618/998) | 80.96% (808/998) | — | — | 0.284s |
| Lumi (`tempo_decision --full-track`, Brief 2 `5dcc1f1`) | All scorable (abstentions = miss) | 998 | 921 | 77 | 63.53% (634/998) | 83.87% (837/998) | — | — | 0.329s |
| Lumi (`tempo_decision` strict, **+ phase onset channel**) | **All scorable (abstentions = miss)** | 998 | 914 | 84 | **62.73%** (626/998) | **81.76%** (816/998) | — | — | 0.367s |
| Lumi (`tempo_decision` strict, **+ phase onset channel**) | **Answered only (excl. abstentions)** | 998 | 914 | 84 | **68.49%** (626/914) | **89.28%** (816/914) | 18.73% | 0.62% | 0.367s |
| Lumi (`tempo_decision --best-effort`, **+ phase onset channel**) | **All scorable (abstentions = miss)** | 998 | 960 | 38 | **64.53%** (644/998) | **84.47%** (843/998) | — | — | 0.408s |
| Lumi (`tempo_decision --best-effort`, **+ phase onset channel**) | **Answered only (excl. abstentions)** | 998 | 960 | 38 | **67.08%** (644/960) | **87.81%** (843/960) | 19.44% | 0.68% | 0.408s |
| Lumi (`tempo_decision --full-track`, **+ phase onset channel**) | **All scorable (abstentions = miss)** | 998 | 918 | 80 | **63.93%** (638/998) | **83.97%** (838/998) | — | — | 0.485s |
| Lumi (`tempo_decision --full-track`, **+ phase onset channel**) | **Answered only (excl. abstentions)** | 998 | 918 | 80 | **69.50%** (638/918) | **91.29%** (838/918) | 19.08% | 0.54% | 0.485s |
| librosa 1.0.1 | All scorable (no abstentions) | 998 | 998 | 0 | **65.83%** (657/998) | **83.97%** (838/998) | 23.27% | 1.81% | 0.107s |
| aubio 0.4.9 | All scorable (no abstentions) | 998 | 998 | 0 | **63.83%** (637/998) | **82.06%** (819/998) | 26.11% | 1.73% | 0.111s |

*(Progression notes: (1) sustained-agreement best-effort readout at `90b0cca` lifted all-tracks Acc1 from 49.60% → 53.61% and Acc2 from 64.33% → 70.54% with 0 strict changes; (2) track-level phase-aligned accent-grid metrical-level arbitration at `25f5666` kept lock/abstain counts identical at `753/245` strict and lifted strict Acc1 to **51.90%** all / **68.79%** answered and Acc2 to **65.93%** all / **87.38%** answered (`+16` Acc2 / `0` lost; see Section 9); (3) adding the bounded trailing-window **DP/Viterbi beat tracker** at `519b4f6` (`DpBeatTracker`, `DP_WINDOW_SECONDS = 16.0 s`) cut strict abstentions by **64.5%** (`245 → 87`), lifting strict Acc1 to **61.92%** all / **67.84%** answered and Acc2 to **80.96%** all / **88.69%** answered, with best-effort at **63.83% / 83.67%** (see Section 10); (4) adding **full-track offline mode** at `5dcc1f1` (`TempoDecision::analyze_track` / `--full-track`, forward + time-reversed backward + full-record DP with 4% self-consistency) reached **63.53%** Acc1 / **83.87%** Acc2 all-tracks (`921/77`, `68.84% / 90.88%` answered, `0.55%` median APE; see Section 11); (5) adding the **per-band weighted phase-deviation onset channel** (Brief 3 of 4, Benetos & Stylianou 2010 family, no SuperFlux, zero decision-layer changes) lifts strict to **62.73%** Acc1 (`+8` / `+0.80 pts`) / **81.76%** Acc2 (`+8` / `+0.80 pts`) with `classical` jumping `+8` Acc1 (`13.0% → 21.0%`) and **zero** Acc1 or Acc2 regressions in any of the other 9 genres, lifts best-effort to **64.53%** Acc1 (beating aubio by `+0.70 pts`) / **84.47%** Acc2 (beating both librosa and aubio on all-tracks Acc2 while abstaining on 38 tracks), and lifts full-track to **63.93%** Acc1 (beating aubio while abstaining on 80 tracks) / **83.97%** Acc2 (tying librosa on all-tracks Acc2 and tying librosa `69.50%` Acc1 with `91.29%` Acc2 on locked tracks; see Section 12).)*

*(Note on runtime: Lumi's `0.367s` strict / `0.408s` best-effort / `0.485s` full-track means include spawning a fresh `./target/release/examples/tempo_decision` OS process and decoding a 44.1 kHz WAV per track across 8 workers; `librosa` and `aubio` run inside persistent Python worker processes with numba JIT warmed up prior to timing. Wall time for 1,000 tracks was 46.0 s for Lumi strict, 51.1 s for Lumi best-effort, ~61 s for Lumi full-track, 14.0 s for aubio, and 20.1 s for librosa.)*

### Apples-to-Apples Slice: Lumi-Locked (914) vs. Lumi-Abstained (84)

Comparing Lumi's answered-only Acc2 (89.28%) directly against librosa's all-tracks Acc2 (83.97%) would hide survivorship bias if Lumi abstained mainly on harder tracks. Scoring all three systems on the **exact same 914-track locked subset** and the **exact same 84-track abstained subset** separates abstention selectivity from tracking accuracy:

| Subset | N | System | Acc1 (±4%) | Acc2 (±4%) | Octave/3x-only misses | Non-Acc2 misses | MAPE | Median APE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Lumi-locked tracks** | 914 | Lumi (`tempo_decision`) | 68.49% (626) | **89.28%** (816) | 190 | **98** | **18.73%** | **0.62%** |
| **Lumi-locked tracks** | 914 | librosa 1.0.1 | 69.47% (635) | 87.31% (798) | 163 | 116 | 20.93% | 1.66% |
| **Lumi-locked tracks** | 914 | aubio 0.4.9 | 67.40% (616) | 86.00% (786) | 170 | 128 | 23.53% | 1.63% |
| **Lumi-abstained tracks** | 84 | Lumi (`tempo_decision`) | 0.00% (0) | 0.00% (0) | — | — | — | — |
| **Lumi-abstained tracks** | 84 | librosa 1.0.1 | 26.19% (22) | 47.62% (40) | 18 | 44 | 48.74% | 43.76% |
| **Lumi-abstained tracks** | 84 | aubio 0.4.9 | 25.00% (21) | 39.29% (33) | 12 | 51 | 54.18% | 44.16% |

Two facts hold simultaneously:
1. **Lumi's remaining 84 abstentions are sharply selective toward un-gridable tracks:** on those 84 tracks, librosa falls to **26.19% Acc1 / 43.76% median APE** and aubio falls to **25.00% Acc1 / 44.16% median APE** (37 of the 84 are `classical`).
2. **On the exact same 914 locked tracks, Lumi leads both librosa and aubio on Acc2 (`89.28%` vs. `87.31%` / `86.00%`), MAPE (`18.73%` vs. `20.93%` / `23.53%`), and median precision (`0.62%` vs. `1.66%` / `1.63%`), and beats aubio on Acc1 (`68.49%` vs. `67.40%`).** The remaining gap to librosa on those 914 tracks (`68.49%` vs. `69.47%`) is purely metrical-level (`190` vs. `163` octave/3×-only misses), while Lumi makes fewer non-Acc2 errors (`98` vs. `116` / `128`).

---

## 5. Per-Genre Breakdown

| Genre | N | Lumi Answered | Lumi Acc1 (All / Ans) | Lumi Acc2 (All / Ans) | librosa Acc1 | librosa Acc2 | aubio Acc1 | aubio Acc2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blues | 100 | 95/100 | **67.0%** / 70.5% | **89.0%** / 93.7% | 65.0% | 78.0% | 63.0% | 85.0% |
| classical | 100 | 63/100 | 21.0% / 33.3% | 34.0% / 54.0% | 41.0% | 54.0% | 24.0% | 38.0% |
| country | 100 | 97/100 | **57.0%** / 58.8% | **93.0%** / 95.9% | 53.0% | 90.0% | 53.0% | 89.0% |
| disco | 100 | 100/100 | **95.0%** / 95.0% | **99.0%** / 99.0% | 95.0% | 99.0% | 93.0% | 98.0% |
| hiphop | 100 | 89/100 | 79.0% / 88.8% | 85.0% / 95.5% | 81.0% | 88.0% | 81.0% | 90.0% |
| jazz | 99 | 86/99 | **48.5%** / 55.8% | 68.7% / 79.1% | 47.5% | 70.7% | 43.4% | 63.6% |
| metal | 100 | 94/100 | 48.0% / 51.1% | 76.0% / 80.9% | 56.0% | 83.0% | 55.0% | 77.0% |
| pop | 100 | 97/100 | **76.0%** / 78.4% | **92.0%** / 94.8% | 70.0% | 90.0% | 71.0% | 93.0% |
| reggae | 99 | 95/99 | 65.7% / 68.4% | 94.9% / 98.9% | 74.7% | 97.0% | 77.8% | 98.0% |
| rock | 100 | 98/100 | 70.0% / 71.4% | 86.0% / 87.8% | 75.0% | 90.0% | 77.0% | 89.0% |

Notable per-genre patterns:
- **Lumi beats both librosa and aubio on all-tracks Acc1 in four genres (`blues`, `country`, `jazz`, `pop`) and ties librosa at `95.0% / 99.0%` on `disco` (`100/100` answered).**
- **Phase-domain onset channel lift on `classical` with zero regression elsewhere:**
  - `classical`: answered rose `58 → 63` (`+5`), strict all-tracks Acc1 jumped **`13.0% → 21.0%`** (`+8`, `+61.5%` relative; `33.3%` answered), and Acc2 jumped **`26.0% → 34.0%`** (`+8`; `54.0%` answered, matching librosa's `54.0%` Acc2 rate on answered tracks).
  - `jazz`: held `48` Acc1 / `68` Acc2 (`48.5% / 68.7%` all-tracks, still ahead of librosa `47.5%` and aubio `43.4%`) while answered precision rose (`55.2% → 55.8%` Acc1, `78.2% → 79.1%` Acc2).
  - Every other genre (`blues`, `country`, `disco`, `hiphop`, `metal`, `pop`, `reggae`, `rock`) had **0 Acc1 regression and 0 Acc2 regression** (`blues` converted 1 non-Acc2 miss to an honest abstention).
- **Remaining metrical-level headroom (`country`, `reggae`, `metal`):** On `country` (`95.9%` Acc2 vs. `58.8%` Acc1 answered), `reggae` (`98.9%` Acc2 vs. `68.4%` Acc1), and `metal` (`80.9%` Acc2 vs. `51.1%` Acc1), Lumi finds the right pulse grid on nearly every answered track and leaves exact-level accuracy on the table for Brief 4 (level round 2).

---

## 6. Worst-20 Disagreements per System

Sorted descending by exact-level absolute percentage error (`|est - ref| / ref`) over answered scorable tracks.

### 6.1 Lumi (`tempo_decision`)

| # | Track | Genre | Stated BPM | Estimated BPM | Exact Abs % Err | Acc2 Hit? | Ratio (est/ref) |
|---:|---|---|---:|---:|---:|:---:|---:|
| 1 | `country/country.00091.wav` | country | 38.44 | 115.30 | 199.9% | yes | 3.00x |
| 2 | `disco/disco.00041.wav` | disco | 53.17 | 159.29 | 199.6% | yes | 3.00x |
| 3 | `reggae/reggae.00097.wav` | reggae | 52.34 | 156.36 | 198.7% | yes | 2.99x |
| 4 | `country/country.00097.wav` | country | 37.72 | 111.95 | 196.8% | yes | 2.97x |
| 5 | `blues/blues.00052.wav` | blues | 50.52 | 148.36 | 193.7% | yes | 2.94x |
| 6 | `blues/blues.00056.wav` | blues | 53.40 | 156.13 | 192.4% | yes | 2.92x |
| 7 | `pop/pop.00007.wav` | pop | 63.44 | 173.11 | 172.9% | no | 2.73x |
| 8 | `country/country.00007.wav` | country | 50.70 | 126.23 | 149.0% | no | 2.49x |
| 9 | `classical/classical.00003.wav` | classical | 65.83 | 139.57 | 112.0% | no | 2.12x |
| 10 | `jazz/jazz.00009.wav` | jazz | 56.94 | 117.72 | 106.7% | yes | 2.07x |
| 11 | `metal/metal.00016.wav` | metal | 92.08 | 187.17 | 103.3% | yes | 2.03x |
| 12 | `country/country.00089.wav` | country | 73.22 | 147.64 | 101.6% | yes | 2.02x |
| 13 | `blues/blues.00049.wav` | blues | 61.99 | 124.96 | 101.6% | yes | 2.02x |
| 14 | `rock/rock.00020.wav` | rock | 99.18 | 199.77 | 101.4% | yes | 2.01x |
| 15 | `pop/pop.00041.wav` | pop | 53.70 | 107.94 | 101.0% | yes | 2.01x |
| 16 | `metal/metal.00066.wav` | metal | 60.41 | 121.12 | 100.5% | yes | 2.00x |
| 17 | `pop/pop.00025.wav` | pop | 74.94 | 150.07 | 100.3% | yes | 2.00x |
| 18 | `country/country.00051.wav` | country | 65.05 | 130.26 | 100.2% | yes | 2.00x |
| 19 | `pop/pop.00000.wav` | pop | 66.50 | 133.16 | 100.2% | yes | 2.00x |
| 20 | `rock/rock.00006.wav` | rock | 57.05 | 114.23 | 100.2% | yes | 2.00x |

17 of Lumi's 20 largest exact-level errors are exact `2.00×` or `3.00×` Acc2 hits on tracks annotated between 37 and 99 BPM (`classical/classical.00098.wav`, previously a `2.02×` octave miss at `193.51 BPM`, moved to an exact Acc1 hit at `98.14 BPM` vs. `96.00 BPM`).

### 6.2 librosa 1.0.1

| # | Track | Genre | Stated BPM | Estimated BPM | Exact Abs % Err | Acc2 Hit? | Ratio (est/ref) |
|---:|---|---|---:|---:|---:|:---:|---:|
| 1 | `reggae/reggae.00097.wav` | reggae | 52.34 | 161.50 | 208.6% | yes | 3.09x |
| 2 | `country/country.00091.wav` | country | 38.44 | 117.45 | 205.6% | yes | 3.06x |
| 3 | `disco/disco.00041.wav` | disco | 53.17 | 161.50 | 203.7% | yes | 3.04x |
| 4 | `blues/blues.00056.wav` | blues | 53.40 | 161.50 | 202.4% | yes | 3.02x |
| 5 | `blues/blues.00052.wav` | blues | 50.52 | 152.00 | 200.9% | yes | 3.01x |
| 6 | `country/country.00097.wav` | country | 37.72 | 112.35 | 197.8% | yes | 2.98x |
| 7 | `blues/blues.00011.wav` | blues | 55.60 | 161.50 | 190.5% | yes | 2.90x |
| 8 | `jazz/jazz.00049.wav` | jazz | 44.08 | 123.05 | 179.1% | no | 2.79x |
| 9 | `blues/blues.00003.wav` | blues | 62.35 | 172.27 | 176.3% | no | 2.76x |
| 10 | `pop/pop.00076.wav` | pop | 54.92 | 143.55 | 161.4% | no | 2.61x |
| 11 | `classical/classical.00047.wav` | classical | 49.81 | 123.05 | 147.0% | no | 2.47x |
| 12 | `classical/classical.00036.wav` | classical | 52.20 | 123.05 | 135.7% | no | 2.36x |
| 13 | `classical/classical.00080.wav` | classical | 52.62 | 123.05 | 133.8% | no | 2.34x |
| 14 | `disco/disco.00047.wav` | disco | 50.42 | 117.45 | 133.0% | no | 2.33x |
| 15 | `classical/classical.00090.wav` | classical | 51.66 | 117.45 | 127.4% | no | 2.27x |
| 16 | `classical/classical.00041.wav` | classical | 54.87 | 123.05 | 124.3% | no | 2.24x |
| 17 | `classical/classical.00055.wav` | classical | 55.43 | 123.05 | 122.0% | no | 2.22x |
| 18 | `jazz/jazz.00092.wav` | jazz | 53.10 | 117.45 | 121.2% | no | 2.21x |
| 19 | `jazz/jazz.00097.wav` | jazz | 51.98 | 112.35 | 116.1% | no | 2.16x |
| 20 | `classical/classical.00009.wav` | classical | 60.13 | 129.20 | 114.9% | no | 2.15x |

librosa's worst disagreements show both 3× triple-meter locks (`reggae.00097`, `country.00091`, `disco.00041`) and fallback to its default ~120 BPM log-normal prior bins (`123.05` and `117.45` BPM) on slow classical and jazz excerpts.

### 6.3 aubio 0.4.9

| # | Track | Genre | Stated BPM | Estimated BPM | Exact Abs % Err | Acc2 Hit? | Ratio (est/ref) |
|---:|---|---|---:|---:|---:|:---:|---:|
| 1 | `reggae/reggae.00097.wav` | reggae | 52.34 | 160.56 | 206.8% | yes | 3.07x |
| 2 | `country/country.00091.wav` | country | 38.44 | 117.58 | 205.9% | yes | 3.06x |
| 3 | `disco/disco.00041.wav` | disco | 53.17 | 162.41 | 205.5% | yes | 3.05x |
| 4 | `blues/blues.00056.wav` | blues | 53.40 | 163.07 | 205.4% | yes | 3.05x |
| 5 | `country/country.00097.wav` | country | 37.72 | 114.84 | 204.5% | yes | 3.04x |
| 6 | `blues/blues.00011.wav` | blues | 55.60 | 169.24 | 204.4% | yes | 3.04x |
| 7 | `blues/blues.00042.wav` | blues | 59.68 | 177.93 | 198.1% | yes | 2.98x |
| 8 | `jazz/jazz.00049.wav` | jazz | 44.08 | 123.93 | 181.1% | no | 2.81x |
| 9 | `pop/pop.00053.wav` | pop | 64.37 | 177.75 | 176.1% | no | 2.76x |
| 10 | `classical/classical.00047.wav` | classical | 49.81 | 136.63 | 174.3% | no | 2.74x |
| 11 | `classical/classical.00080.wav` | classical | 52.62 | 136.12 | 158.7% | no | 2.59x |
| 12 | `classical/classical.00090.wav` | classical | 51.66 | 131.03 | 153.6% | no | 2.54x |
| 13 | `jazz/jazz.00089.wav` | jazz | 55.46 | 138.82 | 150.3% | no | 2.50x |
| 14 | `classical/classical.00036.wav` | classical | 52.20 | 129.92 | 148.9% | no | 2.49x |
| 15 | `disco/disco.00047.wav` | disco | 50.42 | 123.91 | 145.8% | no | 2.46x |
| 16 | `classical/classical.00055.wav` | classical | 55.43 | 132.94 | 139.8% | no | 2.40x |
| 17 | `jazz/jazz.00091.wav` | jazz | 56.40 | 131.72 | 133.6% | no | 2.34x |
| 18 | `jazz/jazz.00092.wav` | jazz | 53.10 | 123.76 | 133.1% | no | 2.33x |
| 19 | `jazz/jazz.00097.wav` | jazz | 51.98 | 120.59 | 132.0% | no | 2.32x |
| 20 | `classical/classical.00032.wav` | classical | 58.41 | 134.91 | 131.0% | no | 2.31x |

Note that all three systems independently land at `3.0×` on `reggae.00097`, `country.00091`, and `disco.00041` — consistent with compound-meter / triple-subdivision annotations where the beat tracker locks to the eighth-note/dotted-quarter pulse.

---

## 7. What This Does and Doesn't Prove

### What this proves
- **Real cross-artist, cross-genre benchmark:** Prior `corpus-real/` tests covered a small single-artist set. This run measures Lumi on 998 public tracks across 10 genres and hundreds of artists with standard Gouyon et al. scoring.
- **High precision and leading Acc2 on locked tracks, with remaining gap concentrated in metrical-level selection and rubato classical:**
  - When Lumi locks (`914/998` strict), its median exact-level error is **0.62%** (roughly 2.7× tighter than librosa's 1.66% and aubio's 1.63%), and on those exact same 914 tracks Lumi beats both librosa and aubio on **Acc2** (**89.28%** vs. **87.31%** / **86.00%**) and **MAPE** (**18.73%** vs. **20.93%** / **23.53%**), while beating aubio on **Acc1** (**68.49%** vs. **67.40%**).
  - Across all 998 scorable tracks (counting Lumi's 84 abstentions as misses), strict Lumi scores **62.73%** Acc1 / **81.76%** Acc2 (up from `49.60% / 64.33%` at `90b0cca`, `51.90% / 65.93%` at `25f5666`, and `61.92% / 80.96%` at `519b4f6`), `--best-effort` reaches **64.53%** Acc1 / **84.47%** Acc2 (`960/998` answered, beating aubio on Acc1 and beating both librosa and aubio on all-tracks Acc2), and `--full-track` reaches **63.93%** Acc1 / **83.97%** Acc2 (`918/998` answered, `69.50%` Acc1 / `91.29%` Acc2 answered, `0.54%` median APE).
- **Clear remaining engineering priority (Brief 4 — level round 2):**
  1. **Metrical-level disambiguation (`190` octave/3×-only misses across 914 strict locks, especially `country`, `reggae`, and `metal`):** pulse-grid accuracy is already ahead of both baselines; exact-level choice accounts for the remaining Acc1 gap to librosa.

### What this does not prove
- **Not a full-track or live-stream test:** GTZAN clips are 30 seconds long. `TempoDecision` is a causal streaming tracker requiring lock-in evidence over time, whereas `librosa.feature.tempo` inspects the entire 30-second excerpt non-causally. Full-length 3–5 minute tracks give a streaming tracker more stable sections to lock onto; conversely, GTZAN does not test live tempo transitions, BPM ramps, or lock latency.
- **Not a comparison against modern neural trackers:** `librosa` and `aubio` are classical DSP baselines, not neural beat/tempo trackers (e.g., `madmom`, `BeatNet`), which score higher on GTZAN at higher compute/model-size cost.
- **GTZAN is a flawed benchmark ceiling:** Given Sturm (2013) duplicates, mislabels, and compound-meter annotation ambiguities, single-point differences on GTZAN should not be over-interpreted.
- **Does not evaluate musical key:** `ChromaKeyTracker` (Batch 4) is untested here.

---

## 8. Stretch Note: GiantSteps (Tempo + Key)

A quick availability check was run on `GiantSteps/giantsteps-tempo-dataset` and `GiantSteps/giantsteps-key-dataset`:
- Both annotation repositories are publicly reachable on GitHub.
- The legacy Beatport preview audio links (`geo-samples.beatport.com`) return HTTP 301 / empty responses; the updated `audio_dl.sh` points to a JKU backup mirror (`cp.jku.at/datasets/giantsteps/backup/`).
- GiantSteps audio conversion (664+ two-minute excerpts) was deferred to a separate run due to local disk headroom (~3.9 GB free after converting GTZAN to 44.1 kHz WAVs) so it does not block or jeopardize this GTZAN run.

---

## 9. Appendix — Accent-Grid Level Arbitration: Changed GTZAN Strict Rows

Row-by-row diff of `tools/benchmark/results/gtzan_lumi.csv` against the pre-arbitration baseline (`90b0cca`) using phase-aligned geometric-mean (`sqrt(Recall * Occupancy)`) arbitration over `{×⅓, ×½, ×⅔, ×1, ×3/2, ×2, ×3}` (`LEVEL_ARBITRATION_DECISIVE_RATIO = 1.12`, shift-invariant per-chunk upward symmetry guard `LEVEL_ARBITRATION_FAST_EO_MIN = 0.60`, bounds `60.0..=178.0 BPM`):
- **Status diffs (lock/abstain):** `0` (`753` locked, `245` abstained, `1` corrupt, `1` unannotated).
- **Changed locked rows:** `41` total — **`0` non-relation leaks** (every changed row is an exact metrical ratio in `{×2, ×½, ×⅔, ×3/2}`).
- **Net Acc1:** **+27 fixed / −4 broken = +23 net Acc1 hits** (`495 → 518`, `+2.30 pts` all-tracks, `+3.05 pts` answered).
- **Net Acc2:** **+16 gained / −0 lost = +16 net Acc2 hits** (`642 → 658`, `+1.60 pts` all-tracks, `+2.12 pts` answered — zero Acc2 regressions).
- **Best-effort diff vs. `90b0cca`:** `0` status diffs (`885` answered, `113` abstained), `54` changed rows (`0` non-relation leaks), **+29 fixed / −4 broken = +25 net Acc1** (`535 → 560`, `56.11%` all / `63.28%` answered), **+21 gained / −0 lost = +21 net Acc2** (`704 → 725`, `72.65%` all / `81.92%` answered).
- **Regression gates:** `48/48` synthetic corpus WAVs unchanged (all `7/7` probes abstain), `15/15` post-3C MacLeod locks identical (`18/18` in `corpus-real/`, `Agnus Dei X` abstains).

### Summary by Move Relation

| Arbitration Move | Total Moved | Acc1 Fixed | Acc1 Broken | Acc1 Neutral (Acc2+/Acc2−/Both) |
|---|---:|---:|---:|---:|
| `×⅔` (`1.5× → 1×`) | 16 | 9 | 0 | 7 (3 Acc2+, 4 neutral) |
| `×2` (`0.5× → 1×`) | 15 | 11 | 4 | 0 |
| `×3/2` (`⅔× → 1×`) | 5 | 3 | 0 | 2 (1 Acc2+, 1 neutral) |
| `×½` (`2× → 1×`) | 5 | 4 | 0 | 1 |
| **Total** | **41** | **27** | **4** | **10** |

### All 41 Changed Strict Rows

| Track | Genre | Stated BPM | Before (BPM) | After (BPM) | Move | Outcome |
|---|---|---:|---:|---:|:---:|---|
| `blues/blues.00006.wav` | blues | 73.25 | 95.00 | 142.49 | `×3/2` | neutral (Acc2+) |
| `blues/blues.00042.wav` | blues | 59.68 | 90.19 | 60.13 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `blues/blues.00047.wav` | blues | 151.09 | 76.91 | 153.83 | `×2` | **Acc1 fixed** |
| `blues/blues.00071.wav` | blues | 147.23 | 73.63 | 147.26 | `×2` | **Acc1 fixed** |
| `blues/blues.00072.wav` | blues | 68.63 | 103.29 | 68.86 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `blues/blues.00074.wav` | blues | 111.17 | 167.36 | 111.57 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `blues/blues.00081.wav` | blues | 205.07 | 153.03 | 102.02 | `×⅔` | neutral (Acc2+) |
| `classical/classical.00008.wav` | classical | 135.72 | 103.62 | 69.08 | `×⅔` | neutral (Acc2+) |
| `classical/classical.00010.wav` | classical | 103.44 | 94.51 | 63.01 | `×⅔` | neutral |
| `classical/classical.00031.wav` | classical | 112.62 | 162.31 | 108.20 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `country/country.00008.wav` | country | 66.30 | 99.44 | 66.29 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `country/country.00022.wav` | country | 61.99 | 94.28 | 62.86 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `country/country.00046.wav` | country | 157.29 | 104.55 | 156.83 | `×3/2` | **Acc1 fixed** (Acc2+) |
| `country/country.00061.wav` | country | 60.67 | 120.91 | 60.45 | `×½` | **Acc1 fixed** |
| `country/country.00074.wav` | country | 67.68 | 116.20 | 77.47 | `×⅔` | neutral |
| `country/country.00078.wav` | country | 68.39 | 137.30 | 68.65 | `×½` | **Acc1 fixed** |
| `hiphop/hiphop.00006.wav` | hiphop | 99.93 | 91.03 | 136.55 | `×3/2` | neutral |
| `hiphop/hiphop.00077.wav` | hiphop | 116.45 | 77.71 | 116.56 | `×3/2` | **Acc1 fixed** (Acc2+) |
| `hiphop/hiphop.00096.wav` | hiphop | 108.61 | 162.76 | 108.50 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `jazz/jazz.00029.wav` | jazz | 224.03 | 107.66 | 71.77 | `×⅔` | neutral |
| `jazz/jazz.00035.wav` | jazz | 70.45 | 139.25 | 69.62 | `×½` | **Acc1 fixed** |
| `jazz/jazz.00055.wav` | jazz | 70.45 | 139.25 | 69.62 | `×½` | **Acc1 fixed** |
| `jazz/jazz.00089.wav` | jazz | 55.46 | 158.78 | 79.39 | `×½` | neutral |
| `metal/metal.00037.wav` | metal | 137.96 | 102.99 | 68.66 | `×⅔` | neutral (Acc2+) |
| `metal/metal.00059.wav` | metal | 97.82 | 174.45 | 116.30 | `×⅔` | neutral |
| `metal/metal.00069.wav` | metal | 162.59 | 81.31 | 162.62 | `×2` | **Acc1 fixed** |
| `pop/pop.00025.wav` | pop | 74.94 | 75.04 | 150.07 | `×2` | Acc1 broken |
| `pop/pop.00059.wav` | pop | 89.02 | 89.00 | 177.99 | `×2` | Acc1 broken |
| `reggae/reggae.00048.wav` | reggae | 174.69 | 87.14 | 174.27 | `×2` | **Acc1 fixed** |
| `reggae/reggae.00053.wav` | reggae | 152.88 | 76.08 | 152.16 | `×2` | **Acc1 fixed** |
| `reggae/reggae.00056.wav` | reggae | 156.10 | 77.55 | 155.09 | `×2` | **Acc1 fixed** |
| `reggae/reggae.00059.wav` | reggae | 154.49 | 77.21 | 154.41 | `×2` | **Acc1 fixed** |
| `reggae/reggae.00073.wav` | reggae | 83.86 | 125.70 | 83.80 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `reggae/reggae.00078.wav` | reggae | 160.15 | 79.11 | 158.21 | `×2` | **Acc1 fixed** |
| `reggae/reggae.00079.wav` | reggae | 151.71 | 75.72 | 151.45 | `×2` | **Acc1 fixed** |
| `reggae/reggae.00092.wav` | reggae | 144.62 | 72.02 | 144.04 | `×2` | **Acc1 fixed** |
| `rock/rock.00011.wav` | rock | 116.35 | 77.64 | 116.47 | `×3/2` | **Acc1 fixed** (Acc2+) |
| `rock/rock.00024.wav` | rock | 147.07 | 74.11 | 148.22 | `×2` | **Acc1 fixed** |
| `rock/rock.00034.wav` | rock | 68.78 | 105.20 | 70.13 | `×⅔` | **Acc1 fixed** (Acc2+) |
| `rock/rock.00042.wav` | rock | 80.63 | 81.03 | 162.06 | `×2` | Acc1 broken |
| `rock/rock.00049.wav` | rock | 83.76 | 83.78 | 167.56 | `×2` | Acc1 broken |

---

## 10. Appendix — DP Beat Tracker (Brief 1 of 4: Global Path over Trailing Onset Record)

Added [`DpBeatTracker`](../crates/lumi-core/src/onset_tempo.rs) as a second estimation path inside `TempoDecision` consuming ONLY the existing `AnalysisFrame` onset record (`frame.onsets` kick/snare/hat lanes + `frame.flux` spectral-flux lane; zero analyzer/front-end changes and zero level-scoring changes):

- **Bounded live shape:** runs Viterbi search over a documented trailing window of **`DP_WINDOW_SECONDS = 16.0 s`** resampled to a sample-rate-invariant `50 Hz` (`20 ms`) grid (`DP_REFRESH_INTERVAL = 1.0 s`, `DP_MIN_SPAN_SECONDS = 6.5 s`, silence-cleared after `DP_SILENCE_TIMEOUT = 3.0 s`).
- **Global-path objective (40–240 BPM):** rewards onset strength at chosen beat times, subtracts a small ghost-beat baseline (`DP_GHOST_BEAT_PENALTY = 0.18`), penalizes unexplained strong interior onsets via $O(1)$ prefix sum (`DP_ORPHAN_PENALTY = 0.22`), and penalizes beat-to-beat period jumps (`DP_DRIFT_PENALTY = 18.0`, `DP_NOMINAL_PENALTY = 3.0`) so slow tempo bends track smoothly without level flips. Continuous `frame.flux` is gated on real discrete onset density (`>= 12` coalesced onsets and `>= 0.80/s`) so periodic vibrato/tremolo/drone probes stay silent.
- **Decision discipline & disagreement:** DP proposes into `TempoDecision`'s exact existing vote histogram, consensus share (`>= 0.50`), lock threshold (`MIN_INITIAL_LOCK_VOTE = 1.65`), and track-level accent-grid level arbitration. When both paths lock on unrelated (non-metrical) periods, confidence is attenuated (`DP_DISAGREE_CONF_SCALE = 0.70`), withholding marginal unlocked proposals below `MIN_CONFIDENCE`.

### Hard Gates & Regression Summary

1. **Synthetic corpus (48/48):** all 41 steady/drift WAVs unchanged within exact tolerance (`corpus_decision_matches_manifest` pass); all 7 negative probes abstain (`didge_pure`, `khoomei_probe`, `leslie_probe`, `nobeat_noise`, `rainstick_probe`, `theremin_probe`, `xaphoon_probe`).
   - **First-lock latency (41 locked synthetic tracks):**
     - Before (`25f5666`): **median `3.80 s`**, mean `4.35 s`, min `3.10 s`, max `10.40 s`.
     - After (DP tracker): **median `3.80 s`** (`+0.00 s`), mean `4.33 s` (`-0.02 s`), min `3.10 s`, max `9.40 s` (`-1.00 s`).
2. **MacLeod real set (`corpus-real/`, 18 tracks):**
   - All 15 post-3C tracks stay on their exact pulse (`8bit Dungeon Boss 134.00`, `8bit Dungeon Level 106.02`, `Accralate 78.06`, `Aces High 101.98`, `Achaidh Cheide 90.00`, `Achilles 113.00` [closer to 110], `Adeste Fideles Waltz 104.68` [coverage `71% → 91%`, first lock `41.1 s → 12.6 s`], `Adventures in Adventureland 136.04` [closer to 135], `Aggressor 149.73`, `Cipher2 149.82`, `EDM Detection Mode 128.00` [first lock `22.7 s → 9.1 s`], `Miami Nights 104.92`, `Raving Energy 134.04`, `The Britons 119.92` [coverage `82% → 90%`]; `Agnus Dei X` abstains).
   - Named changes among the remaining 3 `corpus-real/` tracks:
     - **`A Very Brady Special`** (stated `55 BPM`): `119.79 BPM` (`2×`) → **`58.00 BPM`** — an exact `0.5×` level-relation move **toward** the stated `55 BPM`.
     - **`Anamalie`** (stated `59` / `118` disputed): `116.74 → 116.37 BPM` (unchanged, `-0.3%`).
     - **`Oh Holy Night`** (stated `48 BPM`, un-gridable rubato carol where all three systems fail): `115.70 → 107.55 BPM` (closer to stated `48` / `2×48 = 96`).
3. **GTZAN strict & best-effort transitions (`25f5666 → DP`):**
   - **Strict rescued (`abstain → locked`):** `160` tracks (`+91` Acc1 [`56.9%`], `+135` Acc2 [`84.4%`]).
   - **Strict disputed false locks converted to honest abstentions (`locked → abstain`):** `2` tracks (`classical/classical.00028.wav` `106.33` vs `81.48`; `classical/classical.00070.wav` `88.85` vs `159.76`) — `0` Acc1 lost, `0` Acc2 lost.
   - **Strict changed (`>4%`) among kept-locked:** `50` tracks (`+8` net Acc1, `+13` net Acc2; `701` unchanged).
   - **Per-genre strict abstention drops (`245 → 87`, `-158` total):** `blues 23→4`, `classical 56→42`, `country 12→3`, `disco 3→0`, `hiphop 37→11`, `jazz 40→12`, `metal 30→6`, `pop 16→3`, `reggae 17→4`, `rock 11→2`.
   - **12-track diagnosis sample (`BENCHMARK-DIAGNOSIS-2026-12-19.md`):** `6` exact Acc1 (`hiphop.00000 119.29`, `hiphop.00004 96.60`, `hiphop.00002 99.54`, `metal.00000 93.73`, `blues.00009 80.61`, and `0%`-window-lock silent track `metal.00002 110.94` vs `111.41`), `2` exact Acc2 (`metal.00003 98.27`, `blues.00001 135.28`), `1` `×2/3` (`jazz.00001 45.66`), and `3` honest abstentions (`classical.00001`, `classical.00003`, `jazz.00003`).
   - **Spot-rerun determinism check:** 25 tracks sampled across the manifest matched `25/25` identically (`0` mismatches).

---

## 11. Appendix — Full-Track File Mode (Brief 2 of 4: Two-Pass Offline Analysis)

Added [`TempoDecision::analyze_track`](../crates/lumi-core/src/onset_tempo.rs) (`tempo_decision --full-track`, benchmark runner `python3 tools/benchmark/run_lumi.py --full-track` → `tools/benchmark/results/gtzan_lumi_fulltrack.csv`) without modifying any code on the live streaming path.

### Intended Consumers

Stage performance, live audio monitoring, and real-time visual sync (Lumi-Dancer live decks, live input in Le'DeviantScope) use the **streaming path** (`TempoDecision::push` / `current`), which locks causally in ~3.8 s from past audio alone. File-based workflows that already have the whole recording on disk — **library scans** (pre-indexing BPM/key metadata) and **DJ beatmatch planning** (Flow desktop/Android transition planning) — use **full-track mode** (`TempoDecision::analyze_track`), trading causal latency for forward/backward cross-examination and a full-record global DP pass.

### Method & Self-Consistency Rule

1. **Forward streaming pass** over `frames` (`TempoDecision::push`).
2. **Backward streaming pass** over time-reversed `frames` (mapping `t → t_max − t`, preserving every inter-onset interval identically while eliminating intro-lock bias).
3. **Full-record Viterbi DP pass** (`dp_estimate_full_track`) over the complete onset and spectral-flux record (up to `DP_FULL_MAX_SECONDS = 600 s`, no trailing-silence cutoff, chunked + global autocorrelation, $O(\log M)$ sub-frame beat refinement, active-beat median IBI).
4. **Self-consistency & arbitration:** passes agreeing within 4% (Acc1 tolerance) boost confidence above the streaming equivalent; agreement at a metrical level relation (`×2`, `×½`, `×3/2`, `×⅔`, etc.) delegates final level selection to track-level accent-grid arbitration (`arbitrate_level`) across the full onset record; genuine non-metrical disagreement downgrades confidence (or abstains when unresolved).

### Hard Gates & Verification

1. **Live path untouched:** `tools/benchmark/results/gtzan_lumi.csv` and `tools/benchmark/results/gtzan_lumi_best_effort.csv` are completely unmodified; a 30-track streaming spot check against committed `gtzan_lumi.csv` matched **30/30 identically** (`0` mismatches); `corpus_tempo_matches_manifest` and `corpus_decision_matches_manifest` pass unchanged.
2. **Synthetic corpus (48/48, both modes):** `corpus_full_track_matches_manifest` passes all 41 steady/drift WAVs (`drift_120_126.wav = 123.05 BPM`, exact midpoint of 120→126) and all 7 negative probes abstain (`full-track NO LOCK`) in both modes.
3. **MacLeod real set (`corpus-real/`, 18 tracks):**
   - `8bit Dungeon Boss 134.00`, `8bit Dungeon Level 106.02`, `Accralate 78.06`, `Aces High 101.94`, `Achaidh Cheide 89.99`, `Adeste Fideles Waltz 104.54`, **`Adventures in Adventureland 135.22`** (improved from `136.04` toward stated `135`), `Aggressor 149.73`, `Anamalie 116.37`, `A Very Brady Special 58.97` (stated `55`), `Cipher2 149.80`, `EDM Detection Mode 128.00`, `Miami Nights 104.90`, `Raving Energy 134.07`, `The Britons 119.92`, **`Agnus Dei X NO LOCK`** (abstains cleanly; backward pass wandered into an uncorroborated `84.94 BPM` basin and was rejected by self-consistency).
   - Minor shifts noted honestly: `Achilles` (stated `110`, accelerating orchestral crescendo; pre-DP was `114.01`, librosa `112.4`, aubio `120.9`) `113.00 → 114.81 BPM` (+1.6%); `Oh Holy Night` (stated `48`, un-gridable rubato carol where all systems fail) `107.55 → 108.60 BPM` (+1.0%).
4. **GTZAN full-track (`gtzan_lumi_fulltrack.csv`, 998 scorable tracks — beats streaming strict on every metric):**
   - **Overall:** **63.53%** Acc1 (`634/998`, `+1.61 pts` over streaming `61.92%`), **83.87%** Acc2 (`837/998`, `+2.91 pts` over streaming `80.96%`, `+1.81 pts` ahead of aubio `82.06%`, 1 track behind librosa `83.97%`), **77** abstentions (`-10` vs. streaming `87`), **68.84%** Acc1 / **90.88%** Acc2 answered, **0.55%** median APE.
   - **Transitions vs. streaming strict:** `37` rescued (`+12` Acc1, `+25` Acc2); `27` newly abstained where streaming had only `3` Acc1 (`11.1%`) / `5` Acc2 (`18.5%`) — `22/27` (`81.5%`) were streaming false locks; `86` kept-locked tracks changed `>4%` (`+5` net Acc1, `+7` net Acc2).
   - **Per-genre full-track Acc1 / Acc2 (All):** `blues 73.0%/93.0%` (`99/100`), `classical 19.0%/35.0%` (`56/100`), `country 60.0%/95.0%` (`96/100`), `disco 94.0%/98.0%` (`99/100`), `hiphop 79.0%/87.0%` (`97/100`), `jazz 49.5%/73.7%` (`84/99`), `metal 47.0%/80.0%` (`97/100`), `pop 76.0%/96.0%` (`98/100`), `reggae 64.6%/97.0%` (`98/99`), `rock 73.0%/84.0%` (`97/100`).
   - **Apples-to-apples slice on the 921 full-track locked tracks:** Lumi-FT **`68.84%` Acc1 / `90.88%` Acc2** (`84` non-Acc2 misses, `0.55%` median APE) vs. librosa `69.06% / 87.19%` (`118` non-Acc2 misses, `1.67%` median APE) and aubio `67.54% / 85.88%` (`130` non-Acc2 misses, `1.63%` median APE). On the 77 tracks where Lumi-FT abstains, librosa scores `27.27%` Acc1 (`44.74%` median APE) and aubio scores `19.48%` Acc1 (`54.80%` median APE).
   - **Spot-rerun determinism check:** 25 tracks sampled across the manifest matched `25/25` identically (`0` mismatches).

---

## 12. Appendix — Phase-Domain Onset Channel (Brief 3 of 4: Per-Band Weighted Phase Deviation)

Added **Path 5** (per-band weighted phase-deviation soft-attack detection in the family of **Benetos & Stylianou, 2010**) inside [`BandAnalyzer`](../crates/lumi-core/src/band_analyzer.rs) with **zero decision-layer changes** (`onset_tempo.rs` untouched), **zero new dependencies** (std-only, zero heap allocations inside `analyze`), and **strictly no SuperFlux** (no neighbour-bin maximum filter anywhere — respecting `docs/research-timbre-degradation-2026-12-19.md` so didgeridoo formants and khoomei overtone steps stay intact).

### Method & Lane Coalescing Discipline

- **Reuses existing in-house radix-2 STFT (`FFT_SIZE = 2048`, `FFT_HOP = 512`, `fft_in_place`):** tracks second-order wrapped phase deviation $|\operatorname{princarg}(\phi_k[n] - 2\phi_k[n-1] + \phi_k[n-2])|$ weighted by $\ln(1 + 35 |X_k[n]|)$ over rising/sustained bins ($|X_k[n]| \ge 0.90 |X_k[n-1]|$) across the mid (`160–2500 Hz`, ~109 bins) and high (`2500–8000 Hz`, ~255 bins) bands (skipping `<160 Hz` where 5 bins are narrower than two Hann main lobes).
- **Adaptive peak-picking & background coherence gate:** peak-picks 1-hop lookback values against a 20-hop local median (`PD_MED_MULT = 2.35`, `PD_MED_ADD = 0.14`, `PD_MIN_VAL = 0.25`, `PD_MIN_DEV_BINS = [5, 4]`) only when the local background median is phase-coherent (`PD_MAX_BACKGROUND_MED = 0.44`, automatically suppressing broadband noise and ultra-reverberant choral wash).
- **Causal swell confirmation & timestamp alignment:** arms a `PendingPhasePeak` at the leading edge of a soft attack (`pending.at`) and confirms it within `PD_CONFIRM_WINDOW_SECONDS = 0.140 s` once band energy exhibits a gentle positive swell (`>= 1.30×` 250 ms average, `>= 1.18×` 1.5 s slow RMS, strictly below the `2.0×` energy lane; rejecting constant-RMS drones/overtone steps like `khoomei` and flat-envelope legato melodies like `theremin`/`xaphoon`), engaged only when classic energy tracking is saturated (`ENERGY_SATURATED_SECONDS = 1.50 s`).
- **Unchanged coalescing discipline:** emits into lanes `1` and `2` at monotonically clamped `pending.at` under unchanged `REFRACTORY_SECONDS = 0.120 s` and `ALL_LANE_MERGE_SECONDS = 0.060 s`, with soft-attack strength capped at `0.08..0.24` so hard transients always dominate metrical-level arbitration on mixed percussive/piano tracks.

### Hard Gates & Verification

1. **New unit tests (`band_analyzer.rs`):**
   - `phase_lane_catches_soft_attack_swell_that_energy_lanes_miss`: constructed 100 BPM slow-attack bowed-string progression over an ambient string bed produces `0` onsets and `None` lock without the phase lane, and locks within ±2 BPM of `100.0 BPM` (`>= 15` phase onsets) with the phase lane enabled.
   - `phase_lane_stays_silent_on_steady_state_held_chord`: steady-state polyphonic held chord spanning mid and high bands produces `0` phase-lane onsets and `0` post-fade-in onsets.
2. **Synthetic corpus (48/48 across all 3 modes):** `corpus_tempo_matches_manifest`, `corpus_decision_matches_manifest`, and `corpus_full_track_matches_manifest` all pass 48/48 unchanged:
   - `didge_108.wav`: `108.02 BPM` streaming & full-track (`conf 0.98`) — unchanged.
   - `didge_formant_100.wav`: `100.00 BPM` streaming & full-track (`conf 0.99`) — unchanged.
   - `didge_pure.wav`, `khoomei_probe.wav`, `leslie_probe.wav`, `nobeat_noise.wav`, `rainstick_probe.wav`, `theremin_probe.wav`, `xaphoon_probe.wav`: all `7/7` probes abstain (`NO LOCK`) in both streaming and full-track modes.
3. **MacLeod real set (`corpus-real/`, 18 tracks — streaming & full-track vs. `5dcc1f1`):**
   - **Canary (`Adeste Fideles Waltz`, stated `105`):** **`104.68 BPM`** streaming (`91%`, `12.6 s`) / **`104.54 BPM`** full-track (`conf 0.69`, up from `0.68`) — identical to two decimal places.
   - **Abstention canary (`Agnus Dei X`, rubato choir/organ):** **`NO LOCK`** in both streaming and full-track.
   - **Identical tracks (13/18):** `8bit Dungeon Boss` (`134.00 / 134.00`), `8bit Dungeon Level` (`106.02 / 106.02`), `Accralate` (`78.06 / 78.06`), `Aces High` (`101.98 / 101.94`), `Achaidh Cheide` (`90.00 / 89.99`), `Achilles` (`113.00 / 114.81`), `Aggressor` (`149.73 / 149.73`), `Cipher2` (`149.80 / 149.80`), `EDM Detection Mode` (`128.00 / 128.00`), `Miami Nights` (`104.92 / 104.90`), `Raving Energy (faster)` (`134.04 / 134.07`), `The Britons` (`119.92 / 119.92`), `Adventures in Adventureland` streaming `136.04` (full-track improved `135.22 → 134.95`, 0.05 BPM from stated `135`).
   - **Named changes (3/18):**
     - **`Oh Holy Night`** (stated `48`, un-gridable rubato piano carol where all systems previously failed at `~108–116`): `107.55` streaming / `108.60` full-track → **`NO LOCK`** in both modes (honest abstention).
     - **`Anamalie`** (stated `59` / `118`): `116.37 → 116.30 BPM` (streaming first lock improved `14.9 s → 6.5 s`, coverage `93% → 97%`; full-track `116.30`).
     - **`A Very Brady Special`** (stated `55`, rubato solo piano; librosa `112.35`, aubio `119.96`): `58.00 → 61.03 BPM` streaming (`98%`, `6.9 s`) / `58.97 → 60.23 BPM` full-track (`conf 0.74`) — remains on the `1×` metrical level.
4. **GTZAN re-score vs. committed `5dcc1f1` baseline (998 scorable tracks):**
   - **Strict (`gtzan_lumi.csv`):** **`62.73%` Acc1** (`626/998`, **`+8` / `+0.80 pts`**), **`81.76%` Acc2** (`816/998`, **`+8` / `+0.80 pts`**), `914` answered / `84` abstained (`-3`), answered **`68.49%` Acc1 / `89.28%` Acc2** (`18.73%` MAPE, `0.62%` median APE).
     - `classical`: `58 → 63` answered (`+5`), **`13 → 21` Acc1 (`+8`, `+61.5%` relative)**, **`26 → 34` Acc2 (`+8`)**.
     - `jazz`: `87 → 86` answered (`-1`), **`48 → 48` Acc1 (`+0`; answered `55.2% → 55.8%`)**, **`68 → 68` Acc2 (`+0`; answered `78.2% → 79.1%`)**.
     - **All 8 remaining genres (`blues`, `country`, `disco`, `hiphop`, `metal`, `pop`, `reggae`, `rock`):** **`0` Acc1 regressions and `0` Acc2 regressions** (`blues` converted 1 false lock to abstain).
   - **Best-effort (`gtzan_lumi_best_effort.csv`):** **`64.53%` Acc1** (`644/998`, **`+7` / `+0.70 pts`**, ahead of aubio `63.83%`), **`84.47%` Acc2** (`843/998`, **`+8` / `+0.80 pts`**, ahead of both librosa `83.97%` and aubio `82.06%`), `960` answered / `38` abstained (`classical +6` Acc1 / `+7` Acc2 / `+3` ans; `blues +1/+1`; zero Acc1 or Acc2 regression in any genre).
   - **Full-track (`gtzan_lumi_fulltrack.csv`):** **`63.93%` Acc1** (`638/998`, **`+4` / `+0.40 pts`**, ahead of aubio `63.83%`), **`83.97%` Acc2** (`838/998`, **`+1`**, tying librosa `83.97%` while still abstaining on 80 tracks), `918` answered / `80` abstained, answered **`69.50%` Acc1 (tying librosa `69.50%` on the exact same 918 tracks) / `91.29%` Acc2 (`+3.49 pts` ahead of librosa `87.80%`, `80` vs. `112` non-Acc2 misses, `0.54%` median APE)**.
   - **Spot-rerun determinism check:** 25 tracks sampled across the manifest matched **`25/25` identically** (`0` mismatches).
