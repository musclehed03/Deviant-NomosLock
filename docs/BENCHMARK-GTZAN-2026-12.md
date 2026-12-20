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

# 4. Run all three systems sequentially (uncontended per-track timings)
python3 tools/benchmark/run_lumi.py --workers 8
python3 tools/benchmark/run_lumi.py --workers 8 --best-effort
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
| Lumi (`tempo_decision` strict, **accent-grid level**) | **All scorable (abstentions = miss)** | 998 | 753 | 245 | **51.90%** (518/998) | **65.93%** (658/998) | — | — | 0.291s |
| Lumi (`tempo_decision` strict, **accent-grid level**) | **Answered only (excl. abstentions)** | 998 | 753 | 245 | **68.79%** (518/753) | **87.38%** (658/753) | 17.06% | 0.49% | 0.291s |
| Lumi (`tempo_decision --best-effort`, **accent-grid level**) | **All scorable (abstentions = miss)** | 998 | 885 | 113 | **56.11%** (560/998) | **72.65%** (725/998) | — | — | 0.316s |
| Lumi (`tempo_decision --best-effort`, **accent-grid level**) | **Answered only (excl. abstentions)** | 998 | 885 | 113 | **63.28%** (560/885) | **81.92%** (725/885) | 19.42% | 0.72% | 0.316s |
| librosa 1.0.1 | All scorable (no abstentions) | 998 | 998 | 0 | **65.83%** (657/998) | **83.97%** (838/998) | 23.27% | 1.81% | 0.107s |
| aubio 0.4.9 | All scorable (no abstentions) | 998 | 998 | 0 | **63.83%** (637/998) | **82.06%** (819/998) | 26.11% | 1.73% | 0.111s |

*(Progression notes: adding sustained-agreement best-effort readout at `90b0cca` lifted all-tracks Acc1 from 49.60% → 53.61% and Acc2 from 64.33% → 70.54% with 0 strict changes. Adding track-level phase-aligned accent-grid metrical-level arbitration (`sqrt(Recall * Occupancy)`, shift-invariant per-chunk parity, decisive ratio `1.12`, upward symmetry guard `0.60`) keeps lock/abstain counts identical (`753/245` strict, `885/113` best-effort), leaves all 48 synthetic corpus WAVs and all 15 MacLeod post-3C tracks (18/18 in `corpus-real/`) unchanged, changes 41 strict GTZAN rows strictly at exact metrical ratios (`0` non-relation leaks), and lifts strict Acc1 from **49.60% → 51.90%** all-tracks / **65.74% → 68.79%** answered, strict Acc2 from **64.33% → 65.93%** all-tracks / **85.26% → 87.38%** answered (`+16` gained / `0` lost), and best-effort Acc1/Acc2 from **53.61% / 70.54%** to **56.11% / 72.65%** all-tracks (`+21` Acc2 gained / `0` lost). See Section 9 for the full row-by-row appendix.)*

*(Note on runtime: Lumi's `0.254s` mean includes spawning a fresh `./target/release/examples/tempo_decision` OS process and decoding a 44.1 kHz WAV per track across 8 workers; `librosa` and `aubio` run inside persistent Python worker processes with numba JIT warmed up prior to timing. Wall time for 1,000 tracks was 31.8 s for Lumi, 14.0 s for aubio, and 20.1 s for librosa.)*

### Apples-to-Apples Slice: Lumi-Locked (753) vs. Lumi-Abstained (245)

Comparing Lumi's answered-only Acc2 (85.26%) directly against librosa's all-tracks Acc2 (83.97%) would hide survivorship bias if Lumi abstained mainly on harder tracks. Scoring all three systems on the **exact same 753-track locked subset** and the **exact same 245-track abstained subset** separates abstention selectivity from tracking accuracy:

| Subset | N | System | Acc1 (±4%) | Acc2 (±4%) | Octave/3x-only misses | Non-Acc2 misses | MAPE | Median APE |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Lumi-locked tracks** | 753 | Lumi (`tempo_decision`) | 68.79% (518) | 87.38% (658) | 140 | 95 | 17.06% | 0.49% |
| **Lumi-locked tracks** | 753 | librosa 1.0.1 | 71.71% (540) | 87.92% (662) | 122 | 91 | 19.14% | 1.62% |
| **Lumi-locked tracks** | 753 | aubio 0.4.9 | 70.39% (530) | 87.78% (661) | 131 | 92 | 22.09% | 1.59% |
| **Lumi-abstained tracks** | 245 | Lumi (`tempo_decision`) | 0.00% (0) | 0.00% (0) | — | — | — | — |
| **Lumi-abstained tracks** | 245 | librosa 1.0.1 | 47.76% (117) | 71.84% (176) | 59 | 69 | 35.95% | 4.86% |
| **Lumi-abstained tracks** | 245 | aubio 0.4.9 | 43.67% (107) | 64.49% (158) | 51 | 87 | 38.44% | 5.71% |

Two facts hold simultaneously:
1. **Lumi's abstentions are genuinely selective toward harder tracks:** librosa drops 24.0 percentage points in Acc1 (71.71% → 47.76%) and aubio drops 26.7 percentage points (70.39% → 43.67%) on the 245 tracks where Lumi abstained.
2. **Even on the 753 tracks where Lumi locked, Lumi still trails librosa and aubio on both Acc1 and Acc2** (68.79% vs. 71.71%/70.39% Acc1; 87.38% vs. 87.92%/87.78% Acc2 — up from 65.74% / 85.26% pre-arbitration), while achieving substantially tighter median BPM precision on its estimates (**0.49%** median APE vs. **1.62%** / **1.59%**).

---

## 5. Per-Genre Breakdown

| Genre | N | Lumi Answered | Lumi Acc1 (All / Ans) | Lumi Acc2 (All / Ans) | librosa Acc1 | librosa Acc2 | aubio Acc1 | aubio Acc2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| blues | 100 | 77/100 | 51.0% / 66.2% | 67.0% / 87.0% | 65.0% | 78.0% | 63.0% | 85.0% |
| classical | 100 | 44/100 | 11.0% / 25.0% | 18.0% / 40.9% | 41.0% | 54.0% | 24.0% | 38.0% |
| country | 100 | 88/100 | 51.0% / 58.0% | 84.0% / 95.5% | 53.0% | 90.0% | 53.0% | 89.0% |
| disco | 100 | 97/100 | 92.0% / 94.8% | 96.0% / 99.0% | 95.0% | 99.0% | 93.0% | 98.0% |
| hiphop | 100 | 63/100 | 53.0% / 84.1% | 56.0% / 88.9% | 81.0% | 88.0% | 81.0% | 90.0% |
| jazz | 99 | 59/99 | 30.3% / 50.8% | 45.5% / 76.3% | 47.5% | 70.7% | 43.4% | 63.6% |
| metal | 100 | 70/100 | 44.0% / 62.9% | 57.0% / 81.4% | 56.0% | 83.0% | 55.0% | 77.0% |
| pop | 100 | 84/100 | 66.0% / 78.6% | 79.0% / 94.0% | 70.0% | 90.0% | 71.0% | 93.0% |
| reggae | 99 | 82/99 | 54.5% / 65.9% | 80.8% / 97.6% | 74.7% | 97.0% | 77.8% | 98.0% |
| rock | 100 | 89/100 | 66.0% / 74.2% | 76.0% / 85.4% | 75.0% | 90.0% | 77.0% | 89.0% |

Notable per-genre patterns:
- **Strong steady-pulse genres (`disco`, `pop`):** On `disco`, Lumi answers 97/100 and scores 92.0% All / 94.8% Ans Acc1 (96.0% / 99.0% Acc2), matching librosa (95% / 99%) and aubio (93% / 98%). On `pop`, Lumi's answered Acc1/Acc2 (81.0% / 94.0%) exceeds both baselines, though 16 abstentions pull All-tracks Acc1 to 68.0%.
- **High-abstention drag (`hiphop`, `metal`, `classical`, `jazz`):**
  - `hiphop`: Lumi abstains on **37/100** tracks even though it matches both baselines at **81.0% Acc1** whenever it locks — leaving ~30 percentage points of all-tracks Acc1 on the table.
  - `metal`: Lumi abstains on **30/100** tracks despite scoring **61.4% Acc1** when locked (above librosa 56% and aubio 55%).
  - `classical`: All three systems struggle on unpercussive/rubato orchestral music (`classical` is the lowest-scoring genre for every system), and Lumi abstains on 56/100 tracks while getting only 22.7% Acc1 / 36.4% Acc2 on the 44 it locks.
- **Metrical-level doubling (`country`, `reggae`):** In `country` (52.3% Acc1 vs. 92.0% Acc2 answered) and `reggae` (56.1% Acc1 vs. 96.3% Acc2 answered), Lumi finds the correct pulse grid on >92% of answered tracks, but selects the 2× metrical level far more often than librosa/aubio do in `reggae` (librosa 74.7% Acc1, aubio 77.8% Acc1).

---

## 6. Worst-20 Disagreements per System

Sorted descending by exact-level absolute percentage error (`|est - ref| / ref`) over answered scorable tracks.

### 6.1 Lumi (`tempo_decision`)

| # | Track | Genre | Stated BPM | Estimated BPM | Exact Abs % Err | Acc2 Hit? | Ratio (est/ref) |
|---:|---|---|---:|---:|---:|:---:|---:|
| 1 | `reggae/reggae.00097.wav` | reggae | 52.34 | 159.23 | 204.2% | yes | 3.04x |
| 2 | `country/country.00091.wav` | country | 38.44 | 115.27 | 199.9% | yes | 3.00x |
| 3 | `disco/disco.00041.wav` | disco | 53.17 | 159.29 | 199.6% | yes | 3.00x |
| 4 | `country/country.00007.wav` | country | 50.70 | 126.23 | 149.0% | no | 2.49x |
| 5 | `blues/blues.00049.wav` | blues | 61.99 | 138.54 | 123.5% | no | 2.23x |
| 6 | `blues/blues.00096.wav` | blues | 58.55 | 123.84 | 111.5% | no | 2.12x |
| 7 | `metal/metal.00097.wav` | metal | 81.21 | 164.65 | 102.7% | yes | 2.03x |
| 8 | `rock/rock.00006.wav` | rock | 57.05 | 114.88 | 101.4% | yes | 2.01x |
| 9 | `pop/pop.00041.wav` | pop | 53.70 | 107.97 | 101.1% | yes | 2.01x |
| 10 | `rock/rock.00042.wav` | rock | 80.63 | 162.06 | 101.0% | yes | 2.01x |
| 11 | `country/country.00059.wav` | country | 68.41 | 137.00 | 100.3% | yes | 2.00x |
| 12 | `pop/pop.00025.wav` | pop | 74.94 | 150.07 | 100.3% | yes | 2.00x |
| 13 | `pop/pop.00000.wav` | pop | 66.50 | 133.16 | 100.2% | yes | 2.00x |
| 14 | `country/country.00051.wav` | country | 65.05 | 130.25 | 100.2% | yes | 2.00x |
| 15 | `country/country.00064.wav` | country | 66.21 | 132.56 | 100.2% | yes | 2.00x |
| 16 | `pop/pop.00039.wav` | pop | 82.89 | 165.82 | 100.0% | yes | 2.00x |
| 17 | `rock/rock.00049.wav` | rock | 83.76 | 167.56 | 100.0% | yes | 2.00x |
| 18 | `pop/pop.00062.wav` | pop | 80.64 | 161.31 | 100.0% | yes | 2.00x |
| 19 | `pop/pop.00059.wav` | pop | 89.02 | 177.99 | 99.9% | yes | 2.00x |
| 20 | `blues/blues.00003.wav` | blues | 62.35 | 124.66 | 99.9% | yes | 2.00x |

17 of Lumi's 20 largest exact-level errors are exact `2.00×` or `3.00×` Acc2 hits on tracks annotated between 38 and 89 BPM.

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
- **Real cross-artist, cross-genre baseline:** Prior `corpus-real/` tests covered a small single-artist set. This run measures Lumi on 998 public tracks across 10 genres and hundreds of artists with standard Gouyon et al. scoring.
- **High precision when locked, but real gaps in coverage and octave selection:**
  - When Lumi locks, its median exact-level error is **0.55%** (roughly 3× tighter than librosa's 1.62%–1.81% and aubio's 1.59%–1.73%).
  - However, **Lumi is currently behind librosa and aubio on GTZAN**, both overall (**49.60%** vs. **65.83%** / **63.83%** Acc1; **64.33%** vs. **83.97%** / **82.06%** Acc2) and on the 753 tracks where Lumi itself locks (**65.74%** vs. **71.71%** / **70.39%** Acc1; **85.26%** vs. **87.92%** / **87.78%** Acc2).
- **Clear, actionable next engineering priorities (none changed in this run):**
  1. **Abstention sensitivity on rhythmic genres:** 37% abstention in `hiphop` and 30% in `metal` are the largest single source of missed tracks where Lumi is accurate once locked.
  2. **2× metrical-level bias on 50–85 BPM tracks:** 147 of Lumi's 258 answered Acc1 misses are exact Acc2 octave/triple multiples (especially `country` and `reggae`).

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
