# Deviant NomosLock™ Engine — v1 API stability

**Frozen 2026-12-21 by Sonja's decision.** This is the v1.0.0 contract
surface: the types and entry points consumers (Le'DeviantScope, the Deviant
Multimedia Engine, Designer Core-Engine™, future hosts) may pin against.
Per `docs/JOINING-DESIGNER-CORE-ENGINE.md` rule 4, this pass was owed at the
freeze; this document is it.

## Frozen at v1.0.0 — measured state

GTZAN (998 scorable tracks, Marchand–Peeters annotations, Acc1/Acc2 at ±4%):

| Mode | Acc1 (all) | Acc2 (all) | Abstentions |
|---|---|---|---|
| Streaming (live) | 65.67% | 81.88% | 85 |
| Full-track (file) | 67.57% | 83.58% | 82 |
| Best-effort | 67.37% | 84.58% | 39 |

Reference points: librosa Acc1 65.83%, aubio 63.83% (all-tracks). Median
absolute percentage error when locked: 0.55%. Synthetic corpus: 41 exact
locks, 7 correct abstentions. Key detection: 24/24 synthetic keyed loops
exact. Full detail: `docs/BENCHMARK-GTZAN-2026-12.md`.

## Contract surface (stable)

Changes to these types after v1.0.0 require a major-version bump and a note
to every pinned consumer before the pin moves.

- **Tempo**: `TempoReadout` — including the rule that a `BestEffort` readout
  can never be represented as a lock downstream; `TempoEstimate`;
  `onset_tempo` decision entry points (streaming windows, `best_effort()`,
  full-track `analyze_track`).
- **Clock**: `SongClock`, `MusicalPosition`, `Meter` (beats-per-bar is a
  setting, never assumed 4).
- **Key**: `MusicalKey`, `Mode`, `PitchClass`, Camelot mapping,
  `KeyDecision`, `ChromaKeyTracker`.
- **Spectrum / quality**: the shared 31-band definition
  (`low_hz(k) = 20 * 10^(3k/31)`, 20 Hz–20 kHz), `EqCurve`, `QualityReport`
  (spectral ceiling, lossy-origin classification with corroboration gate,
  content sample rate, upgrade verification fields).
- **DJ planning**: the mix-plan types in `dj` (tempo-adjust cap ±6%,
  bar-aligned joins, `video_fade_bars` for music videos).
- **Cues**: `Cue`, `CueScheduler` / `MusicalCueScheduler`, `LatePolicy`.
- **Latency**: the calibration profile and estimator entry points in
  `latency`.
- **Modulation**: the bus types in `modulation`.

## Internal (may move without a major bump)

Analyzer internals (`band_analyzer` lane weights and thresholds,
`onset_tempo` scoring constants and arbitration parameters), corpus and
benchmark tooling, examples. Internal changes must still pass the full
verification gates (test suite, synthetic corpus, GTZAN re-score with no
unexplained movement) before they land on `main`.

## Post-freeze change policy

- Bug fixes that do not change the contract surface: patch releases.
- New capabilities added without changing existing contract types: minor
  releases.
- Any change to a contract type's shape or meaning: major release, and the
  joining contract's pin discipline applies — consumers move their pins
  deliberately, never by floating.
