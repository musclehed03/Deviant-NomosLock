# Joining contract — Designer Core-Engine™

Decided by Sonja Kelley, 2026-12-21. This document is the contract between
Deviant NomosLock™ Engine (the brain), the Deviant Multimedia Engine™ (the hands), and
their combined product. It lives in this repo because Deviant NomosLock is the half
with the strictest hygiene rules; the same rules are binding on the other two
repos.

## The three artifacts

| Artifact | Repo | Job |
|---|---|---|
| Deviant NomosLock Engine | `musclehed03/Deviant NomosLock` | Brain only: analysis, measurement, decisions. For projects that never touch playback (e.g. Le'DeviantScope). |
| Deviant Multimedia Engine | `musclehed03/Deviant-Multimedia-Engine` | Hands only: applies EQ/gain, executes crossfades and tempo changes, output. For projects that only need the execution layer. |
| Designer Core-Engine | `musclehed03/Designer-Core-Engine` | The combined product: brain + hands in one dependency, for projects that want the whole engine. |

Both halves stay separate and alive. Some projects need one OR the other;
some need both. The combined repo is an **addition**, never a replacement.

## Rules

1. **Assembly only.** Designer Core-Engine contains no feature development.
   It pins verified heads of the two halves and wires them together. A fix or
   feature lands in its home repo first; only then does the combined repo's
   pin move. No drift, no third copy of anything.

2. **Dependency flows one way.** The combined repo depends on both halves.
   The Multimedia Engine may depend on Deviant NomosLock's types (see the seam
   below). **Deviant NomosLock must never depend on the Multimedia Engine**, and no
   code from it may be copied into this repo.

3. **License math, stated plainly.**
   - Deviant NomosLock Engine: MIT OR Apache-2.0. Unchanged by this joining. (The
     proprietary question is a separate, later decision and is not affected.)
   - Deviant Multimedia Engine: GPL-3.0-only.
   - Designer Core-Engine ships under GPL-3.0 overall, because the
     combination includes the GPL half. Its README must say so up front.
   - Rule 2 exists to protect Deviant NomosLock's permissive license: one GPL
     dependency flowing the wrong way would swallow it.

4. **The seam is data, not code.** Brain and hands share types, never
   implementations. The contract surface of this crate is:
   - spectrum: the 31-band definition, `EqCurve`, `QualityReport`
   - DJ planning: the mix plan types in `dj`
   - tempo: `TempoReadout` (a `BestEffort` readout can never be represented
     as a lock downstream), `TempoEstimate`
   - clock: `SongClock`, `MusicalPosition`, `Meter`
   - key: `MusicalKey`, Camelot types, `KeyDecision`
   - latency: the calibration profile types
   Before the v1 freeze, this surface gets an explicit stability pass:
   contract types are the public API; everything else is internal and may
   move.

5. **Pin discipline.** Every consumer pins exact git revisions, never
   floating branches. Precedent: Le'DeviantScope pins
   `nomoslock @ 25f5666`. The combined repo pins both halves the same way,
   so a combined build is reproducible while the halves keep evolving.

6. **Assembly gate.** The first assembly happens only when all three hold:
   1. Deviant NomosLock reaches its v1 freeze (accuracy sequence complete, freeze
      tag cut).
   2. The Multimedia Engine's proof loop runs green against the frozen
      brain.
   3. The combined repo's first integration test passes end to end:
      brain plans → hands execute → brain measures the result and verifies
      the quality change actually happened. That verify loop is the combined
      product's signature; if it cannot prove the loop, it does not ship.

7. **Consumers are unaffected.** Hosts may keep depending on either half
   directly. The combined product's existence changes nothing for
   Le'DeviantScope, NomosLock-Dancer, or Flow.
