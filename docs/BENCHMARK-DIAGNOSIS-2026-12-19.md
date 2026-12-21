# GTZAN Abstention Diagnosis — 2026-12-19

Why did Deviant NomosLock abstain on 245 of 998 scorable GTZAN tracks?
Measured by Baxter with the repo's own instruments: the three
benchmark CSVs (all systems, same tracks) and `tempo_scan` (the raw
window tracker) on a 12-track sample of abstentions across the five
worst genres.

## The abstentions, by genre and tempo

- Genre: classical 56, jazz 40, hiphop 37, metal 30, blues 23,
  reggae 17, pop 16, country 12, rock 11, disco 3.
- Stated-BPM bands are spread evenly (<70: 36; 70–100: 79;
  100–140: 76; >140: 54) — not purely a slow-track problem.
- The pulse is usually *there*: on the exact tracks NomosLock refused,
  librosa scores Acc1 on 117 and Acc2-level on 59 more (176/245
  findable); aubio 158/245. NomosLock is stricter than the field, not
  deafer than the field.

## The 12-track window sample (stated → window median, lock share)

| Track | Stated | Window median | Locks | Class |
|---|---:|---:|---:|---|
| hiphop.00000 | 119.18 | 119.15 | 10% | right, starved |
| hiphop.00004 | 96.55 | 96.09 | 11% | right, starved |
| classical.00001 | 113.30 | 112.56 | 11% | right, starved |
| hiphop.00002 | 99.33 | 148.78 (×1.5) | 4% | level-split |
| metal.00003 | 196.22 | 96.65 (×½) | 1% | level-split |
| jazz.00001 | 68.63 | 45.80 (×⅔) | 15% | level-split |
| blues.00001 | 67.77 | 134.98 (×2) | 4% | level-split |
| metal.00000 | 93.96 | 125.03 | 4% | wrong basin |
| blues.00009 | 81.86 | 100.14 | 15% | wrong basin |
| metal.00002 | 111.41 | — | 0% | silent |
| jazz.00003 | 70.16 | — | 0% | silent |
| classical.00003 | 65.83 | — | 0% | silent |

## Cause breakdown (sample of 12; treat proportions as indicative)

- **Right but starved (~25%)**: the window tracker finds the true
  tempo almost immediately, but in too few windows for the
  decision layer's duration-weighted evidence bar. Recoverable in
  the decision layer: credit *sustained agreement* (a stable
  candidate held across the track) rather than raw lock share.
- **Level-split (~33%)**: evidence exists at a metrical relative
  (×2, ×½, ×1.5, ×⅔) and the levels split the vote. Recoverable
  by track-level accent-grid level selection; converts at Acc2
  immediately, at Acc1 when the level call is right.
- **Wrong basin (~17%)**: weak candidates at no clean relation.
  Partly decision-layer (don't let a 4% basin outvote silence),
  partly front-end.
- **Silent (~25%)**: the window tracker never locks in 30 s —
  dense metal walls, sparse jazz, rubato classical. The front-end
  finds nothing to vote on. Only a beat-tracking path follower
  (DP over the onset stream) or front-end sensitivity work
  touches these, and rubato classical may stay honestly
  abstained by design.

## Fix sequence this implies

1. **Coverage brief (decision layer)**: sustained-agreement
   evidence in the vote, plus a **best-effort readout** — hosts
   choose strict (performer clock: lock or abstain, unchanged) or
   best-effort (leading candidate with its confidence labeled).
   Attacks starved + part of level-split without touching the
   strict path's discipline.
2. **Level-selection brief**: accent-grid level choice at track
   level (the mechanism that fixed Adventures, generalized),
   gated on BOTH benchmarks (GTZAN + MacLeod) so the bias can't
   just flip direction.
3. **Beat-tracker brief (the big one)**: dynamic-programming
   path over the existing onset front-end; attacks the silent
   quarter and level selection structurally.

Every step re-runs GTZAN + the full synthetic/real regression
gates, and the results doc updates either way the numbers land.
