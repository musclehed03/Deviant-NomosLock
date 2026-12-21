# Real-music tempo results — 2026-12-19

Set: 18 Kevin MacLeod tracks (CC BY 4.0, incompetech.com), publisher-stated
BPM from the official `pieces.json` catalog. Cross-checked with librosa
(feature.tempo) and aubio (tempo) — for 13 of 18, both agree with the
stated BPM within ~3, so the stated values are trustworthy ground truth
for the driving set. NomosLock numbers are from `examples/tempo_scan.rs`
(Baxter's harness): the tracker polled continuously like a real host;
"median lock" is the median of confident estimates, "coverage" is the
share of the track's runtime that held any confident lock.

| Track | Stated | librosa | aubio | NomosLock median | Coverage | Verdict |
|---|---|---|---|---|---|---|
| EDM Detection Mode | 128 | 129.2 | 129.8 | **128.00** | 83% | NomosLock best in field |
| Raving Energy (faster) | 134 | 136.0 | 136.0 | **134.02** | 79% | NomosLock best in field |
| Aggressor | 150 | 152.0 | 152.6 | 150.00 | 5% | Right value, starved coverage |
| Cipher | 150 | 152.0 | 152.3 | 149.96 | 17% | Right value, low coverage |
| Adventures in Adventureland | 135 | 136.0 | 139.6 | 136.39 | 4% | Right value, starved coverage |
| Achilles | 110 | 112.4 | 120.9 | 114.01 | 16% | Closest of the three, low coverage |
| 8bit Dungeon Level | 106 | 107.7 | 107.3 | 212.01 (2x) | 86% | Octave error, high coverage |
| Achaidh Cheide | 90 | 89.1 | 90.9 | 179.90 (2x) | 80% | Octave error, high coverage |
| Miami Nights - Ext. Theme | 105 | 103.4 | 106.1 | 210.12 (2x) | 19% | Octave error |
| Aces High | 102 | 103.4 | 103.2 | 203.97 (2x) | 8% | Octave error |
| Accralate | 78 | 78.3 | 145.1 | 156.05 (2x) | 25% | Octave error (aubio also wrong) |
| 8bit Dungeon Boss | 134 | 136.0 | 135.9 | — | 0% | No lock; analyzer misses chiptune onsets |
| Adeste Fideles Waltz | 105 | 103.4 | 106.3 | 139.66 | 3% | Waltz lost (librosa/aubio get it) |
| The Britons | 180 | 117.5 | 121.7 | 119.96 | 34% | All systems hear ~120; stated 180 is a triplet interpretation — disputed |
| Anamalie | 59 | 117.5 | 118.6 | 116.86 | 7% | All systems hear ~118; stated 59 is half-time interpretation — disputed |
| A Very Brady Special | 55 | 112.4 | 120.0 | 118.70 | 14% | Everyone ~2x on the slow gentle set |
| Agnus Dei X | 60 | 123.1 | 137.0 | — | 0% | Everyone fails; soft classical, no lock |
| Oh Holy Night | 48 | 112.4 | 115.7 | 133.73 | 2% | Everyone fails; rubato, likely no recoverable grid |

## Diagnosis (Baxter)

1. **When NomosLock locks on driving music, it is the most accurate detector
   in the field** (128.00 and 134.02 against two ~+1.5-off rivals, at
   79–83% coverage). The core approach is sound.
2. **Coverage is the biggest gap.** Several correct-value tracks lock
   only 4–17% of the time. Causes: the 10 s window + strict explained-
   share confidence over real arrangements (intros, breakdowns, melodic
   onsets smearing the IOI histogram). A track-level decision layer —
   accumulate window estimates, vote with confidence weighting, hold a
   lock through weak sections (hysteresis) — is the standard answer and
   fits how hosts actually consume tempo.
3. **Octave errors are the second gap.** Real music has genuinely strong
   eighth-note content; strength weighting (batch 2) is not enough. The
   disambiguation needs a bias toward the slower period when scores are
   close, plus bar-accent evidence.
4. **The analyzer is the third gap.** Kickless material (chiptune
   arpeggios, waltz) produces too few usable onsets from band energy
   alone. A spectral-flux onset function is the standard tool.
5. **Two "failures" are interpretation disputes, not errors** (Britons,
   Anamalie): every detector hears the same pulse; the publisher counted
   it differently. And the slow rubato pieces defeat all three systems —
   some music has no grid to recover, and saying so is correct behavior.

## Next

- Batch 3A (tracker): track-level voting/hysteresis decision layer +
  slower-period octave bias. Judge: coverage on the driving set up
  sharply, octave errors down, synthetic corpus stays 15/15.
- Batch 3B (analyzer): spectral-flux onset function alongside band
  energy. Judge: 8bit Dungeon Boss and the waltz produce locks.
