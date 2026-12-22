# Deviant NomosLock™ Engine — Architecture v1 (2026-12-19)

Decisions locked by Sonja, 2026-12-19. This replaces the v0 spec; the open
decisions from v0 are all closed below.

## Decisions (locked)

- **Language: one Rust native core.** Not TypeScript-first, not Kotlin-first.
  Doing it twice would cost at least double. One Rust core reaches every host:
  Tauri/Rust (DeviantScope, Flow desktop, future NomosLock-Dancer desktop),
  Android/Kotlin via JNI (NomosLock-Dancer, Flow Android port), and the Deviant
  Multimedia Engine (also Rust) directly.
- **License: MIT OR Apache-2.0** (dual, the Rust ecosystem standard). This is
  GPL-compatible: GPL hosts (Flow, GPL-3.0-only) may include it and stay GPL;
  commercial hosts (DeviantScope) may include it too. **Never copy GPL code
  (e.g. Flow's) into this repo** — that would contaminate the license.
- **Meter: 4/4 by default, never hard-locked.** Beats-per-bar is a setting
  (4 default; 3, 6, others must remain possible). Bar tracking must not
  assume 4 in its math.
- **Inputs: all of them, as adapters.** File playback, microphone, stream,
  system/app audio capture, MIDI clock, and host-provided spectrum/energy
  feeds. The core is input-agnostic: adapters produce PCM blocks or energy
  frames; the core never knows which source they came from.
- **Music videos are first-class** (Sonja, 2026-12-19). Everything in this
  engine — tempo, clock, spectrum, quality, key, DJ planning — works on
  music videos exactly as on audio tracks: the video's audio channel
  drives the analysis, and DJ plans carry a video transition on the same
  musical grid, so picture and sound crossfade together. Flow is a
  music-video-first host; an audio-only engine would miss the point.
- **Auto latency calibration: in v1.** Manual offset ships too and remains
  the performer's override.
- **Musical key detection: in v1, prior to shipping.** Required for harmonic
  mixing in the DJ planner; it is a ship gate, not a post-v1 extra.
- **Brain / hands split with the Deviant Multimedia Engine™ (DME):**
  Deviant NomosLock is the *brain* — it reads audio and decides. DME is the *hands* —
  it executes: EQ/gain application, crossfade and tempo-adjust execution,
  upscaling, bit-perfect output. Both are Rust; they share the types defined
  in this crate. Hosts (Flow, Flow Android, DeviantScope, NomosLock-Dancer) call
  both. Deviant NomosLock also *verifies* DME: its quality measurement proves whether
  upgrade processing is actually running on a track, before and after.
- **Locked shared 31-band frequency definition (20 Hz–20 kHz):**
  Every product in the Dollhouse Deviants family — Deviant NomosLock's spectrum
  analysis, DeviantScope's spectrum display, and Flow's 31-band EQ — reads
  the **exact same** 31 log-spaced third-octave band definition over
  `[20 Hz, 20_000 Hz]` (the EasyEffects log-scale frequency mapping,
  reimplemented clean-room from the mathematics; no GPL code copied):
  for band `k` in `0..31`, `low_hz(k) = 20 * 10^(3*k/31)`,
  `high_hz(k) = 20 * 10^(3*(k+1)/31)`, and geometric center
  `center_hz(k) = sqrt(low_hz(k) * high_hz(k))` (band 15 centered at the
  exact geometric midpoint `sqrt(20 * 20_000) ≈ 632.46 Hz`, bandwidth `3/31`
  decades ≈ `0.3215` octaves, zero overlap and zero gaps). Exposed by `nomoslock::spectrum::band_definitions()`,
  `band_center_hz()`, and `band_for_frequency()` so a frequency means the
  exact same band in every app.
- **Consumer order:** (1) DeviantScope, as a post-publish upgrade only —
  nothing here may delay its Dec 31, 2026 publish; (2) NomosLock-Dancer
  (phone, then tablet, then desktop/laptop); (3) Flow desktop + Flow
  Android, last, only after the engine is proven and most bugs are ironed
  out in the earlier hosts.
- **Prove standalone first.** No host integration until the core passes the
  real-track test corpus (generated exact-BPM loops, published-BPM tracks,
  cross-detector agreement set).

## Modules

1. **input** — the adapter contract: timestamped PCM blocks and energy
   frames in a single monotonic time domain. Source-agnostic.
2. **analyzer** — onset and energy analysis: spectral flux, low/mid/high
   bands, transient (kick/snare/hat-style) lanes. Generalizes the design
   proven in NomosLock-Dancer's Kotlin `BandMusicAnalyzer`.
3. **tempo** — tempo tracking: BPM estimate with confidence, half/double
   disambiguation, drift tracking. Confidence gating is a hard rule:
   no confident tempo → no grid, never a forced wrong grid.
4. **clock** — the song clock: media time ↔ musical time (beat, bar,
   phase), manual beat offset + millisecond fine adjustment, latency
   offset applied, phase preserved across BPM changes.
5. **cue** — cue scheduler: hosts register cues on musical time; the
   engine fires them with look-ahead so visuals land on the beat.
6. **latency** — calibration: measures analysis-path and output-device
   delay, produces the per-device offset the clock applies.
7. **modulation** — the modulation bus: beat/bar/phase/energy/key signals
   hosts route to visual parameters, with smoothing, bounds, and the
   Reduced Motion / Reduced Flash caps defined in NomosLock-Dancer.
8. **spectrum** — locked shared 31-band log-spaced spectrum analysis
   (`20 Hz–20 kHz`, see above), track-level percentile spectra, gated
   loudness (BS.1770-4 approximation) and dynamics, and **true-quality
   measurement**: spectral ceiling, lossy-origin classification (with
   `Unknown` abstention and strict anti-over-claim rules), container vs.
   true content sample rate, and `verify_upgrade(before, after)` checks.
   Feeds honest quality badges (the seal shows ACTUAL quality, never
   selected quality) and computes clamped, smoothed 31-band auto-EQ curves
   for DME to apply.
9. **key** — musical key detection (pitch class, mode, confidence),
   Camelot-style compatibility for harmonic mixing.
10. **dj** — the DJ mix planner: given two tracks' BPM, phase, key, and
    energy, produce a beatmatch plan — tempo-adjust ratio (capped,
    ~±6%; beyond the cap, plan a bar-aligned cut or echo-out instead of
    forcing it), bar-aligned fade length, incoming start cue, and for
    music videos a video transition on the same bars. Applies to endless
    play AND user-built playlists AND music videos: no car crashes, ever.
    Also scores next-track compatibility for endless-play selection.

## Host contract

A host provides: an input adapter, a media clock, and offset settings.
The engine provides: tempo, phase, cues, modulation signals, EQ/quality
readings, and mix plans. A host must remain fully usable with the engine
absent — manual tempo mode is the permanent fallback, not a deprecated
path.

## Non-goals for v1

- No cloud sync, no accounts, no AI inference requirement. On-device only.
- No automatic song-structure analysis (verse/chorus) — beats, bars, key.
- No host UI. Deviant NomosLock is an engine; each app keeps its own controls.
- No audio *execution* (filtering, amplification, playback) — that is the
  Deviant Multimedia Engine's job (brain/hands split, above).

---

SONJA ON FIRE ★ CODER ★ DEV GIRL · [github.com/musclehed03](https://github.com/musclehed03) · [dollhousedeviants.com](https://dollhousedeviants.com)
