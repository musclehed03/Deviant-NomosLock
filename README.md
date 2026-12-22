[![Title card](title-card.png)](https://github.com/musclehed03)

[github.com/musclehed03](https://github.com/musclehed03) · [dollhousedeviants.com](https://dollhousedeviants.com)

# Deviant NomosLock™ Engine

The shared beat and audio-intelligence core for Dollhouse Deviants
instruments — one Rust engine that every host binds to, so tempo, phase,
EQ truth, key, and DJ mixing logic are written once and proven once.

## What it does

- **Automatic BPM detection** with confidence — no confident tempo, no grid
- **A validated song clock** — beat, bar, and phase, drift-corrected, with
  manual beat offset and millisecond fine adjustment
- **Cue scheduling** on musical time, with look-ahead
- **Auto latency calibration** per output device
- **Full-band spectrum, loudness, and true-quality measurement** —
  including fake-lossless (spectral cutoff) detection, so quality badges
  can show *actual* quality, never selected quality
- **Musical key detection** for harmonic mixing
- **DJ beatmatch planning** — tempo-matched, bar-aligned crossfade plans
  for endless play *and* user-built playlists. No car crashes, ever.
- **Music videos included** — everything above works on music videos too:
  the audio channel drives the analysis, and mix plans carry the video
  transition on the same bars, so picture and sound fade together.

## Brain, not hands

Deviant NomosLock *reads and decides*. The **Deviant Multimedia Engine™** *executes*:
EQ/gain application, crossfade and tempo-adjust execution, upscaling,
bit-perfect output. Both are Rust and share this crate's types. Deviant NomosLock
also verifies the Multimedia Engine — its measurements prove whether
upgrade processing is actually running on a track.

## Hosts (in integration order)

1. **Le'DeviantScope** — post-publish upgrade only
2. **NomosLock-Dancer** — phone, then tablet, then desktop/laptop
3. **Flow** (desktop + Android port) — last, once proven

Inputs are adapters: file playback, microphone, stream, system/app audio
capture, MIDI clock, host spectrum feed. The core never knows which.

Every host stays fully usable without the engine — manual tempo is the
permanent fallback. On-device only: no cloud, no accounts, no AI required.

## Status

Scaffold (2026-12-19): workspace, architecture v1, module foundation.
See `docs/ARCHITECTURE.md` for the locked decisions and module map, and
`docs/VISUALIZER-RESEARCH.md` for the visualizer research notes.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. GPL hosts may include it (it is GPL-compatible); nothing
GPL may be copied *into* it.

---

SONJA ON FIRE ★ CODER ★ DEV GIRL · [github.com/musclehed03](https://github.com/musclehed03) · [dollhousedeviants.com](https://dollhousedeviants.com)
