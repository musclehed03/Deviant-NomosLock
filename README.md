# Lumi-Core Engine

**The shared beat engine for Dollhouse Deviants visual instruments.**

Lumi-Core is a standalone engine — not a feature inside any one app. It is built
once, properly, and integrated into apps as needed. When it lands in an app, it
lands as a major upgrade: the app stops guessing the beat and starts *knowing* it.

## What it does

- **Automatic BPM detection** — find the tempo of a playing track without the
  user typing it in.
- **Song clock** — a validated, drift-corrected musical timeline: beat, bar,
  and phase, locked to the media timeline.
- **Cue scheduling** — fire visual events on beats and bars, ahead of time,
  sample-accurately enough for performance.
- **Beat phase + offset** — manual beat offset and millisecond fine adjustment
  applied on top of the detected clock, so a performer can nudge the grid
  instead of fighting it.
- **Latency calibration** — measure and compensate for spectrum/analysis delay
  and per-output-device latency, so what you see lands on what you hear.
- **Modulation routing** — route beat, bar, energy, and phase signals to visual
  parameters in any host app.

## Who consumes it

- **Le' DeviantScope** — audio visualizer. Today it ships with a manual tempo
  field and beat offset (a first slice). Lumi-Core replaces the manual grid
  with a detected, calibrated clock.
- **Lumi-Dancer** — camera light instrument for flow artists and VJs
  (Visual Jockeys). Today its motion languages run on a demo/manual rhythm.
  Lumi-Core gives them a real detected beat to dance to.
- Future Dollhouse Deviants instruments integrate the same engine instead of
  re-inventing beat logic per app.

## Status

**Specification stage.** No engine code yet — by design. The consumer apps ship
first on their own legs; Lumi-Core is not a blocker for any app's release, and
no release deadline rushes the engine. Open design decisions (implementation
language, host bindings for TypeScript/Tauri and Kotlin/Android, detection
algorithm) are tracked in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Principles

- **Provider-neutral, on-device first.** Beat detection runs locally; no cloud
  account, no AI service required.
- **The engine serves the apps, never the reverse.** An app must work — and be
  worth using — without Lumi-Core installed.
- **Performance is the feature.** Detection and scheduling must hold up live,
  on modest hardware, without degrading the host app's frame rate.

---

SONJA ON FIRE ★ CODER ★ DEV GIRL · [github.com/musclehed03](https://github.com/musclehed03) · [dollhousedeviants.com](https://dollhousedeviants.com)
