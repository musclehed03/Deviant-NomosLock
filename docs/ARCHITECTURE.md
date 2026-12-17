# Lumi-Core Engine — Architecture (v0, specification stage)

## Purpose

One beat engine, shared by every Dollhouse Deviants visual instrument, instead
of per-app tempo code. Le' DeviantScope currently implements a manual first
slice (tempo field 40–240 BPM, beat-offset options, millisecond fine
adjustment — see its `model.ts`). Lumi-Dancer currently runs a demo/manual
rhythm transport. Lumi-Core replaces both with detected, calibrated time.

## Modules

1. **Analyzer** — consumes an audio stream (file playback, live input, or a
   host-provided spectrum/energy feed) and produces energy/onset data.
2. **Tempo tracker** — estimates BPM, tracks drift, and maintains beat phase.
   Must degrade gracefully: no confident tempo → no grid, never a wrong grid
   forced on the performer.
3. **Song clock** — maps media time ↔ musical time (beat, bar, phase) using
   the tempo tracker plus manual beat offset and fine adjustment supplied by
   the host.
4. **Cue scheduler** — hosts register cues against musical time; the engine
   fires them with look-ahead so visuals land on the beat, not after it.
5. **Latency calibrator** — measures analysis-path and output-device delay;
   exposes a per-device offset the song clock applies automatically.
6. **Modulation bus** — publishes beat/bar/phase/energy signals hosts route
   to visual parameters.

## Host contract

A host app provides: an audio/energy feed, a media clock, and offset settings.
The engine provides: tempo, phase, cues, and modulation signals. A host must
remain fully usable with the engine absent (manual tempo mode is the permanent
fallback, not a deprecated path).

## Open decisions (Sonja's calls, not yet made)

- Implementation language and distribution: shared TypeScript package first
  (DeviantScope / Tauri hosts), Kotlin port or native core for Lumi-Dancer —
  or a single native core with bindings for both.
- Detection algorithm family (onset + autocorrelation vs. comb-filter /
  dynamic programming beat tracking) — to be chosen by prototyping against
  real tracks from Sonja's library, judged live, not on paper.
- Whether the calibrator ships in v1 of the engine or follows.

## Non-goals for v1

- No cloud sync, no accounts, no AI inference requirement.
- No automatic *song-structure* analysis (verse/chorus) — beats and bars only.
- No host UI. Lumi-Core is an engine; each app keeps its own controls and look.
