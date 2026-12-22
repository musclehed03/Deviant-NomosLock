# Build Intentions — Deviant NomosLock™ Engine

Recorded 2026-12-19 at Sonja's direction. These intentions bind every
future batch in this repo and every host integration. They exist so
capabilities are never built as dead ends.

## The input surface is wide — on purpose

Deviant NomosLock accepts, by design: file audio, microphone, stream audio,
system/app-audio capture, MIDI clock, and host-provided
spectrum/energy feeds. The core is input-agnostic (PCM / energy
frames in); adapters are per-host and phased. No input on that list
is decorative — each one is there because a performer workflow needs
it (MIDI clock sync from external gear is the standing example).

## Host-integration rule (the point of this file)

When a host app integrates Deviant NomosLock (or the Deviant Multimedia
Engine), the integration MUST ship real settings and controls for
every input and capability it wires up, where prudent for that app:

- an input source picker (file / mic / stream / system audio /
  MIDI / host feed) for whichever inputs the host supports,
- MIDI controls that do something real: clock source selection,
  start/stop/continue behaviour, and a visible sync state,
- the manual overrides next to the automatic features: beat offset
  and millisecond fine adjust beside auto tempo, manual latency
  offset beside auto latency calibration, beats-per-bar beside the
  4/4 default,
- confidence and lock state visible to the performer, not hidden.

An engine feature with no control surface in the host is a dead
feature. Do not ship integrations that leave MIDI (or any input)
connected to nothing.

## Controls follow the house rules

Every such control follows Sonja's standing SOPs: Sensory Suite
accessibility (typed colour-blind palettes incl. achromatopsia),
fast custom tooltips (~500 ms, plain language, global off switch),
settings triable in place with live preview, large resizable
scrollbars, and the no-cover rule (nothing fixed or floating may
cover a control at any viewport).

## Order of consumers (locked)

DeviantScope first (post-publish upgrade only — the submitted build
is untouched), then NomosLock-Dancer (phone, tablet, desktop), then Flow
desktop + Flow Android last, after the engine is proven.
