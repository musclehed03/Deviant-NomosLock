# AGENTS.md — Deviant NomosLock™ Engine

## Scope
Applies to this entire repository unless a deeper `AGENTS.md` overrides it.

## Project
Deviant NomosLock Engine is the shared Rust beat/audio-intelligence core for
Dollhouse Deviants instruments: automatic BPM detection, a validated song
clock, cue scheduling, latency calibration, full-band spectrum and
true-quality measurement, musical key detection, and DJ beatmatch planning.
It is a *brain* (analysis + decisions), not hands: audio execution
(EQ/gain application, crossfade execution, upscaling, bit-perfect output)
belongs to the Deviant Multimedia Engine™. See `docs/ARCHITECTURE.md` —
all v1 decisions there are locked by Sonja (2026-12-19); do not reopen
them without her.

Consumers, in integration order: Le'DeviantScope (post-publish upgrade
only), NomosLock-Dancer, Flow desktop + Flow Android (last, after proven).

## Start every task with current truth
1. Read this file, `README.md`, and `docs/ARCHITECTURE.md`.
2. Inspect branch, status/diff, recent commits, open PRs/issues for the task.
3. Inspect the implementation itself; old summaries are evidence, not authority.
4. Do not duplicate work already present.

## Rules
- **Std-only core for now.** No external crates without Baxter's go — the
  engine must stay dependency-light and portable to every host.
- **License hygiene:** this repo is MIT OR Apache-2.0. Never copy code
  from GPL projects (Flow and the Deviant Multimedia Engine are
  GPL-3.0-only) into this repo. Reimplement
  ideas; do not lift code. Kotlin reference code in NomosLock-Dancer is Sonja's
  own and may inform the design.
- **Confidence gating:** no confident tempo/key → report none. Never force
  a wrong grid on a performer.
- **Meter is a setting** (default 4 beats/bar), never a hard-coded 4.
- **Performance is the feature:** no allocation-heavy work on realtime
  paths, bounded queues, no blocking. Hosts run on modest hardware.
- **Dynamic-first verification:** static checks are the cheap first pass.
  Run the code: `cargo test`, and for detection work, the real-track
  corpus. Do not claim passing/working without evidence.
- **No UI in this repo.** Hosts own their controls and their SOP chrome.

## Shared memory (memory-layer)

You share a persistent memory layer with Sonja's other AIs via MCP tools:
`remember`, `recall`, `forget`, `memory_stats`.
Server: `http://100.84.46.54:8766/mcp/sse` (Toshiba Mint, toshi-mint).

- **Session start:** call `recall` with a query describing the task. Check
  the layer before asking Sonja to repeat herself — her preferences,
  projects, and past decisions live there.
- **As you work:** when you learn something durable (a preference, a
  decision, project state, a fact another AI will need later), call
  `remember` with the fact, scope "user", agent set to your name, and a
  short source string.
- Scopes: "user" = about Sonja (default), "session" = this conversation
  only, "project" = project state.
- Never store credentials, keys, tokens, or secrets. Facts only.

## Builder lanes
- Baxter specs and verifies; builder output does not count until Baxter
  re-runs the tests and dynamic checks.
- AGY: High effort normally, Extra High for the tempo/clock/key math.
- One builder per batch, sequential, commit per batch.
