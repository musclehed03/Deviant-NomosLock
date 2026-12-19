#!/usr/bin/env python3
"""Generate the Lumi-Core ground-truth test corpus.

Every file is synthesized at an EXACT known tempo, so the truth is known
by construction: BPM, meter, and the first downbeat's position are in
corpus/manifest.json. Detection work is judged against this manifest.

Stdlib only. Usage: python3 tools/generate_corpus.py [out_dir]
Default out_dir: corpus/ next to the repo root.
"""
import json
import math
import os
import random
import struct
import sys

SR = 44100
LEAD_IN = 0.5  # seconds of silence before the first downbeat
DURATION = 24.0


def kick(t):
    # Sine with pitch drop 150 -> 40 Hz, exponential decay.
    dur = 0.25
    if t < 0 or t >= dur:
        return 0.0
    phase = 2 * math.pi * (150 * t + (40 - 150) * (t * t) / (2 * dur))
    return math.sin(phase) * math.exp(-t * 14) * 0.9


def snare(t, rng):
    dur = 0.14
    if t < 0 or t >= dur:
        return 0.0
    noise = rng.uniform(-1, 1) * math.exp(-t * 30)
    tone = math.sin(2 * math.pi * 190 * t) * math.exp(-t * 22) * 0.4
    return (noise * 0.5 + tone) * 0.8


def hat(t, rng, prev):
    dur = 0.05
    if t < 0 or t >= dur:
        return 0.0, prev
    n = rng.uniform(-1, 1)
    hp = n - prev  # crude highpass
    return hp * math.exp(-t * 90) * 0.35, n


def render(events, duration=DURATION):
    """events: list of (start_time, kind). Returns list of float samples."""
    n = int(SR * duration)
    buf = [0.0] * n
    rng = random.Random(1234)
    # Pre-generate snare/hat clips once per kind for consistency.
    # NOTE: each clip gets ONE persistent rng — creating a fresh Random
    # per sample would return the same first draw every time and turn
    # the noise into a constant (found in verification, 2026-12-19).
    clips = {"kick": [kick(i / SR) for i in range(int(SR * 0.25))]}
    snare_rng = random.Random(7)
    clips["snare"] = [snare(i / SR, snare_rng) for i in range(int(SR * 0.14))]
    hat_rng = random.Random(9)
    hat_clip = []
    prev = 0.0
    for i in range(int(SR * 0.05)):
        v, prev = hat(i / SR, hat_rng, prev)
        hat_clip.append(v)
    clips["hat"] = hat_clip
    clips["stab"] = [stab(i / SR) for i in range(int(SR * 0.18))]
    clips["chop"] = [chop(i / SR) for i in range(int(SR * 0.09))]
    for start, kind in events:
        clip = clips[kind]
        off = int(start * SR)
        for i, s in enumerate(clip):
            if 0 <= off + i < n:
                buf[off + i] += s
    # Soft clip.
    return [max(-1.0, min(1.0, x)) for x in buf]


def drums(bpm, meter=4):
    beat = 60.0 / bpm
    events = []
    t = LEAD_IN
    bar = 0
    while t < DURATION - 1.0:
        for b in range(meter):
            bt = t + b * beat
            if meter == 3:
                # Waltz: kick on 1, hats on 2 and 3.
                events.append((bt, "kick" if b == 0 else "hat"))
            else:
                events.append((bt, "kick"))
                if b in (1, 3):
                    events.append((bt, "snare"))
                events.append((bt + beat / 2, "hat"))  # offbeat hat
        t += meter * beat
        bar += 1
    return events


def clicks(bpm):
    beat = 60.0 / bpm
    events = []
    t = LEAD_IN
    while t < DURATION - 1.0:
        events.append((t, "kick"))
        t += beat
    return events


def drift_events(bpm_from, bpm_to):
    """Tempo ramps linearly from bpm_from to bpm_to across the file."""
    events = []
    t = LEAD_IN
    elapsed = 0.0
    while t < DURATION - 1.0:
        frac = elapsed / DURATION
        bpm = bpm_from + (bpm_to - bpm_from) * frac
        events.append((t, "kick"))
        if int(elapsed * 2) % 2 == 0:
            pass
        step = 60.0 / bpm
        t += step
        elapsed += step
    return events


def stab(t, base=110.0):
    # Broadband chord stab ("guitar hit"): harmonic stack with fast decay.
    # Energy in ALL bands at once — models an instrument striking exactly
    # on the beat alongside the kick (one beat, many layers).
    dur = 0.18
    if t < 0 or t >= dur:
        return 0.0
    v = 0.0
    for mult, gain in ((1, 0.5), (2, 0.35), (3, 0.25), (4, 0.18), (5, 0.12)):
        v += math.sin(2 * math.pi * base * mult * t) * gain
    return v * math.exp(-t * 16) * 0.7


def chop(t):
    # Short offbeat guitar chop with modest low-band bleed (real guitar
    # chords are not band-limited; some energy always reaches the lows).
    dur = 0.09
    if t < 0 or t >= dur:
        return 0.0
    v = math.sin(2 * math.pi * 220 * t) * 0.22 + math.sin(2 * math.pi * 440 * t) * 0.3
    return v * math.exp(-t * 30) * 0.6


def layered(bpm):
    """Rock-beat layering test (Sonja's catch, 2026-12-19): kick + snare +
    a full chord stab land on the SAME instant (one beat, several
    instruments) and offbeat chops bleed into the low band between beats.
    A correct tracker still reads exactly `bpm` — simultaneous hits must
    coalesce to one onset, and bleed must not invent extra beats."""
    beat = 60.0 / bpm
    events = []
    t = LEAD_IN
    while t < DURATION - 1.0:
        for b in range(4):
            bt = t + b * beat
            events.append((bt, "kick"))
            events.append((bt, "stab"))
            if b in (1, 3):
                events.append((bt, "snare"))
            events.append((bt + beat / 2, "hat"))
            events.append((bt + beat / 2, "chop"))
        t += 4 * beat
    return events


def doublekick(bpm):
    """Reverse-guard test (Sonja's catch, 2026-12-19): every beat carries
    a REAL double-kick — a second kick one 16th note later (~100 ms at
    150 BPM, inside the analyzer's 120 ms refractory). Deduplication must
    not erase the grid (tempo still reads `bpm`), and the doubles must
    not shove the read to a wrong tempo either. Overcorrection and
    undercorrection are both failures."""
    beat = 60.0 / bpm
    events = []
    t = LEAD_IN
    while t < DURATION - 1.0:
        for b in range(4):
            bt = t + b * beat
            events.append((bt, "kick"))
            events.append((bt + beat / 4, "kick"))  # the double
            if b in (1, 3):
                events.append((bt, "snare"))
            events.append((bt + beat / 2, "hat"))
        t += 4 * beat
    return events


def nobeat():
    """Slow random swells of noise: energy, but no periodic beat.
    A correct tempo tracker must report NO confident tempo for this."""
    rng = random.Random(42)
    n = int(SR * DURATION)
    buf = [0.0] * n
    # Random-walk amplitude envelope, slow.
    env = 0.3
    for i in range(n):
        env += rng.uniform(-0.00008, 0.00008)
        env = max(0.05, min(0.6, env))
        buf[i] = rng.uniform(-1, 1) * env * 0.4
    return buf


def write_wav(path, samples):
    with open(path, "wb") as f:
        data = b"".join(struct.pack("<h", int(s * 32767)) for s in samples)
        f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16))
        f.write(b"data" + struct.pack("<I", len(data)) + data)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus"
    )
    os.makedirs(out, exist_ok=True)
    manifest = {"sample_rate": SR, "lead_in_seconds": LEAD_IN, "files": []}

    specs = []
    for bpm in (50, 60, 70, 85, 100, 120, 122, 128, 140, 160, 174):
        specs.append((f"drums_{bpm:03d}.wav", drums(bpm), float(bpm), 4))
    specs.append(("waltz_090_3-4.wav", drums(90, meter=3), 90.0, 3))
    specs.append(("click_120.wav", clicks(120), 120.0, 4))
    specs.append(("drift_120_126.wav", drift_events(120, 126), None, 4))
    specs.append(("layered_120.wav", layered(120), 120.0, 4))
    specs.append(("doublekick_150.wav", doublekick(150), 150.0, 4))

    for name, events, bpm, meter in specs:
        samples = render(events)
        write_wav(os.path.join(out, name), samples)
        entry = {
            "file": name,
            "kind": "drums" if name.startswith("drums") else name.split("_")[0],
            "expected_bpm": bpm,
            "meter": meter,
            "first_downbeat_seconds": LEAD_IN,
        }
        if name.startswith("drift"):
            entry["expected_bpm"] = "120->126 linear drift"
            entry["kind"] = "drift"
        manifest["files"].append(entry)
        print("wrote", name)

    write_wav(os.path.join(out, "nobeat_noise.wav"), nobeat())
    manifest["files"].append(
        {
            "file": "nobeat_noise.wav",
            "kind": "nobeat",
            "expected_bpm": None,  # tracker must report NO confident tempo
            "meter": 4,
            "first_downbeat_seconds": None,
        }
    )
    print("wrote nobeat_noise.wav")

    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("manifest:", len(manifest["files"]), "files")


if __name__ == "__main__":
    main()
