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
    clips["gong"] = [gong(i / SR) for i in range(int(SR * 7.0))]
    clips["gong_soft"] = [g * 0.25 for g in clips["gong"]]  # -12 dB strike
    shaker_soft_rng = random.Random(29)
    clips["shaker_soft"] = [shaker(i / SR, shaker_soft_rng) * 0.55
                            for i in range(int(SR * 0.07))]
    clips["pan_bass"] = [handpan(i / SR, 146.83) for i in range(int(SR * 2.5))]
    clips["pan_mel"] = [handpan(i / SR, 293.66) for i in range(int(SR * 2.5))]
    clips["sitar"] = ks_pluck(196.0, 0.8, bright=0.5, damp=0.998, seed=11)
    clips["harp"] = ks_pluck(261.63, 1.2, bright=0.3, damp=0.997, seed=13)
    clips["harp_lo"] = ks_pluck(130.81, 1.2, bright=0.3, damp=0.997, seed=17)
    clips["hpsch"] = ks_pluck(392.0, 0.5, bright=0.65, damp=0.994, seed=19)
    shaker_rng = random.Random(23)
    clips["shaker"] = [shaker(i / SR, shaker_rng) for i in range(int(SR * 0.07))]
    clips["bongo_lo"] = [bongo(i / SR, 118) for i in range(int(SR * 0.16))]
    clips["bongo_hi"] = [bongo(i / SR, 172) for i in range(int(SR * 0.16))]
    clips["talking"] = [talking(i / SR) for i in range(int(SR * 0.32))]
    clips["bkick"] = [bkick(i / SR) for i in range(int(SR * 0.16))]
    bsnare_rng = random.Random(41)
    clips["bsnare"] = [bsnare(i / SR, bsnare_rng) for i in range(int(SR * 0.12))]
    clips["mbox_hi"] = [mbox(i / SR, 2637.0) for i in range(int(SR * 2.0))]
    clips["mbox_lo"] = [mbox(i / SR, 1318.5) for i in range(int(SR * 2.0))]
    clips["click"] = [click(i / SR, 1900.0) for i in range(int(SR * 0.07))]
    clips["kclick"] = [click(i / SR, 2400.0) for i in range(int(SR * 0.07))]
    scrape_rng = random.Random(43)
    clips["scrape"] = [scrape(i / SR, scrape_rng) for i in range(int(SR * 0.45))]
    clips["kalimba"] = ks_pluck(392.0, 0.9, bright=0.45, damp=0.9955, seed=47)
    clips["kalimba_lo"] = ks_pluck(196.0, 0.9, bright=0.45, damp=0.9955, seed=53)
    clips["oud"] = ks_pluck(220.0, 0.4, bright=0.6, damp=0.990, seed=59)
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


def ks_pluck(freq, dur, bright=0.5, damp=0.996, seed=5):
    """Karplus-Strong plucked string (sitar/harp/harpsichord family).
    `bright` is the blend factor of the KS lowpass (higher = brighter/
    buzzier), `damp` the feedback decay (closer to 1 = longer ring)."""
    n = int(SR * dur)
    period = max(2, int(SR / freq))
    rng = random.Random(seed)
    line = [rng.uniform(-1, 1) for _ in range(period)]
    out = []
    idx = 0
    for _ in range(n):
        cur = line[idx]
        nxt = line[(idx + 1) % period]
        new = damp * ((1 - bright) * cur + bright * nxt)
        line[idx] = new
        out.append(cur)
        idx = (idx + 1) % period
    return out


def gong(t):
    # Inharmonic partial stack, slow swell, ~7 s decay. One hit keeps
    # "sounding" for many beats — the classic long-tail false-onset trap.
    if t < 0 or t >= 7.0:
        return 0.0
    swell = 1 - math.exp(-t * 40)
    v = 0.0
    for ratio, gain, dec in ((1.0, 0.55, 0.35), (1.48, 0.3, 0.5), (2.09, 0.24, 0.7),
                             (2.94, 0.18, 0.9), (3.99, 0.12, 1.2), (5.43, 0.08, 1.6)):
        v += math.sin(2 * math.pi * 98 * ratio * t) * gain * math.exp(-t * dec)
    return v * swell * 0.8


def handpan(t, base):
    # Tuned percussive: fundamental + octave + fifth, ~2.5 s ring.
    if t < 0 or t >= 2.5:
        return 0.0
    v = (math.sin(2 * math.pi * base * t) * 0.6 * math.exp(-t * 1.8)
         + math.sin(2 * math.pi * base * 2 * t) * 0.3 * math.exp(-t * 2.6)
         + math.sin(2 * math.pi * base * 2.99 * t) * 0.15 * math.exp(-t * 3.4))
    return v * 0.7


def shaker(t, rng):
    dur = 0.07
    if t < 0 or t >= dur:
        return 0.0
    n = rng.uniform(-1, 1)
    return n * math.exp(-t * 55) * 0.5


def bongo(t, freq):
    dur = 0.16
    if t < 0 or t >= dur:
        return 0.0
    phase = 2 * math.pi * (freq * t - 30 * t * t)
    return math.sin(phase) * math.exp(-t * 26) * 0.75


def theremin_probe(bpm=96.0):
    """Continuous gliding melody, vibrato, NO percussive onsets and no
    accompaniment. Phrases follow the beat, but there is no grid to lock
    onto: reporting NO confident tempo is the correct result."""
    beat = 60.0 / bpm
    scale = [220.0, 261.63, 329.63, 392.0, 329.63, 261.63, 293.66, 220.0]
    n = int(SR * DURATION)
    buf = [0.0] * n
    phase = 0.0
    note_idx = 0
    t = LEAD_IN
    freq = scale[0]
    while t < DURATION - 1.0:
        target = scale[note_idx % len(scale)]
        start = int(t * SR)
        glide = int(0.18 * SR)
        hold = int(beat * SR)
        for i in range(hold):
            pos = start + i
            if pos >= n:
                break
            f = freq + (target - freq) * min(1.0, i / max(1, glide))
            f *= 1.0 + 0.006 * math.sin(2 * math.pi * 5.5 * (pos / SR))
            phase += 2 * math.pi * f / SR
            env = 0.5 * min(1.0, i / (0.05 * SR) + 0.2)
            buf[pos] += math.sin(phase) * env * 0.6
        freq = target
        note_idx += 1
        t += beat
    return buf


def didge(bpm=108.0):
    """Didgeridoo: unbroken ~73 Hz drone (circular breathing); rhythm is
    carried ONLY by tongue/diaphragm amplitude pulses — accents on the
    beats plus syncopated weaker pulses. Expected read: the pulse tempo."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    pulses = []
    t = LEAD_IN
    bar = 0
    while t < DURATION - 1.0:
        for b in range(4):
            pulses.append((t + b * beat, 1.0))
            if b in (1, 3):
                pulses.append((t + b * beat + beat * 0.75, 0.45))
        t += 4 * beat
        bar += 1
    for i in range(n):
        tt = i / SR
        amp = 0.55
        for pt, pg in pulses:
            dt = tt - pt
            if 0 <= dt < 0.22:
                amp += pg * 0.5 * math.exp(-dt * 18)
        v = (math.sin(2 * math.pi * 73.4 * tt) * 0.7
             + math.sin(2 * math.pi * 73.4 * 2 * tt) * 0.35
             + math.sin(2 * math.pi * 73.4 * 3.01 * tt) * 0.2)
        buf[i] = v * amp * 0.5
    return buf


def khoomei_probe():
    """Mongolian throat singing (sygyt) probe, parameters from Bergevin
    et al. 2020 (eLife 9:e50476) via the 2026-12-19 research report:
    f0 ~150 Hz held constant; the melody is ONE focused overtone
    (harmonics 8-13, neighbours 15-65 dB down) stepping every ~900 ms.
    That step rate is ~67/min — inside tempo range, but it is a NOTE
    rate, not a beat. CORRECT result: transition events at most;
    NO confident tempo (and specifically not a confident ~67 BPM)."""
    n = int(SR * DURATION)
    buf = [0.0] * n
    steps = [8, 9, 10, 12, 13, 12, 10, 9]
    f0 = 150.0
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        mel = steps[int((tt - LEAD_IN) / 0.9) % len(steps)]
        v = 0.0
        for h in range(1, 17):
            gain = 0.5 / h
            if h == mel:
                gain = 0.95  # focused overtone: the melody
            elif abs(h - mel) == 1:
                gain *= 0.1  # neighbours 15-35 dB down (Bergevin)
            v += math.sin(2 * math.pi * f0 * h * tt) * gain
        buf[i] = v * 0.35
    return buf


def didge_formant(bpm=100.0):
    """Didgeridoo where the rhythm lives in TIMBRE, not amplitude
    (Wolfe & Smith 2024, via the research report): constant-energy
    65 Hz drone; tongue articulations pulse a ~1.8 kHz formant band
    on the beats. Broadband energy sees nothing; band-limited flux
    in 1-3 kHz should recover the pulse rate. Expected: 100 via the
    formant band; broadband-only detectors abstain or fail."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    pulses = []
    t = LEAD_IN
    while t < DURATION - 1.0:
        for b in range(4):
            pulses.append(t + b * beat)
        t += 4 * beat
    for i in range(n):
        tt = i / SR
        formant = 0.0
        for pt in pulses:
            dt = tt - pt
            if 0 <= dt < 0.3:
                formant += math.exp(-dt * 14)
        v = (math.sin(2 * math.pi * 65 * tt) * 0.7
             + math.sin(2 * math.pi * 130 * tt) * 0.3
             + math.sin(2 * math.pi * 1800 * tt) * 0.28 * formant
             + math.sin(2 * math.pi * 2400 * tt) * 0.14 * formant)
        buf[i] = v * 0.55
    return buf


def didge_pure():
    """Unarticulated didgeridoo drone, 65 Hz, constant. No rhythm
    exists. CORRECT result: NO confident tempo (research row 11)."""
    n = int(SR * DURATION)
    return [
        (math.sin(2 * math.pi * 65 * (i / SR)) * 0.7
         + math.sin(2 * math.pi * 130 * (i / SR)) * 0.3
         + math.sin(2 * math.pi * 195.5 * (i / SR)) * 0.18) * 0.55
        for i in range(n)
    ]


def talking(t):
    # Talking drum: membrane hit whose pitch bends under rope squeeze —
    # onset carries a gliding fundamental (150 -> 260 -> 170 Hz).
    dur = 0.32
    if t < 0 or t >= dur:
        return 0.0
    bend = 150 + 110 * math.sin(math.pi * min(1.0, t / dur)) ** 2
    phase = 2 * math.pi * bend * t
    return math.sin(phase) * math.exp(-t * 9) * 0.8


def bkick(t):
    # Beatbox "kick": lip thump — lower, softer than a drum kick.
    dur = 0.16
    if t < 0 or t >= dur:
        return 0.0
    phase = 2 * math.pi * (105 * t + (45 - 105) * (t * t) / (2 * dur))
    return math.sin(phase) * math.exp(-t * 20) * 0.85


def bsnare(t, rng):
    dur = 0.12
    if t < 0 or t >= dur:
        return 0.0
    noise = rng.uniform(-1, 1) * math.exp(-t * 38)
    tone = math.sin(2 * math.pi * 420 * t) * math.exp(-t * 30) * 0.3
    return (noise * 0.55 + tone) * 0.8


def mbox(t, freq):
    # Music box tine: very high partials, glassy 2 s decay, tiny body.
    if t < 0 or t >= 2.0:
        return 0.0
    return (math.sin(2 * math.pi * freq * t) * 0.55 * math.exp(-t * 2.2)
            + math.sin(2 * math.pi * freq * 2.76 * t) * 0.2 * math.exp(-t * 3.5)) * 0.7


def click(t, freq=1900.0):
    # Marble / bones / kashaka click: ~4 ms transient + short ping.
    if t < 0 or t >= 0.07:
        return 0.0
    burst = math.exp(-t * 700) * 0.7
    ping = math.sin(2 * math.pi * freq * t) * math.exp(-t * 60) * 0.5
    return burst + ping


def scrape(t, rng):
    # Guiro scrape: 0.45 s raspy noise, amplitude pulsing at ridge rate.
    dur = 0.45
    if t < 0 or t >= dur:
        return 0.0
    n = rng.uniform(-1, 1)
    am = 0.55 + 0.45 * math.sin(2 * math.pi * 27 * t)
    env = math.sin(math.pi * t / dur) ** 0.7
    return n * am * env * 0.5


def hurdygurdy(bpm=112.0):
    """Hurdy-gurdy: wheel-bowed drone + melody, with the trompette
    buzzing-bridge rhythm — buzz accents (25 Hz AM noise on the drone)
    mark the beats. Rhythm lives in the buzz. Expected: bpm."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    mel = [220.0, 220.0, 261.63, 293.66, 329.63, 293.66, 261.63, 220.0]
    rng = random.Random(31)
    buzz = []
    t = LEAD_IN
    while t < DURATION - 1.0:
        for b in range(4):
            buzz.append(t + b * beat)
        t += 4 * beat
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        step = int((tt - LEAD_IN) / (beat / 2)) % len(mel)
        f = mel[step]
        v = (math.sin(2 * math.pi * 73.4 * tt) * 0.5
             + math.sin(2 * math.pi * 146.8 * tt) * 0.3
             + math.sin(2 * math.pi * f * tt) * 0.32
             + math.sin(2 * math.pi * f * 2 * tt) * 0.12)
        bz = 0.0
        for bt in buzz:
            dt = tt - bt
            if 0 <= dt < 0.3:
                bz = math.exp(-dt * 10) * (0.5 + 0.5 * math.sin(2 * math.pi * 25 * tt))
        v += rng.uniform(-1, 1) * bz * 0.30
        buf[i] = v * 0.6
    return buf


def leslie_probe(bpm=90.0):
    """Hammond + Leslie probe: organ chords under a ~6.5 Hz Leslie
    tremolo (390 pulses/min — above tempo range, but its half, 195,
    is inside it). Chords change softly once per bar. CORRECT: no
    confident tempo, or the bar-rate 90 from chord changes; a lock
    near 195 (the tremolo's half-rate) is the named failure."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63],
              [196.0, 246.94, 293.66], [164.81, 196.0, 261.63]]
    bar = 4 * beat
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        ci = int((tt - LEAD_IN) / bar) % len(chords)
        trem = 1.0 + 0.35 * math.sin(2 * math.pi * 6.5 * tt)
        v = 0.0
        for f in chords[ci]:
            v += math.sin(2 * math.pi * f * tt) * 0.3
            v += math.sin(2 * math.pi * f * 2 * tt) * 0.1
        buf[i] = v * trem * 0.5
    return buf


def jawharp(bpm=88.0):
    """Jaw harp: lamella plucked on every beat (real transient) over a
    ~65 Hz formant-filtered drone whose mouth-formant melody moves
    between plucks. Expected: bpm from the plucks."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    plucks = []
    t = LEAD_IN
    while t < DURATION - 1.0:
        plucks.append(t)
        t += beat
    steps = [6, 8, 10, 9, 8, 6]
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        mel = steps[int((tt - LEAD_IN) / beat) % len(steps)]
        v = 0.0
        for h in range(1, 15):
            g = 0.4 / h
            if h == mel:
                g = 0.7
            v += math.sin(2 * math.pi * 65 * h * tt) * g
        for pt in plucks:
            dt = tt - pt
            if 0 <= dt < 0.05:
                v += math.exp(-dt * 120) * 0.6
        buf[i] = v * 0.5
    return buf


def xaphoon_probe(bpm=92.0):
    """Xaphoon (pocket sax): breathy single-reed wind. Tongued note
    steps at phrase rate give SOFT onsets, no percussion, no beat
    accent pattern. CORRECT result: NO confident tempo."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    rng = random.Random(61)
    notes = [293.66, 329.63, 392.0, 440.0, 392.0, 329.63, 293.66, 246.94]
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        idx = int((tt - LEAD_IN) / beat)
        f = notes[idx % len(notes)]
        pos = (tt - LEAD_IN) - idx * beat
        env = min(1.0, pos / 0.06) * 0.55  # tongued attack, ~60 ms
        v = (math.sin(2 * math.pi * f * tt) * 0.5
             + math.sin(2 * math.pi * f * 2 * tt) * 0.28
             + math.sin(2 * math.pi * f * 3 * tt) * 0.14)
        buf[i] = (v + rng.uniform(-0.03, 0.03)) * env
    return buf


def orchestra(bpm=100.0):
    """Full harmonic orchestra — Sonja's 'infinite layers' case at
    scale: legato string pads (bar chords), brass stabs + timpani on
    the beats, woodwind melody in 8ths, harp arpeggio underneath.
    Dozens of simultaneous voices; the beat must still read once,
    at bpm, from the accent structure."""
    beat = 60.0 / bpm
    n = int(SR * DURATION)
    buf = [0.0] * n
    roots = [110.0, 87.31, 98.0, 130.81]
    mel = [440.0, 523.25, 587.33, 523.25, 440.0, 392.0, 440.0, 329.63]
    bars = []
    t = LEAD_IN
    while t < DURATION - 4 * beat:
        bars.append(t)
        t += 4 * beat
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        bi = min(len(bars) - 1, int((tt - LEAD_IN) / (4 * beat)))
        root = roots[bi % len(roots)]
        pos = tt - bars[bi]
        # Strings: slow-attack chord pad (root, fifth, octave, third).
        pad_env = min(1.0, pos / 0.4) * 0.5
        v = 0.0
        for mult in (1.0, 1.5, 2.0, 2.5):
            v += math.sin(2 * math.pi * root * mult * tt) * 0.16 * pad_env
        # Woodwind melody in 8ths, soft tongued attacks.
        mi = int(pos / (beat / 2)) % len(mel)
        mp = pos - int(pos / (beat / 2)) * (beat / 2)
        menv = min(1.0, mp / 0.04) * math.exp(-mp * 1.2)
        v += math.sin(2 * math.pi * mel[mi] * tt) * 0.20 * menv
        v += math.sin(2 * math.pi * mel[mi] * 2 * tt) * 0.07 * menv
        # Brass stabs + timpani on beats 1 and 3.
        for b in (0, 2):
            dt = pos - b * beat
            if 0 <= dt < 0.5:
                v += math.sin(2 * math.pi * root * 2 * tt) * 0.30 * math.exp(-dt * 7)
                v += math.sin(2 * math.pi * root * 3 * tt) * 0.18 * math.exp(-dt * 9)
            if 0 <= dt < 0.7:
                v += math.sin(2 * math.pi * (root * 0.75) * tt) * 0.35 * math.exp(-dt * 5)
        buf[i] = v * 0.55
    return buf


def rainstick_probe():
    """Rain stick: a continuous cascade of tiny seed impacts with slow
    swells — texture, not rhythm. No periodic structure exists.
    CORRECT result: NO confident tempo."""
    rng = random.Random(37)
    n = int(SR * DURATION)
    buf = [0.0] * n
    lp = 0.0
    for i in range(n):
        tt = i / SR
        swell = 0.4 + 0.3 * math.sin(2 * math.pi * 0.07 * tt)
        grain = rng.uniform(-1, 1) if rng.random() < 0.35 else 0.0
        lp += 0.25 * (grain - lp)
        buf[i] = lp * swell * 0.8
    return buf


def degrade_reverb(samples, bpm=120.0):
    """Dotted-eighth tempo-synced echo (0.375 s at 120 BPM) + diffuse
    taps. The delay grid implies 160 BPM relationships — the classic
    false-tempo pull. Truth stays the source tempo."""
    out = list(samples)
    taps = [(0.375, 0.38), (0.75, 0.24), (0.5, 0.16), (1.125, 0.12),
            (0.093, 0.10), (0.141, 0.08), (0.217, 0.06)]
    for delay, gain in taps:
        off = int(delay * SR)
        for i in range(len(samples) - off):
            out[i + off] += samples[i] * gain
    return [max(-1.0, min(1.0, x * 0.8)) for x in out]


def degrade_wow(samples, depth=0.006, rate_hz=0.55):
    """Sinusoidal speed wobble (tape wow / warped vinyl): instantaneous
    tempo oscillates +-depth around the truth. Linear-interp resample."""
    n = len(samples)
    out = [0.0] * n
    pos = 0.0
    for i in range(n):
        rate = 1.0 + depth * math.sin(2 * math.pi * rate_hz * (i / SR))
        j = int(pos)
        frac = pos - j
        if j + 1 < n:
            out[i] = samples[j] * (1 - frac) + samples[j + 1] * frac
        pos += rate
        if pos >= n - 1:
            break
    return out


def degrade_lofi(samples, seed=3):
    """Band-limit (~3 kHz one-pole), hiss floor, random crackle pops:
    an old, cheap recording of the same performance."""
    rng = random.Random(seed)
    out = []
    lp = 0.0
    alpha = 0.35
    for s in samples:
        lp += alpha * (s - lp)
        v = lp + rng.uniform(-0.012, 0.012)
        if rng.random() < 0.00012:
            v += rng.uniform(0.2, 0.5) * (1 if rng.random() < 0.5 else -1)
        out.append(max(-1.0, min(1.0, v)))
    return out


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

    def pat(bpm, fn):
        beat = 60.0 / bpm
        ev = []
        t = LEAD_IN
        while t < DURATION - 1.0:
            fn(ev, t, beat)
            t += 4 * beat
        return ev

    def gong_bar(ev, t, beat):
        # Alternating full / -12 dB strikes (research row 1): a detector
        # that misses the soft strikes inside the loud tails reads
        # HALF tempo (37.5) or nothing. Correct read stays 75.
        for b in range(4):
            ev.append((t + b * beat, "gong" if b % 2 == 0 else "gong_soft"))

    def pan_bar(ev, t, beat):
        ev.append((t, "pan_bass"))
        ev.append((t + beat, "pan_mel"))
        ev.append((t + 2 * beat, "pan_bass"))
        ev.append((t + 2.5 * beat, "pan_mel"))
        ev.append((t + 3 * beat, "pan_mel"))

    def sitar_bar(ev, t, beat):
        for e in range(8):
            ev.append((t + e * beat / 2, "sitar"))

    def harp_bar(ev, t, beat):
        for e in range(8):
            ev.append((t + e * beat / 2, "harp"))
        for b in range(4):
            ev.append((t + b * beat, "harp_lo"))

    def hpsch_bar(ev, t, beat):
        for e in range(8):
            ev.append((t + e * beat / 2, "hpsch"))
        for b in range(4):
            ev.append((t + b * beat, "harp_lo"))

    def shaker_bar(ev, t, beat):
        # Alternate strokes weaker (forward/back asymmetry, research
        # row 6): the known failure is a half-density (8th-note) read.
        for s in range(16):
            ev.append((t + s * beat / 4, "shaker" if s % 2 == 0 else "shaker_soft"))
        ev.append((t, "bongo_lo"))
        ev.append((t + 2 * beat, "bongo_lo"))
        ev.append((t + 3.5 * beat, "bongo_lo"))
        for b in range(4):
            ev.append((t + b * beat + beat / 2, "bongo_hi"))

    def musicbox_bar(ev, t, beat):
        for e in range(8):
            ev.append((t + e * beat / 2, "mbox_hi"))
        for b in range(4):
            ev.append((t + b * beat, "mbox_lo"))

    def kalimba_bar(ev, t, beat):
        ev.append((t, "kalimba_lo"))
        ev.append((t + beat, "kalimba"))
        ev.append((t + 1.5 * beat, "kalimba"))
        ev.append((t + 2 * beat, "kalimba_lo"))
        ev.append((t + 3 * beat, "kalimba"))
        ev.append((t + 3.5 * beat, "kalimba"))

    def talking_bar(ev, t, beat):
        for b in range(4):
            ev.append((t + b * beat, "talking"))
        ev.append((t + 2.5 * beat, "talking"))

    def beatbox_bar(ev, t, beat):
        for b in range(4):
            ev.append((t + b * beat, "bkick"))
            ev.append((t + b * beat + beat / 2, "hat"))
            if b in (1, 3):
                ev.append((t + b * beat, "bsnare"))

    def oud_bar(ev, t, beat):
        for s in range(16):
            ev.append((t + s * beat / 4, "oud"))
        for b in range(4):
            ev.append((t + b * beat, "harp_lo"))

    def guzheng_bar(ev, t, beat):
        for k in range(9):
            ev.append((t + k * 0.035, "harp"))
        ev.append((t, "harp_lo"))
        ev.append((t + 2 * beat, "harp_lo"))

    def marble_bar(ev, t, beat):
        for e in range(8):
            ev.append((t + e * beat / 2, "click"))
        ev.append((t + 3.5 * beat, "click"))

    def kashaka_bar(ev, t, beat):
        for b in range(4):
            ev.append((t + b * beat, "kclick"))
        for e in range(8):
            ev.append((t + e * beat / 2, "shaker" if e % 2 == 0 else "shaker_soft"))
        ev.append((t + 3.5 * beat, "kclick"))

    def mbira_bar(ev, t, beat):
        # Interlocking two-voice mbira (kushaura/kutsinhira style):
        # voice B answers voice A an 8th later, hosho shaker beneath.
        for e in range(8):
            ev.append((t + e * beat / 2, "kalimba"))
            ev.append((t + e * beat / 2 + beat / 4, "kalimba_lo"))
            ev.append((t + e * beat / 2, "shaker" if e % 2 == 0 else "shaker_soft"))

    def guiro_bar(ev, t, beat):
        ev.append((t, "scrape"))
        ev.append((t + 2 * beat, "scrape"))
        ev.append((t + beat, "bongo_hi"))
        ev.append((t + 3 * beat, "bongo_hi"))

    specs.append(("musicbox_096.wav", pat(96, musicbox_bar), 96.0, 4))
    specs.append(("kalimba_104.wav", pat(104, kalimba_bar), 104.0, 4))
    specs.append(("talkingdrum_118.wav", pat(118, talking_bar), 118.0, 4))
    specs.append(("beatbox_100.wav", pat(100, beatbox_bar), 100.0, 4))
    specs.append(("oud_124.wav", pat(124, oud_bar), 124.0, 4))
    specs.append(("guzheng_080.wav", pat(80, guzheng_bar), 80.0, 4))
    specs.append(("marbleclicks_120.wav", pat(120, marble_bar), 120.0, 4))
    specs.append(("kashaka_120.wav", pat(120, kashaka_bar), 120.0, 4))
    specs.append(("guiro_116.wav", pat(116, guiro_bar), 116.0, 4))
    specs.append(("mbira_116.wav", pat(116, mbira_bar), 116.0, 4))
    specs.append(("gong_075.wav", pat(75, gong_bar), 75.0, 4))
    specs.append(("handpan_100.wav", pat(100, pan_bar), 100.0, 4))
    specs.append(("sitar_112.wav", pat(112, sitar_bar), 112.0, 4))
    specs.append(("harp_085.wav", pat(85, harp_bar), 85.0, 4))
    specs.append(("harpsichord_132.wav", pat(132, hpsch_bar), 132.0, 4))
    specs.append(("shakerbongo_128.wav", pat(128, shaker_bar), 128.0, 4))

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

    buffers = [
        ("theremin_probe.wav", theremin_probe(96.0), None,
         "Legato theremin melody, phrasing at 96 BPM, no percussive grid. "
         "CORRECT result is NO confident tempo; do not invent a grid."),
        ("khoomei_probe.wav", khoomei_probe(), None,
         "Sygyt throat singing (Bergevin 2020 params): f0 150 Hz constant, "
         "focused overtone H8-H13 stepping every 900 ms (~67/min NOTE rate). "
         "CORRECT: no confident tempo — a confident ~67 BPM is the documented trap."),
        ("hurdygurdy_112.wav", hurdygurdy(112.0), 112.0,
         "Hurdy-gurdy: wheel drone + melody; rhythm marked by trompette "
         "buzzing-bridge accents (25 Hz AM noise bursts) on the beats."),
        ("leslie_probe.wav", leslie_probe(90.0), None,
         "Hammond chords + 6.5 Hz Leslie tremolo, soft chord change per "
         "bar at 90 BPM. CORRECT: no confident tempo (90 via chord "
         "changes acceptable); ~195 = tremolo half-rate = named failure."),
        ("jawharp_088.wav", jawharp(88.0), 88.0,
         "Jaw harp: lamella pluck transient on every beat over a 65 Hz "
         "formant-melody drone. Expected 88 from the plucks."),
        ("orchestra_100.wav", orchestra(100.0), 100.0,
         "Full orchestra, dozens of layers: legato string pads, brass "
         "stabs + timpani on beats 1/3, woodwind 8th melody, all at "
         "once. The infinite-layers coalescing case at scale."),
        ("xaphoon_probe.wav", xaphoon_probe(92.0), None,
         "Xaphoon (single-reed wind): tongued melody notes at 92 BPM "
         "phrase rate, soft attacks, no percussion or beat accents. "
         "CORRECT result is NO confident tempo."),
        ("rainstick_probe.wav", rainstick_probe(), None,
         "Rain stick: continuous seed-cascade texture, slow swells, no "
         "periodic structure. CORRECT result is NO confident tempo."),
        ("didge_formant_100.wav", didge_formant(100.0), 100.0,
         "Didgeridoo with rhythm in the 1-3 kHz formant band only "
         "(Wolfe & Smith 2024): constant-energy 65 Hz drone, tongue-pulse "
         "formants on the beats. Broadband energy hears nothing."),
        ("didge_pure.wav", didge_pure(), None,
         "Unarticulated 65 Hz drone. No rhythm exists. "
         "CORRECT result is NO confident tempo."),
        ("didge_108.wav", didge(108.0), 108.0,
         "Didgeridoo drone (circular breathing): rhythm exists only as "
         "amplitude pulses on the beats (+ weak syncopation). Expected 108."),
        ("reverb_120.wav", degrade_reverb(render(drums(120))), 120.0,
         "drums_120 washed in dotted-eighth tempo-synced echo (375 ms) "
         "that implies 160 BPM relationships. Truth stays 120."),
        ("wow_100.wav", degrade_wow(render(drums(100))), 100.0,
         "drums_100 with +-0.6% sinusoidal speed wobble at 0.55 Hz "
         "(tape wow / warped vinyl). Mean tempo stays 100."),
        ("lofi_128.wav", degrade_lofi(render(drums(128))), 128.0,
         "drums_128 band-limited to ~3 kHz with hiss + crackle: an old, "
         "cheap recording. Truth stays 128."),
    ]
    for name, samples, bpm, note in buffers:
        write_wav(os.path.join(out, name), samples)
        manifest["files"].append(
            {
                "file": name,
                "kind": name.split("_")[0],
                "expected_bpm": bpm,
                "meter": 4,
                "first_downbeat_seconds": LEAD_IN,
                "notes": note,
            }
        )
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
