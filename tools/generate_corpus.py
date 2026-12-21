#!/usr/bin/env python3
"""Generate the Deviant NomosLock ground-truth test corpus.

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


# ---------------------------------------------------------------------------
# Musical key corpus (`corpus-key/`) — Batch 4 ground truth by construction
# ---------------------------------------------------------------------------

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KEY_FILE_NAMES = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"]
KEY_DURATION = 16.0


def midi_to_hz(midi):
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def render_key_loop(tonic_pc, mode, progression, bpm=120.0, subharmonic=False, seed=101):
    """Synthesize a 16 s musical loop in `(tonic_pc, mode)` using KS plucks,
    a warm sustained triad pad, a root bass line, and a simple diatonic melody.

    `progression`: list of `(root_offset_semitones, chord_intervals)` for 4 bars.
    If `subharmonic` is True, adds a physically real f0/2 subharmonic layer
    (fundamental f0/2 + odd subharmonic partials 3*(f0/2) and 5*(f0/2), as in
    kargyraa throat singing or sub-octave synth basses) beneath the bass.
    """
    n = int(SR * KEY_DURATION)
    buf = [0.0] * n
    beat = 60.0 / bpm
    bar = 4 * beat

    # Place bass root comfortably in octave 2 (MIDI 36..47: C2=65.4 Hz .. B2=123.5 Hz).
    base_bass_midi = 36 + tonic_pc
    base_pad_midi = 48 + tonic_pc
    base_mel_midi = 60 + tonic_pc

    # Scale degrees for a simple melody resolving cleanly to the tonic.
    if mode == "major":
        # 1, 3, 5, 6, 5, 4, 3, 2, ... resolving to 1 on final bar.
        mel_degrees = [
            [0, 4, 7, 4],
            [7, 11, 14, 11],
            [9, 12, 9, 7],
            [5, 4, 2, 0],
        ]
    else:
        # Genuinely minor melody (minor 3rd = +3, minor 6th = +8, tonic resolution).
        mel_degrees = [
            [0, 3, 7, 3],
            [5, 8, 12, 8],
            [7, 10 if progression[2][1] == (0, 3, 7) else 11, 7, 5],
            [3, 2, 0, 0],
        ]

    # Cache KS pluck clips by (midi, dur_ms) for speed.
    pluck_cache = {}

    def get_pluck(midi, dur, bright=0.38, damp=0.996):
        key = (midi, int(dur * 1000), int(bright * 100))
        if key not in pluck_cache:
            pluck_cache[key] = ks_pluck(
                midi_to_hz(midi), dur, bright=bright, damp=damp, seed=seed + midi
            )
        return pluck_cache[key]

    t = LEAD_IN
    bar_idx = 0
    while t < KEY_DURATION - 0.5:
        root_off, intervals = progression[bar_idx % len(progression)]
        # Keep bass root close to tonic octave (fold down if > +7 semitones).
        bass_midi = base_bass_midi + root_off
        if bass_midi > 50:
            bass_midi -= 12
        bass_hz = midi_to_hz(bass_midi)

        pad_midis = [base_pad_midi + root_off + iv for iv in intervals]
        # Fold very high pad chords down an octave for warm voicing.
        if pad_midis[0] > 62:
            pad_midis = [m - 12 for m in pad_midis]

        bar_start = int(t * SR)
        bar_len = min(int(bar * SR), n - bar_start)

        # 1. Warm sustained pad + bass line (hits on beats 1 and 3, accented on 1).
        pad_freqs = [midi_to_hz(m) for m in pad_midis]
        for i in range(bar_len):
            dt = i / SR
            env_pad = min(1.0, dt / 0.08) * min(1.0, (bar - dt) / 0.08)
            pad_v = 0.0
            for f in pad_freqs:
                pad_v += (
                    math.sin(2 * math.pi * f * dt) * 0.14
                    + math.sin(2 * math.pi * f * 2.0 * dt) * 0.05
                    + math.sin(2 * math.pi * f * 3.0 * dt) * 0.02
                )
            pad_v *= env_pad

            # Bass note on beat 1 (stronger) and beat 3.
            b_pos = dt % (2 * beat)
            b_gain = 1.0 if dt < 2 * beat else 0.72
            b_env = min(1.0, b_pos / 0.015) * math.exp(-b_pos * 2.4) * b_gain
            bass_v = (
                math.sin(2 * math.pi * bass_hz * dt) * 0.34
                + math.sin(2 * math.pi * bass_hz * 2.0 * dt) * 0.14
                + math.sin(2 * math.pi * bass_hz * 3.0 * dt) * 0.05
            ) * b_env

            if subharmonic:
                # Physically real f0/2 subharmonic layer (kargyraa / sub-synth):
                # fundamental at f0/2 plus odd subharmonic partials 3*(f0/2) and 5*(f0/2).
                sub_hz = bass_hz * 0.5
                sub_v = (
                    math.sin(2 * math.pi * sub_hz * dt) * 0.28
                    + math.sin(2 * math.pi * sub_hz * 3.0 * dt) * 0.16
                    + math.sin(2 * math.pi * sub_hz * 5.0 * dt) * 0.06
                ) * b_env
                bass_v += sub_v

            buf[bar_start + i] += pad_v + bass_v

        # 2. KS pluck arpeggio in 8th notes across the chord tones.
        arp_notes = pad_midis + [pad_midis[0] + 12]
        for step in range(8):
            st = int((t + step * (beat / 2)) * SR)
            clip = get_pluck(arp_notes[step % len(arp_notes)], 0.55, bright=0.35, damp=0.995)
            gain = 0.14 if step % 2 == 0 else 0.10
            for i, s in enumerate(clip):
                if st + i < n:
                    buf[st + i] += s * gain

        # 3. Simple KS melody (quarter notes on each beat).
        deg_bar = mel_degrees[bar_idx % len(mel_degrees)]
        for b in range(4):
            mt = int((t + b * beat) * SR)
            m_midi = base_mel_midi + deg_bar[b]
            clip = get_pluck(m_midi, 0.70, bright=0.42, damp=0.996)
            gain = 0.18 if b == 0 else 0.14
            for i, s in enumerate(clip):
                if mt + i < n:
                    buf[mt + i] += s * gain

        t += bar
        bar_idx += 1

    peak = max((abs(x) for x in buf), default=1.0)
    scale = 0.85 / max(peak, 1e-6)
    return [max(-1.0, min(1.0, x * scale)) for x in buf]


def probe_wholetone():
    """Symmetrical whole-tone augmented-triad loop (6-fold pitch symmetry).
    No tonal center exists; CORRECT key result is None."""
    n = int(SR * KEY_DURATION)
    buf = [0.0] * n
    beat = 0.5
    roots = [0, 2, 4, 6, 8, 10]
    t = LEAD_IN
    idx = 0
    while t < KEY_DURATION - 0.5:
        r = roots[idx % len(roots)]
        start = int(t * SR)
        seg = min(int(beat * SR), n - start)
        freqs = [midi_to_hz(48 + r + iv) for iv in (0, 4, 8)]
        bass_f = midi_to_hz(36 + r)
        for i in range(seg):
            dt = i / SR
            env = min(1.0, dt / 0.02) * min(1.0, (beat - dt) / 0.02)
            v = math.sin(2 * math.pi * bass_f * dt) * 0.25
            for f in freqs:
                v += math.sin(2 * math.pi * f * dt) * 0.20
                v += math.sin(2 * math.pi * f * 2.0 * dt) * 0.06
            buf[start + i] += v * env
        t += beat
        idx += 1
    return [max(-1.0, min(1.0, x)) for x in buf]


def probe_chromatic():
    """Equal-weight 12-tone chromatic sequence cycling through all pitch classes.
    No tonal center exists; CORRECT key result is None."""
    n = int(SR * KEY_DURATION)
    buf = [0.0] * n
    step_dur = 0.25
    t = LEAD_IN
    idx = 0
    while t < KEY_DURATION - 0.3:
        pc = idx % 12
        start = int(t * SR)
        seg = min(int(step_dur * SR), n - start)
        f1 = midi_to_hz(48 + pc)
        f2 = midi_to_hz(60 + pc)
        for i in range(seg):
            dt = i / SR
            env = min(1.0, dt / 0.015) * min(1.0, (step_dur - dt) / 0.015)
            v = (
                math.sin(2 * math.pi * f1 * dt) * 0.30
                + math.sin(2 * math.pi * f2 * dt) * 0.22
                + math.sin(2 * math.pi * f1 * 2.0 * dt) * 0.10
            )
            buf[start + i] += v * env
        t += step_dur
        idx += 1
    return [max(-1.0, min(1.0, x)) for x in buf]


def probe_drone_a():
    """Sustained drone on A2 (110 Hz) with natural harmonic overtones.
    A tonic of A (major or minor, low/moderate confidence) is defensible;
    a confident unrelated key is a failure."""
    n = int(SR * KEY_DURATION)
    buf = [0.0] * n
    f0 = 110.0
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        env = min(1.0, (tt - LEAD_IN) / 0.15)
        v = 0.0
        for h in range(1, 7):
            v += math.sin(2 * math.pi * f0 * h * tt) * (0.45 / h)
        buf[i] = v * env
    return [max(-1.0, min(1.0, x)) for x in buf]


def probe_white_noise():
    """Pure white noise with gentle amplitude swells. CORRECT key: None."""
    rng = random.Random(2026)
    n = int(SR * KEY_DURATION)
    return [rng.uniform(-0.35, 0.35) for _ in range(n)]


def probe_khoomei_d():
    """Khoomei-style overtone melody (H8-H13) over a fixed D3 (146.83 Hz) drone.
    The musical tonic is D (the drone's pitch class)."""
    n = int(SR * KEY_DURATION)
    buf = [0.0] * n
    steps = [8, 9, 10, 12, 13, 12, 10, 9]
    f0 = midi_to_hz(50)  # D3 = 146.832 Hz
    for i in range(n):
        tt = i / SR
        if tt < LEAD_IN:
            continue
        mel = steps[int((tt - LEAD_IN) / 0.8) % len(steps)]
        v = 0.0
        for h in range(1, 17):
            gain = 0.55 / h
            if h == mel:
                gain = 0.90
            elif abs(h - mel) == 1:
                gain *= 0.1
            v += math.sin(2 * math.pi * f0 * h * tt) * gain
        buf[i] = v * 0.38
    return [max(-1.0, min(1.0, x)) for x in buf]


def generate_key_corpus(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest = {"sample_rate": SR, "lead_in_seconds": LEAD_IN, "files": []}

    # Major progressions: I-V-vi-IV (relative-minor trap!) and I-IV-V-I.
    prog_maj_pop = [(0, (0, 4, 7)), (7, (0, 4, 7)), (9, (0, 3, 7)), (5, (0, 4, 7))]
    prog_maj_cad = [(0, (0, 4, 7)), (5, (0, 4, 7)), (7, (0, 4, 7)), (0, (0, 4, 7))]

    # Minor progressions: i-iv-V-i (harmonic minor) and i-iv-v-i (pure natural
    # minor with NO raised leading tone, genuinely testing relative-major separation).
    prog_min_harm = [(0, (0, 3, 7)), (5, (0, 3, 7)), (7, (0, 4, 7)), (0, (0, 3, 7))]
    prog_min_nat = [(0, (0, 3, 7)), (5, (0, 3, 7)), (7, (0, 3, 7)), (0, (0, 3, 7))]

    for pc in range(12):
        pname = PITCH_NAMES[pc]
        fname = KEY_FILE_NAMES[pc]

        # Major key file
        if pc % 2 == 0:
            prog, label = prog_maj_pop, "I-V-vi-IV"
        else:
            prog, label = prog_maj_cad, "I-IV-V-I"
        wav_name = f"{fname}_major.wav"
        write_wav(
            os.path.join(out_dir, wav_name),
            render_key_loop(pc, "major", prog, seed=200 + pc),
        )
        manifest["files"].append(
            {
                "file": wav_name,
                "kind": "keyed",
                "expected_tonic": pname,
                "expected_mode": "major",
                "progression": label,
            }
        )
        print("wrote key:", wav_name)

        # Minor key file
        if pc % 2 == 0:
            prog, label = prog_min_harm, "i-iv-V-i"
        else:
            prog, label = prog_min_nat, "i-iv-v-i"
        wav_name = f"{fname}_minor.wav"
        write_wav(
            os.path.join(out_dir, wav_name),
            render_key_loop(pc, "minor", prog, seed=300 + pc),
        )
        manifest["files"].append(
            {
                "file": wav_name,
                "kind": "keyed",
                "expected_tonic": pname,
                "expected_mode": "minor",
                "progression": label,
            }
        )
        print("wrote key:", wav_name)

    # Subharmonic probes (f0/2 layer with odd subharmonic partials under bass)
    sub_specs = [
        (
            "probe_subharmonic_D_minor.wav",
            2,
            "minor",
            prog_min_harm,
            "D minor i-iv-V-i with f0/2 kargyraa/sub-bass layer; tonic must stay D minor.",
        ),
        (
            "probe_subharmonic_G_major.wav",
            7,
            "major",
            prog_maj_pop,
            "G major I-V-vi-IV with f0/2 kargyraa/sub-bass layer; tonic must stay G major.",
        ),
    ]
    for wav_name, pc, mode, prog, note in sub_specs:
        write_wav(
            os.path.join(out_dir, wav_name),
            render_key_loop(pc, mode, prog, subharmonic=True, seed=500 + pc),
        )
        manifest["files"].append(
            {
                "file": wav_name,
                "kind": "subharmonic",
                "expected_tonic": PITCH_NAMES[pc],
                "expected_mode": mode,
                "notes": note,
            }
        )
        print("wrote key:", wav_name)

    # Atonal, drone, noise, and khoomei probes
    probe_specs = [
        (
            "probe_wholetone.wav",
            "atonal",
            None,
            None,
            probe_wholetone(),
            "Whole-tone symmetrical chord loop; must abstain (None).",
        ),
        (
            "probe_chromatic.wav",
            "atonal",
            None,
            None,
            probe_chromatic(),
            "Equal-weight 12-tone chromatic loop; must abstain (None).",
        ),
        (
            "probe_noise.wav",
            "noise",
            None,
            None,
            probe_white_noise(),
            "White noise; must abstain (None).",
        ),
        (
            "probe_drone_A.wav",
            "drone",
            "A",
            "any",
            probe_drone_a(),
            "Pure drone on A2 (110 Hz) with natural overtones; tonic A (major/minor) or None, never an unrelated key.",
        ),
        (
            "probe_khoomei_D.wav",
            "khoomei",
            "D",
            "any",
            probe_khoomei_d(),
            "Khoomei-style overtone melody (H8-H13) over fixed D3 drone; tonic must be D.",
        ),
    ]
    for wav_name, kind, tonic, mode, samples, note in probe_specs:
        write_wav(os.path.join(out_dir, wav_name), samples)
        manifest["files"].append(
            {
                "file": wav_name,
                "kind": kind,
                "expected_tonic": tonic,
                "expected_mode": mode,
                "notes": note,
            }
        )
        print("wrote key:", wav_name)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("key manifest:", len(manifest["files"]), "files")


# ---------------------------------------------------------------------------
# Quality / spectrum ground-truth corpus (`corpus-quality/`)
# ---------------------------------------------------------------------------

def write_wav_stereo_sr(path, left, right, sr):
    """Write stereo 16-bit PCM WAV at arbitrary sample rate `sr`."""
    import wave

    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for l_s, r_s in zip(left, right):
            lv = int(max(-1.0, min(1.0, l_s)) * 32767.0)
            rv = int(max(-1.0, min(1.0, r_s)) * 32767.0)
            frames += struct.pack("<hh", lv, rv)
        w.writeframes(frames)


def render_quality_master(sr=44100, duration=10.0):
    """Synthesize a harmonically rich, full-spectrum STEREO musical master with
    realistic dynamics (percussive beats + chordal body + stereo broadband
    high-frequency shimmer extending smoothly up to Nyquist).

    Stereo is critical: LAME MP3 selects its lowpass cutoff per-channel, so
    real-world 320 / 192 / 128 / 96 / 64 kbps stereo files exhibit the classic
    20.5 / 18.6 / 16.5 / 15.0 / 11.0 kHz ladder.
    """
    rng_l = random.Random(20261219)
    rng_r = random.Random(20261220)
    n = int(sr * duration)
    left = [0.0] * n
    right = [0.0] * n
    beat_dur = 0.5  # 120 BPM

    chord_roots = [110.0, 146.83, 164.81, 130.81]  # A2, D3, E3, C3
    for i in range(n):
        t = i / sr
        beat_idx = int(t / beat_dur)
        bt = t - beat_idx * beat_dur
        bar_idx = (beat_idx // 4) % len(chord_roots)
        root = chord_roots[bar_idx]

        accent = 1.0 if (beat_idx % 2 == 0) else 0.52
        bar_gain = 1.0 if ((beat_idx // 4) % 2 == 0) else 0.42

        # Center kick drum transient
        kick = 0.0
        if bt < 0.14:
            k_env = math.exp(-bt * 26.0)
            k_freq = 52.0 + 110.0 * math.exp(-bt * 38.0)
            kick = math.sin(2.0 * math.pi * k_freq * bt) * k_env * 0.72 * accent

        # Rich harmonic bass + stereo-detuned triad chord
        c_env = math.exp(-bt * 4.5) * 0.65 + 0.12
        chord_l = 0.0
        chord_r = 0.0
        for ratio in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 12.0):
            w = 1.0 / (ratio ** 0.85)
            chord_l += math.sin(2.0 * math.pi * root * ratio * t) * w
            chord_r += math.sin(2.0 * math.pi * (root * 1.003) * ratio * t + 0.4) * w
        chord_l *= 0.11 * c_env
        chord_r *= 0.11 * c_env

        # Decorrelated stereo hi-hat / air shimmer filling smoothly up to Nyquist
        hat_env = math.exp(-bt * 32.0) * 0.24 * accent + 0.035
        noise_l = rng_l.uniform(-1.0, 1.0) * hat_env
        noise_r = rng_r.uniform(-1.0, 1.0) * hat_env

        left[i] = (kick + chord_l + noise_l) * bar_gain
        right[i] = (kick + chord_r + noise_r) * bar_gain

    peak = max(max(abs(x) for x in left), max(abs(x) for x in right)) or 1.0
    scale = 0.89125 / peak  # -1.0 dBFS peak
    return [x * scale for x in left], [x * scale for x in right]


def generate_quality_corpus(out_dir):
    import subprocess
    import tempfile

    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        "description": "Ground-truth spectrum, spectral-ceiling, lossy-origin, sample-rate, and loudness/dynamics corpus (stereo).",
        "files": [],
    }

    def run_ffmpeg(args):
        res = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {' '.join(args)}\n{res.stderr}")

    # 1. Full-spectrum 44.1 kHz stereo lossless master
    master_44k = os.path.join(out_dir, "master_44k.wav")
    m_l, m_r = render_quality_master(sr=44100, duration=10.0)
    write_wav_stereo_sr(master_44k, m_l, m_r, 44100)
    manifest["files"].append(
        {
            "file": "master_44k.wav",
            "kind": "lossless_master",
            "container_rate": 44100,
            "expected_content_rate": 44100,
            "true_origin": "lossless",
            "min_ceiling_hz": 19000,
            "max_ceiling_hz": 22050,
            "notes": "Full-spectrum 44.1 kHz stereo lossless synth master with realistic musical dynamics.",
        }
    )
    print("wrote quality: master_44k.wav")

    # 2. Fake-lossless MP3 round-trip ladder (320 / 192 / 128 / 96 / 64 kbps stereo -> 44.1 kHz WAV)
    mp3_specs = [
        (320, "mp3_320", 19000, 21200),
        (192, "mp3_192", 17200, 19800),
        (128, "mp3_128_or_below", 15000, 17500),
        (96, "mp3_128_or_below", 13500, 16500),
        (64, "mp3_128_or_below", 9500, 13000),
    ]
    for kbps, origin_class, min_hz, max_hz in mp3_specs:
        wav_name = f"mp3_{kbps}.wav"
        wav_path = os.path.join(out_dir, wav_name)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            tmp_mp3 = tf.name
        try:
            run_ffmpeg(["-i", master_44k, "-c:a", "libmp3lame", "-b:a", f"{kbps}k", tmp_mp3])
            run_ffmpeg(["-i", tmp_mp3, "-ar", "44100", "-ac", "2", "-sample_fmt", "s16", wav_path])
        finally:
            if os.path.exists(tmp_mp3):
                os.unlink(tmp_mp3)
        manifest["files"].append(
            {
                "file": wav_name,
                "kind": "mp3_roundtrip",
                "bitrate_kbps": kbps,
                "container_rate": 44100,
                "expected_content_rate": 44100,
                "true_origin": origin_class,
                "min_ceiling_hz": min_hz,
                "max_ceiling_hz": max_hz,
                "notes": f"master_44k -> libmp3lame {kbps} kbps stereo -> 44.1 kHz WAV container (fake lossless).",
            }
        )
        print("wrote quality:", wav_name)

    # 3. 44.1 -> 96 kHz upsample (container 96 kHz, content capped at 44.1 kHz class)
    up_name = "upsampled_44k_to_96k.wav"
    up_path = os.path.join(out_dir, up_name)
    run_ffmpeg(["-i", master_44k, "-ar", "96000", "-ac", "2", "-sample_fmt", "s16", up_path])
    manifest["files"].append(
        {
            "file": up_name,
            "kind": "upsampled_fake_hires",
            "container_rate": 96000,
            "expected_content_rate": 44100,
            "true_origin": "lossless",
            "min_ceiling_hz": 19000,
            "max_ceiling_hz": 22500,
            "notes": "44.1 kHz master resampled to 96 kHz; content ceiling <= ~22 kHz, content_rate must be 44.1k-class.",
        }
    )
    print("wrote quality:", up_name)

    # 4. Genuine 96 kHz hi-res master (native 96 kHz synth with energy up to ~44 kHz)
    gen96_name = "genuine_96k.wav"
    gen96_path = os.path.join(out_dir, gen96_name)
    g_l, g_r = render_quality_master(sr=96000, duration=8.0)
    write_wav_stereo_sr(gen96_path, g_l, g_r, 96000)
    manifest["files"].append(
        {
            "file": gen96_name,
            "kind": "genuine_hires",
            "container_rate": 96000,
            "expected_content_rate": 96000,
            "true_origin": "lossless",
            "min_ceiling_hz": 30000,
            "max_ceiling_hz": 48000,
            "notes": "Native 96 kHz full-spectrum stereo synth; verifies genuine hi-res reports content_rate=96000.",
        }
    )
    print("wrote quality:", gen96_name)

    # 5. Lowpassed-at-12 kHz fake hi-res (96 kHz container, steep 12 kHz brickwall)
    lp12_name = "lowpass_12k_fake_hires.wav"
    lp12_path = os.path.join(out_dir, lp12_name)
    run_ffmpeg(
        [
            "-i",
            master_44k,
            "-af",
            "firequalizer=gain='if(lte(f,12000),0,-60)':zero_phase=on",
            "-ar",
            "96000",
            "-ac",
            "2",
            "-sample_fmt",
            "s16",
            lp12_path,
        ]
    )
    manifest["files"].append(
        {
            "file": lp12_name,
            "kind": "lowpass_fake_hires",
            "container_rate": 96000,
            "expected_content_rate": 32000,
            "true_origin": "band_limited",
            "min_ceiling_hz": 11000,
            "max_ceiling_hz": 13000,
            "notes": "Lossless 12 kHz lowpass saved at 96 kHz; must read ~12 kHz ceiling, content_rate <= 32 kHz, and BandLimited (lossy_origin=false).",
        }
    )
    print("wrote quality:", lp12_name)

    # 6. Quiet master (-20 dB gain)
    quiet_name = "quiet_minus20db.wav"
    quiet_path = os.path.join(out_dir, quiet_name)
    run_ffmpeg(
        [
            "-i",
            master_44k,
            "-af",
            "volume=-20dB",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-sample_fmt",
            "s16",
            quiet_path,
        ]
    )
    manifest["files"].append(
        {
            "file": quiet_name,
            "kind": "quiet_master",
            "container_rate": 44100,
            "expected_content_rate": 44100,
            "true_origin": "lossless",
            "expected_lufs_delta_vs_master": -20.0,
            "notes": "master_44k attenuated by exact -20 dB.",
        }
    )
    print("wrote quality:", quiet_name)

    # 7. Clipped master (+18 dB hard-clipped)
    clipped_name = "clipped_master.wav"
    clipped_path = os.path.join(out_dir, clipped_name)
    run_ffmpeg(
        [
            "-i",
            master_44k,
            "-af",
            "volume=18dB",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-sample_fmt",
            "s16",
            clipped_path,
        ]
    )
    manifest["files"].append(
        {
            "file": clipped_name,
            "kind": "clipped_master",
            "container_rate": 44100,
            "expected_content_rate": 44100,
            "true_origin": "lossless",
            "notes": "master_44k driven +18 dB into 16-bit hard clipping; dynamic range and crest drop materially.",
        }
    )
    print("wrote quality:", clipped_name)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("quality manifest:", len(manifest["files"]), "files")


if __name__ == "__main__":
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if len(sys.argv) > 1 and sys.argv[1] == "--key-only":
        key_out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(repo_root, "corpus-key")
        generate_key_corpus(key_out)
    elif len(sys.argv) > 1 and sys.argv[1] == "--quality-only":
        qual_out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(repo_root, "corpus-quality")
        generate_quality_corpus(qual_out)
    else:
        main()
        if len(sys.argv) == 1:
            generate_key_corpus(os.path.join(repo_root, "corpus-key"))
            generate_quality_corpus(os.path.join(repo_root, "corpus-quality"))
