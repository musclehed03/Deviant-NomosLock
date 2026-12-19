#!/usr/bin/env python3
"""Verify the generated corpus against its manifest, independently of
the generator: decode each WAV and measure onsets from the samples.

- Drums/click files: low-pass first (kills hat/snare noise), then find
  kick onsets; median inter-onset interval must match the manifest BPM
  within 1%, and the first onset must land at the manifest downbeat.
- Waltz (kick only on beat 1): all-onset detection must find the beat.
- Drift and no-beat files are listed, not measured here.

Stdlib only. Usage: python3 tools/verify_corpus.py [corpus_dir]
"""
import json
import os
import struct
import sys

SR = 44100


def read_wav(path):
    d = open(path, "rb").read()
    i = d.find(b"data")
    n = struct.unpack("<I", d[i + 4 : i + 8])[0]
    return [x / 32768.0 for x in struct.unpack("<%dh" % (n // 2), d[i + 8 : i + 8 + n])]


def envelope(s, w=220):
    env, run = [], 0.0
    for j, x in enumerate(s):
        run += abs(x)
        if j >= w:
            run -= abs(s[j - w])
        env.append(run / w)
    return env


def find_onsets(env, thr, min_gap_s):
    out, last = [], -10**9
    for j, e in enumerate(env):
        if (
            e > thr
            and j - last > int(SR * min_gap_s)
            and (j <= 882 or max(env[max(0, j - 882) : j]) < thr)
        ):
            out.append(j / SR)
            last = j
    return out


def lowpass(s, w=256):
    out, run = [], 0.0
    for j, x in enumerate(s):
        run += x
        if j >= w:
            run -= s[j - w]
        out.append(run / w)
    return out


def median_bpm(onsets):
    iv = sorted(round(b - a, 4) for a, b in zip(onsets, onsets[1:]))
    if not iv:
        return 0.0
    return 60.0 / iv[len(iv) // 2]


def main():
    corpus = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus"
    )
    manifest = json.load(open(os.path.join(corpus, "manifest.json")))
    bad = 0
    for e in manifest["files"]:
        exp = e["expected_bpm"]
        if not isinstance(exp, (int, float)):
            print(f"{e['file']}: skip (special case: {exp})")
            continue
        samples = read_wav(os.path.join(corpus, e["file"]))
        if e["file"].startswith("waltz"):
            onsets = find_onsets(envelope(samples, 110), 0.03, 0.3)
        else:
            onsets = find_onsets(envelope(lowpass(samples)), 0.10, 0.2)
        got = median_bpm(onsets)
        ok = (
            abs(got - exp) / exp < 0.01
            and onsets
            and abs(onsets[0] - e["first_downbeat_seconds"]) < 0.05
        )
        if not ok:
            bad += 1
        print(
            f"{e['file']}: expected {exp}, measured {got:.2f}, "
            f"first onset {onsets[0]:.3f}s, {'OK' if ok else 'MISMATCH'}"
        )
    print("BAD:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
