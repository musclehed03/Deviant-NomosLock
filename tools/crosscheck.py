import json
import os

import numpy as np

base = "/home/sonja-on-fire/Deviant NomosLock/corpus-real"
tracks = json.load(open(os.path.join(base, "tracks.json")))

import librosa
from aubio import source as aubio_source
from aubio import tempo as aubio_tempo


def librosa_bpm(path):
    y, sr = librosa.load(path, sr=22050, mono=True)
    t = librosa.feature.tempo(y=y, sr=sr)
    return float(np.atleast_1d(t)[0])


def aubio_bpm(path):
    hop = 512
    s = aubio_source(path, 0, hop)
    sr = s.samplerate
    o = aubio_tempo("default", 1024, hop, sr)
    beats = []
    while True:
        samples, read = s()
        if o(samples):
            beats.append(o.get_last_s())
        if read < hop:
            break
    if len(beats) < 4:
        return None
    iv = np.diff(beats)
    iv = iv[(iv > 0.25) & (iv < 1.5)]
    if len(iv) == 0:
        return None
    return float(60.0 / np.median(iv))


out = []
for tr in tracks:
    p = os.path.join(base, tr["file"])
    row = dict(tr)
    try:
        row["librosa_bpm"] = round(librosa_bpm(p), 2)
    except Exception as e:
        row["librosa_bpm"] = None
        row["librosa_err"] = str(e)[:120]
    try:
        ab = aubio_bpm(p)
        row["aubio_bpm"] = round(ab, 2) if ab else None
    except Exception as e:
        row["aubio_bpm"] = None
        row["aubio_err"] = str(e)[:120]
    out.append(row)
    print(
        row["title"],
        "stated", row["stated_bpm"],
        "librosa", row["librosa_bpm"],
        "aubio", row["aubio_bpm"],
        flush=True,
    )
json.dump(out, open(os.path.join(base, "crosscheck.json"), "w"), indent=1)
print("CROSSCHECK_DONE")
