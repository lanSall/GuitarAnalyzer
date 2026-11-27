"""Local attack evidence for experimental same-pitch re-pluck validation."""
import numpy as np


def attack_evidence(audio, sr, onset):
    frame = round(.016 * sr)
    o = round(onset * sr)
    def rms(a, b):
        x = audio[max(0, a):min(len(audio), b)]
        return float(np.sqrt(np.mean(x * x) + 1e-18)) if len(x) else 1e-9
    before = [rms(o - k * frame, o - (k - 1) * frame) for k in range(2, 7)]
    after = [rms(o + k * frame, o + (k + 1) * frame) for k in range(-1, 3)]
    db = 20 * np.log10(np.asarray(before + after) + 1e-12)
    return dict(local_rms_rise_db=float(max(db[5:]) - np.median(db[:5])),
                local_peak_db=float(max(db[5:])))


def validate_repeat(midi, previous_midi, gap, local_rise_db):
    """A sustained-level exception only for a recent same-pitch note with a new amplitude attack."""
    return midi == previous_midi and .08 <= gap <= .75 and local_rise_db >= 3.0
