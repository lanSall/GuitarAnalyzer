"""Independent harmonic evidence from equal-duration before/after windows."""
import numpy as np

from guitar_hmi.analysis import _HarmonicBank, _spectrum, _multi_pitch

SR = 48000
SAMPLES = round(.17 * SR)
BANK = _HarmonicBank(SR, 32768, SAMPLES)


def matched_evidence(audio, onset_s=.2, subtraction=.8):
    onset = round(onset_s * SR)
    if onset < SAMPLES or len(audio) < onset + 480 + SAMPLES:
        raise ValueError('Need 170 ms before and 180 ms after the attack')
    pre = _spectrum(audio[onset-SAMPLES:onset], BANK.nfft)
    post = _spectrum(audio[onset+480:onset+480+SAMPLES], BANK.nfft)
    residual = np.maximum(post - subtraction * pre, 0)
    scores = BANK.salience(residual)
    order = np.argsort(scores)[::-1][:5]
    selected = _multi_pitch(BANK, residual)
    return dict(pitches=[int(m) for m in selected],
                ranked=[dict(midi=int(BANK.midis[i]), score=float(scores[i])) for i in order])
