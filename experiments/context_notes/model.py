"""Jointly normalized before/after/change inputs, pitch+no-attack and string heads."""
import numpy as np
import torch
from torch import nn

from . import DEFAULT_MODEL
from Training.data import ONSET_S, POST_S, SAMPLE_RATE, STORE_SAMPLES
from Training.features import N_FFT, HOP, F_MIN, F_MAX, BANDS_PER_OCTAVE, log_filterbank
from Training.model import Fretboard

FORMAT = "before-after-notes-v1"
SETTINGS = dict(sr=SAMPLE_RATE, onset=ONSET_S, post=POST_S, n_fft=N_FFT, hop=HOP,
                f_min=F_MIN, f_max=F_MAX, bands_per_octave=BANDS_PER_OCTAVE,
                channels=["before", "after", "positive_change"])


def context_features(audio, bank):
    pre = round(ONSET_S * SAMPLE_RATE)
    if audio.ndim != 2 or audio.shape[1] != STORE_SAMPLES:
        raise ValueError(f"Expected a batch of {STORE_SAMPLES}-sample aligned clips")
    window = torch.hann_window(N_FFT)
    def stft(x):
        return torch.stft(x, N_FFT, HOP, window=window, center=False, return_complex=True).abs()
    before = bank @ stft(audio[:, :pre]).mean(dim=2, keepdim=True)
    after = bank @ stft(audio[:, pre:])
    before = before.expand_as(after)
    change = (after - before).clamp(min=0)
    values = torch.stack([before, after, change], dim=1)
    db = 20 * torch.log10(values + 1e-8)
    # A shared reference preserves how loud the new note is relative to the background.
    db = db - db.amax(dim=(1, 2, 3), keepdim=True)
    return db.clamp(min=-80) / 80 + 1


class ContextNet(nn.Module):
    def __init__(self, n_bands, n_pitches):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, (5, 3), padding=(2, 1)),
                                 nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.conv = nn.Sequential(block(3, 16), block(16, 24), block(24, 24))
        self.dropout = nn.Dropout(.2)
        width = 24 * (n_bands // 8) * 2
        # Retain early/late time bins rather than averaging the attack and next note together.
        self.pitch_head = nn.Linear(width, n_pitches + 1)  # final class = no new note
        self.string_head = nn.Linear(width, 6)

    def forward(self, features):
        x = self.dropout(self.conv(features).flatten(1))
        return self.pitch_head(x), self.string_head(x)


class ContextPredictor:
    def __init__(self, path=DEFAULT_MODEL):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != FORMAT or saved.get("settings") != SETTINGS:
            raise ValueError("Incompatible context model; train the context experiment first")
        self.board = Fretboard({tuple(p) for p in saved["positions"]})
        self.bank = log_filterbank()
        self.model = ContextNet(self.bank.shape[0], len(self.board.pitches))
        self.model.load_state_dict(saved["state_dict"])
        self.model.eval()
        self.manifest = saved["training_manifest"]

    def predict(self, clip):
        audio = torch.zeros(1, STORE_SAMPLES)
        x = torch.from_numpy(np.asarray(clip, np.float32).copy()).flatten()[:STORE_SAMPLES]
        audio[0, :len(x)] = x
        audio /= audio.abs().max().clamp(min=1e-6)
        with torch.inference_mode():
            pitch_logits, string_logits = self.model(context_features(audio, self.bank))
            probs = pitch_logits.softmax(dim=1)[0]
            pitch_id = int(probs.argmax())
            no_note = pitch_id == len(self.board.pitches)
            if no_note:
                return dict(new_note=False, no_note_score=float(probs[-1]))
            midi = self.board.pitches[pitch_id]
            string, fret = self.board.decode(torch.tensor([pitch_id]), string_logits)[0]
        return dict(new_note=True, midi=midi, string=string, fret=fret,
                    pitch_score=float(probs[pitch_id]), no_note_score=float(probs[-1]))
