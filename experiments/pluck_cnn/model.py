"""A small framewise CNN with a bounded 35 ms future receptive field."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SR, FFT, HOP, BANDS = 48000, 2048, 240, 48
CHANGE_LAG = 4
FUTURE = 7  # Temporal kernels: dilation 1 + 2 + 4, one frame on each side.
FORMAT = "continuous-guitar-plucks-v1"
SETTINGS = dict(sr=SR, fft=FFT, hop=HOP, bands=BANDS, future=FUTURE,
                change_lag=CHANGE_LAG, channels=["absolute_db", "relative_spectrum", "positive_change"])


def filterbank():
    freqs = torch.fft.rfftfreq(FFT, 1/SR)
    edges = torch.logspace(np.log10(60), np.log10(10000), BANDS+2)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    bank = torch.minimum((freqs-lo)/(mid-lo), (hi-freqs)/(hi-mid)).clamp(min=0)
    rows = torch.arange(BANDS)
    nearest = (freqs-mid).abs().argmin(dim=1)
    bank[rows, nearest] = bank[rows, nearest].clamp(min=1)
    return bank/bank.sum(dim=1, keepdim=True)


def features(audio, bank, pad=True):
    """Each frame ends at (frame+1)*HOP; no global/time-axis normalization.

    Streaming callers supply FFT-HOP real historical samples when pad=False.
    Absolute dB plus gain-independent spectral differences preserve quiet attacks.
    """
    if audio.ndim != 2:
        raise ValueError("Expected batch × audio samples")
    if pad:
        audio = F.pad(audio, (FFT-HOP, 0))
    mag = torch.stft(audio, FFT, HOP, window=torch.hann_window(FFT),
                     center=False, return_complex=True).abs() * (4/FFT)
    db = (20*torch.log10(bank @ mag + 1e-10)).clamp(-110, 0)
    older = (F.pad(db[..., :-CHANGE_LAG], (CHANGE_LAG, 0), value=-110)
             if db.shape[-1] > CHANGE_LAG else torch.full_like(db, -110))
    relative = (db-db.amax(dim=1, keepdim=True)).clamp(-80, 0)/80
    change = (db-older).clamp(0, 40)/40
    return torch.stack([(db+110)/110, relative, change], dim=1)


class PluckNet(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for a, b, dilation in [(3, 8, 1), (8, 12, 2), (12, 16, 4)]:
            blocks.extend([nn.Conv2d(a, b, (5, 3), dilation=(1, dilation),
                                    padding=(2, dilation)), nn.ReLU(), nn.MaxPool2d((2, 1))])
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Conv1d(16, 1, 1)

    def forward(self, x):
        return self.head(self.conv(x).mean(dim=2)).squeeze(1)


def peak_frames(probabilities, threshold, gap_frames=12):
    """Local peaks, one-frame lookahead, fixed separation; independent of DSP flux."""
    found, last = [], -10**9
    for i in range(1, len(probabilities)-1):
        if (probabilities[i] >= threshold and probabilities[i] >= probabilities[i-1]
                and probabilities[i] > probabilities[i+1] and i-last >= gap_frames):
            found.append(i)
            last = i
    return found


class PluckPredictor:
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("format") != FORMAT or saved.get("settings") != SETTINGS:
            raise ValueError("Incompatible continuous pluck model")
        self.model = PluckNet().eval()
        self.model.load_state_dict(saved["state_dict"])
        self.bank = filterbank()
        self.threshold = float(saved["threshold"])
        self.gap_frames = int(saved["gap_frames"])
        self.manifest = saved["training_manifest"]

    def probabilities(self, audio, pad=True):
        with torch.inference_mode():
            return self.model(features(audio, self.bank, pad)).sigmoid()
