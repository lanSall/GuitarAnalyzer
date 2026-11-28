"""Synthetic labeled attacks, ringing backgrounds and no-new-note windows."""
import torch

from . import ROOT
from Training.data import SAMPLE_RATE, ONSET_S, STORE_SAMPLES, load_clips, load_rows

LONG_SAMPLES = round(2.1 * SAMPLE_RATE)


def split_sources(dataset, val_session):
    rows = load_rows(dataset)
    # Only original isolated clips: never derived exercise/validation audio.
    rows = [r for r in rows if not r.get("exercise") and not r["session"].startswith("ring_")]
    train = [r for r in rows if r["session"] != val_session]
    val = [r for r in rows if r["session"] == val_session]
    if not train or not val:
        raise ValueError("Need nonempty isolated-clip training and held-session validation sets")
    train_positions = {(r["string"], r["fret"]) for r in train}
    val_positions = {(r["string"], r["fret"]) for r in val}
    if val_positions != train_positions:
        raise ValueError("Training and held-session validation must cover the same positions")
    return train, val


class ContextMixer:
    def __init__(self, rows, board):
        self.rows, self.board = rows, board
        self.clips = load_clips(rows, LONG_SAMPLES)
        self.by_string = {s: [i for i, r in enumerate(rows) if r["string"] == s] for s in range(1, 7)}

    def batch(self, n, generator):
        """Labels belong to the attack near t=100 ms, never to ringing/next notes."""
        pre = round(ONSET_S * SAMPLE_RATE)
        out = torch.zeros(n, STORE_SAMPLES)
        pitch = torch.full((n,), len(self.board.pitches), dtype=torch.long)
        strings = torch.full((n,), -100, dtype=torch.long)
        def uniform(lo, hi):
            return lo + float(torch.rand((), generator=generator)) * (hi - lo)
        def choice(values):
            return values[int(torch.randint(len(values), (), generator=generator))]
        def put(destination, source, offset, gain=1):
            lo, hi = max(0, offset), min(len(destination), offset + len(source))
            if hi > lo:
                destination[lo:hi] += source[lo-offset:hi-offset] * gain
        for b in range(n):
            target = int(torch.randint(len(self.rows), (), generator=generator))
            row = self.rows[target]
            positive = uniform(0, 1) >= .25
            onset_shift = round(uniform(-.008, .008) * SAMPLE_RATE)
            # Up to three independent previous notes. Background can be stronger than the attack.
            count = int(torch.randint(4, (), generator=generator))
            for _ in range(count):
                background = int(torch.randint(len(self.rows), (), generator=generator))
                age = round(uniform(.08, 1.4) * SAMPLE_RATE)
                fragment = self.clips[background, age:age + STORE_SAMPLES].clone()
                if positive and self.rows[background]["string"] == row["string"]:
                    # A re-pluck replaces the previous vibration on that string.
                    cut = pre + onset_shift
                    fragment[cut:] = 0
                    fade = min(round(.005 * SAMPLE_RATE), cut)
                    fragment[cut-fade:cut] *= torch.linspace(1, 0, fade)
                out[b] += fragment * 10 ** (uniform(-10, 2) / 20)
            if positive:
                put(out[b], self.clips[target], onset_shift, 10 ** (uniform(-24, 0) / 20))
                midi = {1:64, 2:59, 3:55, 4:50, 5:45, 6:40}[row["string"]] + row["fret"]
                pitch[b] = self.board.pitch_ids[midi]
                strings[b] = row["string"] - 1
                if uniform(0, 1) < .25:
                    # A different string may be plucked later inside the classification window.
                    options = [s for s in range(1, 7) if s != row["string"] and self.by_string[s]]
                    if options:
                        nxt = choice(self.by_string[choice(options)])
                        delay = round(uniform(.1, .3) * SAMPLE_RATE)
                        put(out[b], self.clips[nxt], delay, 10 ** (uniform(-18, -3) / 20))
            elif uniform(0, 1) < .5:
                # Short unpitched touches/noise should not become a pitched note.
                duration = round(.008 * SAMPLE_RATE)
                touch = torch.randn(duration, generator=generator) * torch.exp(-torch.arange(duration) / 80)
                put(out[b], touch, pre + onset_shift, uniform(.001, .01))
        out += torch.randn(out.shape, generator=generator) * 10 ** (uniform(-65, -40) / 20)
        out /= out.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
        return out, pitch, strings
