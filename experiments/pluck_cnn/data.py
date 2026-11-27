"""Known-time synthetic sequences from original isolated clips; no review audio."""
import torch
from torch.nn import functional as F

from experiments.context_notes.data import split_sources
from data import load_clips, ONSET_S
from .model import SR, HOP

SECONDS = 1.6
SAMPLES = round(SECONDS*SR)
FRAMES = SAMPLES//HOP


class SequenceMixer:
    def __init__(self, rows):
        self.rows = rows
        self.clips = load_clips(rows, round(2.1*SR))

    def batch(self, n, generator):
        audio = torch.zeros(n, SAMPLES)
        labels = torch.zeros(n, FRAMES)
        events = []
        times = (torch.arange(FRAMES)+1)*HOP/SR
        def uniform(lo, hi):
            return lo+float(torch.rand((), generator=generator))*(hi-lo)
        def choice():
            return int(torch.randint(len(self.rows), (), generator=generator))
        def put(out, clip, start, gain):
            lo, hi = max(0, start), min(SAMPLES, start+len(clip))
            if hi > lo:
                out[lo:hi] += clip[lo-start:hi-start]*gain
        for b in range(n):
            parts, tracks = [], {}
            for _ in range(int(torch.randint(4, (), generator=generator))):
                index = choice()
                age = round(uniform(.2, 1.2)*SR)
                fragment = self.clips[index, age:age+SAMPLES]
                track = torch.zeros(SAMPLES)
                put(track, fragment, 0, 10**(uniform(-15, 0)/20))
                # Fade pre-existing background in before the scored warmup ends.
                fade = round(.05*SR)
                track[:fade] *= torch.linspace(0, 1, fade)
                string = self.rows[index]["string"]
                if string not in tracks:
                    tracks[string] = track
                    parts.append(track)
            attacks = []
            if uniform(0, 1) >= .25:
                t = uniform(.18, .4)
                previous = None
                while t < SECONDS-.18:
                    index = previous if previous is not None and uniform(0, 1)<.3 else choice()
                    string = self.rows[index]["string"]
                    onset = round(t*SR)
                    if string in tracks:
                        track = tracks[string]
                        end = min(SAMPLES, onset)
                        k = min(round(.005*SR), end)
                        track[end-k:end] *= torch.linspace(1, 0, k)
                        track[end:] = 0
                    track = torch.zeros(SAMPLES)
                    put(track, self.clips[index], onset-round(ONSET_S*SR), 10**(uniform(-24, 0)/20))
                    tracks[string] = track
                    parts.append(track)
                    attacks.append(onset/SR)
                    previous = index
                    t += uniform(.12, .48)
            for track in parts:
                audio[b] += track
            # Independent no-note transients: handling/touches, not pitched attacks.
            if uniform(0, 1)<.45:
                length = round(uniform(.003, .012)*SR)
                touch = torch.randn(length, generator=generator)*torch.exp(-torch.arange(length)/80)
                put(audio[b], touch, round(uniform(.12, 1.4)*SR), uniform(.0005, .005))
            if uniform(0, 1)<.25:
                # A constant low-E-like component is not itself a new pluck.
                audio[b] += torch.sin(2*torch.pi*uniform(80, 84)*torch.arange(SAMPLES)/SR)*uniform(.001, .03)
            audio[b] /= audio[b].abs().max().clamp(min=1e-6)
            noise = torch.randn(SAMPLES, generator=generator)
            audio[b] += noise*10**(-uniform(28, 60)/20)
            audio[b] *= 10**(uniform(-60, -18)/20)
            for t in attacks:
                labels[b] = torch.maximum(labels[b], torch.exp(-.5*((times-t)/.01)**2))
            events.append(attacks)
        return audio, labels, events
