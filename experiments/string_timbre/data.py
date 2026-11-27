"""Balanced ambiguous positions mixed with physical per-string ringing tracks."""
import torch

from data import load_clips, midi_of, SAMPLE_RATE, STORE_SAMPLES


class StringMixer:
    def __init__(self, rows, board, pre_s=.1):
        self.rows, self.board = rows, board
        self.pre = round(pre_s*SAMPLE_RATE)
        self.samples = self.pre + round(.25*SAMPLE_RATE)
        self.clips = load_clips(rows, round(2.1*SAMPLE_RATE))
        self.positions = [p for p in board.positions if int(board.allowed[board.pitch_ids[midi_of(*p)]].sum()) > 1]
        self.by_position = {p: [i for i, r in enumerate(rows) if (r['string'],r['fret']) == p] for p in self.positions}

    def batch(self, count, rng):
        audio = torch.zeros(count, self.samples)
        midis, strings = [], []
        def uniform(lo, hi):
            return lo + float(torch.rand((), generator=rng))*(hi-lo)
        def choice(values):
            return values[int(torch.randint(len(values), (), generator=rng))]
        def put(destination, source, offset, gain):
            lo, hi = max(0,offset), min(len(destination),offset+len(source))
            if hi > lo:
                destination[lo:hi] += source[lo-offset:hi-offset]*gain
        for b in range(count):
            position = choice(self.positions)
            index = choice(self.by_position[position])
            string, fret = position
            midi = midi_of(string, fret)
            shift = round(uniform(-.008,.008)*SAMPLE_RATE)
            onset = self.pre + shift
            used = set()
            for _ in range(int(torch.randint(4, (), generator=rng))):
                # Oversample the confusing cases independently of which string
                # is the target: same pitch and related harmonic backgrounds.
                group = uniform(0,1)
                options = list(range(len(self.rows)))
                if group < .35:
                    options = [i for i,r in enumerate(self.rows) if midi_of(r['string'],r['fret']) == midi]
                elif group < .7:
                    options = [i for i,r in enumerate(self.rows)
                               if abs(midi_of(r['string'],r['fret'])-midi) in (7,12,19,24)] or options
                background = choice(options)
                previous = self.rows[background]['string']
                if previous in used:
                    continue
                used.add(previous)
                age = round(uniform(.08,1.4)*SAMPLE_RATE)
                fragment = self.clips[background,age:age+self.samples].clone()
                if previous == string:
                    fragment[onset-240:onset] *= torch.linspace(1,0,240)
                    fragment[onset:] = 0
                audio[b] += fragment*10**(uniform(-12,0)/20)
            put(audio[b],self.clips[index],self.pre-4800+shift,10**(uniform(-24,0)/20))
            if uniform(0,1) < .25:
                later = choice([i for i,r in enumerate(self.rows) if r['string'] != string])
                put(audio[b],self.clips[later],self.pre-4800+round(uniform(.1,.24)*SAMPLE_RATE),10**(uniform(-18,-3)/20))
            audio[b] += torch.randn(self.samples,generator=rng)*10**(uniform(-65,-42)/20)
            midis.append(midi)
            strings.append(string-1)
        audio /= audio.abs().amax(1,keepdim=True).clamp(min=1e-6)
        return audio, torch.tensor(midis), torch.tensor(strings)
