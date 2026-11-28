"""Context model live adapter, with DSP onsets and optional existing repeat/rise checks."""
import numpy as np
from . import DEFAULT_MODEL
from .model import ContextPredictor
from Training.data import SAMPLE_RATE, ONSET_S, POST_S
from experiments.attack_gate import attack_evidence, validate_repeat
from guitar_hmi.analysis import DspAnalyzer, FluxOnsetDetector, _spectrum, _level_db
from experiments.cnn_analyzer import CnnAnalyzer


class ContextAnalyzer(DspAnalyzer):
    name = "EXPERIMENT: before/after-context CNN (250 ms)"
    picking_only = True

    def __init__(self, sr, path=DEFAULT_MODEL, *, use_rise_gate=True):
        if sr != SAMPLE_RATE:
            raise ValueError(f"Context model needs {SAMPLE_RATE} Hz")
        super().__init__(sr)
        from collections import Counter, deque
        self.mode = "picking"
        self.predictor = ContextPredictor(path)
        self.onsets = FluxOnsetDetector(sr, delta_db=1)
        self.pre, self.post = round(ONSET_S * sr), round(POST_S * sr)
        self.waiting = []
        self.counts, self.diagnostics = Counter(), deque(maxlen=256)
        self.use_rise_gate = use_rise_gate

    def _analyze_onset(self, ring, onset):
        self.waiting.append(onset)
        self.counts["onsets"] += 1
        return []

    def process(self, ring):
        self.mode = "picking"
        frame = super().process(ring)
        due = sorted(o for o in self.waiting if o + self.post <= ring.total)
        self.waiting = [o for o in self.waiting if o + self.post > ring.total]
        for onset in due:
            clip = ring.get_range(onset-self.pre, onset+self.post)
            rms = np.sqrt(np.mean(clip[self.pre:self.pre+self.seg_len] ** 2))
            if 20 * np.log10(rms + 1e-9) < -72:
                self.counts["quiet"] += 1
                self.diagnostics.append(dict(time=onset/self.sr, stage="quiet"))
                continue
            prediction = self.predictor.predict(clip)
            detail = dict(time=onset/self.sr, **prediction)
            if not prediction["new_note"]:
                self.counts["model_no_note"] += 1
                self.diagnostics.append(dict(detail, stage="model_no_note"))
                continue
            midi = prediction["midi"]
            post = self.seg_bank.peaks(_spectrum(clip[self.pre:self.pre+self.seg_len], self.seg_bank.nfft))
            pre = self.track_bank.peaks(_spectrum(ring.get_range(onset-self.track_len, onset), self.track_bank.nfft))
            rise = _level_db(post, midi) - _level_db(pre, midi)
            repeat = False
            if rise < 6 and self.tab.notes:
                from guitar_hmi.guitar import OPEN_MIDI
                prev = self.tab.notes[-1]
                prev_midi = next(OPEN_MIDI[i] + f for i, f in prev.frets.items())
                fl = round(.016 * self.sr)
                local = ring.get_range(onset-6*fl, onset+3*fl)
                evidence = attack_evidence(local, self.sr, 6*fl/self.sr)
                repeat = validate_repeat(midi, prev_midi, onset/self.sr-prev.time, evidence["local_rms_rise_db"])
            accepted = not self.use_rise_gate or rise >= 6 or repeat
            self.diagnostics.append(dict(detail, rise_db=float(rise), repeat_validated=repeat,
                                         stage="accepted" if accepted else "rise_rejected"))
            self.counts["accepted" if accepted else "rise_rejected"] += 1
            if not accepted:
                continue
            event = self._commit_strike(onset/self.sr, {6-prediction['string']: prediction['fret']}, [midi], post)
            event.detected_at = frame.time
            event.label += f"   context CNN {prediction['pitch_score']:.0%}"
            frame.events.append(event)
        frame.chord = self.chord
        return frame


class ContextFallbackAnalyzer(CnnAnalyzer):
    name = "EXPERIMENT: CNN repeats + before/after-context rescue"

    def __init__(self, sr, path=DEFAULT_MODEL, shared_path=None):
        from . import ROOT
        super().__init__(sr, shared_path or ROOT / 'models/string_model.pt',
                         onset_delta=1, min_attack_db=-72, local_repeat=True)
        self.context = ContextPredictor(path)

    def _fallback_prediction(self, clip, ring, onset):
        # Restrict the fallback to the intended case: another string is still ringing.
        if not self.tab.notes or not any(s.active for s in self.strings):
            return None
        if onset/self.sr - self.tab.notes[-1].time > 2:
            return None
        found = self.context.predict(clip)
        if not found['new_note']:
            self.counts['context_no_note'] += 1
            return None
        probs = self.predictor.string_probs(clip, found['midi'])
        if not probs:
            return None
        from Training.data import OPEN_MIDI
        string = max(probs, key=probs.get)
        return dict(found, string=string, fret=found['midi']-OPEN_MIDI[string])
