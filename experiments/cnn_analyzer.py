"""Experimental live inference: DSP onsets, then shared CNN pitch and string."""
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "Training") not in sys.path:
    sys.path.insert(0, str(ROOT / "Training"))
from data import SAMPLE_RATE, ONSET_S, POST_S, STORE_SAMPLES, OPEN_MIDI
from features import spectrogram, standardized_harmonics
from predictor import StringPredictor
from guitar_hmi.analysis import (DspAnalyzer, SILENCE_DB, RESTRIKE_RISE_DB,
                                 FluxOnsetDetector, _spectrum, _level_db)
from .attack_gate import attack_evidence, validate_repeat


class CnnAnalyzer(DspAnalyzer):
    name = "EXPERIMENT: DSP plucks + CNN pitch and string (250 ms)"
    picking_only = True

    def __init__(self, sr, model_path=ROOT / "models" / "string_model.pt", *,
                 onset_delta=2.0, min_rise_db=RESTRIKE_RISE_DB, repeat_attacks=False,
                 min_attack_db=SILENCE_DB + 10, local_repeat=False):
        if sr != SAMPLE_RATE:
            raise ValueError(f"CNN inference requires {SAMPLE_RATE} Hz; got {sr}")
        super().__init__(sr)
        if onset_delta <= 0:
            raise ValueError("Onset threshold must be positive")
        self.onsets = FluxOnsetDetector(sr, delta_db=onset_delta)
        self.min_rise_db = min_rise_db
        self.repeat_attacks = repeat_attacks
        self.min_attack_db = min_attack_db
        self.local_repeat = local_repeat
        self.diagnostics = deque(maxlen=256)
        self.counts = Counter()
        self.mode = "picking"
        self.predictor = StringPredictor(model_path)
        self.pre = round(ONSET_S * sr)
        self.post = round(POST_S * sr)
        self.waiting = []

    def _analyze_onset(self, ring, onset):
        # No DSP pitch decision, no temporary fret assignment, one note per onset.
        self.waiting.append(onset)
        self.counts["onsets"] += 1
        return []

    def _input_spectrogram(self, audio):
        return spectrogram(audio, self.predictor.bank)

    def _pitch_logits(self, audio, embedding):
        return self.predictor.model.pitch_head(embedding)

    def _fallback_prediction(self, clip, ring, onset):
        return None

    def _review_prediction(self, clip, ring, onset, post, pre, decision):
        """Optional experimental review; the existing presets keep their decision."""
        return None

    def process(self, ring):
        self.mode = "picking"
        frame = super().process(ring)
        due = sorted(o for o in self.waiting if o + self.post <= ring.total)
        self.waiting = [o for o in self.waiting if o + self.post > ring.total]
        for onset in due:
            clip = ring.get_range(onset - self.pre, onset + self.post)
            attack = clip[self.pre:self.pre + self.seg_len]
            if 20 * np.log10(np.sqrt(np.mean(attack * attack)) + 1e-9) < self.min_attack_db:
                self.counts["quiet"] += 1
                self.diagnostics.append(dict(time=onset / self.sr, stage="quiet"))
                continue
            audio = torch.from_numpy(clip.copy()).reshape(1, STORE_SAMPLES)
            audio = audio / audio.abs().max().clamp(min=1e-6)
            p = self.predictor
            with torch.inference_mode():
                embedding = p.model.embed(self._input_spectrogram(audio))
                pitch_probs = self._pitch_logits(audio, embedding).softmax(dim=1)
                pitch_id = pitch_probs.argmax(dim=1)
                midi = p.board.pitch_midi(pitch_id)
                harmonics = standardized_harmonics(audio, midi, p.stats)
                logits = p.model.string_logits(embedding, harmonics)
                string, fret = p.board.decode(pitch_id, logits)[0]
            post = self.seg_bank.peaks(_spectrum(attack, self.seg_bank.nfft))
            # Reuse the existing rise test, now at the CNN's pitch. It rejects a
            # ringing note/drone that did not get louder at this detected attack.
            before = ring.get_range(onset - self.track_len, onset)
            pre = self.track_bank.peaks(_spectrum(before, self.track_bank.nfft))
            rise = _level_db(post, int(midi.item())) - _level_db(pre, int(midi.item()))
            accepted = rise >= self.min_rise_db
            repeat_validated = False
            local_rise = None
            if not accepted and self.local_repeat and self.tab.notes:
                previous = self.tab.notes[-1]
                previous_pitch = next((OPEN_MIDI[6 - i] + f for i, f in previous.frets.items()), None)
                fl = round(.016 * self.sr)
                local = ring.get_range(onset - 6 * fl, onset + 3 * fl)
                local_rise = attack_evidence(local, self.sr, 6 * fl / self.sr)["local_rms_rise_db"]
                repeat_validated = validate_repeat(int(midi.item()), previous_pitch,
                                                   onset / self.sr - previous.time, local_rise)
                accepted = repeat_validated
            if not accepted and self.repeat_attacks and self.tab.notes:
                previous = self.tab.notes[-1]
                previous_pitch = next((OPEN_MIDI[6 - i] + f for i, f in previous.frets.items()), None)
                gap = onset / self.sr - previous.time
                # Equal-level re-plucks need not increase sustained pitch energy.
                # Only an immediately repeated pitch with a fresh local transient qualifies.
                if previous_pitch == int(midi.item()) and .06 <= gap <= .5:
                    fl = round(.004 * self.sr)
                    x = ring.get_range(onset - 12 * fl, onset + 4 * fl + 1)
                    energy = 10 * np.log10(np.mean(np.diff(x).reshape(16, fl) ** 2, axis=1) + 1e-15)
                    transient = float(energy[10:].max() - np.median(energy[:10]))
                    repeat_validated = transient >= 3
                    accepted = repeat_validated
            pitch_score = float(pitch_probs[0, pitch_id.item()])
            context_rescued = False
            if not accepted:
                fallback = self._fallback_prediction(clip, ring, onset)
                if fallback is not None:
                    fallback_rise = _level_db(post, fallback["midi"]) - _level_db(pre, fallback["midi"])
                    if fallback_rise >= self.min_rise_db:
                        midi = torch.tensor([fallback["midi"]])
                        string, fret = fallback["string"], fallback["fret"]
                        pitch_score, rise = fallback["pitch_score"], fallback_rise
                        accepted = context_rescued = True
                        self.counts["context_rescued"] += 1
            review = self._review_prediction(clip, ring, onset, post, pre, dict(
                midi=int(midi.item()), string=string, fret=fret, pitch_score=pitch_score,
                rise_db=float(rise), accepted=accepted, repeat_validated=repeat_validated,
                context_rescued=context_rescued))
            if review is not None:
                midi = torch.tensor([review["midi"]])
                string, fret = review["string"], review["fret"]
                pitch_score, rise = review["pitch_score"], review["rise_db"]
                accepted, repeat_validated = review["accepted"], review["repeat_validated"]
                context_rescued = review["context_rescued"]
            self.diagnostics.append(dict(time=onset / self.sr, midi=int(midi.item()),
                                         string=string, fret=fret, rise_db=float(rise),
                                         repeat_validated=repeat_validated,
                                         local_rms_rise_db=local_rise,
                                         context_rescued=context_rescued,
                                         **({"decision_review": review["reason"],
                                             "decision_evidence": review.get("evidence", {})} if review is not None else {}),
                                         stage="accepted" if accepted else "rise_rejected"))
            self.counts["accepted" if accepted else "rise_rejected"] += 1
            if not accepted:
                continue
            if repeat_validated:
                self.counts["repeat_rescued"] += 1
            event = self._commit_strike(onset / self.sr, {6 - string: fret},
                                        [OPEN_MIDI[string] + fret], post)
            event.detected_at = frame.time
            event.label += f"   {'context rescue' if context_rescued else 'CNN pitch'} {pitch_score:.0%}"
            frame.events.append(event)
        frame.chord = self.chord
        return frame
