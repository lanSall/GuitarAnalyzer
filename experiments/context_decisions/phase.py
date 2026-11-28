"""Opt-in timbre review after a well-fitted ringing waveform is removed."""
import numpy as np

from .agreement import PitchAgreementAnalyzer
from .cancellation import cancel_ringing
from experiments.pluck_cnn import DEFAULT_MODEL
from Training.data import OPEN_MIDI


class RingingCancellationAnalyzer(PitchAgreementAnalyzer):
    name = 'EXPERIMENT: pluck CNN + ringing cancellation'
    phase_raw_limit = .95
    phase_min_score = .55
    phase_min_explained = .95

    def __init__(self,sr,pluck_path=DEFAULT_MODEL,*,onset_detector=None):
        super().__init__(sr,pluck_path,onset_detector=onset_detector)

    def _review_string(self,clip,ring,onset,decision):
        if not decision['accepted']:
            return None
        midi = decision['midi']
        pitch_id = self.predictor.board.pitch_ids.get(midi)
        if pitch_id is None or int(self.predictor.board.allowed[pitch_id].sum()) < 2:
            return None
        raw = self.predictor.string_probs(clip,midi)
        raw_string = max(raw,key=raw.get)
        # Preserve strong raw choices and corrections already supported by v3.
        if max(raw.values()) >= self.phase_raw_limit or decision['string'] != raw_string:
            return None
        history = ring.get_range(onset-round(.2*self.sr),onset+self.post)
        try:
            cleaned,evidence = cancel_ringing(history,strength=1.)
        except (ValueError,np.linalg.LinAlgError):
            self.counts['phase_fit_unavailable'] += 1
            return None
        if (not np.isfinite(evidence['explained_pre_energy']) or
                evidence['explained_pre_energy'] < self.phase_min_explained):
            return None
        scores = self.predictor.string_probs(cleaned[4800:],midi)
        string = max(scores,key=scores.get)
        if scores[string] < self.phase_min_score or string == decision['string']:
            return None
        self.counts['phase_string_review'] += 1
        previous = decision.get('reason','')
        return dict(decision,string=string,fret=midi-OPEN_MIDI[string],
            reason=(previous+'+' if previous else '')+'phase_string_review',
            evidence=dict(previous=decision.get('evidence'),raw=raw,cleaned=scores,cancellation=evidence))

    def _review_prediction(self,clip,ring,onset,post,pre,decision):
        revised = super()._review_prediction(clip,ring,onset,post,pre,decision)
        chosen = revised if revised is not None else decision
        strings = self._review_string(clip,ring,onset,chosen)
        return strings if strings is not None else revised
