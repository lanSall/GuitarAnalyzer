"""Offline conditional-string ablations over the unchanged v3 pitch decisions."""
from .model import TimbrePredictor
from .cancellation import cancel_ringing
from experiments.context_decisions.agreement import PitchAgreementAnalyzer
from data import OPEN_MIDI


class StringReviewAnalyzer(PitchAgreementAnalyzer):
    name = 'EXPERIMENT: conditional string review'

    def __init__(self,sr,*,timbre_path=None,cancel_min_score=None,stable=False):
        super().__init__(sr)
        self.timbre = TimbrePredictor(timbre_path,self.predictor) if timbre_path else None
        self.cancel_min_score = cancel_min_score
        self.stable = stable

    def _review_prediction(self,clip,ring,onset,post,pre,decision):
        revised = super()._review_prediction(clip,ring,onset,post,pre,decision)
        chosen = revised if revised is not None else decision
        if not chosen['accepted']:
            return revised
        midi = chosen['midi']
        pitch_id = self.predictor.board.pitch_ids.get(midi)
        if pitch_id is None or int(self.predictor.board.allowed[pitch_id].sum()) < 2:
            return revised
        if self.cancel_min_score is not None:
            raw = self.predictor.string_probs(clip,midi)
            if max(raw.values()) < .95:
                history = ring.get_range(onset-round(.2*self.sr),onset+self.post)
                cleaned,evidence = cancel_ringing(history,strength=1.)
                scores = self.predictor.string_probs(cleaned[4800:],midi)
                string = max(scores,key=scores.get)
                agrees = True
                if self.stable and scores[string] < .75:
                    partial = history*.2+cleaned*.8
                    alternate = self.predictor.string_probs(partial[4800:],midi)
                    agrees = max(alternate,key=alternate.get) == string
                if scores[string] >= self.cancel_min_score and string != chosen['string'] and agrees:
                    revised = chosen = dict(chosen,string=string,fret=midi-OPEN_MIDI[string],
                        reason=chosen.get('reason','')+'+phase_string_review',
                        evidence=dict(previous=chosen.get('evidence'),raw=raw,cleaned=scores,cancellation=evidence))
                    self.counts['phase_string_review'] += 1
        if self.timbre is not None:
            found = self.timbre.predict(clip,midi)
            if (found and found['score'] >= self.timbre.policy['minimum_score'] and
                    found['raw_score'] < self.timbre.policy['raw_limit'] and found['string'] != chosen['string']):
                revised = dict(chosen,string=found['string'],fret=midi-OPEN_MIDI[found['string']],
                    reason=chosen.get('reason','')+'+conditional_timbre',
                    evidence=dict(previous=chosen.get('evidence'),timbre=found))
                self.counts['conditional_timbre'] += 1
        return revised
