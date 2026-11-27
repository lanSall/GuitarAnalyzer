"""Offline candidates: independent pitch-attack evidence and earlier string views."""
from collections import deque

import torch

from .model import AttackPitchPredictor, SR
from experiments.context_decisions.analyzer import SelectiveContextAnalyzer
from experiments.cross_string_study import new_energy_spectrogram
from features import standardized_harmonics
from data import OPEN_MIDI
from guitar_hmi.analysis import _level_db


def earlier_string_review(predictor, clip, midi):
    """A strong early residual may correct a moderate raw string choice."""
    pitch_id = predictor.board.pitch_ids.get(midi)
    if pitch_id is None or int(predictor.board.allowed[pitch_id].sum()) < 2:
        return None
    raw = predictor.string_probs(clip, midi)
    if max(raw.values()) >= .95:
        return None
    x = torch.from_numpy(clip.copy()).reshape(1, -1)
    x = x / x.abs().max().clamp(min=1e-6)
    with torch.inference_mode():
        spec = new_energy_spectrogram(x, predictor.bank, 4800)[..., :8]
        embedding = predictor.model.embed(spec)
        harmonics = standardized_harmonics(x, torch.tensor([midi]), predictor.stats)
        logits = predictor.model.string_logits(embedding, harmonics)[0]
        probabilities = logits.masked_fill(~predictor.board.allowed[pitch_id], float('-inf')).softmax(0)
    scores = {s: float(probabilities[s-1]) for s in raw}
    string = max(scores, key=scores.get)
    if scores[string] < .85 or string == max(raw, key=raw.get):
        return None
    return dict(string=string, raw=raw, earlier=scores)


class AttackReviewAnalyzer(SelectiveContextAnalyzer):
    name = 'EXPERIMENT: pitch-specific attack review'
    attack_min_score = .8
    attack_pitch_min_score = .8
    agreement_min_score = .5
    attack_min_rise_db = 0.

    def __init__(self, sr, *, network_path=None, early_strings=False, agreement=True, spectral_review=False):
        super().__init__(sr, refine_strings=True)
        self.attack_predictor = AttackPitchPredictor(network_path) if network_path else None
        self.early_strings = early_strings
        self.require_agreement = agreement
        self.spectral_review = spectral_review
        self.pitch_evidence = deque(maxlen=256)

    def _review_prediction(self, clip, ring, onset, post, pre, decision):
        revised = super()._review_prediction(clip, ring, onset, post, pre, decision)
        chosen = revised if revised is not None else decision
        if self.spectral_review and not chosen['accepted']:
            from .spectral import matched_evidence
            found = self._fallback_prediction(clip, ring, onset)
            if found is not None and found['pitch_score'] >= .7:
                spectrum = matched_evidence(ring.get_range(onset-round(.2*SR), onset+self.post))
                first, second = spectrum['ranked'][:2]
                if first['midi'] == found['midi'] and first['score'] >= 1.3 * second['score'] and first['score'] > 0:
                    revised = chosen = dict(chosen, midi=found['midi'], string=found['string'], fret=found['fret'],
                        pitch_score=found['pitch_score'],
                        rise_db=float(_level_db(post, found['midi']) - _level_db(pre, found['midi'])),
                        accepted=True, repeat_validated=False, context_rescued=True,
                        reason='spectral_context_agreement', evidence=dict(context=found, spectrum=spectrum))
                    self.counts['spectral_context_agreement'] += 1
                    from experiments.context_decisions.strings import attack_string_review
                    strings = attack_string_review(self.predictor, clip, chosen['midi'])
                    if strings is not None:
                        revised = chosen = dict(chosen, string=strings['string'],
                            fret=chosen['midi']-OPEN_MIDI[strings['string']],
                            reason=chosen['reason']+'+attack_string_corrected',
                            evidence=dict(previous=chosen['evidence'], strings=strings))
        if self.attack_predictor is not None:
            attack = self.attack_predictor.predict(ring.get_range(onset-round(.2*SR), onset+self.post))
            self.pitch_evidence.append(dict(time=onset / self.sr, **attack))
            supported = attack['midi'] in self.predictor.board.pitch_ids
            strong = attack['score'] >= self.attack_min_score and attack['pitch_score'] >= self.attack_pitch_min_score
            if strong and supported and (not chosen['accepted'] or attack['midi'] != chosen['midi']):
                found = self.context.predict(clip) if self.require_agreement else None
                agrees = (not self.require_agreement or (found['new_note'] and
                          found['midi'] == attack['midi'] and found['pitch_score'] >= self.agreement_min_score))
                rise = float(_level_db(post, attack['midi']) - _level_db(pre, attack['midi']))
                if agrees and rise >= self.attack_min_rise_db:
                    probabilities = self.predictor.string_probs(clip, attack['midi'])
                    string = max(probabilities, key=probabilities.get)
                    revised = chosen = dict(chosen, midi=attack['midi'], string=string,
                        fret=attack['midi']-OPEN_MIDI[string], pitch_score=attack['pitch_score'],
                        rise_db=rise, accepted=True, repeat_validated=False, context_rescued=True,
                        reason='pitch_attack_review', evidence=dict(attack=attack, context=found))
                    self.counts['pitch_attack_review'] += 1
        if self.early_strings and chosen['accepted']:
            found = earlier_string_review(self.predictor, clip, chosen['midi'])
            if found is not None and found['string'] != chosen['string']:
                revised = dict(chosen, string=found['string'], fret=chosen['midi']-OPEN_MIDI[found['string']],
                    reason=chosen.get('reason', '') + '+earlier_string_review',
                    evidence=dict(previous=chosen.get('evidence'), strings=found))
                self.counts['earlier_string_review'] += 1
        return revised
