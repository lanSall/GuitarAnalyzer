"""Opt-in rescue when context and an independent spectral change agree."""
import numpy as np
import torch

from .analyzer import SelectiveContextAnalyzer
from .strings import attack_string_review
from guitar_hmi.inference_features import new_energy_spectrogram
from experiments.pluck_cnn import DEFAULT_MODEL
from Training.data import OPEN_MIDI
from Training.features import standardized_harmonics
from guitar_hmi.analysis import _HarmonicBank, _spectrum, _multi_pitch, _level_db

SR = 48000
SPECTRAL_WINDOW_S = .17
SPECTRAL_OFFSET_S = .01
SPECTRAL_SUBTRACTION = .8
SPECTRAL_FFT = 32768
EARLY_FRAMES = 8  # 160 ms after the attack, using the existing FFT/hop.
SAMPLES = round(SPECTRAL_WINDOW_S * SR)
BANK = _HarmonicBank(SR, SPECTRAL_FFT, SAMPLES)


def matched_evidence(audio, onset_s=.2, subtraction=SPECTRAL_SUBTRACTION):
    """Equal-length spectra avoid comparing different frequency resolutions.

    This is support for a pitch already proposed by context. It is not a
    separate pluck detector, a string classifier, or a polyphonic decoder.
    """
    onset = round(onset_s * SR)
    offset = round(SPECTRAL_OFFSET_S * SR)
    if onset < SAMPLES or len(audio) < onset + offset + SAMPLES:
        raise ValueError('Need 170 ms before and 180 ms after the attack')
    pre = _spectrum(audio[onset-SAMPLES:onset], BANK.nfft)
    post = _spectrum(audio[onset+offset:onset+offset+SAMPLES], BANK.nfft)
    residual = np.maximum(post - subtraction * pre, 0)
    scores = BANK.salience(residual)
    order = np.argsort(scores)[::-1][:5]
    return dict(pitches=[int(m) for m in _multi_pitch(BANK, residual)],
                ranked=[dict(midi=int(BANK.midis[i]), score=float(scores[i])) for i in order])


def earlier_string_review(predictor, clip, midi, raw_limit=.95, minimum_score=.85):
    """An earlier, background-suppressed view of an ambiguous string choice.

    Keep strong raw choices. Use the same pitch, harmonic features, trained
    string head and allowed positions; no new pitch or event is introduced.
    """
    pitch_id = predictor.board.pitch_ids.get(midi)
    if pitch_id is None or int(predictor.board.allowed[pitch_id].sum()) < 2:
        return None
    raw = predictor.string_probs(clip, midi)
    if max(raw.values()) >= raw_limit:
        return None
    x = torch.from_numpy(clip.copy()).reshape(1, -1)
    x = x / x.abs().max().clamp(min=1e-6)
    with torch.inference_mode():
        spec = new_energy_spectrogram(x, predictor.bank, round(.1*SR))[..., :EARLY_FRAMES]
        embedding = predictor.model.embed(spec)
        harmonics = standardized_harmonics(x, torch.tensor([midi]), predictor.stats)
        logits = predictor.model.string_logits(embedding, harmonics)[0]
        probabilities = logits.masked_fill(~predictor.board.allowed[pitch_id], float('-inf')).softmax(0)
    scores = {s: float(probabilities[s-1]) for s in raw}
    string = max(scores, key=scores.get)
    if scores[string] < minimum_score or string == max(raw, key=raw.get):
        return None
    return dict(string=string, raw=raw, earlier=scores)


class PitchAgreementAnalyzer(SelectiveContextAnalyzer):
    name = 'EXPERIMENT: pluck CNN + pitch agreement'
    agreement_context_min_score = .7
    spectral_min_ratio = 1.3
    early_string_raw_limit = .95
    early_string_min_score = .85

    def __init__(self, sr, pluck_path=DEFAULT_MODEL, *, use_agreement=True, use_early_strings=True,
                 onset_detector=None):
        super().__init__(sr, pluck_path, refine_strings=True, onset_detector=onset_detector)
        self.use_agreement = use_agreement
        self.use_early_strings = use_early_strings

    def _review_rejected(self, clip, ring, onset, post, pre, decision):
        if decision['accepted'] or not self.use_agreement:
            return None
        # Reuse the recent-note/active-ringing restrictions and cached context
        # from v2. Quiet candidates were already rejected by the caller.
        found = self._fallback_prediction(clip, ring, onset)
        if found is None or found['pitch_score'] < self.agreement_context_min_score:
            return None
        if found['midi'] not in self.predictor.board.pitch_ids:
            return None
        spectrum = matched_evidence(ring.get_range(onset-round(.2*SR), onset+self.post))
        first, second = spectrum['ranked'][:2]
        if (first['midi'] != found['midi'] or first['score'] <= 0 or
                first['score'] < self.spectral_min_ratio * second['score']):
            return None
        probabilities = self.predictor.string_probs(clip, found['midi'])
        string = max(probabilities, key=probabilities.get)
        self.counts['spectral_context_agreement'] += 1
        return dict(decision, midi=found['midi'], string=string,
            fret=found['midi']-OPEN_MIDI[string], pitch_score=found['pitch_score'],
            rise_db=float(_level_db(post, found['midi']) - _level_db(pre, found['midi'])),
            accepted=True, repeat_validated=False, context_rescued=True,
            reason='spectral_context_agreement', evidence=dict(context=found, spectrum=spectrum))

    def _review_prediction(self, clip, ring, onset, post, pre, decision):
        revised = super()._review_prediction(clip, ring, onset, post, pre, decision)
        chosen = revised if revised is not None else decision
        agreement = self._review_rejected(clip, ring, onset, post, pre, chosen)
        if agreement is not None:
            revised = chosen = agreement
            strings = attack_string_review(self.predictor, clip, chosen['midi'])
            if strings is not None:
                revised = chosen = dict(chosen, string=strings['string'],
                    fret=chosen['midi']-OPEN_MIDI[strings['string']],
                    reason=chosen['reason']+'+attack_string_corrected',
                    evidence=dict(previous=chosen['evidence'], strings=strings))
                self.counts['attack_string_corrected'] += 1
        if self.use_early_strings and chosen['accepted']:
            strings = earlier_string_review(self.predictor, clip, chosen['midi'],
                self.early_string_raw_limit, self.early_string_min_score)
            if strings is not None and strings['string'] != chosen['string']:
                revised = dict(chosen, string=strings['string'],
                    fret=chosen['midi']-OPEN_MIDI[strings['string']],
                    reason=chosen.get('reason', '')+'+earlier_string_review',
                    evidence=dict(previous=chosen.get('evidence'), strings=strings))
                self.counts['earlier_string_review'] += 1
        return revised
