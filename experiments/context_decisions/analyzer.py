"""Decision studies and opt-in selective context/string review."""
from experiments.context_notes.analyzer import ContextAnalyzer, ContextFallbackAnalyzer
from experiments.context_notes import ROOT
from experiments.pluck_cnn import DEFAULT_MODEL
from experiments.pluck_cnn.detector import CnnPluckDetector
from Training.predictor import StringPredictor
from Training.data import OPEN_MIDI
from guitar_hmi.analysis import _level_db


class SharedStringContext:
    def __init__(self, context, shared_path):
        self.context = context
        self.shared = StringPredictor(shared_path)

    def predict(self, clip):
        found = self.context.predict(clip)
        if not found["new_note"]:
            return found
        probabilities = self.shared.string_probs(clip, found["midi"])
        if not probabilities:
            return dict(new_note=False, reason="unsupported_pitch")
        string = max(probabilities, key=probabilities.get)
        return dict(found, string=string, fret=found["midi"] - OPEN_MIDI[string])


class ContextDecisionAnalyzer(ContextAnalyzer):
    name = "EXPERIMENT: continuous plucks + context decisions"

    def __init__(self, sr, *, gate=False, shared_strings=True, pluck_path=DEFAULT_MODEL):
        super().__init__(sr, use_rise_gate=gate)
        if shared_strings:
            self.predictor = SharedStringContext(self.predictor, ROOT / "models/string_model.pt")
        self.onsets = CnnPluckDetector(sr, pluck_path, threshold=.7)


class SelectiveContextAnalyzer(ContextFallbackAnalyzer):
    """Keep accepted strikes; review rejected/exception-only pitches over ringing."""
    name = "EXPERIMENT: continuous plucks + selective context"
    context_min_score = .8
    context_min_rise_db = 3.

    def __init__(self, sr, pluck_path=DEFAULT_MODEL, *, refine_strings=False, onset_detector=None):
        super().__init__(sr)
        self.onsets = (onset_detector if onset_detector is not None
                       else CnnPluckDetector(sr, pluck_path, threshold=.7))
        self._review_cache = None
        self.refine_strings = refine_strings

    def _fallback_prediction(self, clip, ring, onset):
        if self._review_cache is not None and self._review_cache[0] == onset:
            return self._review_cache[1]
        found = super()._fallback_prediction(clip, ring, onset)
        self._review_cache = (onset, found)
        return found

    def _review_prediction(self, clip, ring, onset, post, pre, decision):
        reviewed = self._review_pitch(clip, ring, onset, post, pre, decision)
        chosen = reviewed if reviewed is not None else decision
        if self.refine_strings and chosen["accepted"]:
            from .strings import attack_string_review
            strings = attack_string_review(self.predictor, clip, chosen["midi"])
            if strings is not None:
                self.counts["attack_string_corrected"] += 1
                reason = chosen.get("reason", "")
                return dict(chosen, string=strings["string"],
                    fret=chosen["midi"] - OPEN_MIDI[strings["string"]],
                    reason=(reason + "+" if reason else "") + "attack_string_corrected",
                    evidence=dict(raw_string_scores=strings["raw"], attack_string_scores=strings["residual"]))
        return reviewed

    def _review_pitch(self, clip, ring, onset, post, pre, decision):
        if decision["accepted"] and not decision["repeat_validated"]:
            return None
        found = self._fallback_prediction(clip, ring, onset)
        if found is None or found["pitch_score"] < self.context_min_score:
            return None
        if decision["accepted"] and found["midi"] == decision["midi"]:
            return None
        rise = float(_level_db(post, found["midi"]) - _level_db(pre, found["midi"]))
        if rise < self.context_min_rise_db:
            return None
        reason = "repeat_pitch_corrected" if decision["accepted"] else "context_gate_rescued"
        self.counts[reason] += 1
        return dict(decision, midi=found["midi"], string=found["string"], fret=found["fret"],
                    pitch_score=found["pitch_score"], rise_db=rise, accepted=True,
                    repeat_validated=False, context_rescued=True, reason=reason)
