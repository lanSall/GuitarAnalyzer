"""Main v6 attack ownership/startup policy and optional offline candidates."""
from experiments.context_decisions.phase import RingingCancellationAnalyzer
from experiments.pluck_cnn import DEFAULT_MODEL

# Main v6 uses saved policy checkpoint 2; the v4 benchmark and all weights stay unchanged.
SELECTED_POLICY = dict(threshold=.55, frames=8, pitch_only=True, warm_pitch=True,
                       peak_gap=.08, weak_min_rise=4.,context_gate=None,pitch_review=None,
                       spectral_s=.1,pitch_min_score=0.,low_phase=False,ambiguous_score=None,
                       time_centroid=False,residual_pitch=False)


class AttackRefinementAnalyzer(RingingCancellationAnalyzer):
    def __init__(self, sr, pluck_path=DEFAULT_MODEL, *, threshold=.6, frames=None, context_gate=None, peak_gap=None,
                 pitch_review=None, spectral_s=.1, pitch_only=False, warm_pitch=False,
                 pitch_min_score=0., weak_min_rise=None, low_phase=False, ambiguous_score=None,
                 time_centroid=False, residual_pitch=False):
        detector = None
        if peak_gap is not None:
            from .peaks import ConfidencePeakDetector
            detector = ConfidencePeakDetector(sr,pluck_path,threshold,peak_gap,time_centroid)
        super().__init__(sr,pluck_path,onset_detector=detector)
        self.onsets.threshold = threshold
        self.frames = frames
        self.context_gate = context_gate
        self.context_observations = []
        self.pitch_review, self.spectral_s = pitch_review,spectral_s
        self.pitch_only = pitch_only
        self.warm_pitch = warm_pitch
        self.pitch_min_score = pitch_min_score
        self.weak_min_rise = weak_min_rise
        self.low_phase = low_phase
        self.ambiguous_score = ambiguous_score
        self.residual_pitch = residual_pitch

    def _input_spectrogram(self, audio):
        spec = super()._input_spectrogram(audio)
        self._full_features = spec
        return spec if self.frames is None or self.pitch_only else spec[..., :self.frames]

    def _sync_refractory(self):
        super()._sync_refractory()
        if hasattr(self.onsets,'centroid_ready'):
            self.onsets.centroid_ready=not self.warm_pitch or bool(self.tab.notes)

    def _pitch_logits(self, audio, embedding):
        if self.pitch_only and self.frames is not None and (not self.warm_pitch or self.tab.notes):
            features = self._full_features
            if self.residual_pitch:
                from guitar_hmi.inference_features import new_energy_spectrogram
                features=new_energy_spectrogram(audio,self.predictor.bank,self.pre)
            features=features[..., :self.frames]
            if features.shape[-1] < 8:
                import torch.nn.functional as F
                features = F.pad(features,(0,8-features.shape[-1],0,0),mode='replicate')
            early = self.predictor.model.pitch_head(self.predictor.model.embed(features))
            if self.pitch_min_score and float(early.softmax(dim=1).max()) < self.pitch_min_score:
                return self.predictor.model.pitch_head(embedding)
            return early
        return self.predictor.model.pitch_head(embedding)

    def _review_prediction(self, clip, ring, onset, post, pre, decision):
        revised = super()._review_prediction(clip, ring, onset, post, pre, decision)
        chosen = revised if revised is not None else decision
        if self.pitch_review and (chosen['accepted'] or self.pitch_review == 'all'):
            changed = self._context_pitch(clip,ring,onset,post,pre,chosen)
            if changed is not None:
                revised = chosen = changed
        if self.weak_min_rise is not None and chosen['accepted']:
            score = next((x['score'] for x in reversed(self.onsets.emitted)
                          if abs(x['time']-onset/self.sr)<.001),1.)
            if score < .6 and not chosen['repeat_validated'] and chosen['rise_db'] < self.weak_min_rise:
                self.counts['weak_attack_veto'] += 1
                return dict(chosen,accepted=False,reason='weak_attack_veto')
        if self.low_phase and chosen['accepted']:
            score = next((x['score'] for x in reversed(self.onsets.emitted)
                          if abs(x['time']-onset/self.sr)<.001),1.)
            if score < .55 and not self._cleaned_pitch_support(ring,onset,chosen['midi']):
                self.counts['cleaned_pitch_veto'] += 1
                return dict(chosen,accepted=False,reason='cleaned_pitch_veto')
        if self.ambiguous_score is not None and chosen['accepted'] and chosen['pitch_score'] < self.ambiguous_score:
            found=self.context.predict(clip)
            if not found['new_note'] or found['midi']!=chosen['midi'] or found['pitch_score']<.5:
                self.counts['ambiguous_pitch_veto']+=1
                return dict(chosen,accepted=False,reason='ambiguous_pitch_veto')
        if not chosen['accepted'] or self.context_gate is None:
            return revised
        found = self.context.predict(clip)
        detector_score = next((x['score'] for x in reversed(self.onsets.emitted)
                               if abs(x['time']-onset/self.sr)<.001),None)
        self.context_observations.append(dict(time=onset/self.sr, chosen=chosen,
            context=found, detector_score=detector_score, first=not self.tab.notes))
        reject = False
        if self.context_gate == 'first':
            reject = not self.tab.notes and not found['new_note']
        elif self.context_gate == 'no_note':
            reject = not found['new_note']
        elif self.context_gate == 'strong_no_note':
            reject = not found['new_note'] and found['no_note_score'] >= .9
        elif self.context_gate == 'weak_agreement' and detector_score is not None and detector_score < .6:
            reject = (not found['new_note'] or found['pitch_score'] < .7 or found['midi'] != chosen['midi'])
        elif self.context_gate == 'weak_no_note' and detector_score is not None and detector_score < .6:
            reject = not found['new_note']
        if reject:
            self.counts['context_veto'] += 1
            return dict(chosen, accepted=False, reason='context_veto')
        return revised

    def _cleaned_pitch_support(self,ring,onset,midi):
        import numpy as np
        from experiments.context_decisions.cancellation import cancel_ringing
        from guitar_hmi.analysis import _HarmonicBank,_spectrum
        history=ring.get_range(onset-round(.2*self.sr),onset+self.post)
        try:
            cleaned,evidence=cancel_ringing(history)
        except (ValueError,np.linalg.LinAlgError):
            return False
        if not np.isfinite(evidence['explained_pre_energy']) or evidence['explained_pre_energy']<.95:
            return False
        if not hasattr(self,'_weak_bank'):
            self._weak_bank=_HarmonicBank(self.sr,32768,round(.1*self.sr))
        start=round(.21*self.sr)
        scores=self._weak_bank.salience(_spectrum(cleaned[start:start+round(.1*self.sr)],32768))
        order=np.argsort(scores)[::-1][:2]
        return (int(self._weak_bank.midis[order[0]])==midi and scores[order[0]]>0
                and scores[order[0]]>=1.3*scores[order[1]])

    def _context_pitch(self,clip,ring,onset,post,pre,chosen):
        import numpy as np
        from guitar_hmi.analysis import _HarmonicBank,_spectrum,_level_db
        from Training.data import OPEN_MIDI
        found = self.context.predict(clip)
        if (not found['new_note'] or found['pitch_score'] < .8 or
            found['midi'] == chosen['midi'] or found['midi'] not in self.predictor.board.pitch_ids):
            return None
        n=round(self.spectral_s*self.sr)
        bank=getattr(self,'_short_bank',None)
        if bank is None:
            bank=self._short_bank=_HarmonicBank(self.sr,32768,n)
        offset=round(.01*self.sr)
        before=_spectrum(ring.get_range(onset-n,onset),bank.nfft)
        after=_spectrum(ring.get_range(onset+offset,onset+offset+n),bank.nfft)
        scores=bank.salience(np.maximum(after-.8*before,0))
        order=np.argsort(scores)[::-1][:2]
        if (int(bank.midis[order[0]]) != found['midi'] or scores[order[0]]<=0 or
            scores[order[0]] < 1.3*scores[order[1]]):
            return None
        probs=self.predictor.string_probs(clip,found['midi'])
        string=max(probs,key=probs.get)
        changed=dict(chosen,midi=found['midi'],string=string,fret=found['midi']-OPEN_MIDI[string],
            pitch_score=found['pitch_score'],accepted=True,repeat_validated=False,context_rescued=True,
            rise_db=float(_level_db(post,found['midi'])-_level_db(pre,found['midi'])),
            reason='early_context_pitch_agreement',evidence=dict(previous=chosen,context=found,
                spectral_s=self.spectral_s,ratio=float(scores[order[0]]/max(scores[order[1]],1e-12))))
        self.counts['early_context_pitch_agreement']+=1
        strings=self._review_string(clip,ring,onset,changed)
        return strings if strings is not None else changed
