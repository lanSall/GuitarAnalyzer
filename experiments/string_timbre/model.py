"""Frozen encoder views plus a small pitch-conditioned timbre head."""
import hashlib

import numpy as np
import torch
from torch import nn

from . import ROOT, DEFAULT_MODEL
from data import STORE_SAMPLES
from features import spectrogram, standardized_harmonics, _harmonic_peaks, midi_hz
from experiments.cross_string_study import new_energy_spectrogram
from predictor import StringPredictor

FORMAT = 'conditional-string-timbre-v1'
SETTINGS = dict(sr=48000,pre=.1,post=.25,subtraction=.8,early_frames=8,
                views=['raw','residual','early_residual','harmonics','partial_change','pitch'])


class FeatureEncoder:
    def __init__(self, predictor=None):
        self.predictor = predictor or StringPredictor(ROOT/'models/string_model.pt')

    def encode(self, audio, midi):
        if audio.ndim != 2 or audio.shape[1] != STORE_SAMPLES:
            raise ValueError('Expected aligned 100 ms before / 250 ms after audio')
        p = self.predictor
        audio = audio/audio.abs().amax(1,keepdim=True).clamp(min=1e-6)
        with torch.inference_mode():
            raw = p.model.embed(spectrogram(audio,p.bank))
            residual_spec = new_energy_spectrogram(audio,p.bank,4800)
            residual = p.model.embed(residual_spec)
            early = p.model.embed(residual_spec[...,:8])
            harmonic = standardized_harmonics(audio,midi,p.stats)
            f0 = midi_hz(midi)
            _,before = _harmonic_peaks(audio,f0,(-.1,0))
            _,after = _harmonic_peaks(audio,f0,(0,.25))
            before -= 20*np.log10(.1*48000)
            after -= 20*np.log10(.25*48000)
            reference = after.amax(1,keepdim=True)
            partials = torch.cat([(before-reference).clamp(-80,40)/40,
                                  (after-reference).clamp(-80,0)/40,
                                  (after-before).clamp(-40,40)/40],1)
            ids = torch.tensor([p.board.pitch_ids[int(m)] for m in midi])
            pitch = nn.functional.one_hot(ids,len(p.board.pitches)).float()
            allowed = p.board.allowed[ids]
            logits = [p.model.string_logits(e,harmonic).masked_fill(~allowed,float('-inf'))
                      for e in (raw,residual,early)]
            probabilities = torch.stack([v.softmax(1) for v in logits],1)
            values = torch.cat([raw,residual,early,harmonic,partials,pitch],1)
        return values, probabilities


def baseline_strings(probabilities):
    """The v3 string-only policy with pitch already supplied."""
    score, strings = probabilities[:,0].max(1)
    residual_score, residual = probabilities[:,1].max(1)
    early_score, early = probabilities[:,2].max(1)
    strings = torch.where((score < .8) & (residual_score >= .8),residual,strings)
    return torch.where((score < .95) & (early_score >= .85) &
                       (early != probabilities[:,0].argmax(1)),early,strings)


class TimbreNet(nn.Module):
    def __init__(self, width, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width,hidden),nn.ReLU(),nn.Dropout(.2),nn.Linear(hidden,6))

    def forward(self, features):
        return self.net(features)


class TimbrePredictor:
    def __init__(self,path=DEFAULT_MODEL,predictor=None):
        saved = torch.load(path,map_location='cpu',weights_only=True)
        if saved.get('format') != FORMAT or saved.get('settings') != SETTINGS:
            raise ValueError('Incompatible conditional string model')
        expected = hashlib.sha256((ROOT/'models/string_model.pt').read_bytes()).hexdigest()
        if saved['encoder_sha256'] != expected:
            raise ValueError('Conditional string model needs its original shared encoder')
        self.encoder = FeatureEncoder(predictor)
        self.mean,self.std = saved['mean'],saved['std']
        self.model = TimbreNet(len(self.mean)).eval()
        self.model.load_state_dict(saved['state_dict'])
        self.policy = saved['policy']

    def predict(self,clip,midi):
        pitch_id = self.encoder.predictor.board.pitch_ids.get(midi)
        if pitch_id is None:
            return None
        allowed = self.encoder.predictor.board.allowed[pitch_id]
        if int(allowed.sum()) < 2:
            return None
        audio = torch.from_numpy(np.asarray(clip,np.float32).copy()).reshape(1,-1)
        values,views = self.encoder.encode(audio,torch.tensor([midi]))
        with torch.inference_mode():
            logits = self.model(((values-self.mean)/self.std).clamp(-10,10))[0]
            probabilities = logits.masked_fill(~allowed,float('-inf')).softmax(0)
        string = int(probabilities.argmax())+1
        return dict(string=string,score=float(probabilities.max()),
                    raw_score=float(views[0,0].max()),probabilities=probabilities.tolist())
