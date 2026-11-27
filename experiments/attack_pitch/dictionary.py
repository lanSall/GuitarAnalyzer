"""Matched-window spectral-change decompositions from isolated guitar sources."""
import json
import numpy as np
from scipy.optimize import nnls

from . import ROOT
from experiments.context_notes.data import split_sources
from data import load_clips,training_manifest,OPEN_MIDI

SR,FFT,WINDOW=48000,16384,3840
FREQUENCIES=np.fft.rfftfreq(FFT,1/SR)
BINS=(FREQUENCIES>=60)&(FREQUENCIES<=5000)


def spectrum(x):
    return abs(np.fft.rfft(x*np.hanning(WINDOW),FFT))[BINS]


def window(audio,start):
    out=np.zeros(WINDOW,np.float32);lo=max(0,start);hi=min(len(audio),start+WINDOW)
    if hi>lo:out[lo-start:hi-start]=audio[lo:hi]
    return out


class AttackDictionary:
    def __init__(self,path):
        saved=np.load(path,allow_pickle=False)
        self.positions=saved['positions'].tolist();self.pitches=saved['pitches'].tolist()
        self.weight=saved['weight'];self.position_basis=saved['position_basis'];self.basis=saved['pitch_basis']

    @staticmethod
    def build(path):
        if path.exists():raise ValueError('Dictionary output already exists')
        rows,held=split_sources(ROOT/'dataset','20261117_123244')
        clips=load_clips(rows).numpy();positions=sorted({(r['string'],r['fret']) for r in rows})
        values=np.array([spectrum(clip[5280:9120]) for clip in clips])
        # Unit source magnitude makes the dictionary independent of recording gain.
        values/=np.linalg.norm(values,axis=1,keepdims=True).clip(1e-12)
        templates=np.array([values[[i for i,r in enumerate(rows) if (r['string'],r['fret'])==position]].mean(0) for position in positions]).T
        mean=templates.mean(1);weight=1/np.sqrt(np.maximum(mean,mean.max()*.01))
        position_basis=templates*weight[:,None]
        position_basis/=np.linalg.norm(position_basis,axis=0,keepdims=True).clip(1e-12)
        pitches=sorted({OPEN_MIDI[s]+f for s,f in positions})
        pitch_basis=np.array([templates[:,[i for i,(s,f) in enumerate(positions) if OPEN_MIDI[s]+f==m]].mean(1) for m in pitches]).T*weight[:,None]
        pitch_basis/=np.linalg.norm(pitch_basis,axis=0,keepdims=True).clip(1e-12)
        np.savez_compressed(path,positions=positions,pitches=pitches,weight=weight,position_basis=position_basis,pitch_basis=pitch_basis,
                            training_manifest=json.dumps(training_manifest(rows)),validation_manifest=json.dumps(training_manifest(held)))
        return AttackDictionary(path)

    def predict(self,audio,onset_s=.2):
        onset=round(onset_s*SR)
        pre=spectrum(window(audio,onset-4320));post=spectrum(window(audio,onset+480))
        positive=np.maximum(post-pre,0)*self.weight
        residual,_=nnls(self.basis,positive)
        pre_coeff,_=nnls(self.basis,pre*self.weight)
        post_coeff,_=nnls(self.basis,post*self.weight)
        difference=np.maximum(post_coeff-pre_coeff,0)
        correlation=self.basis.T@positive
        output={}
        for name,scores in [('positive_nnls',residual),('activation_change',difference),('correlation',correlation)]:
            index=int(scores.argmax());total=float(scores.sum())
            output[name]=dict(midi=self.pitches[index],score=float(scores[index]/max(total,1e-12)))
        # Position evidence is conditional on the selected pitch. It is a probe,
        # not a preference for open strings or an expected chord chart.
        midi=output['positive_nnls']['midi']
        ids=[i for i,(s,f) in enumerate(self.positions) if OPEN_MIDI[s]+f==midi]
        scores=[float(self.position_basis[:,i]@positive) for i in ids]
        string,fret=self.positions[ids[int(np.argmax(scores))]]
        output['positive_nnls'].update(string=string,fret=fret)
        return output
