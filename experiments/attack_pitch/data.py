"""Timed pitch targets for the original isolated-clip sequence mixer."""
import torch

from experiments.pluck_cnn.data import SequenceMixer as BaseMixer
from data import load_clips, ONSET_S
from .model import SR,HOP

SAMPLES=round(1.6*SR)
FRAMES=SAMPLES//HOP


class PitchMixer(BaseMixer):
    def __init__(self,rows,pitches):
        super().__init__(rows)
        self.pitch_ids={m:i+1 for i,m in enumerate(pitches)}

    def batch(self,n,generator):
        # Same physical construction as the binary detector, with exact pitch
        # metadata retained; no review audio or inferred labels are sources.
        audio=torch.zeros(n,SAMPLES);target=torch.zeros(n,FRAMES,dtype=torch.long);events=[]
        times=(torch.arange(FRAMES)+1)*HOP/SR
        def uniform(lo,hi):return lo+float(torch.rand((),generator=generator))*(hi-lo)
        def choice():return int(torch.randint(len(self.rows),(),generator=generator))
        def put(out,clip,start,gain):
            lo,hi=max(0,start),min(SAMPLES,start+len(clip))
            if hi>lo:out[lo:hi]+=clip[lo-start:hi-start]*gain
        for b in range(n):
            parts,tracks=[],{}
            for _ in range(int(torch.randint(4,(),generator=generator))):
                index=choice();string=self.rows[index]['string']
                if string in tracks:continue
                age=round(uniform(.2,1.2)*SR);track=torch.zeros(SAMPLES)
                put(track,self.clips[index,age:],0,10**(uniform(-15,0)/20))
                track[:2400]*=torch.linspace(0,1,2400);tracks[string]=track;parts.append(track)
            attacks=[]
            if uniform(0,1)>=.25:
                t=uniform(.2,.4);previous=None
                while t<1.42:
                    index=previous if previous is not None and uniform(0,1)<.3 else choice()
                    row=self.rows[index];string=row['string'];onset=round(t*SR)
                    if string in tracks:
                        track=tracks[string];k=min(240,onset)
                        track[onset-k:onset]*=torch.linspace(1,0,k);track[onset:]=0
                    track=torch.zeros(SAMPLES)
                    put(track,self.clips[index],onset-round(ONSET_S*SR),10**(uniform(-24,0)/20))
                    tracks[string]=track;parts.append(track)
                    midi={1:64,2:59,3:55,4:50,5:45,6:40}[string]+row['fret']
                    target[b,(times-onset/SR).abs()<=.015]=self.pitch_ids[midi]
                    attacks.append((onset/SR,midi));previous=index;t+=uniform(.12,.48)
            for part in parts:audio[b]+=part
            if uniform(0,1)<.45:
                length=round(uniform(.003,.012)*SR)
                touch=torch.randn(length,generator=generator)*torch.exp(-torch.arange(length)/80)
                put(audio[b],touch,round(uniform(.12,1.4)*SR),uniform(.0005,.005))
            if uniform(0,1)<.25:
                audio[b]+=torch.sin(2*torch.pi*uniform(80,84)*torch.arange(SAMPLES)/SR)*uniform(.001,.03)
            audio[b]/=audio[b].abs().max().clamp(min=1e-6)
            audio[b]+=torch.randn(SAMPLES,generator=generator)*10**(-uniform(28,60)/20)
            audio[b]*=10**(uniform(-60,-18)/20);events.append(attacks)
        return audio,target,events
