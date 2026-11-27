"""Small temporal CNN retaining frequency position to identify new-note pitch."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SR, FFT, HOP, BANDS, FUTURE, CHANGE_LAG = 48000, 4096, 240, 144, 7, 4
FORMAT = 'pitch-attacks-v1'
SETTINGS = dict(sr=SR,fft=FFT,hop=HOP,bands=BANDS,future=FUTURE,lag=CHANGE_LAG)
LONG_FUTURE = 31
LONG_FORMAT = 'pitch-attacks-long-v1'
LONG_SETTINGS = dict(SETTINGS, future=LONG_FUTURE, batch_norm=True)


def filterbank():
    f=torch.fft.rfftfreq(FFT,1/SR)
    edges=torch.logspace(np.log10(60),np.log10(10000),BANDS+2)
    lo,mid,hi=edges[:-2,None],edges[1:-1,None],edges[2:,None]
    bank=torch.minimum((f-lo)/(mid-lo),(hi-f)/(hi-mid)).clamp(min=0)
    rows=torch.arange(BANDS);near=(f-mid).abs().argmin(1)
    bank[rows,near]=bank[rows,near].clamp(min=1)
    return bank/bank.sum(1,keepdim=True)


def features(audio,bank):
    x=F.pad(audio,(FFT-HOP,0))
    mag=torch.stft(x,FFT,HOP,window=torch.hann_window(FFT),center=False,return_complex=True).abs()*(4/FFT)
    db=(20*torch.log10(bank@mag+1e-10)).clamp(-110,0)
    older=F.pad(db[...,:-CHANGE_LAG],(CHANGE_LAG,0),value=-110) if db.shape[-1]>CHANGE_LAG else torch.full_like(db,-110)
    relative=(db-db.amax(1,keepdim=True)).clamp(-80,0)/80
    return torch.stack([(db+110)/110,relative,(db-older).clamp(0,40)/40],1)


class AttackPitchNet(nn.Module):
    def __init__(self,n_pitches):
        super().__init__();layers=[]
        for a,b,d in [(3,8,1),(8,12,2),(12,16,4)]:
            layers.extend([nn.Conv2d(a,b,(5,3),padding=(2,d),dilation=(1,d)),nn.ReLU(),nn.MaxPool2d((2,1))])
        self.conv=nn.Sequential(*layers)
        self.head=nn.Conv1d(16*(BANDS//8),n_pitches+1,1)

    def forward(self,x):
        return self.head(self.conv(x).flatten(1,2))


class LongAttackPitchNet(nn.Module):
    """155 ms future context, still within the existing 250 ms audio budget."""
    def __init__(self, n_pitches):
        super().__init__()
        layers = []
        for i, (a, b, d) in enumerate([(3, 8, 1), (8, 12, 2), (12, 16, 4),
                                        (16, 16, 8), (16, 16, 16)]):
            layers.extend([nn.Conv2d(a, b, (5, 3), padding=(2, d), dilation=(1, d)),
                           nn.BatchNorm2d(b), nn.ReLU()])
            if i < 3:
                layers.append(nn.MaxPool2d((2, 1)))
        self.conv = nn.Sequential(*layers)
        self.head = nn.Conv1d(16 * (BANDS // 8), n_pitches + 1, 1)

    def forward(self, x):
        return self.head(self.conv(x).flatten(1, 2))


class AttackPitchPredictor:
    def __init__(self,path):
        saved=torch.load(path,map_location='cpu',weights_only=True)
        long = saved.get('format') == LONG_FORMAT and saved.get('settings') == LONG_SETTINGS
        if not long and (saved.get('format')!=FORMAT or saved.get('settings')!=SETTINGS):
            raise ValueError('Incompatible pitch-attack checkpoint')
        self.pitches=saved['pitches'];self.threshold=saved['threshold']
        self.future = LONG_FUTURE if long else FUTURE
        self.bank=filterbank();self.model=(LongAttackPitchNet if long else AttackPitchNet)(len(self.pitches)).eval()
        self.model.load_state_dict(saved['state_dict'])

    def predict(self,audio,onset_s=.2):
        x=torch.as_tensor(np.asarray(audio,np.float32).copy()).reshape(1,-1)
        with torch.inference_mode():probs=self.model(features(x,self.bank)).softmax(1)[0]
        lo=max(0,round((onset_s-.025)*SR/HOP)-1)
        hi=min(probs.shape[1]-self.future,round((onset_s+.025)*SR/HOP))
        if hi <= lo:
            raise ValueError('Not enough future audio for this pitch-attack model')
        window=probs[:,lo:hi]
        peak=int((1-window[0]).argmax())
        index=int(window[1:,peak].argmax())
        attack_score=float(1-window[0,peak])
        return dict(midi=self.pitches[index],score=attack_score,
                    pitch_score=float(window[index+1,peak]),
                    new_note=attack_score>=self.threshold)
