"""Known-time multi-string sequences from isolated clips; never optimizer input."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from experiments.context_notes import ROOT
from experiments.context_notes.data import split_sources
from Training.data import load_clips,SAMPLE_RATE,ONSET_S
from guitar_hmi.analyzer_options import make_analyzer,describe_analyzer
from guitar_hmi.sources import RingBuffer
from experiments.evaluate_annotations import score_labels
from .evaluate import POLICIES,factory


def scenes(rows, clips, count, seed):
    rng=np.random.default_rng(seed)
    sr=SAMPLE_RATE
    for index in range(count):
        n=round(3*sr)
        tracks={}
        events=[]
        def add(source,start,gain):
            out=np.zeros(n,np.float32)
            lo,hi=max(0,start),min(n,start+len(source))
            if hi>lo:out[lo:hi]=source[lo-start:hi-start]*gain
            return out
        # Backgrounds started before the scene, independently of future labels.
        for _ in range(int(rng.integers(0,4))):
            i=int(rng.integers(len(rows)))
            age=round(rng.uniform(.3,1.1)*sr)
            track=add(clips[i,age:],0,10**(rng.uniform(-12,-3)/20))
            track[:4800]*=np.linspace(0,1,4800)
            tracks[rows[i]['string']]=track
        parts=list(tracks.values())
        if index%8:
            t=float(rng.uniform(.3,.5))
            previous=None
            while t<2.55:
                i=previous if previous is not None and rng.random()<.3 else int(rng.integers(len(rows)))
                row=rows[i]
                onset=round(t*sr)
                if row['string'] in tracks:
                    track=tracks[row['string']]
                    track[onset-240:onset]*=np.linspace(1,0,240)
                    track[onset:]=0
                track=add(clips[i],onset-round(ONSET_S*sr),10**(rng.uniform(-18,0)/20))
                tracks[row['string']]=track
                parts.append(track)
                events.append(dict(sample=onset,string=row['string'],fret=row['fret']))
                previous=i
                t+=float(rng.uniform(.14,.4))
        audio=sum(parts,np.zeros(n,np.float32))
        if index%3==0:
            start=int(rng.uniform(.2,2.5)*sr)
            touch=(rng.normal(0,1,480)*np.exp(-np.arange(480)/80)).astype(np.float32)*.005
            audio[start:start+480]+=touch
        audio+=rng.normal(0,10**(-55/20),n).astype(np.float32)
        audio/=max(float(abs(audio).max()),1e-6)
        audio*=10**(rng.uniform(-42,-18)/20)
        yield audio,events


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--count',type=int,default=64)
    ap.add_argument('--seed',type=int,default=2711)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--policies',nargs='+',choices=list(POLICIES),default=['v4','v5','v6'])
    args=ap.parse_args()
    if args.report.exists():ap.error('Choose an unused report path')
    torch.set_num_threads(4)
    _,rows=split_sources(ROOT/'dataset','20261117_123244')
    clips=load_clips(rows,round(2.1*SAMPLE_RATE)).numpy()
    sources=[dict(path=str(r['path']),sha256=hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()) for r in rows]
    batch=list(scenes(rows,clips,args.count,args.seed))
    report=dict(seed=args.seed,count=args.count,sources=sources,models={},
        scenes=[dict(sha256=hashlib.sha256(a.tobytes()).hexdigest(),events=e) for a,e in batch],
        limitations='Synthetic source-session stress only, not independently recorded performance. '
        'Session excluded from newer context/pluck training; legacy shared encoder source provenance is incomplete. '
        'Known assembly attacks inherit isolated-clip onset alignment. Not used for optimization.')
    for name in args.policies:
        kind='cnn_plucks_'+name if name in ('v4','v5','v6') else 'cnn_plucks_v6'
        build=factory(name)
        results=[]
        start=time.perf_counter()
        for audio,events in batch:
            analyzer=build(SAMPLE_RATE)
            ring=RingBuffer(SAMPLE_RATE)
            padded=np.r_[audio,np.zeros(28800,np.float32)]
            for i in range(0,len(padded),768):
                ring.write(padded[i:i+768])
                analyzer.process(ring)
            predictions=[dict(time_s=n.time,positions=[dict(string=6-i,fret=f) for i,f in n.frets.items()])
                         for n in analyzer.tab.notes]
            results.append(score_labels(dict(sample_rate=SAMPLE_RATE,events=events),predictions))
        total=Counter()
        for item in results:total.update(item['counts'])
        report['models'][name]=dict(total=dict(total),scenes=results,seconds=time.perf_counter()-start,policy_config=POLICIES[name],
            profile=describe_analyzer(analyzer,kind,chords='dsp'))
        assert all(hashlib.sha256(Path(e['path']).read_bytes()).hexdigest()==e['sha256'] for e in sources)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(kind,dict(total),flush=True)

if __name__=='__main__':main()
