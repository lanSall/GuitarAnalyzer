"""CPU pitch-specific attack training with held-session selection and checkpoints."""
import argparse,copy,time
from pathlib import Path
import torch
from torch.nn import functional as F

from . import ROOT,DEFAULT_MODEL
from .model import AttackPitchNet,features,filterbank,SR,HOP,FUTURE,FORMAT,SETTINGS
from .model import LongAttackPitchNet, LONG_FUTURE, LONG_FORMAT, LONG_SETTINGS
from .data import PitchMixer
from experiments.context_notes.data import split_sources
from experiments.pluck_cnn.model import peak_frames
from guitar_hmi.annotations import match_times
from data import training_manifest,midi_of
from Training import atomic_save


def validate(model,bank,batches,pitches,future=FUTURE):
    model.eval();cases=[]
    with torch.inference_mode():
        for audio,_,events in batches:
            probs=model(features(audio,bank)).softmax(1)
            cases.extend(zip(probs.numpy(),events))
    choices=[]
    for threshold in [.2,.3,.4,.5,.6,.7,.8]:
        correct=expected=found=0
        for probs,events in cases:
            frames=peak_frames(1-probs[0],threshold)
            frames=[i for i in frames if .15<=(i+1)*HOP/SR<=1.6-future*HOP/SR]
            times=[(i+1)*HOP/SR for i in frames]
            guess=[int(probs[1:,i].argmax()) for i in frames]
            pairs,_=match_times([t for t,_ in events],times,.05)
            correct+=sum(j is not None and pitches[guess[j]]==events[i][1] for i,j in pairs)
            expected+=len(events);found+=len(frames)
        choices.append(dict(threshold=threshold,correct=correct,expected=expected,found=found,
                            pitch_event_f1=2*correct/max(expected+found,1)))
    return max(choices,key=lambda r:(r['pitch_event_f1'],-r['found']))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=DEFAULT_MODEL);ap.add_argument('--epochs',type=int,default=25)
    ap.add_argument('--steps',type=int,default=30);ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--threads',type=int,default=2);ap.add_argument('--resume',type=Path)
    ap.add_argument('--long-context',action='store_true')
    args=ap.parse_args();checkpoint=args.out.with_suffix('.checkpoint.pt')
    if args.out.exists() or (checkpoint.exists() and not args.resume):ap.error('Choose a new output or resume the matching unfinished checkpoint')
    if min(args.epochs,args.steps,args.batch_size,args.threads)<1:ap.error('Use positive training settings')
    torch.set_num_threads(args.threads);torch.manual_seed(0)
    train,held=split_sources(ROOT/'dataset','20261117_123244')
    pitches=sorted({midi_of(r['string'],r['fret']) for r in train})
    manifests=[training_manifest(rows) for rows in (train,held)]
    assert not ({r['sha256'] for r in manifests[0]} & {r['sha256'] for r in manifests[1]})
    mixer,validation=PitchMixer(train,pitches),PitchMixer(held,pitches)
    vrng=torch.Generator().manual_seed(10000);batches=[validation.batch(16,vrng) for _ in range(8)]
    rng=torch.Generator().manual_seed(0);bank=filterbank()
    model=(LongAttackPitchNet if args.long_context else AttackPitchNet)(len(pitches))
    future=LONG_FUTURE if args.long_context else FUTURE
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs*args.steps)
    config=dict(epochs=args.epochs,steps=args.steps,batch_size=args.batch_size,seed=0,lr=.002,validation_session='20261117_123244')
    if args.long_context:config['long_context']=True
    start,best,state,history,selected=0,-1.,None,[],None
    if args.resume:
        saved=torch.load(args.resume,weights_only=True)
        if saved['config']!=config or saved['manifests']!=manifests:ap.error('Resume requires unchanged sources and settings')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);schedule.load_state_dict(saved['schedule'])
        rng.set_state(saved['generator']);torch.set_rng_state(saved['torch_rng'])
        start,best,state,history,selected=(saved[k] for k in ['epoch','best','best_state','history','selected'])
    print(len(train),'training /',len(held),'held sources;',len(pitches),'pitches;',sum(p.numel() for p in model.parameters()),'parameters',flush=True)
    for epoch in range(start,args.epochs):
        t=time.perf_counter();model.train();loss_sum=0
        for _ in range(args.steps):
            audio,target,_=mixer.batch(args.batch_size,rng);logits=model(features(audio,bank))
            loss=F.cross_entropy(logits,target,reduction='none')
            mask=torch.ones_like(loss);mask[:,:30]=0;mask[:,-future:]=0
            loss=(loss*torch.where(target>0,12.,1.)*mask).sum()/mask.sum()
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();schedule.step();loss_sum+=float(loss.detach())
        result=validate(model,bank,batches,pitches,future);history.append(dict(epoch=epoch+1,loss=loss_sum/args.steps,**result))
        if result['pitch_event_f1']>best:best,state,selected=result['pitch_event_f1'],copy.deepcopy(model.state_dict()),result
        atomic_save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),schedule=schedule.state_dict(),generator=rng.get_state(),torch_rng=torch.get_rng_state(),epoch=epoch+1,best=best,best_state=state,selected=selected,history=history,manifests=manifests,config=config),checkpoint)
        print('Epoch',epoch+1,history[-1],f'{time.perf_counter()-t:.1f}s',flush=True)
    atomic_save(dict(format=LONG_FORMAT if args.long_context else FORMAT,settings=LONG_SETTINGS if args.long_context else SETTINGS,state_dict=state,pitches=pitches,threshold=selected['threshold'],training_manifest=manifests[0],validation_manifest=manifests[1],training_config=config,history=history),args.out)
    print('Saved',args.out,flush=True)


if __name__=='__main__':main()
