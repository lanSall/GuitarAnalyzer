"""Train a conditional string head from isolated sources without changing the encoder."""
import argparse
import copy
import hashlib
from pathlib import Path
import time

import torch
from torch import nn

from . import ROOT, DEFAULT_MODEL
from .data import StringMixer
from .model import FeatureEncoder, TimbreNet, baseline_strings, FORMAT, SETTINGS
from experiments.context_notes.data import split_sources
from data import training_manifest
from Training import atomic_save


def make_cache(path, encoder, train, held, manifests, encoder_hash):
    config = dict(train=4096,validation=1024,seed=0,version='ambiguous-ringing-mixtures-v1')
    if path.exists():
        saved = torch.load(path,weights_only=True)
        if (saved['config'] != config or saved['manifests'] != manifests or
                saved['encoder_sha256'] != encoder_hash):
            raise ValueError('Cached source/encoder identities changed; choose a new cache')
        return saved
    values = []
    for rows, count, seed in ((train,config['train'],0),(held,config['validation'],10000)):
        mixer = StringMixer(rows,encoder.predictor.board)
        rng = torch.Generator().manual_seed(seed)
        features, views, pitches, targets = [],[],[],[]
        for i in range(0,count,32):
            audio,midi,string = mixer.batch(min(32,count-i),rng)
            f,p = encoder.encode(audio,midi)
            features.append(f);views.append(p);pitches.append(midi);targets.append(string)
        values.append(dict(features=torch.cat(features),views=torch.cat(views),
                           midi=torch.cat(pitches),target=torch.cat(targets)))
        print('Cached',count,'mixtures',flush=True)
    saved = dict(config=config,sets=values,manifests=manifests,encoder_sha256=encoder_hash)
    atomic_save(saved,path)
    return saved


def validate(model, values, mean, std, allowed):
    model.eval()
    with torch.inference_mode():
        scores = model(((values['features']-mean)/std).clamp(-10,10))
        probabilities = scores.masked_fill(~allowed,float('-inf')).softmax(1)
    score,guess = probabilities.max(1)
    baseline = baseline_strings(values['views'])
    raw_score = values['views'][:,0].amax(1)
    target = values['target']
    policies = []
    for raw_limit in (.8,.9,.95,1.):
        for minimum in (.8,.9,.95,.98):
            use = (raw_score < raw_limit) & (score >= minimum) & (guess != baseline)
            chosen = torch.where(use,guess,baseline)
            policies.append(dict(raw_limit=raw_limit,minimum_score=minimum,
                expected=len(target),correct=int((chosen==target).sum()),
                changed=int(use.sum()),fixed=int((use & (guess==target) & (baseline!=target)).sum()),
                broken=int((use & (guess!=target) & (baseline==target)).sum())))
    result = max(policies,key=lambda p:(p['correct'],-p['broken'],-p['changed'],p['minimum_score']))
    return dict(result,baseline_correct=int((baseline==target).sum()),head_correct=int((guess==target).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--cache',type=Path,default=ROOT/'models/experiments/string_timbre_features_v1.pt')
    parser.add_argument('--epochs',type=int,default=40)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--resume',type=Path)
    args = parser.parse_args()
    checkpoint = args.out.with_suffix('.checkpoint.pt')
    if args.out.exists() or (checkpoint.exists() and not args.resume):
        parser.error('Choose an unused output or resume an interrupted run')
    if min(args.epochs,args.batch_size,args.threads) < 1:
        parser.error('Use positive training settings')
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    encoder = FeatureEncoder()
    encoder_hash = hashlib.sha256((ROOT/'models/string_model.pt').read_bytes()).hexdigest()
    train,held = split_sources(ROOT/'dataset','20261117_123244')
    manifests = [training_manifest(rows) for rows in (train,held)]
    if {r['sha256'] for r in manifests[0]} & {r['sha256'] for r in manifests[1]}:
        parser.error('Exact audio copies cross the source split')
    cache = make_cache(args.cache,encoder,train,held,manifests,encoder_hash)
    training,validation = cache['sets']
    mean = training['features'].mean(0)
    std = training['features'].std(0,unbiased=False).clamp(min=.01)
    x = ((training['features']-mean)/std).clamp(-10,10)
    board = encoder.predictor.board
    masks = [board.allowed[torch.tensor([board.pitch_ids[int(m)] for m in v['midi']])] for v in cache['sets']]
    model = TimbreNet(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs)
    rng = torch.Generator().manual_seed(0)
    config = dict(epochs=args.epochs,batch_size=args.batch_size,seed=0,lr=.001,
                  cache_sha256=hashlib.sha256(args.cache.read_bytes()).hexdigest())
    start,best,best_state,policy,history = 0,(-1,0,0),None,None,[]
    if args.resume:
        saved = torch.load(args.resume,weights_only=True)
        if saved['config'] != config or saved['encoder_sha256'] != encoder_hash:
            parser.error('Resume needs the same cache, encoder and settings')
        model.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule']);rng.set_state(saved['generator'])
        torch.set_rng_state(saved['torch_rng'])
        start,best,best_state,policy,history = (saved[k] for k in ('epoch','best','best_state','policy','history'))
    print(len(train),'source clips,',len(held),'held;',len(x),'mixtures;',x.shape[1],
          'features;',sum(p.numel() for p in model.parameters()),'new parameters',flush=True)
    for epoch in range(start,args.epochs):
        started = time.perf_counter();model.train();loss_sum = 0
        for ids in torch.randperm(len(x),generator=rng).split(args.batch_size):
            logits = model(x[ids]).masked_fill(~masks[0][ids],float('-inf'))
            loss = nn.functional.cross_entropy(logits,training['target'][ids])
            optimizer.zero_grad();loss.backward();optimizer.step();loss_sum += float(loss.detach())*len(ids)
        schedule.step()
        result = validate(model,validation,mean,std,masks[1])
        history.append(dict(epoch=epoch+1,loss=loss_sum/len(x),**result))
        rank = (result['correct'],-result['broken'],-result['changed'])
        if rank > best:
            best,best_state,policy = rank,copy.deepcopy(model.state_dict()),result
        atomic_save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
            schedule=schedule.state_dict(),generator=rng.get_state(),torch_rng=torch.get_rng_state(),
            epoch=epoch+1,best=best,best_state=best_state,policy=policy,history=history,config=config,
            encoder_sha256=encoder_hash),checkpoint)
        print('Epoch',epoch+1,history[-1],f'{time.perf_counter()-started:.1f}s',flush=True)
    atomic_save(dict(format=FORMAT,settings=SETTINGS,state_dict=best_state,mean=mean,std=std,
        policy=policy,encoder_sha256=encoder_hash,training_manifest=manifests[0],
        validation_manifest=manifests[1],positions=[list(p) for p in board.positions],
        history=history,config=config,selection='best conditional-string policy on fixed held-source synthetic mixtures'),args.out)
    print('Saved',args.out,flush=True)


if __name__ == '__main__':
    main()
