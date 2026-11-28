"""Train an independent continuous attack detector on CPU, with resumable checkpoints."""
import argparse
import copy
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import ROOT, DEFAULT_MODEL
from .model import FORMAT, SETTINGS, SR, HOP, FUTURE, PluckNet, features, filterbank, peak_frames
from .data import SequenceMixer, split_sources
from Training.data import training_manifest
from Training.Training import atomic_save
from guitar_hmi.annotations import match_times


def validate(model, bank, batches):
    model.eval()
    cached = []
    with torch.inference_mode():
        for audio, labels, events in batches:
            probabilities = model(features(audio, bank)).sigmoid().numpy()
            cached.extend(zip(probabilities, events))
    choices = []
    for threshold in [.2, .3, .4, .5, .6, .7]:
        tp = fp = fn = 0
        for probabilities, events in cached:
            found = [(i+1)*HOP/SR for i in peak_frames(probabilities, threshold)
                     if .12 <= (i+1)*HOP/SR <= 1.55]
            pairs, extras = match_times(events, found, .05)
            matched = sum(j is not None for _, j in pairs)
            tp += matched
            fp += len(extras)
            fn += len(events)-matched
        f1 = 2*tp/max(2*tp+fp+fn, 1)
        choices.append(dict(threshold=threshold, tp=tp, fp=fp, fn=fn, f1=f1))
    return max(choices, key=lambda r:(r["f1"], -r["fp"], r["threshold"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT/"dataset")
    ap.add_argument("--val-session", default="20261117_123244")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=.002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if min(args.epochs,args.steps,args.batch_size,args.threads)<1 or args.lr<=0:
        ap.error("Use positive epochs, steps, batch size, threads and learning rate")
    checkpoint = args.out.with_suffix(".checkpoint.pt")
    if args.out.exists() or (checkpoint.exists() and not args.resume):
        ap.error("Choose an unused output, or resume its checkpoint; existing inference bundles are preserved")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train, held = split_sources(args.dataset, args.val_session)
    manifest, held_manifest = training_manifest(train), training_manifest(held)
    mixer, held_mixer = SequenceMixer(train), SequenceMixer(held)
    bank = filterbank()
    validation_rng = torch.Generator().manual_seed(args.seed+10000)
    validation = [held_mixer.batch(16,validation_rng) for _ in range(8)]
    generator = torch.Generator().manual_seed(args.seed)
    model = PluckNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs*args.steps)
    config = {k:getattr(args,k) for k in ("epochs","steps","batch_size","lr","seed","val_session")}
    epoch0, best, state, history, selected = 0, -1., None, [], None
    if args.resume:
        saved = torch.load(args.resume,map_location="cpu",weights_only=True)
        if saved["config"]!=config or saved["training_manifest"]!=manifest or saved["validation_manifest"]!=held_manifest:
            ap.error("Resume needs the same source files, settings and total epochs")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        generator.set_state(saved["generator"])
        torch.set_rng_state(saved["torch_rng"])
        epoch0,best,state,history,selected=(saved[k] for k in ["epoch","best","best_state","history","selected"])
    print(f"{len(train)} isolated training clips; {len(held)} held-session clips; "
          f"{sum(p.numel() for p in model.parameters())} parameters",flush=True)
    for epoch in range(epoch0,args.epochs):
        t0=time.perf_counter()
        model.train()
        loss_sum=0
        for _ in range(args.steps):
            audio,targets,_=mixer.batch(args.batch_size,generator)
            logits=model(features(audio,bank))
            mask=torch.ones_like(targets)
            mask[:,:round(.12*SR/HOP)]=0
            mask[:,-FUTURE:]=0
            error=F.binary_cross_entropy_with_logits(logits,targets,reduction="none")
            loss=(error*(1+8*targets)*mask).sum()/mask.sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step()
            schedule.step()
            loss_sum+=float(loss.detach())
        result=validate(model,bank,validation)
        history.append(dict(epoch=epoch+1,loss=loss_sum/args.steps,seconds=time.perf_counter()-t0,**result))
        if result["f1"]>best:
            best,state,selected=result["f1"],copy.deepcopy(model.state_dict()),result
        atomic_save(dict(state_dict=model.state_dict(),optimizer=optimizer.state_dict(),schedule=schedule.state_dict(),
            generator=generator.get_state(),torch_rng=torch.get_rng_state(),epoch=epoch+1,best=best,
            best_state=state,history=history,selected=selected,config=config,
            training_manifest=manifest,validation_manifest=held_manifest),checkpoint)
        print(f"Epoch {epoch+1}/{args.epochs}: loss {loss_sum/args.steps:.3f}; synthetic held-session "
              f"TP {result['tp']} FP {result['fp']} FN {result['fn']}; F1 {result['f1']:.3f}; "
              f"threshold {result['threshold']}; {time.perf_counter()-t0:.1f}s",flush=True)
    atomic_save(dict(format=FORMAT,settings=SETTINGS,state_dict=state,threshold=selected["threshold"],
        gap_frames=12,training_manifest=manifest,validation_manifest=held_manifest,
        training_config=config,history=history,selection="best synthetic held-session event F1; no review labels used"),args.out)
    print("Saved",args.out,flush=True)


if __name__=="__main__":
    main()
