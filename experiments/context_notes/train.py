"""CPU training of a separate context model on synthetic overlapping single notes."""
import argparse
import copy
from pathlib import Path

import torch
from torch import nn

from . import ROOT, DEFAULT_MODEL
from .model import ContextNet, context_features, FORMAT, SETTINGS
from .data import ContextMixer, split_sources
from Training.data import training_manifest
from Training.features import log_filterbank
from Training.model import Fretboard
from Training.Training import atomic_save


def validate(model, bank, batches, no_note):
    model.eval()
    positive = exact = negative = rejected = 0
    with torch.inference_mode():
        for audio, pitch, string in batches:
            p, s = model(context_features(audio, bank))
            predicted = p.argmax(dim=1)
            pos = pitch != no_note
            positive += int(pos.sum())
            exact += int(((predicted == pitch) & (s.argmax(dim=1) == string) & pos).sum())
            negative += int((~pos).sum())
            rejected += int(((predicted == no_note) & ~pos).sum())
    return dict(positive=positive, exact=exact, negative=negative, rejected=rejected,
                balanced_score=.5 * (exact / max(positive, 1) + rejected / max(negative, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    ap.add_argument("--val-session", default="20261117_123244")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=.001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    if min(args.epochs, args.steps, args.batch_size, args.threads) < 1:
        ap.error("Epochs, steps, batch size and threads must be positive")
    if args.out.exists():
        ap.error("Refusing to overwrite an existing model; use a new --out")
    checkpoint = args.out.with_suffix(".checkpoint.pt")
    if checkpoint.exists() and not args.resume:
        ap.error(f"Checkpoint already exists at {checkpoint}; resume it or choose a new output")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train_rows, val_rows = split_sources(args.dataset, args.val_session)
    board = Fretboard({(r["string"], r["fret"]) for r in train_rows})
    manifest, val_manifest = training_manifest(train_rows), training_manifest(val_rows)
    mixer, validation = ContextMixer(train_rows, board), ContextMixer(val_rows, board)
    bank = log_filterbank()
    validation_rng = torch.Generator().manual_seed(10000 + args.seed)
    val_batches = [validation.batch(32, validation_rng) for _ in range(8)]
    generator = torch.Generator().manual_seed(args.seed)
    model = ContextNet(bank.shape[0], len(board.pitches))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * args.steps)
    config = {k: getattr(args, k) for k in ("epochs", "steps", "batch_size", "lr", "seed", "val_session")}
    start, best, best_state, history = 0, -1, None, []
    if args.resume:
        saved = torch.load(args.resume, weights_only=True)
        if saved["config"] != config or saved["training_manifest"] != manifest or saved["validation_manifest"] != val_manifest:
            ap.error("Resume requires identical source files, settings and total epochs")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        generator.set_state(saved["generator"])
        torch.set_rng_state(saved["torch_rng"])
        start, best, best_state, history = saved["epoch"], saved["best"], saved["best_state"], saved["history"]
    print(f"{len(train_rows)} isolated source clips train; {len(val_rows)} held-session clips; "
          f"{len(board.positions)} positions; {sum(p.numel() for p in model.parameters())} parameters", flush=True)
    for epoch in range(start, args.epochs):
        model.train()
        loss_sum = 0
        for _ in range(args.steps):
            audio, pitch, string = mixer.batch(args.batch_size, generator)
            logits, string_logits = model(context_features(audio, bank))
            pos = string >= 0
            loss = nn.functional.cross_entropy(logits, pitch)
            if pos.any():
                loss += nn.functional.cross_entropy(string_logits[pos], string[pos])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            loss_sum += float(loss.detach())
        result = validate(model, bank, val_batches, len(board.pitches))
        history.append(dict(epoch=epoch+1, loss=loss_sum / args.steps, **result))
        if result["balanced_score"] > best:
            best, best_state = result["balanced_score"], copy.deepcopy(model.state_dict())
        atomic_save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                         schedule=schedule.state_dict(), generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                         epoch=epoch+1, best=best, best_state=best_state, history=history, config=config,
                         training_manifest=manifest, validation_manifest=val_manifest), checkpoint)
        print(f"Epoch {epoch+1}/{args.epochs}: loss {loss_sum/args.steps:.3f}; synthetic held-session "
              f"exact {result['exact']}/{result['positive']}; reject {result['rejected']}/{result['negative']}", flush=True)
    atomic_save(dict(format=FORMAT, settings=SETTINGS, state_dict=best_state,
                     positions=[list(p) for p in board.positions], training_manifest=manifest,
                     validation_manifest=val_manifest, training_config=config, history=history,
                     selection="best balanced positive-exact and negative-rejection on fixed synthetic validation"), args.out)
    print(f"Saved separate context model {args.out}", flush=True)


if __name__ == "__main__":
    main()
