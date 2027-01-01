"""Train and test T-Mamba on one benchmark.  Every data set gets the same command and the same configuration.

    python -m tmamba.train --data ETTh1 --pred_len 96 --data_dir dataset
    python -m tmamba.train --data Traffic --pred_len 720 --data_dir dataset --device cuda
"""
import argparse
import ast
import copy
import json
import math
import os
import time

import numpy as np
import torch

from .data import load
from .model import TMamba


@torch.no_grad()
def evaluate(model, data, part, device="cpu", stride=1):
    """-> squared and absolute error of every window of a part [2, 1 + streams, windows], of the model and of every stream alone.  Their
    means are the MSE and the MAE (test: every window, no incomplete batch is dropped)"""
    model.eval()
    out = []
    for x, y, t in batches(data, data.starts[part][::stride], device):
        p = model(x, t, each=True)
        e = torch.cat([(model.belief * p[0] + (1 - model.belief) * p[-1])[None], p]) - y
        out.append(torch.stack([e.square().mean((2, 3)), e.abs().mean((2, 3))]).double().cpu())
    model.train()
    return torch.cat(out, -1)


def batches(data, starts, device="cpu"):
    size = min(64, max(1, int(2e7 / data.n_vars / data.pred_len)))       # windows, fewer if the forecasts are large
    for some in np.array_split(starts, max(1, len(starts) // size)):
        yield data.batch(some, device)


def summary(errors):
    """[2, windows] -> MSE and MAE"""
    return dict(mse=round(errors[0].mean().item(), 4), mae=round(errors[1].mean().item(), 4))


def update(model, mean, optimizer, x, y, t, sign, weight, keep):
    """One step: each stream has a loss of its own, `mean` holds running averages of the weights"""
    optimizer.zero_grad()
    for stream in model.streams:
        loss = ((stream(x * sign, t, sign) - y * sign).abs() * weight[:, None]).mean() + stream.penalty(weight)
        loss.backward()
    optimizer.step()
    with torch.no_grad():
        for a, b in zip(mean.parameters(), model.parameters()):
            a.lerp_(b, 1 - keep)


def finish(model, data, stride, device="cpu", n_blocks=5):
    """The belief in the streams from the validation part, then the errors of the model and of its streams"""
    parts = np.array_split(data.starts["val"][::stride], n_blocks)
    model.eval()
    model.weigh([((x, t, y) for x, y, t in batches(data, part, device)) for part in parts])
    val, test = (evaluate(model, data, part, device, by) for part, by in (("val", stride), ("test", 1)))
    out = [dict(summary(test[:, k]), val=summary(val[:, k])) for k in range(test.shape[1])]
    return dict(**out[0], belief=round(model.belief.mean().item(), 3), **dict(zip(("carried", "reset"), out[1:] if len(out) > 2 else ())))


def between(first, last, share):
    """weights on the straight line from the state `first` (share 0) to the state `last` (share 1)"""
    return {k: torch.lerp(first[k], v, share) if v.is_floating_point() else v for k, v in last.items()}


def step_back(model, first, data, stride, device="cpu", shares=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """The training part is the past, and gradient descent follows it further than the closed form does.  Each stream goes back towards the
    closed form `first` as far as this lowers its MAE on the validation part (as WiSE-FT does with a fine-tuned model) -> the shares"""
    last, best = copy.deepcopy(model.state_dict()), [(math.inf, 1.0)] * len(model.streams)
    for share in shares:
        model.load_state_dict(between(first, last, share))
        errors = evaluate(model, data, "val", device, stride)[1, 1:].mean(1).tolist()
        best = [min(old, (e, share)) for old, e in zip(best, errors)]
    model.load_state_dict(last)
    for stream, name, (_, share) in zip(model.streams, map("streams.{}.".format, range(len(best))), best):
        stream.load_state_dict({k[len(name):]: v for k, v in between(first, last, share).items() if k.startswith(name)})
    return [share for _, share in best]


def fit(model, data, lr=1e-3, epochs=6, steps=500, series=2048, warm_up=0.2, average=0.99, mirror=1000, seed=0,
        device="cpu", verbose=True, checkpoint=""):
    """Closed form for everything that is linear, then gradient descent on everything: L1 loss with the weights h^(-1/2) (as OLinear) and
    the priors that the closed form has chosen, Adam, linear warm-up and cosine decay of the learning rate.  Each stream has to
    forecast on its own, i.e. it has its own loss.

    Some of the windows are mirrored (x -> -x): in which direction the levels happened to drift in the training part should not matter.
    These dummy observations are a prior, and as any prior they count less the more data there are: a training part with room for N
    windows that do not overlap (all variates together) is extended by mirrored windows that are worth `mirror` of them, at most N.

    An epoch is one pass over the training windows, at most `steps` batches; a batch holds about `series` series (4 to 32
    windows), whatever the number of variates.  Running averages of the weights are validated after every epoch.  Four things are
    decided on the validation part: the trust in the calendar (Stream._choose_trust), the epoch of each stream (lowest MAE), how far it
    goes back to the closed form (step_back) and how much each variate relies on which stream (TMamba.weigh).  The test part has no
    influence on anything.

    checkpoint: file that keeps the state of the training after every epoch; a run that was interrupted goes on from there.
    """
    start, n = time.time(), data.n_vars
    saved = torch.load(checkpoint, map_location=device, weights_only=True) if checkpoint and os.path.exists(checkpoint) else None
    few = data.starts["val"][:: max(1, math.ceil(len(data.starts["val"]) * n / 6e4))]                 # at most 60 000 series
    if saved is None:
        model.identify(data.x[: data.n_train], data.clock[: data.n_train],
                       held_out=lambda: ((x, t, y) for x, y, t in batches(data, few))).to(device)
    else:
        model.to(device).load_state_dict(saved["model"])
        for stream, trusted in zip(model.streams, saved["trusted"]):
            stream.trusted = trusted
        start -= saved["seconds"]
    torch.manual_seed(seed + 7)
    rng = np.random.default_rng(seed)
    batch_size = int(min(32, max(4, series // n)))
    stride = max(1, math.ceil(len(data.starts["val"]) * n / 2e5))        # at most 200 000 series per validation
    steps = min(steps, len(data.starts["train"]) // batch_size)
    weight = torch.arange(1, data.pred_len + 1, device=device).float().rsqrt()
    separate = data.n_train * n / (data.seq_len + data.pred_len)         # windows that do not overlap, all variates together
    share = min(mirror, separate) / (min(mirror, separate) + separate)   # of the mirrored windows, 0 to 1/2

    if saved is None:
        for stream in model.streams:
            stream.selective = False                                     # before the training the selection adds nothing: no need to compute it
        begin, first = finish(model, data, stride, device), copy.deepcopy(model.state_dict())       # the closed form
        for stream in model.streams:
            stream.selective = True
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mean, step = copy.deepcopy(model), 0                                 # running averages of the weights
    best, last = [(math.inf, 0, copy.deepcopy(stream.state_dict())) for stream in model.streams], 0     # (error, epoch, weights)
    if saved is not None:
        mean.load_state_dict(saved["mean"])
        optimizer.load_state_dict(saved["optimizer"])
        best, begin, first, last, step = (saved[k] for k in ("best", "begin", "first", "epoch", "step"))
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"].cpu())
    for epoch in range(last + 1, epochs + 1):
        order = rng.permutation(data.starts["train"])[: steps * batch_size]
        for k in range(0, len(order), batch_size):
            done = step / (epochs * steps)
            optimizer.param_groups[0]["lr"] = lr * 0.5 * (1 + math.cos(math.pi * done)) * min(1.0, done / warm_up)
            x, y, t = data.batch(order[k: k + batch_size], device)
            sign = torch.from_numpy(rng.choice([-1, 1], (len(x), 1, 1), p=[share, 1 - share])).to(x)
            step += 1
            update(model, mean, optimizer, x, y, t, sign, weight, min(average, (1 + step) / (10 + step)))
        errors = evaluate(mean, data, "val", device, stride)[1, 1:].mean(1).tolist()
        best = [min(old, (e, epoch, copy.deepcopy(stream.state_dict())), key=lambda v: v[0]) for old, e, stream in zip(best, errors, mean.streams)]
        if verbose:
            print(f"epoch {epoch}: val mae of the streams", " ".join(f"{e:.4f}" for e in errors), f" [{time.time() - start:.0f} s]", flush=True)
        if checkpoint:
            torch.save(dict(model=model.state_dict(), mean=mean.state_dict(), optimizer=optimizer.state_dict(), best=best, begin=begin, first=first,
                            epoch=epoch, step=step, rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), trusted=[s.trusted for s in model.streams],
                            seconds=time.time() - start), checkpoint + ".new")
            os.replace(checkpoint + ".new", checkpoint)
    for stream, (_, _, state) in zip(model.streams, best):
        stream.load_state_dict(state)
    shares = step_back(model, first, data, stride, device)
    return dict(**finish(model, data, stride, device), epoch=[epoch for _, epoch, _ in best], share=shares, start=begin, mirrored=round(share, 3),
                params=sum(p.numel() for p in model.parameters()), seconds=round(time.time() - start), found=model.found())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="ETTh1 ETTh2 ETTm1 ETTm2 Weather Exchange ECL Traffic Solar PEMS03 PEMS04 PEMS07 PEMS08 NOAA")
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps", type=int, default=500, help="largest number of batches per epoch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, 0: as torch decides")
    parser.add_argument("--set", default="", help='for ablations and the sensitivity analysis only, e.g. "carry=(True,)", "leadlag=False;exchange=False" or "lr=5e-4"')
    parser.add_argument("--name", default="T-Mamba", help="name of the variant in the output")
    parser.add_argument("--out", default="", help="append the result to this file (one JSON object per line)")
    parser.add_argument("--save", default="", help="write the weights of the final model to this file; until then FILE.part keeps the state after every epoch")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    data = load(args.data, args.data_dir, args.seq_len, args.pred_len)
    torch.manual_seed(args.seed)
    change = {k.strip(): ast.literal_eval(v) for k, v in (item.split("=", 1) for item in args.set.split(";") if item.strip())}
    training = {k: change.pop(k) for k in ("lr", "mirror") if k in change}                             # the others are options of the model
    model = TMamba(args.seq_len, args.pred_len, data.n_vars, data.day_len, **change)
    result = dict(model=args.name, data=args.data, n_vars=data.n_vars, seq_len=args.seq_len, pred_len=args.pred_len, seed=args.seed,
                  **fit(model, data, epochs=args.epochs, steps=args.steps, seed=args.seed, device=args.device,
                        checkpoint=args.save and args.save + ".part", **training))
    print(json.dumps(result))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
    if args.save:
        torch.save(model.state_dict(), args.save)
        if os.path.exists(args.save + ".part"):
            os.remove(args.save + ".part")


if __name__ == "__main__":
    main()
