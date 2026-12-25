"""Train and test T-Mamba on one benchmark.  Every data set gets the same command and the same configuration.

    python -m tmamba.train --data ETTh1 --pred_len 96 --data_dir dataset
    python -m tmamba.train --data Traffic --pred_len 720 --data_dir dataset --device cuda
"""
import argparse
import ast
import copy
import json
import math
import time

import numpy as np
import torch

from .data import load
from .identification import significant
from .model import TMamba


@torch.no_grad()
def evaluate(model, data, part, device="cpu", stride=1, batch_size=64):
    """-> squared and absolute error of every window of a part [2, windows], their means are the MSE and the MAE (test: every
    window, no incomplete batch is dropped)"""
    model.eval()
    out, starts = [], data.starts[part][::stride]
    for some in np.array_split(starts, max(1, len(starts) // batch_size)):
        x, y, t = data.batch(some, device)
        e = model(x, t) - y
        out.append(torch.stack([e.square().mean((1, 2)), e.abs().mean((1, 2))]).double().cpu())
    model.train()
    return torch.cat(out, 1)


def summary(val, test):
    """errors of the windows as from `evaluate` -> the four means"""
    return {k: round(v.item(), 4) for k, v in zip(("mse", "mae", "val_mse", "val_mae"), (*test.mean(1), *val.mean(1)))}


def improves(trained, start, n_blocks):
    """absolute errors of the same validation windows in the order of time -> whether training has reduced them by more than two standard
    errors over blocks that do not overlap; False if there is only one block, i.e. no way to tell"""
    return bool(significant(torch.stack([gain.mean() for gain in (trained - start).tensor_split(n_blocks)])))


def fit(model, data, lr=1e-3, epochs=6, steps=500, series=2048, warm_up=0.2, average=0.99, seed=0, device="cpu", verbose=True):
    """Closed form for everything that is linear, then gradient descent on the whole model: L1 loss with the weights h^(-1/2)
    (as OLinear) and the priors that the closed form has chosen, Adam, linear warm-up and cosine decay of the learning rate.

    An epoch is one pass over the training windows, at most `steps` batches; a batch holds about `series` series (4 to 32
    windows), whatever the number of variates.  Running averages of the weights are validated after every epoch.  The best
    epoch replaces the closed form if it is better by more than two standard errors on the validation part.  The test part has no
    influence on anything; the errors of the closed form ("start") and of the best epoch ("trained") are reported as well.
    """
    start, n = time.time(), data.n_vars
    model.identify(data.x[: data.n_train], data.clock[: data.n_train]).to(device)
    torch.manual_seed(seed + 7)
    rng = np.random.default_rng(seed)
    batch_size = int(min(32, max(4, series // n)))
    stride = max(1, math.ceil(len(data.starts["val"]) * n / 2e5))        # at most 200 000 series per validation
    steps = min(steps, len(data.starts["train"]) // batch_size)
    weight = torch.arange(1, data.pred_len + 1, device=device).float().rsqrt()
    begin = copy.deepcopy(model.state_dict()), evaluate(model, data, "val", device, stride)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mean, step, best = copy.deepcopy(model), 0, None
    for epoch in range(1, epochs + 1):
        order = rng.permutation(data.starts["train"])[: steps * batch_size]
        for k in range(0, len(order), batch_size):
            done = step / (epochs * steps)
            optimizer.param_groups[0]["lr"] = lr * 0.5 * (1 + math.cos(math.pi * done)) * min(1.0, done / warm_up)
            x, y, t = data.batch(order[k: k + batch_size], device)
            loss = ((model(x, t) - y).abs() * weight[:, None]).mean() + model.penalty(weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            keep = min(average, (1 + step) / (10 + step))
            with torch.no_grad():
                for a, b in zip(mean.parameters(), model.parameters()):
                    a.lerp_(b, 1 - keep)
        errors = evaluate(mean, data, "val", device, stride)
        if verbose:
            print("epoch {}: val mse {:.4f} mae {:.4f}  [{:.0f} s]".format(epoch, *errors.mean(1), time.time() - start), flush=True)
        if best is None or errors[1].mean() < best[1][1].mean():
            best = copy.deepcopy(mean.state_dict()), errors, epoch
    n_blocks = max(1, (len(data.starts["val"]) + data.seq_len + data.pred_len - 1) // (data.seq_len + data.pred_len))
    accepted, out = improves(best[1][1], begin[1][1], n_blocks), {}
    for name, (state, errors, *_) in dict(start=begin, trained=best).items():
        model.load_state_dict(state)
        out[name] = summary(errors, evaluate(model, data, "test", device))
    model.load_state_dict(best[0] if accepted else begin[0])
    return dict(**out["trained" if accepted else "start"], epoch=best[2] if accepted else 0, **out, best_epoch=best[2],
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
    parser.add_argument("--set", default="", help='for ablations only, e.g. "leadlag=False;clocked=False"')
    parser.add_argument("--name", default="T-Mamba", help="name of the variant in the output")
    parser.add_argument("--out", default="", help="append the result to this file (one JSON object per line)")
    parser.add_argument("--save", default="", help="write the weights of the final model to this file")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    data = load(args.data, args.data_dir, args.seq_len, args.pred_len)
    torch.manual_seed(args.seed)
    change = {k.strip(): ast.literal_eval(v) for k, v in (item.split("=", 1) for item in args.set.split(";") if item.strip())}
    model = TMamba(args.seq_len, args.pred_len, data.n_vars, data.day_len, **change)
    result = dict(model=args.name, data=args.data, n_vars=data.n_vars, seq_len=args.seq_len, pred_len=args.pred_len, seed=args.seed,
                  **fit(model, data, epochs=args.epochs, steps=args.steps, seed=args.seed, device=args.device))
    print(json.dumps(result))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")
    if args.save:
        torch.save(model.state_dict(), args.save)


if __name__ == "__main__":
    main()
