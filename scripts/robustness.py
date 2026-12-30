"""Errors on the test part if the windows are disturbed.  The models were trained on clean data, every model sees the same disturbance.

    python scripts/robustness.py T-Mamba --data ETTm1 --pred_len 96 --weights w.pt --data_dir dataset --out robustness.jsonl

noise s     Gaussian noise with s standard deviations of the training part is added to every value
missing p   every value is missing with probability p and replaced by the last one that is known (at the start of a window: by the first)
spikes p    every value jumps up or down by five standard deviations with probability p
"""
import argparse
import json
import os

import numpy as np
import torch
from baselines import NAMES, build, places, prepare, windows
from tmamba.data import load

LEVELS = [("clean", 0.0), *(("noise", v) for v in (0.1, 0.2, 0.3, 0.5)), *(("missing", v) for v in (0.1, 0.3, 0.5)), *(("spikes", v) for v in (0.01, 0.02, 0.05))]
KINDS = ("clean", "noise", "missing", "spikes")


def disturbance(kind, level, shape):
    """-> what is added to the series, which values are missing (one draw for the whole series, common to all windows and models)"""
    rng = np.random.default_rng([7, int(1000 * level), KINDS.index(kind)])
    if kind == "noise":
        return torch.from_numpy(rng.standard_normal(shape, "float32")) * level, None
    if kind == "spikes":
        return torch.from_numpy((rng.random(shape) < level) * rng.choice([-5.0, 5.0], shape)).float(), None
    return None, torch.from_numpy(rng.random(shape) < level) if kind == "missing" else None


def fill(x, gone):
    """windows [B, L, N]: missing values are replaced by the last one before them"""
    size = x.shape[1]
    k = torch.arange(size, device=x.device)[None, :, None].expand_as(x)
    last = torch.where(gone, -1, k).cummax(1).values
    first = torch.where(gone, size, k).amin(1, keepdim=True)
    return torch.where(first < size, x.gather(1, torch.where(last < 0, first, last).clamp(max=size - 1)), 0.0)            # nothing known: the mean


@torch.no_grad()
def evaluate(model, data, add=None, gone=None, device="cpu", each=False):
    """-> MSE and MAE over all windows of the test part, with `each` of every variate [2, N]"""
    starts, total, over = data.starts["test"], 0.0, 1 if each else (1, 2)
    for some, x, y, t in windows(data, starts, device):
        rows = torch.as_tensor(some)[:, None] + torch.arange(data.seq_len)
        x = x if add is None else x + add[rows].to(device)
        x = x if gone is None else fill(x, gone[rows].to(device))
        e = model(x, t) - y
        total = total + torch.stack([v.mean(over).double().sum(0) for v in (e.square(), e.abs())]).cpu().numpy()
    return total / len(starts)


@torch.no_grad()
def passed_on(model, data, add, device="cpu"):
    """T-Mamba: mean over windows and steps of (change of a part) x (change of the forecast) if `add` is added to the series, for every variate {part: [N]}.  The sum of the parts is the mean squared change of the forecast"""
    from case_study import parts
    starts, total = data.starts["test"], {}
    for some, x, _, t in windows(data, starts, device):
        clean, noisy = parts(model, x, t), parts(model, x + add[torch.as_tensor(some)[:, None] + torch.arange(data.seq_len)].to(device), t)
        change = {k: noisy[k] - clean[k] for k in clean}
        whole = sum(change.values())
        for k, v in change.items():
            total[k] = total.get(k, 0) + (v * whole).mean(1).double().sum(0).cpu().numpy()
    return {k: v / len(starts) for k, v in total.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=NAMES)
    parser.add_argument("--data", required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", default="", help="append the results to this file; as with --each and --parts nothing is done if they are there already")
    parser.add_argument("--each", default="", help="only append the errors of every variate, clean and with the strongest noise, to this file")
    parser.add_argument("--same", type=int, nargs="+", default=[], help="with --each: these variates get one and the same noise, and only the errors with noise are written")
    parser.add_argument("--parts", default="", help="T-Mamba: only append how much of the strongest noise every part of the model passes on to the forecast of every variate to this file")
    places(parser)
    args = parser.parse_args()
    prepare(args)
    target = args.parts or args.each or args.out                         # one of them is written per call
    if target and os.path.exists(target):
        with open(target) as f:
            if any((r["model"], r["data"], r["pred_len"], r["seed"], r.get("same", [])) == (args.model, args.data, args.pred_len, args.seed, args.same) for r in map(json.loads, f)):
                return print("skipped", args.model, args.data, args.pred_len, args.seed)
    data = load(args.data, args.data_dir, 96, args.pred_len)
    model = build(args.model, data, args.data).to(args.device)
    model.load_state_dict(torch.load(args.weights, map_location=args.device))
    model.eval()
    rows = []
    if args.parts:
        shares = passed_on(model, data, disturbance("noise", 0.5, tuple(data.x.shape))[0], args.device)
        with open(args.parts, "a") as f:
            return f.write(json.dumps(dict(model=args.model, data=args.data, pred_len=args.pred_len, seed=args.seed, kind="noise", level=0.5, parts={k: v.round(5).tolist() for k, v in shares.items()})) + "\n")
    if args.each:
        for kind, level in (LEVELS[0], ("noise", 0.5))[1 if args.same else 0:]:
            add, gone = disturbance(kind, level, tuple(data.x.shape))
            if args.same:
                add[:, args.same] = add[:, args.same[:1]]
            mse, mae = evaluate(model, data, add, gone, args.device, each=True).round(4).tolist()
            rows.append(dict(model=args.model, data=args.data, pred_len=args.pred_len, seed=args.seed, kind=kind, level=level, **(dict(same=args.same) if args.same else {}), mse=mse, mae=mae))
        with open(args.each, "a") as f:
            return f.write("".join(json.dumps(r) + "\n" for r in rows))
    for kind, level in LEVELS:
        mse, mae = evaluate(model, data, *disturbance(kind, level, tuple(data.x.shape)), args.device)
        rows.append(dict(model=args.model, data=args.data, pred_len=args.pred_len, seed=args.seed, kind=kind, level=level, mse=round(mse, 4), mae=round(mae, 4)))
    print(args.model, args.data, args.pred_len, args.seed, *(f"{r['kind']} {r['level']}: {r['mse']}/{r['mae']}" for r in rows), sep="  ")
    if args.out:
        with open(args.out, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
