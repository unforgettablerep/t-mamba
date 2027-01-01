"""Errors on the test part if entries of the windows are missing.  The model was trained on complete data and stays as it is; only the fill differs.
Every fill may use the window and as many steps before it.

    python scripts/missing.py --data ETTm1 --pred_len 96 --weights w96.pt --longer 192 w192.pt --data_dir dataset --out missing.jsonl

--longer: a model for more steps, trained on complete data as well.  If values are late it can forecast from the last window that is complete for all
variates, without any fill ("older window").

block p     every variate misses one block of p L values
point p     every value is missing with probability p
late h      the last h values of all variates have not arrived yet
async h     every variate has its own delay between 0 and h
outage p    the share p of the variates has no value in the window; what they reported before it is known
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba.data import load                                             # noqa: E402
from tmamba.model import TMamba                                          # noqa: E402
from tmamba.repair import Repair                                         # noqa: E402

PATTERNS = [("block", 0.25), ("block", 0.5), ("point", 0.5), ("late", 6), ("late", 24), ("async", 48), ("outage", 0.25)]


def observed(kind, level, size, n, rng):
    """-> [L, N], True where a value was observed"""
    seen = np.ones((size, n), bool)
    if kind == "block":
        width = int(level * size)
        for i, start in enumerate(rng.integers(0, size - width + 1, n)):
            seen[start: start + width, i] = False
    elif kind == "point":
        seen = rng.random((size, n)) >= level
    elif kind == "late":
        seen[size - level:] = False
    elif kind == "async":
        seen = np.arange(size)[:, None] < size - rng.integers(0, level + 1, n)
    elif kind == "outage":
        seen[:, rng.permutation(n)[: max(1, round(level * n))]] = False
    return torch.from_numpy(seen)


def usual_fills(x, seen, day):
    """x [B, T, N]: the window and what is known before it, seen [T, N] -> the fills of common practice, 0 is the mean of the training part"""
    size, step = len(seen), torch.arange(len(seen))[:, None].expand(seen.shape)
    before = torch.where(seen, step, -1).cummax(0).values                # last observed step up to now, next one from now on
    after = torch.where(seen, step, size).flip(0).cummin(0).values.flip(0)
    empty = ~seen.any(0)
    a, b = torch.where(before < 0, after, before), torch.where(after >= size, before, after)
    a, b = a.clamp(0, size - 1), b.clamp(0, size - 1)
    share = torch.where(b > a, (step - a) / (b - a).clamp(min=1), 0.0)
    take = lambda k: x.gather(1, k[None].expand_as(x)).masked_fill(empty, 0)
    out = {"mean": x.masked_fill(~seen, 0), "forward": torch.where(seen, x, take(a)), "linear": torch.where(seen, x, take(a) * (1 - share) + take(b) * share)}
    seasonal, found = out["linear"].clone(), seen.clone()
    for k in (-1, 1, -2, 2, -3, 3):                                      # the same time of a neighbouring day, if it was observed
        source = step + k * day
        good = (source >= 0) & (source < size) & ~found
        good &= seen.gather(0, source.clamp(0, size - 1))
        seasonal = torch.where(good, x.gather(1, source.clamp(0, size - 1)[None].expand_as(x)), seasonal)
        found |= good
    return {**out, "seasonal": seasonal}


@torch.no_grad()
def evaluate(model, repairs, calendar, data, starts, longer=None, patterns=PATTERNS, groups=6, batch=32, seed=0):
    """-> {pattern: {fill: [mse, mae]}}.  A pattern is drawn `groups` times, window i gets the draw i % groups; the same for every fill."""
    size, steps, total = data.seq_len, data.pred_len, {}
    index = {i: torch.as_tensor(starts[i::groups]) for i in range(groups)}
    view = lambda s: data.windows[s].transpose(1, 2)

    def add(name, fill, x, y, t, late=None):
        e = (model(x, t) if late is None else longer(x, t)[:, late: late + steps]) - y
        total.setdefault(name, {}).setdefault(fill, []).append(torch.stack([e.square().mean((1, 2)).sum(), e.abs().mean((1, 2)).sum()]).double())

    for s in torch.as_tensor(starts).split(batch):
        v = view(s)
        add("complete", "complete", v[:, :size], v[:, size:], data.clock[s])
        if longer is not None:
            add("complete", "older window", v[:, :size], v[:, size:], data.clock[s], 0)
    for kind, level in patterns:
        rng = np.random.default_rng([seed, int(100 * level), ord(kind[0]), ord(kind[1])])
        for i in range(groups):
            seen = observed(kind, level, size, data.n_vars, rng)
            s = index[i]
            v, t = view(s), data.clock[s]
            x, y = torch.cat([view(s - size)[:, :size], v[:, :size]], 1), v[:, size:]                  # the window and the steps before it
            seen = torch.cat([torch.ones_like(seen), seen])
            fills = {**{k: w[:, size:] for k, w in usual_fills(x, seen, data.day_len).items()},
                     **{k: f(x, t - size, seen.expand_as(x), calendar) for k, f in repairs.items()}}
            for fill, z in fills.items():
                for z_, y_, t_ in zip(z.split(batch), y.split(batch), t.split(batch)):
                    add(f"{kind} {level}", fill, z_, y_, t_)
            if longer is not None and kind in ("late", "async"):
                late = int((~seen).sum(0).max())
                for s_, y_ in zip((s - late).split(batch), y.split(batch)):
                    add(f"{kind} {level}", "older window", view(s_)[:, :size], y_, data.clock[s_], late)
    return {k: {f: (torch.stack(e).sum(0) / len(starts)).tolist() for f, e in v.items()} for k, v in total.items()}


def trained(weights, data, pred_len):
    model = TMamba(data.seq_len, pred_len, data.n_vars, data.day_len)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--longer", nargs=2, metavar=("PRED_LEN", "WEIGHTS"))
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--windows", type=int, default=1000, help="number of evenly spaced test windows")
    parser.add_argument("--patterns", nargs="+", default=[], metavar="KIND:LEVEL", help="only these, e.g. point:0.5 late:24")
    parser.add_argument("--no_check", action="store_true", help="also the repair without the check whether a variate has left the statistics of the training part")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--name", default="T-Mamba")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    start = time.time()
    data = load(args.data, args.data_dir, 96, args.pred_len)
    model = trained(args.weights, data, args.pred_len)
    longer = trained(args.longer[1], data, int(args.longer[0])) if args.longer else None
    calendar = model.streams[0].carried.at
    x, clock = data.x[: data.n_train], data.clock[: data.n_train]
    last = int(data.starts["test"][0]) + 96                              # end of the validation part
    later = data.x[data.n_train: last], data.clock[data.n_train: last]
    repairs = {"repair, own": Repair(96, data.n_vars, n_neighbours=0), "repair": Repair(96, data.n_vars)}
    if args.no_check:
        repairs["repair, no check"] = Repair(96, data.n_vars, limit=math.inf)
    for repair in repairs.values():
        repair.identify(x, clock, calendar, later)
    starts = data.starts["test"]
    starts = starts[np.linspace(0, len(starts) - 1, min(len(starts), args.windows)).astype(int)]
    patterns = [(kind, float(level) if "." in level else int(level)) for kind, level in (p.split(":") for p in args.patterns)] or PATTERNS
    out = evaluate(model, repairs, calendar, data, starts, longer, patterns)
    base = out["complete"]["complete"]
    print(f"{args.data}-{args.pred_len} {len(starts)} windows, complete " + ", ".join(f"{e[0]:.4f}/{e[1]:.4f}" for e in out["complete"].values()) + f" ({time.time() - start:.0f} s), level variance {repairs['repair'].level.mean():.2f}")
    for k, v in out.items():
        if k != "complete":
            print(f"  {k:12s}" + " | ".join(f"{f} {100 * (e[0] / base[0] - 1):+.1f}%/{100 * (e[1] / base[1] - 1):+.1f}%" for f, e in v.items()))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(dict(model=args.name, data=args.data, pred_len=args.pred_len, windows=len(starts), errors=out)) + "\n")


if __name__ == "__main__":
    main()
