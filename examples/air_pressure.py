"""Which stations does a forecast of the air pressure come from?  Ten US airports from west to east, hourly (NOAA).

    python -m tmamba.noaa --out dataset/noaa_pressure.npz
    python examples/air_pressure.py --data_dir dataset

Weather systems travel eastwards, so a station follows its western neighbours.  The model is not told where the stations are
and has the same configuration as on every other data set.  Printed: for every station and hour ahead the share of its own
history and the other station that contributes most (the contribution of a station is the change of the forecast when this
station shows nothing but its calendar), and how much every station gains from the others: the further east, the more stations
are upstream, the larger the gain.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba import TMamba
from tmamba.data import load
from tmamba.noaa import STATIONS
from tmamba.train import fit


def train(data, seed=0, device="cpu", **change):
    torch.manual_seed(seed)
    model = TMamba(data.seq_len, data.pred_len, data.n_vars, data.day_len, **change)
    result = fit(model, data, seed=seed, device=device, verbose=False)
    return model.cpu().eval(), result


@torch.no_grad()
def errors(model, data):
    """MSE of every hour ahead and station over all test windows [H, N]"""
    total = 0
    for part in np.array_split(data.starts["test"], 20):
        x, y, t = data.batch(part)
        total = total + (model(x, t) - y).square().sum(0)
    return total / len(data.starts["test"])


@torch.no_grad()
def contributions(model, x, t):
    """What every station contributes to every forecast: the change of the forecast when this station shows nothing but its
    calendar, standard deviation over the windows [H, station, source]"""
    forecast, usual = model(x, t), model.streams[0].carried(x, t)[2][:, : x.shape[1]]
    out = torch.zeros(model.pred_len, x.shape[2], x.shape[2])
    for j in range(x.shape[2]):
        without = x.clone()
        without[:, :, j] = usual[:, :, j]
        out[:, :, j] = (forecast - model(without, t)).std(0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", help="write shares and gains to this .json file")
    parser.add_argument("--device", default="cpu", help="for the training")
    args = parser.parse_args()
    torch.set_flush_denormal(True)
    data, names = load("NOAA", args.data_dir, 96, args.pred_len), list(STATIONS)
    size, both, shown = 0, [], data.batch(data.starts["test"][::29])
    for seed in args.seeds:
        model, result = train(data, seed, args.device)
        alone, other = train(data, seed, args.device, leadlag=False, exchange=False)
        print(f"seed {seed}: test MSE {result['mse']}, MAE {result['mae']}; without relations MSE {other['mse']}, MAE {other['mae']}", flush=True)
        size = size + contributions(model, shown[0], shown[2])
        both.append((errors(model, data), errors(alone, data)))
    share = size / size.sum(-1, keepdim=True)                            # [H, station, source]
    hours = [h for h in (1, 3, 6, 12, 24, 36, 48, 72, 96) if h <= args.pred_len]
    print("\nown share / other station with the largest contribution, by hours ahead")
    print(" " * 12 + "".join(f"{h:>4d} h{'':10s}" for h in hours))
    for n, name in enumerate(names):
        other = share[:, n].index_fill(1, torch.tensor([n]), 0).argmax(-1)
        print(f"{name:12s}" + "".join(f"{100 * share[h - 1, n, n]:3.0f} % {names[other[h - 1]]:11s}" for h in hours))
    a, b = (sum(e[i] for e in both) for i in (0, 1))
    print("\nreduction of the MSE by the relations between the stations, from west to east")
    for n, name in enumerate(names):
        print(f"{name:12s}{100 * (1 - a[:, n].mean() / b[:, n].mean()):5.1f} %")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(stations=names, share=share.tolist(), station=(1 - a.mean(0) / b.mean(0)).tolist(),
                           hour=(1 - a.mean(1) / b.mean(1)).tolist()), f)


if __name__ == "__main__":
    main()
