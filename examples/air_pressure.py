"""Which stations does a forecast of the air pressure come from?  Ten US airports from west to east, hourly (NOAA).

    python -m tmamba.noaa --out dataset/noaa_pressure.npz
    python examples/air_pressure.py --data_dir dataset

Weather systems travel eastwards, so a station follows its western neighbours.  The model is not told where the stations are
and has the same configuration as on every other data set.  Printed: for every station and hour ahead the share of its own
history and the other station that contributes most (the contribution of a station is the change of the forecast when this
station shows nothing but its calendar), and how much every station gains from the others: the further east, the more stations
are upstream, the larger the gain.  The file of --out also holds the forecasts of the window with the largest fall of the
pressure at Boston, and how often the relations help.
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba import TMamba
from tmamba.data import find, load, read
from tmamba.noaa import START, STATIONS
from tmamba.train import fit


def train(data, seed=0, device="cpu", **change):
    torch.manual_seed(seed)
    model = TMamba(data.seq_len, data.pred_len, data.n_vars, data.day_len, **change)
    result = fit(model, data, seed=seed, device=device, verbose=False)
    return model.cpu().eval(), result


@torch.no_grad()
def errors(model, data):
    """squared errors of all test windows [window, H, N]"""
    batches = (data.batch(some) for some in np.array_split(data.starts["test"], 100))
    return torch.cat([(model(x, t) - y).square() for x, y, t in batches])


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


@torch.no_grad()
def storm(models, data, scale, names):
    """Boston in the window where its pressure falls most after the origin, in hPa.  scale: mean and standard deviation of the training part"""
    (mean, std), b = scale, names.index("Boston")
    x, y, t = data.batch(data.starts["test"])
    k = int((y[:, :, b].amin(1) - x[:, -1, b]).argmin())
    forecast = {key: model(x[k: k + 1], t[k: k + 1])[0, :, b] for key, model in models.items()}
    seen = torch.cat([x[k], y[k]]).numpy() * std + mean
    return dict(station="Boston", windows=len(x), origin=str(START + datetime.timedelta(hours=int(data.starts["test"][k]) + data.seq_len - 1)),
                observed={name: seen[:, names.index(name)].round(2).tolist() for name in ("Buffalo", "Boston")},
                forecast={key: (v.numpy() * std[b] + mean[b]).round(2).tolist() for key, v in forecast.items()},
                mse={key: (v - y[k, :, b]).square().mean().item() for key, v in forecast.items()})


def falls(data, both, b):
    """reduction of the MSE at station b in the 5 % of the test windows in which its pressure falls most"""
    x, y, _ = data.batch(data.starts["test"])
    fall = x[:, -1, b] - y[:, :, b].amin(1)
    a, none = (e[fall >= fall.quantile(0.95), :, b].mean().item() for e in both)
    return 1 - a / none


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--pred_len", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", help="write shares, gains and the example to this .json file")
    parser.add_argument("--device", default="cpu", help="for the training")
    args = parser.parse_args()
    torch.set_flush_denormal(True)
    data, names = load("NOAA", args.data_dir, 96, args.pred_len), list(STATIONS)
    raw = read(find("NOAA", args.data_dir), 24)[0][: data.n_train]
    size, a, b, first, shown = 0, 0, 0, {}, data.batch(data.starts["test"][::29])
    for seed in args.seeds:
        model, result = train(data, seed, args.device)
        alone, other = train(data, seed, args.device, leadlag=False, exchange=False)
        print(f"seed {seed}: test MSE {result['mse']}, MAE {result['mae']}; without relations MSE {other['mse']}, MAE {other['mae']}", flush=True)
        both = errors(model, data), errors(alone, data)
        size, a, b = size + contributions(model, shown[0], shown[2]), a + both[0].mean(0) / len(args.seeds), b + both[1].mean(0) / len(args.seeds)
        first = first or dict(example=storm(dict(full=model, none=alone), data, (raw.mean(0), raw.std(0)), names), falls=falls(data, both, names.index("Boston")),
                              wins=(both[0].mean(1) < both[1].mean(1)).float().mean(0).tolist())
    share = size / size.sum(-1, keepdim=True)                            # [H, station, source]
    hours = [h for h in (1, 3, 6, 12, 24, 36, 48, 72, 96) if h <= args.pred_len]
    print("\nown share / other station with the largest contribution, by hours ahead")
    print(" " * 12 + "".join(f"{h:>4d} h{'':10s}" for h in hours))
    for n, name in enumerate(names):
        other = share[:, n].index_fill(1, torch.tensor([n]), 0).argmax(-1)
        print(f"{name:12s}" + "".join(f"{100 * share[h - 1, n, n]:3.0f} % {names[other[h - 1]]:11s}" for h in hours))
    print("\nreduction of the MSE by the relations between the stations, from west to east, and share of the windows in which they help (first seed)")
    for n, name in enumerate(names):
        print(f"{name:12s}{100 * (1 - a[:, n].mean() / b[:, n].mean()):5.1f} %{100 * first['wins'][n]:8.0f} %")
    if args.out:                                                         # mse [station][hour], share [hour][station][source]; example, falls and wins are those of the first seed
        alone = {}                                                       # the stations that get no leader, a result of the closed form
        for h in (24, 48, 96):
            part = load("NOAA", args.data_dir, 96, h)
            model = TMamba(96, h, part.n_vars, part.day_len).identify(part.x[: part.n_train], part.clock[: part.n_train])
            alone[h] = [name for name, led in zip(names, model.streams[0].leadlag.driven[:, 1]) if not led]
        with open(args.out, "w") as f:
            json.dump(dict(names=names, horizon=args.pred_len, seeds=len(args.seeds), share=share.tolist(), mse=dict(full=a.T.tolist(), none=b.T.tolist()), alone=alone, **first), f)


if __name__ == "__main__":
    main()
