"""Forecasts of one variate by several trained models, and what the parts of T-Mamba contribute to them.

    python scripts/case_study.py --data ETTm2 --variate 6 --pred_len 96 --data_dir dataset --out ETTm2.json \\
        --weights T-Mamba=a.pt OLinear=b.pt iTransformer=c.pt

The windows are picked by rules that do not look at a single model.  All test windows are ordered by the geometric mean of the squared
errors of all models: `typical` is the median.  `good` and `bad` show how much T-Mamba can differ from the others: of the fifth of the
windows around the median, they have the ratio of its error to the geometric mean of the others that only 5 % of these windows go below
(exceed).  Forecasts are written in the units of the data, errors are those of the standardized series.
"""
import argparse
import json

import numpy as np
import torch
from baselines import build, places, prepare, windows
from tmamba.data import FILES, find, load, read, splits


def parts(model, x, t0):
    """The terms whose sum is the forecast of T-Mamba, mean of the streams weighted with the belief: the level of the window, the calendar
    (with the way back of the level), the free response with the own states, the relations (leaders and exchange) and the selection"""
    total = {}
    for stream, belief in zip(model.streams, (model.belief, 1 - model.belief)):
        phi = stream.clock(t0)
        y, z, c = stream.carried(x, t0)
        seen, level = z.clamp(-5, 5), x.mean(1, keepdim=True).expand_as(y)
        led, known = stream.leadlag(seen, lambda: stream.free(seen, phi))
        lag, own = stream.leadlag, 0
        if lag.driven[:, 0].any():
            own = lag.read @ torch.einsum("bns,nsr,n->brn", lag.states(seen), lag.write[:, 0], lag.driven[:, 0].float())
        e = stream.response.features(z - known)
        free = stream.response(e, phi) + stream.carried.relax * (e[:, -1:] - z.mean(1, keepdim=True))
        shared, centred = stream.exchange(seen), x - x.mean(1, keepdim=True)
        most = 5 * centred.square().mean(1, keepdim=True).sqrt().clamp(min=1)
        selected = stream.selection(centred, c, e.clamp(-most, most), phi)
        terms = {"level": level, "calendar": y - level, "free response": free + own, "relations": led - own + shared, "selection": selected}
        for name, term in terms.items():
            total[name] = total.get(name, 0) + belief * term
    return total


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--variate", type=int, required=True)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--weights", nargs="+", required=True, help="MODEL=FILE ...")
    parser.add_argument("--out", required=True)
    places(parser)
    args = parser.parse_args()
    prepare(args)
    data, n, horizon = load(args.data, args.data_dir, 96, args.pred_len), args.variate, args.pred_len
    raw, _ = read(find(args.data, args.data_dir), FILES[args.data][1])
    known = raw[: splits(args.data, len(raw))[0], n]
    mean, std, starts = float(known.mean()), float(known.std()), data.starts["test"]
    truth = data.x[:, n].unfold(0, 96 + horizon, 1)[torch.as_tensor(starts)][:, 96:]
    models, forecasts, whole = {}, {}, {}
    for item in args.weights:
        name, path = item.split("=")
        model = models[name] = build(name, data, args.data).to(args.device)
        model.load_state_dict(torch.load(path, map_location=args.device))
        model.eval()
        out, total = [], np.zeros(2)
        for _, x, y, t in windows(data, starts, args.device):
            p = model(x, t)
            total += [(p - y).square().mean((1, 2)).double().sum().item(), (p - y).abs().mean((1, 2)).double().sum().item()]
            out.append(p[:, :, n].clone().cpu())
        forecasts[name], whole[name] = torch.cat(out), [round(v / len(starts), 4) for v in total]
    names = list(forecasts)
    error = torch.stack([(forecasts[k] - truth).square().mean(1) for k in names])                      # [models, windows]
    logs = error.clamp(min=1e-9).log()
    order = logs.mean(0).argsort()
    ratio = logs[names.index("T-Mamba")] - logs[[k for k, name in enumerate(names) if name != "T-Mamba"]].mean(0)
    near = order[int(0.4 * len(order)): int(0.6 * len(order))]
    near = near[ratio[near].argsort()]
    picked = dict(typical=int(order[len(order) // 2]), good=int(near[int(0.05 * len(near))]), bad=int(near[int(0.95 * len(near))]))
    result = dict(data=args.data, variate=n, pred_len=horizon, mean=mean, std=std, all_variates=whole,
                  variate_errors={k: [round(error[i].mean().item(), 4), round((forecasts[k] - truth).abs().mean().item(), 4)] for i, k in enumerate(names)},
                  lowest_error={k: round(100 * (error.argmin(0) == i).double().mean().item(), 1) for i, k in enumerate(names)}, windows={})

    def units(v, shift=mean):
        return [round(float(u) * std + shift, 6) for u in v]
    for kind, k in picked.items():
        x, _, t = data.batch(starts[k: k + 1], args.device)
        terms = {name: units(term[0, :, n], mean if name == "level" else 0) for name, term in parts(models["T-Mamba"], x, t).items()}
        gap = max(abs(sum(term[h] for term in terms.values()) - float(forecasts["T-Mamba"][k, h]) * std - mean) for h in range(horizon)) / std
        result["windows"][kind] = dict(start=int(starts[k]), clock=int(t), window=units(x[0, :, n]), truth=units(truth[k]), forecasts={name: units(forecasts[name][k]) for name in names}, parts=terms,
                                       mse={name: round(error[i, k].item(), 4) for i, name in enumerate(names)}, ratio=round(float(ratio[k].exp()), 3),
                                       correlation={name: round(float(np.corrcoef(forecasts[name][k], truth[k])[0, 1]), 3) for name in names})
        print(kind, result["windows"][kind]["mse"], f"largest difference between the forecast and the sum of its parts: {gap:.1e} standard deviations")
    print(result["variate_errors"], result["lowest_error"], whole)
    with open(args.out, "w") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
