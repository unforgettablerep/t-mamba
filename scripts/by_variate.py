"""Errors of every variate: which ones decide the average, and which ones change when a part is removed.

    python -m tmamba.train --data PEMS08 --pred_len 12 --save full.pt
    python -m tmamba.train --data PEMS08 --pred_len 12 --set "leadlag=False;exchange=False" --save none.pt
    python scripts/by_variate.py --data PEMS08 --pred_len 12 "full.pt" "none.pt|leadlag=False;exchange=False" --out errors.json

The first file is the reference; behind the bar stands what was passed to --set for the training.  In the file of --out every
model has the name of its weights up to the first "_", as benchmark.py writes them.
"""
import argparse
import ast
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba import TMamba                                                # noqa: E402
from tmamba.data import load                                             # noqa: E402


@torch.no_grad()
def errors(model, data, part):
    """-> MSE and MAE of every variate over all windows of the part [2, N]"""
    total, count = 0, 0
    for some in np.array_split(data.starts[part], max(1, len(data.starts[part]) // 64)):
        x, y, t = data.batch(some)
        e = model(x, t) - y
        total = total + torch.stack([e.square().mean(1).sum(0), e.abs().mean(1).sum(0)]).double()
        count += len(some)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", nargs="+", help='"FILE" or "FILE|changes of the configuration"')
    parser.add_argument("--data", required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--part", choices=("train", "val", "test"), default="test")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--out", default="", help="write the errors of every variate to this .json file")
    args = parser.parse_args()
    torch.set_flush_denormal(True)
    data, first, table = load(args.data, args.data_dir, 96, args.pred_len), None, {}
    for item in args.weights:
        path, _, change = item.partition("|")
        change = {k.strip(): ast.literal_eval(v) for k, v in (c.split("=", 1) for c in change.split(";") if c.strip())}
        model = TMamba(96, args.pred_len, data.n_vars, data.day_len, **change)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        mse, mae = errors(model.eval(), data, args.part)
        table[os.path.splitext(os.path.basename(path))[0].split("_")[0]] = {key: [round(v, 5) for v in e.tolist()] for key, e in (("mse", mse), ("mae", mae))}
        largest = mse.argsort(descending=True)[: args.top].tolist()
        print(f"{item}: MSE {mse.mean():.4f}  MAE {mae.mean():.4f}")
        print("  largest share of the MSE:", ", ".join(f"variate {i}: {100 * mse[i] / mse.sum():.0f} %" for i in largest))
        rest = torch.ones(len(mse), dtype=torch.bool)
        rest[largest[0]] = False
        print(f"  without variate {largest[0]}: MSE {mse[rest].mean():.4f}  MAE {mae[rest].mean():.4f}")
        if first is None:
            first = mse
        else:
            change = (mse - first) / len(mse)
            order = change.argsort()
            for name, some in (("lower", order[: args.top]), ("higher", order.flip(0)[: args.top])):
                print(f"  {name} than in the first file, share in the average:", ", ".join(f"variate {i}: {change[i]:+.5f}" for i in some.tolist()))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(table, f)


if __name__ == "__main__":
    main()
