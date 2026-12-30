"""Rolling-origin evaluation inside the training and validation part of a benchmark.  The test part is never read.  This is how a choice
is judged for which the usual validation part is a poor guide, because it follows directly on the training part (mirrored windows).

    python scripts/rolling.py --data Exchange --pred_len 336 --fold 0 --data_dir dataset
    python scripts/rolling.py --data Exchange --pred_len 336 --fold 0 --data_dir dataset --name "no mirror" --set "mirror=0"

Everything before the test part is cut into eighths.  Fold 0, 1, 2: train on the first 3, 4, 5 of them, validate on the next one (epochs
and belief), report the errors on the two that follow.
"""
import argparse
import ast
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba import TMamba                                                # noqa: E402
from tmamba.data import FILES, Series, find, read, splits                # noqa: E402
from tmamba.train import fit                                             # noqa: E402


def load_fold(name, root, seq_len, pred_len, fold):
    x, clock = read(find(name, root), FILES[name][1])
    end, overlap = splits(name, len(x))[1::2]                            # where the test part starts
    return Series(x[:end], clock[:end], FILES[name][1], seq_len, pred_len, [end * (k + fold) // 8 for k in (3, 4, 6)], overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--fold", type=int, required=True, choices=(0, 1, 2))
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, 0: as torch decides")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", default="", help="as in tmamba.train")
    parser.add_argument("--name", default="T-Mamba")
    parser.add_argument("--out", default="", help="append the result to this file; nothing is done if it is there already")
    args = parser.parse_args()
    if args.out and os.path.exists(args.out):
        with open(args.out) as f:
            if any((r["model"], r["data"], r["pred_len"], r["fold"], r["seed"]) == (args.name, args.data, args.pred_len, args.fold, args.seed) for r in map(json.loads, f)):
                return print("skipped", args.name, args.data, args.pred_len, args.fold, args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    data = load_fold(args.data, args.data_dir, 96, args.pred_len, args.fold)
    torch.manual_seed(args.seed)
    change = {k.strip(): ast.literal_eval(v) for k, v in (item.split("=", 1) for item in args.set.split(";") if item.strip())}
    mirror, model = change.pop("mirror", 1000), TMamba(96, args.pred_len, data.n_vars, data.day_len, **change)
    result = dict(model=args.name, data=args.data, pred_len=args.pred_len, fold=args.fold, seed=args.seed,
                  **fit(model, data, mirror=mirror, seed=args.seed, device=args.device, verbose=False))
    print(json.dumps(result))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
