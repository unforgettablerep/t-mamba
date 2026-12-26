"""The closed form alone: what the identification finds on every data set, and how well the model forecasts before any gradient
descent.  The same rule on every data set; what differs is what the training parts contain.

    python scripts/identify.py --data_dir dataset --out results/identification.jsonl      seconds to minutes per task

calendar   share of the variance that the persistent calendar explains (mean over the variates, training part)
returns    variates whose level returns to the calendar
prior      strengths of the priors of the free response: constant part, clock-dependent part (large: hardly used)
own, led, delayed   variates that are driven by own states, by leaders, by delayed leaders
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from benchmark import HORIZONS
from tmamba import TMamba
from tmamba.data import load
from tmamba.train import fit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=[name for name in HORIZONS if name not in ("PEMS03", "PEMS07")])
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--horizons", type=int, default=4, help="use the first ... horizons")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads, 0: as torch decides")
    parser.add_argument("--out", default="results/identification.jsonl")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)
    for name in args.data:
        for horizon in HORIZONS[name][: args.horizons]:
            data = load(name, args.data_dir, 96, horizon)
            torch.manual_seed(0)
            result = fit(TMamba(96, horizon, data.n_vars, data.day_len), data, epochs=0)
            result = dict(data=name, n_vars=data.n_vars, pred_len=horizon, **result["start"], seconds=result["seconds"], found=result["found"])
            print(json.dumps(result), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
