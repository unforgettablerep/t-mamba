"""The whole benchmark: the same command for every data set, only the name of the data set and the horizon differ.

    python scripts/benchmark.py --data_dir dataset --seeds 0 1 2 --jobs 4 --out results/benchmark.jsonl
    python scripts/benchmark.py --data_dir dataset --data ETTm1 Weather --set "leadlag=False" --name "no lead-lag" --horizons 1
    python scripts/benchmark.py --data_dir dataset --data ETTm1 Weather ECL --horizons 1 --seq_len 336 --out results/lookback.jsonl
    python scripts/benchmark.py --data_dir dataset --seeds 0 1 2 --device cuda --out results/gpu/benchmark.jsonl --save_dir weights

Results that are already in the output file are skipped, so an interrupted run can be continued.
"""
import argparse
import json
import os
import subprocess
import sys
import time

LONG, SHORT = (96, 192, 336, 720), (12, 24, 48, 96)
HORIZONS = {"ETTh1": LONG, "ETTh2": LONG, "ETTm1": LONG, "ETTm2": LONG, "Weather": LONG, "Exchange": LONG, "Solar": LONG,
            "ECL": LONG, "Traffic": LONG, "PEMS03": SHORT, "PEMS04": SHORT, "PEMS07": SHORT, "PEMS08": SHORT, "NOAA": (24, 48, 96)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=[name for name in HORIZONS if name != "NOAA"])
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--horizons", type=int, default=4, help="use the first ... horizons")
    parser.add_argument("--seq_len", type=int, default=96, help="length of the window")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--jobs", type=int, default=1, help="runs at the same time")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per run")
    parser.add_argument("--epochs", type=int, default=6, help="for every data set")
    parser.add_argument("--steps", type=int, default=500, help="largest number of batches per epoch, for every data set")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", default="", help='ablations only, e.g. "leadlag=False"')
    parser.add_argument("--name", default="T-Mamba")
    parser.add_argument("--out", default="results/benchmark.jsonl")
    parser.add_argument("--save_dir", default="", help="also write the weights to this folder: NAME_DATA_HORIZON_SEED.pt")
    args = parser.parse_args()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["model"], r["data"], r["pred_len"], r["seed"]) for r in map(json.loads, f) if r["seq_len"] == args.seq_len}
    todo = [(name, horizon, seed) for seed in args.seeds for name in args.data for horizon in HORIZONS[name][: args.horizons]]
    todo = [job for job in todo if (args.name, *job) not in done]
    running, failed = [], 0
    for folder in (os.path.dirname(args.out), args.save_dir):
        os.makedirs(folder or ".", exist_ok=True)
    while todo or running:
        while todo and len(running) < args.jobs:
            name, horizon, seed = todo.pop(0)
            command = [sys.executable, "-m", "tmamba.train", "--data", name, "--seq_len", str(args.seq_len), "--pred_len", str(horizon), "--seed", str(seed),
                       "--data_dir", os.path.abspath(args.data_dir), "--out", os.path.abspath(args.out), "--device", args.device,
                       "--epochs", str(args.epochs), "--steps", str(args.steps), "--threads", str(args.threads), "--name", args.name,
                       "--set", args.set]
            if args.save_dir:
                command += ["--save", os.path.join(os.path.abspath(args.save_dir), f"{args.name}_{name}_{horizon}_{seed}.pt")]
            running.append((name, horizon, seed, subprocess.Popen(command, cwd=root)))
        time.sleep(1)
        for job in list(running):
            if job[3].poll() is not None:
                running.remove(job)
                failed += job[3].returncode != 0
    sys.exit(f"{failed} runs failed" if failed else 0)


if __name__ == "__main__":
    main()
