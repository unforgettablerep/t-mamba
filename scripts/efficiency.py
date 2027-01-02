"""Size and speed of T-Mamba and the baselines: one process per measurement, nothing else should run.

    python scripts/efficiency.py T-Mamba --data ETTm1 --pred_len 96 --threads 4 --data_dir dataset --out efficiency.jsonl

A record holds the number of parameters that are trained, the time of a training step and of a forecast for a batch of 16 windows
(median and quartiles, the first ones are not counted) and the peak memory that the model adds to the process while it is trained and
while it forecasts.  For T-Mamba also the time and the memory of the closed form, which is computed once before the training (always on the CPU), and with
--parts the time that its parts take of a forecast.  With --device cuda the memory is that of the tensors on the GPU, and its name is in the record.
"""
import argparse
import copy
import ctypes
import json
import os
import time

import numpy as np
import torch
from baselines import NAMES, build, mamba_ssm, mixed, objective, places, prepare, recipe
from tmamba.data import FILES, Series, find, read, splits
from tmamba.train import update


def memory(key):
    with open("/proc/self/status") as f:
        return int(next(line for line in f if line.startswith(key)).split()[1]) / 1024                  # MB


def now(device="cpu"):
    """the clock in s, on a GPU after everything that was started there is done"""
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return time.perf_counter()


def peak(device):
    return torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.startswith("cuda") else memory("VmHWM")


def reset(device="cpu"):
    """gives free memory back, forgets the peak -> memory in use"""
    if device.startswith("cuda"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device) / 2 ** 20
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return memory("VmRSS")


def warm_up():
    """loads and uses the libraries once, so that their memory is not counted for the model"""
    net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.LayerNorm(64), torch.nn.GELU(), torch.nn.TransformerEncoderLayer(64, 2, 64, batch_first=True), torch.nn.Conv1d(8, 8, 3))
    optimizer = torch.optim.Adam(net.parameters())
    for _ in range(3):
        optimizer.zero_grad()
        (torch.fft.irfft(torch.fft.rfft(net(torch.randn(4, 8, 64)))).abs().sum() + torch.einsum("abc,abd->cd", *[torch.randn(4, 8, 64)] * 2).sum()).backward()
        optimizer.step()


def shares(model, step, count, device="cpu"):
    """time in ms that the parts of T-Mamba take of `step`, mean of `count` calls; a part that is called by another one counts for itself"""
    spent, inner = {}, []

    def timed(name, call):
        def run(*inputs, **options):
            inner.append(0.0)
            begin = now(device)
            result = call(*inputs, **options)
            whole = now(device) - begin
            spent[name] = spent.get(name, 0) + whole - inner.pop()
            if inner:
                inner[-1] += whole
            return result
        return run
    for stream in model.streams:
        for name, part in (("carried state", stream.carried), ("free response", stream.response), ("leaders", stream.leadlag), ("exchange", stream.exchange), ("selection", stream.selection),
                           *(("scan", block.scan) for block in stream.selection.trunk.blocks)):
            part.forward = timed(name, part.forward)
    begin = now(device)
    for k in range(count):
        step(k)
    total = now(device) - begin
    return dict(all=round(1e3 * total / count, 3), **{name: round(1e3 * v / count, 3) for name, v in spent.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=NAMES)
    parser.add_argument("--data", required=True)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--variates", type=int, default=0, help="use the first ones only (every model with its settings for large sets)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--skip", type=int, default=10, help="steps that are not counted")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--parts", action="store_true")
    parser.add_argument("--name", default="")
    parser.add_argument("--out", default="", help="append the record to this file")
    parser.add_argument("--times", type=int, default=0, help="nothing is done if --out has as many records of this model with these variates already")
    places(parser)
    args = parser.parse_args()
    prepare(args)
    x, clock = read(find(args.data, args.data_dir), FILES[args.data][1])
    *ends, overlap = splits(args.data, len(x))
    data = Series(x[:, : args.variates or None], clock, FILES[args.data][1], 96, args.pred_len, ends, overlap)
    del x
    label = args.name or args.model
    if args.model in ("S-Mamba", "CMamba") and hasattr(mamba_ssm(), "missing"):      # on a GPU without the kernel of the official package: this is not their speed
        label += " (PyTorch)"
    if args.times and os.path.exists(args.out):
        with open(args.out) as f:
            there = sum((r["model"], r["data"], r["pred_len"], r["n_vars"]) == (label, args.data, args.pred_len, data.n_vars) for r in map(json.loads, f))
        if there >= args.times:
            return print("skipped", label, args.data, args.pred_len, data.n_vars)

    device, gpu = args.device, args.device.startswith("cuda")

    def batch(k):
        return data.batch(np.random.default_rng(k).choice(data.starts["train"], args.batch, replace=False), device)

    def measure(step, first=0):
        times = []
        for k in range(args.skip + args.steps):
            some, begin = batch(first + k), now(device)
            step(*some)
            times.append(1e3 * (now(device) - begin))
        low, middle, high = np.percentile(times[args.skip:], (25, 50, 75))
        return round(float(middle), 2), [round(float(low), 2), round(float(high), 2)]
    torch.manual_seed(0)
    data.x.sum()                                                         # the series is in memory
    warm_up()
    base = reset()
    record = dict(model=label, data=args.data, n_vars=data.n_vars, pred_len=args.pred_len, batch=args.batch, threads=args.threads)
    model = build(args.model, data, args.data, large=True if args.variates else None)
    weight = torch.arange(1, args.pred_len + 1, device=device).float().rsqrt()
    if args.model == "T-Mamba":
        begin = time.perf_counter()
        model.identify(data.x[: data.n_train], data.clock[: data.n_train])
        record.update(closed_s=round(time.perf_counter() - begin, 2), closed_mb=round(memory("VmHWM") - base))
        reset()                                                          # what the training needs is counted from here
    if gpu:                                                              # there the parameters are the first thing that counts
        base = reset(device)
        record["gpu"] = torch.cuda.get_device_name(device)
    model.to(device)
    if args.model == "T-Mamba":
        mean, rng = copy.deepcopy(model), np.random.default_rng(0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    plan = {} if args.model == "T-Mamba" else recipe(args.model, data, args.data)[1]
    loss = plan and objective(plan, args.pred_len, device)

    def step(x, y, t):
        if args.model == "T-Mamba":
            sign = torch.from_numpy(rng.choice([-1, 1], (len(x), 1, 1), p=[0.1, 0.9])).to(x)
            return update(model, mean, optimizer, x, y, t, sign, weight, 0.99)
        if "mixing" in plan:
            x, y = mixed(x, y, plan["mixing"])
        optimizer.zero_grad()
        loss(model(x, t) - y).backward()
        optimizer.step()
    record["train_ms"], record["train_quartiles"] = measure(step)
    record.update(train_mb=round(peak(device) - base), params=sum(p.numel() for p in model.parameters() if p.grad is not None))
    model.zero_grad(set_to_none=True)
    model.eval()
    optimizer = mean = None
    reset(device)
    with torch.no_grad():
        record["forecast_ms"], record["forecast_quartiles"] = measure(lambda x, y, t: model(x, t), 1000)
    record["forecast_mb"] = round(peak(device) - base)
    if args.parts and args.model == "T-Mamba":
        batches = [batch(2000 + k) for k in range(args.steps)]
        with torch.no_grad():
            record["parts_ms"] = shares(model, lambda k: model(batches[k][0], batches[k][2]), args.steps, device)
        count = {}
        for name, p in model.named_parameters():
            key = name.split(".")[2]
            count[key] = count.get(key, 0) + p.numel()
        record["parts_params"] = count
    print(json.dumps(record))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
