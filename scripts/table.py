"""Markdown tables of the results in results/*.jsonl.

    python scripts/table.py results/benchmark.jsonl              averages over the horizons next to published results
    python scripts/table.py results/benchmark.jsonl --part trained    the same if the trained model is always used (start: the closed form)
    python scripts/table.py results/benchmark.jsonl --full       every horizon, also before and after the training
    python scripts/table.py results/benchmark.jsonl results/ablation.jsonl --variants    change against the full model
    python scripts/table.py results/benchmark.jsonl results/noaa.jsonl --found           what the training parts contain
"""
import argparse
import collections
import json
import math

NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "ECL", "Traffic", "Solar", "PEMS04", "PEMS08")
HORIZONS = {name: (12, 24, 48, 96) if name.startswith("PEMS") else (24, 48, 96) if name == "NOAA" else (96, 192, 336, 720)
            for name in (*NAMES, "PEMS03", "PEMS07", "NOAA")}
# Published averages (MSE, MAE) with a look-back of 96 steps, copied from the papers and not rerun.
PUBLISHED = {
    "vLinear (2026)": ((.416, .420), (.358, .385), (.369, .378), (.268, .310), (.233, .256), None, (.153, .245), (.440, .252),
                       (.209, .226), None, (.111, .195)),                # arXiv 2601.13768, from secondary sources: check them against the paper
    "OLinear": ((.424, .424), (.367, .388), (.374, .377), (.270, .313), (.237, .260), (.355, .399), (.159, .248), (.451, .247),
                (.215, .217), (.091, .190), (.113, .194)),               # arXiv 2505.08550, Tables 1 and 15
    "TimeMixer++": ((.419, .432), (.339, .380), (.369, .378), (.269, .320), (.226, .262), (.357, .409), (.165, .253), (.416, .264),
                    (.203, .258), (.136, .251), (.200, .279)),           # as reported in arXiv 2505.08550
    "S-Mamba": ((.455, .450), (.381, .405), (.398, .405), (.288, .332), (.251, .276), (.367, .408), (.170, .265), (.414, .276),
                (.240, .273), (.103, .211), (.148, .224)),               # arXiv 2403.11144, Tables 2 to 4
}


def mean(v):
    return sum(v) / len(v)


def spread(v):
    return math.sqrt(sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def load(paths):
    """{model: {(data, horizon): {seed: result}}}"""
    out = collections.OrderedDict()
    for path in paths:
        with open(path) as f:
            for r in map(json.loads, f):
                out.setdefault(r["model"], collections.OrderedDict()).setdefault((r["data"], r["pred_len"]), {})[r["seed"]] = r
    return out


def found(cells):
    """what the training part of every data set contains, shortest horizon"""
    print("| data | variates | calendar explains | level returns | own states | leaders | selected delays |\n|---|---|---|---|---|---|---|")
    for name in (*NAMES, "PEMS03", "PEMS07", "NOAA"):
        for r in list(cells.get((name, HORIZONS[name][0]), {}).values())[:1]:
            v = r["found"]
            print(f"| {name} | {r['n_vars']} | {100 * v['calendar']:.0f} % | " + " | ".join(str(v[k]) for k in ("returns", "own", "led", "delayed")) + " |")


def average(cells, name, part=""):
    """average over the horizons of a data set, None if one is missing"""
    if any((name, h) not in cells for h in HORIZONS[name]):
        return None
    return tuple(mean([mean([(r[part] if part else r)[k] for r in cells[name, h].values()]) for h in HORIZONS[name]]) for k in ("mse", "mae"))


def variants(runs, own, name, only, horizon):
    """errors of the full model and their change when a part is removed; variants that were not run on all of the data sets are left out"""
    keys = sorted((key for key in own if (not only or key[0] in only) and (horizon is None or key[1] == HORIZONS[key[0]][horizon])
                   and any(key in cells for model, cells in runs.items() if model != name)),
                  key=lambda key: (list(HORIZONS).index(key[0]), key[1]))
    table = [["", *(f"{data}-{h}" for data, h in keys), "mean"]]
    for model, cells in runs.items():
        seeds = [sorted(set(own[key]) & set(cells.get(key, {}))) for key in keys]
        if not all(seeds):
            continue
        a, b = ([[mean([c[key][s][k] for s in some]) for k in ("mse", "mae")] for key, some in zip(keys, seeds)] for c in (cells, own))
        change = [[u / v for u, v in zip(*pair)] for pair in zip(a, b)]
        change.append([math.exp(mean([math.log(v) for v in c])) for c in zip(*change)])                 # geometric mean
        table.append([model] + (["{:.3f} / {:.3f}".format(*v) for v in a] + [""] if model == name else
                                ["{:+.1f} % / {:+.1f} %".format(*(100 * (v - 1) for v in c)) for c in change]))
    if len(table) < len(keys):                                           # more data sets than variants: one row per data set
        table = list(zip(*table))
    print("| " + " | ".join(table[0]) + " |\n|" + "---|" * len(table[0]))
    for row in table[1:]:
        print("| " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--part", choices=("start", "trained"), default="", help="closed form or trained model for every task, whichever was kept")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--variants", action="store_true")
    parser.add_argument("--data", nargs="+", default=[], help="with --variants: only these data sets")
    parser.add_argument("--horizon", type=int, help="with --variants: only this horizon, 0: the shortest, 3: the longest")
    parser.add_argument("--found", action="store_true")
    parser.add_argument("--model", default="T-Mamba")
    args = parser.parse_args()
    runs = load(args.files)
    own = runs[args.model]
    if args.found:
        found(own)
    elif args.full:
        print("| data | H | MSE | MAE | closed form | after training | kept | seeds |\n|---|---|---|---|---|---|---|---|")
        for (name, h), seeds in sorted(own.items(), key=lambda c: (list(HORIZONS).index(c[0][0]), c[0][1])):
            group = list(seeds.values())
            cell = [f"{mean(v):.3f}" + (f" ± {spread(v):.3f}" if len(v) > 1 else "") for v in ([r[k] for r in group] for k in ("mse", "mae"))]
            cell += [" / ".join(f"{mean([r[part][k] for r in group]):.3f}" for k in ("mse", "mae")) for part in ("start", "trained")]
            kept = sum(r["epoch"] > 0 for r in group)
            print(f"| {name} | {h} | " + " | ".join(cell) + f" | {'trained' if kept == len(group) else 'closed form' if not kept else 'both'} | {len(group)} |")
    elif args.variants:
        variants(runs, own, args.model, args.data, args.horizon)
    else:
        print("| MSE / MAE | " + args.model + " | " + " | ".join(PUBLISHED) + " |\n|" + "---|" * (len(PUBLISHED) + 2))
        ratio = {k: [] for k in PUBLISHED}
        for i, name in enumerate(NAMES):
            mine = average(own, name, args.part)
            for k, v in PUBLISHED.items():
                if mine and v[i]:
                    ratio[k].append([math.log(a / b) for a, b in zip(mine, v[i])])
            print(f"| {name} | " + ("{:.3f} / {:.3f}".format(*mine) if mine else "") + " | "
                  + " | ".join("{:.3f} / {:.3f}".format(*v[i]) if v[i] else "" for v in PUBLISHED.values()) + " |")
        if any(ratio.values()):
            print(f"| {args.model} against it | | " + " | ".join(
                "{:+.1f} % / {:+.1f} %".format(*(100 * (math.exp(mean(c)) - 1) for c in zip(*r))) for r in ratio.values()) + " |")


if __name__ == "__main__":
    main()
