"""Markdown tables of the results in results/*.jsonl.

    python scripts/table.py results/benchmark.jsonl              averages over the horizons next to published results
    python scripts/table.py results/benchmark.jsonl --part carried    the same for one stream alone (carried, reset) or before the training (start)
    python scripts/table.py results/benchmark.jsonl --full       every horizon, also the closed form and every stream alone
    python scripts/table.py results/benchmark.jsonl results/ablation.jsonl --variants    change against the full model
    python scripts/table.py results/benchmark.jsonl --found      what the training parts contain
    python scripts/table.py results/cpu/rolling.jsonl --rolling  errors of the folds of scripts/rolling.py
    python scripts/table.py results/efficiency.jsonl --efficiency    size, time and memory of the models, median of the measurements
    python scripts/table.py results/robustness.jsonl --robustness    errors on clean windows and their change on disturbed ones
    python scripts/table.py results/benchmark.jsonl results/baselines.jsonl results/lookback.jsonl --lookback    windows of different lengths
    python scripts/table.py results/cpu/synthetic.jsonl results/benchmark.jsonl results/cpu/noaa.jsonl --relations    series whose variates lead each other
"""
import argparse
import collections
import json
import math
import statistics

NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "ECL", "Traffic", "Solar", "PEMS03", "PEMS04", "PEMS07", "PEMS08")
HORIZONS = {name: (12, 24, 48, 96) if name.startswith("PEMS") else (24, 48, 96) if name == "NOAA" else (96, 192, 336, 720)
            for name in (*NAMES, "NOAA")}
LEFT_OUT = ("DLinear", "DLinear-raw")    # their runs are in the files, but they are no longer part of the comparison
# Published averages (MSE, MAE) with a look-back of 96 steps, copied from the papers and not rerun.
PUBLISHED = {
    "vLinear (2026)": ((.416, .420), (.358, .385), (.369, .378), (.268, .310), (.233, .256), (.341, .391), (.153, .245), (.440, .252),
                       (.209, .226), (.093, .197), (.090, .190), (.076, .164), (.111, .195)),                            # arXiv 2601.13768, Tables 27 and 28
    "OLinear": ((.424, .424), (.367, .388), (.374, .377), (.270, .313), (.237, .260), (.355, .399), (.159, .248), (.451, .247),
                (.215, .217), (.095, .199), (.091, .190), (.077, .164), (.113, .194)),                                   # arXiv 2505.08550, Tables 1 and 15
    "DeMa (2026)": ((.423, .419), (.370, .396), (.367, .389), (.270, .318), (.221, .262), (.342, .387), (.165, .236), (.372, .241),
                    (.231, .258), None, None, None, None),                                                               # arXiv 2601.05527, Table 2; on PEMS it has other horizons
    "CMamba": ((.433, .425), (.368, .391), (.376, .379), (.273, .316), (.237, .259), (.359, .405), (.169, .258), (.444, .265),
               (.245, .276), None, None, None, None),                                                                    # arXiv 2406.05316, Table 11; Exchange and Solar as reported by DeMa
    "TimeMixer++": ((.419, .432), (.339, .380), (.369, .378), (.269, .320), (.226, .262), (.357, .409), (.165, .253), (.416, .264),
                    (.203, .258), (.165, .263), (.136, .251), (.152, .258), (.200, .279)),                               # as reported in arXiv 2505.08550
    "S-Mamba": ((.455, .450), (.381, .405), (.398, .405), (.288, .332), (.251, .276), (.367, .408), (.170, .265), (.414, .276),
                (.240, .273), (.122, .228), (.103, .211), (.089, .188), (.148, .224)),                                   # arXiv 2403.11144, Tables 2 to 4; PEMS03 and PEMS07 as reported in arXiv 2602.10847
}


def mean(v):
    return sum(v) / len(v)


def spread(v):
    return math.sqrt(sum((a - mean(v)) ** 2 for a in v) / (len(v) - 1)) if len(v) > 1 else 0.0


def three(*errors):
    """with three decimals; a half goes up: the records have four, and the representation of a mean like 0.3675 must not decide"""
    return " / ".join(f"{e + 1e-9:.3f}" for e in errors)


def load(paths):
    """{model: {(data, horizon): {seed: result}}}, windows of 96 steps"""
    out = collections.OrderedDict()
    for path in paths:
        with open(path) as f:
            for r in map(json.loads, f):
                if r["seq_len"] == 96 and r["model"] not in LEFT_OUT:
                    out.setdefault(r["model"], collections.OrderedDict()).setdefault((r["data"], r["pred_len"]), {})[r["seed"]] = r
    return out


def found(cells):
    """what the training part of every data set contains, shortest horizon"""
    print("| data | variates | calendar explains | level returns | own states | leaders | selected delays | belief |\n|---|---|---|---|---|---|---|---|")
    for name in (*NAMES, "NOAA"):
        for r in list(cells.get((name, HORIZONS[name][0]), {}).values())[:1]:
            v = r["found"]
            print(f"| {name} | {r['n_vars']} | {100 * v['calendar']:.0f} % | " + " | ".join(str(v[k]) for k in ("returns", "own", "led", "delayed"))
                  + f" | {100 * r['belief']:.0f} % |")


def average(cells, name, part=""):
    """average over the horizons of a data set, None if one is missing"""
    if any((name, h) not in cells for h in HORIZONS[name]):
        return None
    return tuple(mean([mean([(r[part] if part else r)[k] for r in cells[name, h].values()]) for h in HORIZONS[name]]) for k in ("mse", "mae"))


def variants(runs, own, name, only, horizon, chosen=()):
    """errors of the full model and their change when only one stream is used or a part is removed; variants that were not run on all of the
    data sets are not shown, but named below the table"""
    alone = {f"{part} only": {key: {seed: dict(r, **r[part]) for seed, r in cell.items()} for key, cell in own.items()} for part in ("carried", "reset")}
    keys = sorted((key for key in own if (not only or key[0] in only) and (horizon is None or key[1] == HORIZONS[key[0]][:horizon + 1][-1])
                   and any(key in cells for model, cells in runs.items() if model != name and (not chosen or model in chosen))),
                  key=lambda key: (list(HORIZONS).index(key[0]), key[1]))
    table, missing = [["", *(f"{data}-{h}" for data, h in keys), "mean"]], []
    others = {**alone, **{model: cells for model, cells in runs.items() if model != name}}
    for model, cells in [(name, own), *((model, cells) for model, cells in others.items() if not chosen or model in chosen)]:
        seeds = [sorted(set(own[key]) & set(cells.get(key, {}))) for key in keys]
        if not all(seeds):
            missing.append(f"{model} ({seeds.count([])} of {len(keys)})")
            continue
        a, b = ([[mean([c[key][s][k] for s in some]) for k in ("mse", "mae")] for key, some in zip(keys, seeds)] for c in (cells, own))
        change = [[u / v for u, v in zip(*pair)] for pair in zip(a, b)]
        change.append([math.exp(mean([math.log(v) for v in c])) for c in zip(*change)])                 # geometric mean
        table.append([model] + ([three(*v) for v in a] + [""] if model == name else
                                ["{:+.1f} % / {:+.1f} %".format(*(100 * (v - 1) for v in c)) for c in change]))
    if len(table) < len(keys):                                           # more data sets than variants: one row per data set
        table = list(zip(*table))
    print("| " + " | ".join(table[0]) + " |\n|" + "---|" * len(table[0]))
    for row in table[1:]:
        print("| " + " | ".join(row) + " |")
    if missing:
        print("\nnot shown, because results are missing: " + ", ".join(missing))


def rolling(paths):
    """MSE / MAE on the later part of every fold (in brackets: on the validation part) and the geometric mean of the changes against T-Mamba"""
    cells = collections.defaultdict(dict)
    for path in paths:
        with open(path) as f:
            for r in map(json.loads, f):
                cells[r["data"], r["pred_len"], r["fold"]][r["model"]] = r
    names = sorted(collections.OrderedDict.fromkeys(name for cell in cells.values() for name in cell), key=lambda name: name != "T-Mamba")
    keys = sorted((key for key in cells if len(cells[key]) == len(names)), key=lambda k: (list(HORIZONS).index(k[0]), k))
    print("| data | H | fold | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 3))
    for key in keys:
        print("| " + " | ".join([*map(str, key), *("{} ({})".format(*(three(part["mse"], part["mae"]) for part in (r, r["val"])))
                                                   for r in (cells[key][name] for name in names))]) + " |")
    for data in list(collections.OrderedDict.fromkeys(key[0] for key in keys)):
        change = [["{:+.1f} %".format(100 * (math.exp(mean([math.log(part(cells[key][name])[k] / part(cells[key][names[0]])[k]) for key in keys if key[0] == data])) - 1))
                   for part in (lambda r: r, lambda r: r["val"]) for k in ("mse", "mae")] for name in names[1:]]
        print(f"| {data} | | mean | | " + " | ".join("{} / {} ({} / {})".format(*c) for c in change) + " |")


def groups(paths, *keys):
    """records of the files as {first key: {second key: … [records]}}, in the order of the files"""
    out = collections.OrderedDict()
    for path in paths:
        with open(path) as f:
            for r in (r for r in map(json.loads, f) if r["model"] not in LEFT_OUT):
                node, names = out, [tuple(r.get(k) for k in key) if isinstance(key, tuple) else r[key] for key in keys]
                for name in names[:-1]:
                    node = node.setdefault(name, collections.OrderedDict())
                node.setdefault(names[-1], []).append(r)
    return out


def efficiency(paths):
    """one table per data set and machine, medians over the measurements"""
    for (data, n, horizon, batch, threads, gpu), models in groups(paths, ("data", "n_vars", "pred_len", "batch", "threads", "gpu"), "model").items():
        print(f"\n{data}, {n} variates, {horizon} steps ahead, batches of {batch} windows, {gpu or f'{threads} CPU threads'}\n")
        print("| model | parameters | training step | forecast | memory, training | memory, forecast | closed form | measurements |\n" + "|---" * 8 + "|")
        for model, some in models.items():
            middle = {k: statistics.median(r[k] for r in some) for k in ("train_ms", "forecast_ms", "train_mb", "forecast_mb", "closed_s") if k in some[0]}
            print(f"| {model} | {some[0]['params'] / 1e6:.3f} M | {middle['train_ms']:.1f} ms | {middle['forecast_ms']:.1f} ms | {middle['train_mb']:.0f} MB | "
                  f"{middle['forecast_mb']:.0f} MB | " + (f"{middle['closed_s']:.0f} s" if "closed_s" in middle else "") + f" | {len(some)} |")


def robustness(paths):
    """MSE / MAE averaged over the seeds and then over the horizons, and how much they change under every disturbance"""
    for data, models in groups(paths, "data", "model", ("kind", "level"), "pred_len").items():
        levels = [key for key in next(iter(models.values())) if key[0] != "clean"]
        print(f"\n{data}\n\n| model | horizons | clean | " + " | ".join(f"{kind} {level:g}" for kind, level in levels) + " |\n" + "|---" * (len(levels) + 3) + "|")
        for model, cells in models.items():
            errors = {key: [mean([mean([r[k] for r in some]) for some in by.values()]) for k in ("mse", "mae")] for key, by in cells.items()}
            clean = errors["clean", 0.0]
            print(f"| {model} | {len(cells['clean', 0.0])} | {three(*clean)} | "
                  + " | ".join("{:+.1f} % / {:+.1f} %".format(*(100 * (a / b - 1) for a, b in zip(errors[key], clean))) for key in levels) + " |")


def lookback(paths):
    """MSE / MAE for windows of different lengths, mean of the seeds: one table for every task with more than one length"""
    for (data, horizon), models in groups(paths, ("data", "pred_len"), "model", "seq_len").items():
        lengths = sorted({n for cells in models.values() for n in cells})
        if len(lengths) > 1:
            print(f"\n{data}, {horizon} steps ahead\n\n| model | " + " | ".join(f"{n} steps" for n in lengths) + " |\n" + "|---" * (len(lengths) + 1) + "|")
            for model, cells in models.items():
                print(f"| {model} | " + " | ".join(three(*(mean([r[k] for r in cells[n]]) for k in ("mse", "mae"))) if n in cells else "" for n in lengths) + " |")


def relations(paths):
    """MSE on the synthetic series (48 steps ahead) and on the air pressure, mean and standard deviation of the seeds"""
    columns, rows = (("fixed", 48), ("drift", 48), ("NOAA", 24), ("NOAA", 48), ("NOAA", 96)), collections.OrderedDict()
    for path in paths:
        with open(path) as f:
            for r in map(json.loads, f):
                if r["data"] in ("fixed", "drift", "NOAA"):
                    how = f", lag information: {r['place']}" + (", normalized windows" if r["window_normalization"] else "") if "place" in r else ""
                    rows.setdefault(r["model"] + how, {}).setdefault((r["data"], r.get("pred_len", 48)), {})[r["seed"]] = r["mse"]          # of two equal runs the later one
    print("| MSE | fixed delays | drifting delays | air pressure, 24 h | 48 h | 96 h |\n" + "|---" * 6 + "|")
    for name, cells in rows.items():
        values = [list(cells.get(c, {}).values()) for c in columns]
        print(f"| {name} | " + " | ".join(three(mean(v)) + (f" ± {spread(v):.3f}" if len(v) > 1 else "") if v else "" for v in values) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--part", choices=("start", "carried", "reset"), default="", help="the closed form, or one stream of the trained model alone")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--variants", action="store_true")
    parser.add_argument("--data", nargs="+", default=[], help="with --variants: only these data sets")
    parser.add_argument("--horizon", type=int, help="with --variants: only this horizon, 0: the shortest, 3: the longest")
    parser.add_argument("--only", nargs="+", default=[], help="with --variants: only these variants")
    parser.add_argument("--found", action="store_true")
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--efficiency", action="store_true")
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--lookback", action="store_true")
    parser.add_argument("--relations", action="store_true")
    parser.add_argument("--model", default="T-Mamba")
    args = parser.parse_args()
    for name, show in (("rolling", rolling), ("efficiency", efficiency), ("robustness", robustness), ("lookback", lookback), ("relations", relations)):
        if getattr(args, name):
            return show(args.files)
    runs = load(args.files)
    own = runs[args.model]
    if args.found:
        found(own)
    elif args.full:
        print("| data | H | MSE | MAE | carried alone | reset alone | belief | closed form | seeds |\n|---|---|---|---|---|---|---|---|---|")
        for (name, h), seeds in sorted(own.items(), key=lambda c: (list(HORIZONS).index(c[0][0]), c[0][1])):
            group = list(seeds.values())
            cell = [three(mean(v)) + (f" ± {spread(v):.3f}" if len(v) > 1 else "") for v in ([r[k] for r in group] for k in ("mse", "mae"))]
            cell += [three(*(mean([r[part][k] for r in group]) for k in ("mse", "mae"))) for part in ("carried", "reset")]
            cell += [f"{100 * mean([r['belief'] for r in group]):.0f} %", three(*(mean([r["start"][k] for r in group]) for k in ("mse", "mae")))]
            print(f"| {name} | {h} | " + " | ".join(cell) + f" | {len(group)} |")
    elif args.variants:
        variants(runs, own, args.model, args.data, args.horizon, args.only)
    else:
        print("| MSE / MAE | " + args.model + " | " + " | ".join(PUBLISHED) + " |\n|" + "---|" * (len(PUBLISHED) + 2))
        ratio = {k: [] for k in PUBLISHED}
        for i, name in enumerate(NAMES):
            mine = average(own, name, args.part)
            for k, v in PUBLISHED.items():
                if mine and v[i]:
                    ratio[k].append([math.log(a / b) for a, b in zip(mine, v[i])])
            print(f"| {name} | " + (three(*mine) if mine else "") + " | "
                  + " | ".join(three(*v[i]) if v[i] else "" for v in PUBLISHED.values()) + " |")
        if any(ratio.values()):
            print(f"| {args.model} against it | | " + " | ".join(
                "{:+.1f} % / {:+.1f} %".format(*(100 * (math.exp(mean(c)) - 1) for c in zip(*r))) for r in ratio.values()) + " |")


if __name__ == "__main__":
    main()
