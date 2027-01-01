"""Markdown tables of the results in results/*.jsonl.

    python scripts/table.py results/benchmark_v2.jsonl --against results/benchmark.jsonl     averages over the horizons, next to those of the
                                                                                             first version and to published results
    python scripts/table.py results/benchmark_v2.jsonl --part carried    the same for one stream alone (carried, reset) or before the training (start)
    python scripts/table.py results/benchmark_v2.jsonl --full    every horizon, also the closed form and every stream alone
    python scripts/table.py results/benchmark.jsonl results/ablation.jsonl --variants    change against the full model
    python scripts/table.py results/benchmark_v2.jsonl --found   what the training parts contain
    python scripts/table.py results/benchmark_v2.jsonl --versions results/benchmark.jsonl    change of every task against the first version
    python scripts/table.py results/missing.jsonl --missing      errors if entries of the windows are missing, for every fill
    python scripts/table.py results/rolling.jsonl --rolling      errors of the folds of scripts/rolling.py
    python scripts/table.py results/efficiency.jsonl --efficiency    size, time and memory of the models, median of the measurements
    python scripts/table.py results/robustness.jsonl --robustness    errors on clean windows and their change on disturbed ones
"""
import argparse
import collections
import json
import math
import statistics

NAMES = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Exchange", "ECL", "Traffic", "Solar", "PEMS04", "PEMS08")
HORIZONS = {name: (12, 24, 48, 96) if name.startswith("PEMS") else (24, 48, 96) if name == "NOAA" else (96, 192, 336, 720)
            for name in (*NAMES, "PEMS03", "PEMS07", "NOAA")}
# Published averages (MSE, MAE) with a look-back of 96 steps, copied from the papers and not rerun.  Order of the values: NAMES.
PUBLISHED = {
    "vLinear (2026)": ((.416, .420), (.358, .385), (.369, .378), (.268, .310), (.233, .256), (.341, .391), (.153, .245), (.440, .252),
                       (.209, .226), (.090, .190), (.111, .195)),        # arXiv 2601.13768, Tables 27 and 28; also the source of SimpleTM and TQNet
    "CvLoss (2026)": ((.419, .427), (.359, .391), (.372, .381), (.270, .317), (.236, .260), None, (.157, .252), (.407, .254),
                      (.218, .254), None, None),                         # arXiv 2608.05742, Table 1; its averages over PEMS leave out 96 steps
    "GTR (2026)": ((.439, .434), (.372, .400), (.367, .389), (.268, .315), (.239, .268), None, (.166, .260), (.470, .280),
                   (.194, .245), None, None),                            # arXiv 2602.10847
    "PhiMixer (2026)": ((.433, .427), (.356, .384), (.359, .377), (.254, .302), (.231, .255), (.369, .399), (.152, .243), (.467, .293),
                        None, (.127, .242), (.180, .265)),                # arXiv 2612.26191, Tables 1 and 2
    "TVTS (2026)": ((.428, .426), (.363, .390), (.375, .386), (.270, .315), (.240, .267), (.334, .390), (.157, .249), (.428, .277),
                    None, (.112, .215), (.145, .229)),                    # arXiv 2612.32872, Tables 2 and 3
    "OLinear": ((.424, .424), (.367, .388), (.374, .377), (.270, .313), (.237, .260), (.355, .399), (.159, .248), (.451, .247),
                (.215, .217), (.091, .190), (.113, .194)),               # arXiv 2505.08550, Tables 1 and 15
    "SimpleTM": ((.422, .428), (.353, .391), (.381, .396), (.275, .322), (.243, .271), None, (.166, .260), (.444, .289), (.184, .247), None, None),
    "TQNet": ((.441, .434), (.378, .402), (.377, .393), (.277, .323), (.242, .269), None, (.164, .259), (.445, .276), (.198, .256), None, None),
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
    print("| data | variates | calendar explains | level returns | own states | leaders | selected delays | belief |\n|---|---|---|---|---|---|---|---|")
    for name in (*NAMES, "PEMS03", "PEMS07", "NOAA"):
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
    keys = sorted((key for key in own if (not only or key[0] in only) and (horizon is None or key[1] == HORIZONS[key[0]][horizon])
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
        table.append([model] + (["{:.3f} / {:.3f}".format(*v) for v in a] + [""] if model == name else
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
        print("| " + " | ".join([*map(str, key), *("{mse:.3f} / {mae:.3f}".format(**r) + " ({mse:.3f} / {mae:.3f})".format(**r["val"])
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
            for r in map(json.loads, f):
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
            print(f"| {model} | {len(cells['clean', 0.0])} | {clean[0]:.3f} / {clean[1]:.3f} | "
                  + " | ".join("{:+.1f} % / {:+.1f} %".format(*(100 * (a / b - 1) for a, b in zip(errors[key], clean))) for key in levels) + " |")


def versions(own, old):
    """change of the errors against another version of the model, mean over the seeds that both have, geometric mean over the tasks"""
    change = {}
    for key in own:
        seeds = set(own[key]) & set(old.get(key, {}))
        if seeds:
            change[key] = [math.log(mean([own[key][s][k] for s in seeds]) / mean([old[key][s][k] for s in seeds])) for k in ("mse", "mae")]
    print("| MSE / MAE | 1st horizon | 2nd | 3rd | 4th | mean |\n|" + "---|" * 6)
    show = lambda v: "{:+.1f} % / {:+.1f} %".format(*(100 * (math.exp(c) - 1) for c in v)) if v else ""
    for name in NAMES:
        cells = [change.get((name, h)) for h in HORIZONS[name]]
        if any(cells):
            print(f"| {name} | " + " | ".join(map(show, [*cells, [mean(c) for c in zip(*filter(None, cells))]])) + " |")
    print(f"| {len(change)} tasks | | | | | " + show([mean(c) for c in zip(*change.values())]) + " |")


def missing(paths):
    """change of the MSE against complete windows, geometric mean over the data sets, and for every data set"""
    names = {"mean": "mean of the training part", "forward": "last value", "linear": "linear interpolation", "seasonal": "same time of the next cycle",
             "older window": "forecast from an older window", "repair, own": "repair, own variate only", "repair": "repair"}
    with open(paths[0]) as f:
        rows = [json.loads(line) for line in f]
    patterns = [p for p in rows[0]["errors"] if p != "complete"]

    def change(r, p, k):
        return r["errors"][p][k][0] / r["errors"]["complete"]["complete"][0]

    print(f"| {len(rows)} data sets | " + " | ".join(patterns) + " |\n|" + "---|" * (len(patterns) + 1))
    for k, label in names.items():
        cells = [[math.log(change(r, p, k)) for r in rows if k in r["errors"][p]] for p in patterns]
        if any(cells):
            print(f"| {label} | " + " | ".join("{:+.1f} %".format(100 * (math.exp(mean(v)) - 1)) if v else "" for v in cells) + " |")
    print("\n| linear interpolation / repair | MSE / MAE, complete | " + " | ".join(patterns) + " |\n|" + "---|" * (len(patterns) + 2))
    for r in rows:
        print("| {}-{} | {:.3f} / {:.3f} | ".format(r["data"], r["pred_len"], *r["errors"]["complete"]["complete"])
              + " | ".join("{:+.1f} % / {:+.1f} %".format(*(100 * (change(r, p, k) - 1) for k in ("linear", "repair"))) for p in patterns) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--part", choices=("start", "carried", "reset"), default="", help="the closed form, or one stream of the trained model alone")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--against", default="", help="results of another version of the model, shown next to the published ones")
    parser.add_argument("--versions", default="", help="results of another version of the model: change of every task, same seeds")
    parser.add_argument("--missing", action="store_true")
    parser.add_argument("--variants", action="store_true")
    parser.add_argument("--data", nargs="+", default=[], help="with --variants: only these data sets")
    parser.add_argument("--horizon", type=int, help="with --variants: only this horizon, 0: the shortest, 3: the longest")
    parser.add_argument("--only", nargs="+", default=[], help="with --variants: only these variants")
    parser.add_argument("--found", action="store_true")
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--efficiency", action="store_true")
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--model", default="T-Mamba")
    args = parser.parse_args()
    for name, show in (("rolling", rolling), ("efficiency", efficiency), ("robustness", robustness), ("missing", missing)):
        if getattr(args, name):
            return show(args.files)
    runs = load(args.files)
    own = runs[args.model]
    if args.found:
        found(own)
    elif args.versions:
        versions(own, load([args.versions])[args.model])
    elif args.full:
        print("| data | H | MSE | MAE | carried alone | reset alone | belief | closed form | seeds |\n|---|---|---|---|---|---|---|---|---|")
        for (name, h), seeds in sorted(own.items(), key=lambda c: (list(HORIZONS).index(c[0][0]), c[0][1])):
            group = list(seeds.values())
            cell = [f"{mean(v):.3f}" + (f" ± {spread(v):.3f}" if len(v) > 1 else "") for v in ([r[k] for r in group] for k in ("mse", "mae"))]
            cell += [" / ".join(f"{mean([r[part][k] for r in group]):.3f}" for k in ("mse", "mae")) for part in ("carried", "reset")]
            cell += [f"{100 * mean([r['belief'] for r in group]):.0f} %", " / ".join(f"{mean([r['start'][k] for r in group]):.3f}" for k in ("mse", "mae"))]
            print(f"| {name} | {h} | " + " | ".join(cell) + f" | {len(group)} |")
    elif args.variants:
        variants(runs, own, args.model, args.data, args.horizon, args.only)
    else:
        others = dict(PUBLISHED)
        if args.against:
            old = load([args.against])[args.model]
            others = {"first version": [average(old, name, args.part) for name in NAMES], **others}
        others = {k: v for k, v in others.items() if any(e and average(own, name, args.part) for e, name in zip(v, NAMES))}
        print("| MSE / MAE | " + args.model + " | " + " | ".join(others) + " |\n|" + "---|" * (len(others) + 2))
        ratio = {k: [] for k in others}
        for i, name in enumerate(NAMES):
            mine = average(own, name, args.part)
            for k, v in others.items():
                if mine and v[i]:
                    ratio[k].append([math.log(a / b) for a, b in zip(mine, v[i])])
            print(f"| {name} | " + ("{:.3f} / {:.3f}".format(*mine) if mine else "") + " | "
                  + " | ".join("{:.3f} / {:.3f}".format(*v[i]) if v[i] else "" for v in others.values()) + " |")
        if ratio:
            print(f"| {args.model} against it | | " + " | ".join(
                "{:+.1f} % / {:+.1f} %".format(*(100 * (math.exp(mean(c)) - 1) for c in zip(*r))) for r in ratio.values()) + " |")
            print(f"| data sets with a lower error | | " + " | ".join("{} / {} of {}".format(*(sum(v < 0 for v in c) for c in zip(*r)), len(r)) for r in ratio.values()) + " |")


if __name__ == "__main__":
    main()
