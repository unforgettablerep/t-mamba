"""Does the model find delays, and how much of what they are worth does it use?

    python examples/synthetic_lag.py --seeds 0 1 2 3 4

Two leaders (autoregressive noise) and six followers that repeat one of them 4 to 40 steps later, with a random sign and
additive noise.  "fixed": the delays are constants, "drift": they make a random walk.  Everything is Gaussian, so the best
possible forecast is known: the conditional mean under the true process and the true delays.  The model has the same
configuration as on every other data set.  Printed: the test MSE of the followers over the next 48 steps, also without the
parts that relate the variates to each other.  About ten minutes per seed on one core.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba import TMamba
from tmamba.data import Series
from tmamba.train import fit

L, H, ROOT, NOISE = 96, 48, 0.8, 0.3
VARIANTS = {"T-Mamba": dict(), "no selected delays": dict(delay=False), "exchange only": dict(leadlag=False),
            "no relations": dict(leadlag=False, exchange=False)}
BOUNDS = ("best possible", "best possible, delays of the horizon known")


def noise(rng, n):
    """autoregressive process of order 2 with a double root, unit variance"""
    e, z = rng.standard_normal(n + 300), np.zeros(n + 300)
    for t in range(2, n + 300):
        z[t] = 2 * ROOT * z[t - 1] - ROOT ** 2 * z[t - 2] + e[t]
    z = z[300:]
    return (z - z.mean()) / z.std()


def make(regime, seed, n=9000, leaders=2, followers=6, low=4, high=40, warm_up=200):
    """-> x [T, N] standardized with the training part, delay [T, N], leader of every column (-1: is a leader)"""
    rng, size = np.random.default_rng(1000 + seed), leaders + followers
    z = np.stack([noise(rng, n + warm_up) for _ in range(leaders)], 1)
    x, delay, leader = np.zeros((n, size)), np.zeros((n, size), int), -np.ones(size, int)
    x[:, :leaders] = z[warm_up:]
    for k in range(followers):
        now, column = int(rng.integers(low, high + 1)), leaders + k
        for t in range(n):
            if regime == "drift" and t % 30 == 0:
                now = int(np.clip(now + rng.integers(-1, 2), low, high))
            delay[t, column] = now
        leader[column] = k % leaders
        sign = 1 if rng.random() < 0.7 else -1
        x[:, column] = sign * z[warm_up + np.arange(n) - delay[:, column], k % leaders] + NOISE * noise(rng, n)
    n_train = int(0.7 * n)
    x = (x - x[:n_train].mean(0)) / x[:n_train].std(0)
    order = rng.permutation(size)                                        # hide which columns are leaders
    leader = np.array([np.argsort(order)[j] if j >= 0 else -1 for j in leader])[order]
    return x[:, order], delay[:, order], leader


def optimum(x, delay, leader, known=False):
    """MSE of the conditional mean of the horizon given the window, the true process and the true delays (drift: those of the window,
    and the last one of them for the horizon; with `known` also those of the horizon, which no model can see)"""
    n, train, start = len(x), int(0.7 * len(x)), int(0.8 * len(x)) - L
    steps, total, count = np.arange(L + H), 0.0, 0

    def correlation(k):
        k = np.abs(k)
        return (1 + k * (1 - ROOT ** 2) / (1 + ROOT ** 2)) * ROOT ** k

    for j in np.where(leader < 0)[0]:
        columns, gain, rest = [j, *np.where(leader == j)[0]], [1.0], [0.0]
        for c in columns[1:]:                                            # gain and noise level after standardization
            t = np.arange(60, train)
            u = x[t - delay[t, c], j]
            gain.append(u @ x[t, c] / (u @ u))
            rest.append(np.mean((x[t, c] - gain[-1] * u) ** 2))
        for i in range(start, n - L - H, 3):
            d = delay[i: i + L + H, columns].T.copy()
            if not known:
                d[:, L:] = d[:, L - 1: L]
            t, series = (steps - d).ravel(), np.repeat(np.arange(len(columns)), L + H)
            clock = np.tile(steps, len(columns))
            cov = np.outer(np.take(gain, series), np.take(gain, series)) * correlation(t[:, None] - t)
            cov += (series[:, None] == series) * np.take(rest, series) * correlation(clock[:, None] - clock)
            past, future = clock < L, (clock >= L) & (series > 0)
            weight = np.linalg.solve(cov[np.ix_(past, past)] + 1e-6 * np.eye(past.sum()), cov[np.ix_(past, future)]).T
            error = weight @ x[i: i + L, columns].T.ravel() - x[i + L: i + L + H, columns[1:]].T.ravel()
            total, count = total + np.sum(error ** 2), count + len(error)
    return total / count


@torch.no_grad()
def test(model, data, followers, stride=3):
    model.eval()
    errors = [(model(x, t) - y)[:, :, followers].square().mean((1, 2))
              for x, y, t in (data.batch(s) for s in np.array_split(data.starts["test"][::stride], 10))]
    return torch.cat(errors).mean().item()


@torch.no_grad()
def track(model, data, delay, leader, stride=10):
    """For every follower with a delayed leader: the true delays at the forecast origins of the test part, the most probable
    delay given the window, and the most probable one of the prior alone."""
    stream, starts, out = model.streams[0], data.starts["test"][::stride], []
    lead = stream.leadlag
    x, _, t = data.batch(starts)
    z = stream.carried(x, t)[1].clamp(-5, 5)
    p = lead.prior + lead.likelihood(lead.correlation(z))
    for n in np.where(leader >= 0)[0]:
        if leader[n] in lead.leader[n].tolist():
            k = lead.leader[n].tolist().index(leader[n])
            out.append(dict(follower=int(n), true=delay[starts + L - 1, n].tolist(), selected=p[:, n, k].argmax(-1).tolist(),
                            fixed=int(lead.prior[n, k].argmax())))
    return dict(origin=(starts + L).tolist(), followers=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--regimes", nargs="+", default=["fixed", "drift"])
    parser.add_argument("--out", help="append the results to this .jsonl file; what is there already is not computed again")
    parser.add_argument("--track", help="write the true and the selected delays of the drifting series to this file")
    parser.add_argument("--device", default="cpu", help="for the training")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    results, tracks = {}, {}
    if args.out and os.path.exists(args.out):
        with open(args.out) as f:
            results = {(r["data"], r["model"], r["seed"]): r["mse"] for r in map(json.loads, f)}
    if args.track and os.path.exists(args.track):
        with open(args.track) as f:
            tracks = json.load(f)
    for regime, seed in itertools.product(args.regimes, args.seeds):
        x, delay, leader = make(regime, seed)
        data = Series(x, np.arange(len(x)), 24, L, H, (int(0.7 * len(x)), int(0.8 * len(x)), len(x)))
        for name in (*VARIANTS, *BOUNDS[: 1 if regime == "fixed" else 2]):
            if (regime, name, seed) not in results:
                if name in BOUNDS:
                    mse = optimum(x, delay, leader, known=name != BOUNDS[0])
                else:
                    torch.manual_seed(seed)
                    model = TMamba(L, H, data.n_vars, data.day_len, **VARIANTS[name])
                    fit(model, data, seed=seed, device=args.device, verbose=False)
                    mse = test(model.cpu(), data, np.where(leader >= 0)[0])
                if args.track and regime == "drift" and name == "T-Mamba":
                    tracks[str(seed)] = track(model, data, delay, leader)
                    with open(args.track, "w") as f:
                        json.dump(tracks, f)
                results[regime, name, seed] = round(mse, 4)
                if args.out:
                    with open(args.out, "a") as f:
                        f.write(json.dumps(dict(model=name, data=regime, seed=seed, mse=round(mse, 4))) + "\n")
            so_far = [v for (r, n, s), v in results.items() if (r, n) == (regime, name) and s in args.seeds]
            print(f"{regime:6s} seed {seed} {name:28s} MSE {results[regime, name, seed]:.3f}   mean so far {np.mean(so_far):.3f}", flush=True)


if __name__ == "__main__":
    main()
