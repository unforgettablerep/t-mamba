"""Where does lag information belong?  Models of others on series whose variates lead each other: the synthetic series of examples/synthetic_lag.py
(fixed or drifting delays, 48 steps ahead) and the air pressure at ten airports (tmamba/noaa.py).

    host      S-Mamba turns the window of every variate into one token.  It gets the leaders of every variate, shifted by their delays, at one of PLACES;
              with and without its normalization of every window
    LightMTS  the stand-alone form of LIFT (ICLR 2024), which moves the leaders of every window over the forecast origin.  It looks for them in the
              history before the window as well, or ("LightMTS, window") only inside the window
    VAR       vector autoregression: a ridge regression of the horizon on the windows of all variates, in closed form

    python scripts/relations.py host --data fixed drift --code ../baselines --device cuda --out results/gpu/placement.jsonl
    python scripts/relations.py LightMTS --lift ../LIFT --device cuda --out results/gpu/relations.jsonl

--code: see baselines.py, --lift: a clone of github.com/SJTU-DMTai/LIFT.  Every call goes through all its runs (data sets, places, seeds) and skips
those that are in the output file already.  OLinear on the air pressure: scripts/baselines.py OLinear (and OLinear-raw) --data NOAA.
"""
import argparse
import copy
import itertools
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, ".."), os.path.join(HERE, "..", "examples")]
import baselines                                                         # noqa: E402
from synthetic_lag import make                                           # noqa: E402
from tmamba.data import Series, load                                     # noqa: E402

L, MAX_LAG = 96, 48
PLACES = ("none", "identity", "input, window only", "inside the scan", "input", "output", "input, true delays")


def series(name, seed, pred_len, data_dir):
    """-> Series, the variates that are scored, true delays [T, N] and leaders [N] of the synthetic series"""
    if name == "NOAA":
        data = load(name, data_dir, L, pred_len)
        return data, np.arange(data.n_vars), None, None
    x, delay, leader = make(name, seed)
    data = Series(x, np.arange(len(x)), 24, L, pred_len, (int(0.7 * len(x)), int(0.8 * len(x)), len(x)))
    return data, np.where(leader >= 0)[0], delay, leader


# ------------------------------------------------------------------------------------------------------------ the leaders, shifted
def shifted(x, leader, lag, rho, pred_len, tau=0.1):
    """window x [B, L, N]; K leaders of every variate, their delays and correlations [B, N, K] -> mean of the delayed leaders and of the correlations
    over the window and the horizon [B, N, L + H].  At every step only the leaders count that are still visible."""
    batch = torch.arange(len(x), device=x.device)[:, None, None]
    step = torch.arange(L + pred_len, device=x.device) - lag[..., None]
    seen = (step >= 0) & (step < L)
    known = x.transpose(1, 2)[batch, leader].gather(-1, step.clamp(0, L - 1))                          # [B, N, K, L + H]
    weight = (rho.abs()[..., None] / tau).masked_fill(~seen, -1e4).softmax(2) * seen
    return (weight * rho[..., None] * known).sum(2), (weight * rho.abs()[..., None]).sum(2)


class Leaders(nn.Module):
    """The features that the host gets: the five best of 16 candidates, once with the delays of the training part, once with those of the window"""

    def __init__(self, train, pred_len, n_candidates=16, n_leaders=5):
        super().__init__()
        z, self.pred_len = (train - train.mean(0)) / (train.std(0) + 1e-5), pred_len
        r = torch.stack([z[lag:].T @ z[:-lag] / len(z) for lag in range(1, MAX_LAG + 1)], -1)          # [follower, leader, lag]
        candidates = r.abs().amax(-1).fill_diagonal_(-1).topk(min(n_candidates, len(r) - 1), -1).indices
        self.n_leaders = min(n_leaders, candidates.shape[1])
        self.register_buffer("candidates", candidates)
        self.register_buffer("prior", r.gather(1, candidates[..., None].expand(-1, -1, MAX_LAG)))

    def correlation(self, x):
        """Pearson correlation of x_n(t) and x_j(t - lag) over the steps that both windows have [B, N, candidates, lags]"""
        lag = torch.arange(1, MAX_LAG + 1, device=x.device)
        z = (x - x.mean(1, keepdim=True)).transpose(1, 2)
        f = torch.fft.rfft(z, n=2 * L)
        product = torch.fft.irfft(f[:, :, None] * f[:, self.candidates].conj(), n=2 * L)[..., lag]
        total = torch.stack([z, z * z]).cumsum(-1)
        late, early, count = total[..., -1:] - total[..., lag - 1], total[..., L - 1 - lag], L - lag
        cov = product - late[0][:, :, None] * early[0][:, self.candidates] / count
        power = (late[1] - late[0] ** 2 / count)[:, :, None] * (early[1] - early[0] ** 2 / count)[:, self.candidates]
        return cov / power.clamp(min=1e-8).sqrt()

    @torch.no_grad()
    def forward(self, x):
        out, r = [], self.correlation(x)
        for rho, score in ((self.prior.expand_as(r), self.prior.abs().expand_as(r)), (r, r.abs() * (1 - torch.arange(1, MAX_LAG + 1, device=x.device) / L))):
            best, lag = score.max(-1)
            top = best.topk(self.n_leaders, -1).indices
            leader = self.candidates.expand(len(x), -1, -1).gather(-1, top)
            out += shifted(x, leader, lag.gather(-1, top) + 1, rho.gather(-1, lag[..., None])[..., 0].gather(-1, top), self.pred_len)
        return torch.cat(out, -1)                                        # [B, N, 4 (L + H)]


class TrueLeaders(nn.Module):
    """the same for the one true leader with its true delay at the forecast origin"""

    def __init__(self, data, delay, leader, pred_len):
        super().__init__()
        x, sign, self.pred_len = data.x.numpy(), np.zeros(data.n_vars), pred_len
        for n in np.where(leader >= 0)[0]:                               # the sign of the relation
            t = np.arange(60, data.n_train)
            sign[n] = np.sign(x[t, n] @ x[t - delay[t, n], leader[n]])
        self.register_buffer("leader", torch.as_tensor(np.maximum(leader, 0))[None, :, None])
        self.register_buffer("delay", torch.as_tensor(delay).clamp(min=1))
        self.register_buffer("rho", torch.as_tensor(0.95 * sign).float()[None, :, None])

    def forward(self, x, start):
        size = (len(x), -1, -1)
        return torch.cat(shifted(x, self.leader.expand(size), self.delay[start + L - 1][..., None], self.rho.expand(size), self.pred_len), -1)


# ------------------------------------------------------------------------------------------------------------------------ the host
class Steered(baselines.Mamba):
    """a Mamba layer in which the features of the leaders enter where step size, input and output matrix are computed"""

    def __init__(self, d_model, **options):
        super().__init__(d_model, **options)
        self.extra, self.features = nn.Linear(d_model, self.in_proj.out_features // 2), None
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)
        self.x_proj.register_forward_pre_hook(lambda _, inputs: (inputs[0] + self.extra(self.features),))


class Host(nn.Module):
    def __init__(self, data, place, normalize, truth, width=64):
        super().__init__()
        self.net = baselines.build("S-Mamba", data, "", large=False, d_model=width, d_ff=2 * width, d_state=4).net
        self.place, self.normalize, h = place, normalize, data.pred_len
        if place == "identity":
            self.identity = nn.Parameter(torch.randn(data.n_vars, width) * 0.02)
        elif place != "none":
            self.leaders = TrueLeaders(data, *truth, h) if place == "input, true delays" else Leaders(data.x[: data.n_train], h)
            self.embed = nn.Linear((2 if place == "input, true delays" else 4) * (L + h), width)
            self.gate = nn.Parameter(torch.full((width,), float(place == "inside the scan")))          # the host starts as it is, here because of `extra`
        if place == "inside the scan":
            for layer in self.net.encoder.attn_layers:
                layer.attention, layer.attention_r = (Steered(width, d_state=4, d_conv=2, expand=1) for _ in range(2))

    def forward(self, x, start):
        mean, std = (x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()) if self.normalize else (0, 1)
        x, net, place = (x - mean) / std, self.net, self.place
        h = net.enc_embedding(x, None)
        if place == "identity":
            h = h + self.identity
        elif place != "none":
            known = self.leaders(x, start) if place == "input, true delays" else self.leaders(x)
            if place == "input, window only":
                known = known * (torch.arange(known.shape[-1], device=x.device) % (L + net.pred_len) < L)
            known = self.gate * self.embed(known)
            if place.startswith("input"):
                h = h + known
            elif place == "inside the scan":
                for layer in net.encoder.attn_layers:
                    layer.attention.features, layer.attention_r.features = known, known.flip(1)        # the second one scans the variates backwards
        h = net.encoder(h)[0]
        if place == "output":
            h = h + known
        return net.projector(h).transpose(1, 2) * std + mean


# ------------------------------------------------------------------------------------------------------------------------------ LIFT
class LightMTS(nn.Module):
    """with the leaders of every window, their delays and their correlations as its code estimates them, for all windows of the series at once"""

    def __init__(self, data, folder, older, n_leaders, temperature, n_states=8):
        super().__init__()
        net, estimator = baselines.borrow(folder, ("models", "util", "layers"), "models.LightMTS", "util.lead_estimate")
        k = min(n_leaders, data.n_vars)
        self.net = net.Model(types.SimpleNamespace(seq_len=L, pred_len=data.pred_len, enc_in=data.n_vars, in_dim=1, leader_num=k, state_num=n_states, temperature=temperature, local_rank=-1))
        w = data.x.unfold(0, L, 1)                                       # [windows, N, L]
        w = w - w.mean(-1, keepdim=True)
        w = w / (w.square().mean(-1, keepdim=True) + 1e-8).sqrt()
        found = zip(*(estimator.estimate_indicator(some, k) for some in (w[:L] if older else w).split(256)))
        if older:                                                        # a follower against segments that start up to L steps earlier; the first L windows have no history
            rest = zip(*(estimator.accurate_indicator(w, n, k) for n in range(data.n_vars)))
            found = ((*inside, torch.stack(before, 1)) for inside, before in zip(found, rest))
        for name, v in zip(("leader", "delay", "rho"), found):
            self.register_buffer(name, torch.cat(v))

    def forward(self, x, start):
        return self.net(x, self.leader[start], self.delay[start], self.rho[start])


# Its learning rate and options, chosen by the validation error (first synthetic set of each kind; air pressure 48 hours ahead).  True: with the history before the window
LIFT = {("fixed", True): dict(lr=2e-3, n_leaders=4, temperature=1.0), ("drift", True): dict(lr=5e-3, n_leaders=2, temperature=0.1), ("NOAA", True): dict(lr=5e-3, n_leaders=4, temperature=1.0),
        ("fixed", False): dict(lr=2e-3, n_leaders=4, temperature=0.1), ("drift", False): dict(lr=2e-3, n_leaders=4, temperature=1.0), ("NOAA", False): dict(lr=5e-3, n_leaders=8, temperature=1.0)}


# -------------------------------------------------------------------------------------------------------------------- the training
@torch.no_grad()
def errors(model, data, starts, chosen, device):
    """-> MSE and MAE of the chosen variates"""
    model.eval()
    out = []
    for some in np.array_split(starts, max(1, len(starts) // 64)):
        x, y, _ = data.batch(some, device)
        e = (model(x, torch.as_tensor(some, device=device)) - y)[:, :, chosen]
        out.append(torch.stack([e.square().mean((1, 2)), e.abs().mean((1, 2))], 1))
    model.train()
    return torch.cat(out).double().mean(0).tolist()


def train(model, data, chosen, seed, device, lr, steps=900, every=150, epochs=0, strides=(6, 3)):
    """Batches of 32 windows, squared errors, one cycle of the learning rate and the best of the validations after every `every` steps.  With `epochs`:
    so many epochs of at most 400 steps, absolute errors weighted with h^(-1/2), cosine decay, early stopping after 5 epochs -> test errors"""
    model.to(device)
    rng, best, state, bad = np.random.default_rng(seed), math.inf, None, 0
    optimizer, train_starts = torch.optim.Adam(model.parameters(), lr=lr), data.starts["train"]
    weight = torch.arange(1, data.pred_len + 1, device=device).float().rsqrt()[:, None]
    if epochs:
        every = min(400, len(train_starts) // 32)
        steps = epochs * every
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda k: 0.5 * (1 + math.cos(math.pi * (k // every) / epochs))) if epochs else \
        torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps)
    for k in range(steps):
        if k % every == 0:                                               # an epoch never repeats a window, the cycle draws its windows independently
            order = rng.permutation(train_starts) if epochs else rng.choice(train_starts, 32 * every)
        some = order[k % every * 32:][:32]
        x, y, _ = data.batch(some, device)
        e = model(x, torch.as_tensor(some, device=device)) - y
        loss = (e.abs() * weight).mean() if epochs else e.square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if k + 1 < steps:
            schedule.step()
        if (k + 1) % every == 0:
            error = errors(model, data, data.starts["val"][::strides[0]], chosen, device)[1 if epochs else 0]
            best, state, bad = (error, copy.deepcopy(model.state_dict()), 0) if error < best else (best, state, bad + 1)
            if epochs and bad >= 5:
                break
    model.load_state_dict(state)
    return errors(model, data, data.starts["test"][::strides[1]], chosen, device)


def regression(data, chosen, strides=(6, 3)):
    """VAR: centring of the windows (none, mean, last value) and penalty by the validation error -> test errors"""
    best = None
    for centre in (lambda w: 0 * w[:, :1], lambda w: w.mean(1, keepdim=True), lambda w: w[:, -1:]):
        def rows(part, stride=1):
            for some in np.array_split(data.starts[part][::stride], max(1, len(data.starts[part]) // stride // 4096)):
                x, y, _ = data.batch(some)
                c = centre(x.double())
                yield torch.cat([(x - c).flatten(1), torch.ones(len(x), 1).double()], 1), (y - c)[:, :, chosen].flatten(1)

        def score(w, part, stride):
            e = torch.cat([a @ w - b for a, b in rows(part, stride)])
            return e.square().mean().item(), e.abs().mean().item()
        gram, load_ = (sum(v) for v in zip(*((a.T @ a, a.T @ b) for a, b in rows("train"))))
        size, axes = torch.linalg.eigh(gram)
        for power in np.arange(-1, 6.1, 0.5):
            w = axes @ (axes.T @ load_ / (size.clamp(min=0) + 10 ** power)[:, None])
            error = score(w, "val", strides[0])[0]
            if best is None or error < best[0]:
                best = error, score(w, "test", strides[1])
    return best[1]


# ------------------------------------------------------------------------------------------------------------------------- the runs
def runs(args):
    """-> what every run is called in the output"""
    for name in args.data:
        horizons, seeds = args.pred_len or ((24, 48, 96) if name == "NOAA" and args.model != "host" else (48,)), args.seeds or range(3 if name == "NOAA" else 5)
        if args.model == "host":
            for normalize, place, seed in itertools.product((False, True), PLACES, seeds):
                if not (name == "NOAA" and place == "input, true delays") and (not args.places or place in args.places):
                    yield dict(model="S-Mamba", place=place, window_normalization=normalize, data=name, pred_len=48, seed=seed)
        elif args.model == "VAR":
            yield from (dict(model="vector autoregression", data=name, pred_len=h, seed=seed) for h in horizons for seed in (seeds if name != "NOAA" else (0,)))
        else:                                                            # inside the window on air pressure: only at 48 hours
            yield from (dict(model=model, data=name, pred_len=h, seed=seed) for model in ("LightMTS", "LightMTS, window") for h in horizons for seed in seeds
                        if name != "NOAA" or model == "LightMTS" or h == 48)


def compute(run, args):
    name, seed, begin = run["data"], run["seed"], time.time()
    data, chosen, *truth = series(name, seed, run["pred_len"], args.data_dir)
    strides = (24 if args.model == "host" else 1, 1) if name == "NOAA" else (6, 3)                     # of the validation and the test windows
    torch.manual_seed(seed)
    if args.model == "VAR":
        mse, mae = regression(data, chosen, strides)
        params = (L * data.n_vars + 1) * data.pred_len * len(chosen)
    elif args.model == "host":
        model = Host(data, run["place"], run["window_normalization"], truth)
        mse, mae = train(model, data, chosen, seed, args.device, lr=2e-3, steps=3000 if name == "NOAA" else 900, strides=strides)
    else:
        older = run["model"] == "LightMTS"
        options = dict(LIFT[name, older])
        lr = options.pop("lr")
        model = LightMTS(data, args.lift, older, **options)
        mse, mae = train(model, data, chosen, seed, args.device, lr, epochs=10 if name == "NOAA" else 0, strides=strides)
    if args.model != "VAR":
        params = sum(w.numel() for w in model.parameters())
    return dict(run, mse=round(mse, 4), mae=round(mae, 4), params=params, seconds=round(time.time() - begin))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("host", "LightMTS", "VAR"))
    parser.add_argument("--data", nargs="+", default=["fixed", "drift", "NOAA"], choices=("fixed", "drift", "NOAA"))
    parser.add_argument("--places", nargs="+", default=[], help="host: only these places")
    parser.add_argument("--pred_len", type=int, nargs="+", default=[], help="LightMTS and VAR: 48, for the air pressure 24 48 96")
    parser.add_argument("--seeds", type=int, nargs="+", default=[], help="0 to 4, for the air pressure 0 to 2")
    parser.add_argument("--lift", default="../LIFT", help="clone of the official LIFT repository")
    parser.add_argument("--out", default="", help="append the results to this file; what is there already is not computed again")
    baselines.places(parser)
    args = parser.parse_args()
    baselines.prepare(args)
    done = []
    if args.out and os.path.exists(args.out):
        with open(args.out) as f:
            done = [{k: v for k, v in json.loads(line).items() if k not in ("mse", "mae", "params", "seconds")} for line in f]
    for run in runs(args):
        if run not in done:
            record = json.dumps(compute(run, args))
            print(record, flush=True)
            if args.out:
                with open(args.out, "a") as f:
                    f.write(record + "\n")


if __name__ == "__main__":
    main()
