"""Self checks (about two minutes on a CPU):  python tests/test_tmamba.py"""
import copy
import math
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tmamba import TMamba, mamba3, train
from tmamba.carried import CarriedState
from tmamba.data import Series
from tmamba.identification import cross_validate, significant
from tmamba.leadlag import Exchange, LeadLag, change, regress
from tmamba.repair import Repair
from tmamba.response import Response
from tmamba.train import evaluate, fit, step_back

torch.set_num_threads(1)                                                 # test_fit compares bit by bit; with several threads the rounding differs from run to run


def test_kernel():
    """The C++ scan and the closed form are the same function with the same gradients, in every mode."""
    if mamba3.KERNEL is None:
        print("no C++ kernel (g++ missing or switched off): the closed form is used everywhere")
        return
    for mode in ("full", "norot", "static"):
        torch.manual_seed(0)
        mixer = mamba3.Mamba3Mixer(32, d_state=8, expand=2, mode=mode)
        u = torch.randn(6, 12, 32)
        results = []
        for kernel in (mamba3.KERNEL, None):
            keep, mamba3.KERNEL = mamba3.KERNEL, kernel
            v = u.clone().requires_grad_()
            y = mixer(v)
            mixer.zero_grad()
            (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
            results.append([y.detach(), v.grad] + [p.grad.clone() for p in mixer.parameters() if p.grad is not None])
            mamba3.KERNEL = keep
        worst = max((a - b).abs().max().item() / (b.abs().max().item() + 1e-6) for a, b in zip(*results))
        assert worst < 1e-4, (mode, worst)


def test_calendar():
    """A calendar that persists is kept, one that changes from block to block gets the gain 0, and no training window
    sees a calendar that was fitted to the block of the window."""
    torch.manual_seed(0)
    t = torch.arange(24 * 7 * 50)
    phase = (t // (24 * 70)).float() * 2 * math.pi / 5                   # turns once in the training part
    x = torch.stack([torch.sin(2 * math.pi * t / 24), torch.sin(2 * math.pi * t / 24 + phase)], 1) + 0.3 * torch.randn(len(t), 2)
    state = CarriedState(2, 96, 96, 24)
    state.identify(x, t)
    power = state.calendar[-1].square().mean(0)
    assert power[0] > 0.4 and power[1] < 0.02, power
    x[: len(x) // 5, 0] *= 1.5                                           # block 0 is different
    state.identify(x, t)
    size = state.calendar[..., 0].square().mean(1).sqrt()                # amplitudes 1 1 1 1 without it, 1.5 1 1 1 with it
    assert (size[1:5] / size[0] - 4.5 / 4).abs().max() < 0.03 and abs(size[5] / size[0] - 5.5 / 5) < 0.03, size
    assert torch.equal(state.ends, torch.arange(1, 6) * len(x) // 5)
    x[len(x) // 5:, 0] *= torch.linspace(1, 3, len(x) - len(x) // 5)     # an amplitude that grows is followed, not extrapolated
    state.identify(x, t)
    assert state.gain[0] == 1, state.gain


def test_level():
    """The level of a mean-reverting series decays, the level of a random walk stays where it is."""
    torch.manual_seed(0)
    t, e = torch.arange(12000), torch.randn(12000, 2)
    x = torch.zeros(12000, 2)
    for k in range(1, 12000):
        x[k] = torch.tensor([0.98, 1.0]) * x[k - 1] + e[k]
    x = x / x.std(0)
    state = CarriedState(2, 96, 96, 24)
    state.identify(x, t)
    assert state.rate[0] > 0.5 and state.rate[1] == 0, state.rate
    y, z, _ = state(x[None, 5000:5096], t[5000:5001])
    level = x[5000:5096].mean(0)
    assert (y[0, -1, 1] - level[1]).abs() < 0.05 and z[0, :, 1].mean().abs() < 1e-5                    # stays: no information
    assert (y[0, -1, 0] - level[0]).abs() > 0.3 * level[0].abs() and z[0, :, 0].mean().abs() > 0.3 * level[0].abs()
    assert state.relax[0, 0] > 0.9 and state.relax[-1, 0] == 0 and (state.relax[:, 1] == 1).all()


def test_persistence():
    """The slopes of single modes are drawn towards their group as far as they do not differ from it by more than their noise."""
    torch.manual_seed(0)
    power, true = 100 * torch.ones(4, 84, 6), torch.zeros(84, 6)
    true[6::7] = torch.tensor([0.9, 0.9, 0.9, 0.9, 0.9, 0.2])            # the harmonics of the day persist, in one variate less than in the others
    cross = true * power + 3 * power.sqrt() * torch.randn(4, 84, 6)      # standard error of a single slope: 0.15
    raw, keep = cross.sum(0) / power.sum(0), CarriedState(6, 96, 96, 24)._persistence(cross, power)
    other = torch.arange(1, 85) % 7 != 0
    assert raw[other].abs().max() > 0.35 and keep[other].max() < 0.2, keep[other].max()
    assert (keep - true)[6::7].square().mean() < 0.8 * (raw - true)[6::7].square().mean() and keep[6::7, 5].mean() < 0.45, keep[6::7]


def test_last_year():
    """A daily profile that changes with the season is remembered from the training part; without a season or a full year nothing is recalled."""
    torch.manual_seed(0)
    t, year = torch.arange(20000), 52 * 168
    day, noise = 2 * math.pi * t / 24, torch.randn(20000, 2)
    season = (torch.sin(2 * math.pi * t / year) * torch.sin(2 * day))[:, None]
    only = dict(carry=(True,), leadlag=False, exchange=False, selection=False, **SMALL)
    recall = []
    for size, n in ((0.8, 20000), (0.0, 20000), (0.8, 8000)):
        state = TMamba(96, 48, 2, 24, **only).identify((torch.sin(day)[:, None] + size * season + noise)[:n], t[:n]).streams[0].carried
        recall.append(state.recall.mean().item())
    assert recall[0] > 0.05 and recall[1] == recall[2] == 0 and len(state.memory) == 0, recall
    model = TMamba(96, 48, 2, 24, **only).identify((torch.sin(day)[:, None] + 0.8 * season + 0.3 * noise)[:19000], t[:19000])
    state = model.streams[0].carried
    assert len(state.memory) == 19000 + year                             # made of the training part alone, therefore it reaches one year further
    assert (state.last_year(torch.tensor([100, 19000 + year - 100])) == 0).all()                       # no year before, no training part a year before
    truth = 0.8 * (season[19596:19644] - season[19500:19596].mean())
    assert (state.last_year(torch.tensor([19500]))[0] - truth).square().mean() < 0.2 * truth.square().mean()
    other = TMamba(96, 48, 2, 24, **only)
    other.load_state_dict(model.state_dict())                            # the size of the table is part of the state
    assert torch.equal(other.streams[0].carried.memory, state.memory)


def test_trust():
    """Later data decide how far a window may correct the amplitude of the calendar: no variate gets worse on them, a noisy one gets better."""
    torch.manual_seed(0)
    t = torch.arange(6000)
    profile = torch.sin(2 * math.pi * t / 24)[:, None]
    x = (1 + 0.5 * torch.sin(2 * math.pi * t / 1500)[:, None]) * profile + 0.5 * torch.randn(6000, 2)                   # windows are informative
    later = profile + torch.tensor([3.0, 0.1]) * torch.randn(6000, 2)    # now they are not (variate 0)
    starts = torch.arange(0, 5000, 10)
    view = later.unfold(0, 144, 1)[starts].transpose(1, 2)
    errors = []
    for held_out in (None, lambda: [(view[:, :96], starts, view[:, 96:])]):
        model = TMamba(96, 48, 2, 24, carry=(True,), leadlag=False, exchange=False, selection=False, **SMALL).identify(x, t, held_out=held_out)
        with torch.no_grad():
            errors.append((model(view[:, :96], starts) - profile[starts[:, None] + torch.arange(96, 144)]).square().mean((0, 1)))
    assert model.streams[0].trusted[0] < 2 and errors[1][0] < 0.9 * errors[0][0] and errors[1][1] < 1.1 * errors[0][1], (errors, model.streams[0].trusted)


SMALL = dict(n_day=1, n_week=1)                                          # a coarse clock: the regressions of the tests take seconds


def leaders(n=4000, lags=(0, 5, 17)):
    """column 0 leads, columns 1 and 2 repeat it 5 and 17 steps later, column 3 has nothing to do with them"""
    torch.manual_seed(0)
    z, other = torch.nn.functional.avg_pool1d(torch.randn(2, n + 40), 7, 1, 3) * 2.6
    return torch.stack([z[40 - k: n + 40 - k] for k in lags] + [other[:n]], 1) + 0.1 * torch.randn(n, 4)


def parts_of(d, response, size=96, ahead=48, n_blocks=4):
    """what the identifications want: windows inside a block / reaching into the next block, block by block"""
    view, phi, parts = d.unfold(0, size + ahead, 1), torch.zeros(100, 1), []
    for part in torch.arange(0, len(view), 4).chunk(n_blocks):
        parts += [part[part <= part[-1] - size - ahead], part[part > part[-1] - size - ahead]]

    def windows(part):
        for s in part.split(100):
            z, y = view[s].transpose(1, 2).split([size, ahead], 1)
            yield response.features(z), phi[: len(z)], y

    def left(part):
        for s in part.split(100):
            z, y = view[s].transpose(1, 2).split([size, ahead], 1)
            yield z, y - response(response.features(z), phi[: len(z)]), phi[: len(z)]

    response.identify([windows(part) for part in parts])
    return [lambda part=part: left(part) for part in parts]


def test_leaders():
    """Leaders, delays and gains are found without training; the last steps of the leader are the next steps of the follower."""
    d = leaders()
    response = Response(96, 48, 1)
    for delay in (True, False):
        module = LeadLag(4, 96, 48, n_leaders=1, delay=delay)
        module.find_leaders(d[:3000])
        assert module.leader[1:3, 0].tolist() in ([0, 0], [0, 1]), module.leader                       # 17 steps behind 0, 12 behind 1
        parts = parts_of(d[:3000], response)
        if delay:
            module.find_delays([d[s: s + 96][None] for s in range(0, 2900, 50)])
        free = lambda z, phi, n=None, shapes=None: response(response.features(z), phi, shapes)
        module.identify(parts, free)
        z, y = d.unfold(0, 144, 1)[3000::9].transpose(1, 2).split([96, 48], 1)
        phi = torch.zeros(len(z), 1)
        with torch.no_grad():
            led, known = module(z, lambda: free(z, phi))
            change = (led + free(z - known, phi) - y).square() / (free(z, phi) - y).square()[:, :, 1:3].mean()
        change = change[:, :12, 2].mean()                                # follower 2 knows 12 or 17 steps
        assert change < (0.25 if delay else 0.6), (delay, change)
        assert module.driven[1:, 1].tolist() == [True, True, False], module.driven                     # nobody leads variate 3


def test_rotation():
    """The product of the spectra equals the sum over the delays."""
    torch.manual_seed(0)
    module = LeadLag(4, 96, 48, n_leaders=2, max_lag=9)
    z, future = torch.randn(2, 96, 4), torch.randn(2, 48, 4)
    module.leader.copy_(torch.tensor([[1, 2], [2, 3], [3, 0], [0, 1]]))
    with torch.no_grad():
        module.prior.normal_()
        module.match.normal_(0, 10)
        led, full = torch.cat(module.back(module.delayed(z, future)), -1), torch.cat([z, future], 1)
        p = (module.prior + module.likelihood(module.correlation(z))).softmax(-1)
    direct = torch.zeros(2, 4, 2, 144)
    for n in range(4):
        for k in range(2):
            for lag in range(10):
                direct[:, n, k, lag:] += p[:, n, k, lag, None] * full[:, : 144 - lag, module.leader[n, k]]
    assert torch.allclose(led, direct, atol=1e-5)


def test_exchange():
    """Nothing is exchanged at the start; then every variate gets the same response to its own mixture of all variates."""
    torch.manual_seed(0)
    module, z = Exchange(5, 96, 48), torch.randn(2, 96, 5)
    assert (module(z) == 0).all()
    with torch.no_grad():
        module.size.fill_(1 / module.UNIT)
        response = module(torch.ones(2, 96, 5))                          # all mixtures of equal series are equal: rows of P sum to 1
        assert torch.allclose(response, response[:1, :, :1].expand(2, 48, 5), atol=1e-5)
        module.partner[0] = torch.tensor([-1e3, -1e3, 1e3, -1e3, -1e3])  # variate 0 listens to variate 2 only
        assert torch.allclose(module(z)[:, :, 0], z[:, :, 2] @ module.response.T * module.UNIT, atol=1e-4)


def test_regressions():
    """The closed forms solve the regressions they stand for."""
    torch.manual_seed(0)
    b, n, i, k, r = 300, 2, 5, 3, 4
    s, g, y = torch.randn(b, n, i), torch.randn(b, n, k, r), torch.randn(b, n, r)
    moments = [torch.einsum("bni,bnj->nij", s, s), torch.einsum("bni,bnr->nir", s, y), torch.einsum("bni,bnkr->nikr", s, g),
               torch.einsum("bnkr,bnlr->nkl", g, g), torch.einsum("bnkr,bnr->nk", g, y)]
    w, a = (v.requires_grad_() for v in regress(moments, 0.1, 5, True))
    loss = (torch.einsum("bni,nir->bnr", s, w) + torch.einsum("bnkr,nk->bnr", g, a) - y).square().sum()
    for m, v in ((moments[0], w), (moments[3], a)):                      # the ridge penalty
        size = 0.1 * m.diagonal(dim1=1, dim2=2).mean(1) + 1e-6
        loss = loss + (size * v.square().flatten(1).sum(1)).sum()
    assert max(v.abs().max() for v in torch.autograd.grad(loss, (w, a))) < 0.01
    assert torch.allclose(change(moments, w, a), (torch.einsum("bni,nir->bnr", s, w) + torch.einsum("bnkr,nk->bnr", g, a) - y).square()
                          .sum((0, 2)) - y.square().sum((0, 2)), atol=0.01)

    response = Response(4, 3, 2, rank=3)                                 # full rank: 3 steps
    e, phi, y = torch.randn(1200, response.n_in, 2), torch.randn(1200, 2), torch.randn(1200, 3, 2)
    y = y + e[:, :3] + phi[:, :1, None] * e[:, 3:6]
    response.identify([[v] for v in zip(e.split(200), phi.split(200), y.split(200))])
    w = torch.cat([response.constant[None], torch.einsum("hi,ikf->khf", response.read, response.write)]).detach().requires_grad_()
    loss = (torch.einsum("bk,khf,bfn->bhn", torch.cat([torch.ones(1200, 1), phi], 1), w, e) - y).square().sum()
    size = e[:, :4].square().sum((0, 2)).mean() * torch.tensor([response.prior[0]] + 2 * [response.prior[1]])
    loss = loss + (size * w.square().sum((1, 2))).sum()
    assert torch.autograd.grad(loss, w)[0].abs().max() < 0.05 and response.prior[1] < 1, response.prior
    weight = torch.tensor([1.0, 0.5, 2.0])                               # the penalty keeps the training at this solution as well
    loss = (weight / (2 * response.scale) * (response(e, phi) - y).square().mean((0, 2))).mean()
    pull = torch.autograd.grad(loss, list(response.parameters())), torch.autograd.grad(response.penalty(weight), list(response.parameters()))
    assert max(v.abs().max() for v in pull[1]) > 1e-4 and all(torch.allclose(a, -b, atol=1e-5) for a, b in zip(*pull))


def test_priors():
    """Relations: the closed form is the minimum of squared error and penalty, on the scale of the absolute errors of every variate."""
    d, response, module = leaders(), Response(96, 48, 1), LeadLag(4, 96, 48, n_leaders=2, delay=False)
    module.find_leaders(d)
    parts = parts_of(d, response)
    module.identify(parts, None)
    assert module.driven[1:3].any(1).all() and (module.ridge[1:3] > 0).all(), module.ridge
    error = torch.cat([module(z, None)[0] - y for part in parts for z, y, _ in part()]).square().mean((0, 1))                    # of every variate
    fall, pull = torch.autograd.grad(error.sum(), module.write)[0], torch.autograd.grad(4 * module.penalty(torch.ones(48)), module.write)[0]
    for n in (1, 2):
        assert torch.allclose(fall[n] / (1.6 * error[n].sqrt()), -pull[n], atol=0.01 * pull[n].abs().max().item()), n


def test_cross_validation():
    """The block that is left out, and the windows that overlap with it, are not used for the fit."""
    parts = 10 ** torch.arange(6.0)                                      # inside 0, into 1, inside 1, into 2, inside 2, rest
    seen = cross_validate([lambda m: m[0]], lambda m, w: torch.stack([m[0], w]), [parts])[0]
    assert seen.tolist() == [[1, 111100], [100, 110001], [10000, 111]], seen


def test_significance():
    """A part is accepted only if it lowers the error by more than two standard errors over the blocks."""
    gain = torch.stack([torch.tensor([-1.0, -1.1, -0.9]), torch.tensor([-1.0, 1.0, -0.6])], 1)
    assert significant(gain).tolist() == [True, False] and not significant(gain[:1]).any()             # one block: no way to tell


class Fixed(torch.nn.Module):
    """a stream that forecasts the truth plus an error of its own"""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def forward(self, x, t0, sign=None):
        return x[:, -48:] + self.error[t0]


def test_belief():
    """Two streams with independent errors: the belief follows from their variances, and variates differ only if the blocks agree on it."""
    torch.manual_seed(0)
    size = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 3.0]])    # error of the second stream of variate 3: three times as large
    for sizes, expected in ((torch.ones(2, 4), (0.5, 0.5)), (size, (0.5, 0.9)), (size.flip(0), (0.5, 0.1))):
        model = TMamba(96, 48, 4, 24)
        model.streams = torch.nn.ModuleList(Fixed(torch.randn(400, 48, 4) * s) for s in sizes)
        x, t = torch.randn(400, 96, 4), torch.arange(400)
        model.weigh([[(x[k], t[k], x[k, -48:])] for k in t.chunk(5)])
        assert (model.belief[:3] - expected[0]).abs().max() < 0.03 and abs(model.belief[3] - expected[1]) < 0.03, model.belief
        first, second = model(x, t, each=True)
        assert torch.allclose(model(x, t), model.belief * first + (1 - model.belief) * second)
    # one variate with huge errors does not decide what the others rely on
    model.streams = torch.nn.ModuleList(Fixed(torch.randn(400, 48, 4) * s) for s in torch.tensor([[1.0, 1.0, 1.0, 90.0], [3.0, 3.0, 3.0, 30.0]]))
    model.weigh([[(x[k], t[k], x[k, -48:])] for k in t.chunk(5)])
    assert torch.allclose(model.belief, torch.tensor([0.9, 0.9, 0.9, 0.1]), atol=0.03), model.belief


def test_streams():
    """What the first stream knows and the second does not is the calendar; the closed form of a mirrored window is the mirrored forecast."""
    d, t = leaders(3000), torch.arange(3000)
    d[:, 3] += torch.sin(2 * math.pi * t / 24)
    torch.manual_seed(0)
    model = TMamba(96, 48, 4, 24, **SMALL).identify(d[:2400], t[:2400])
    carried, reset = (stream.carried.calendar.abs().amax((0, 1)) for stream in model.streams)
    assert carried[3] > 0.8 and (reset == 0).all(), (carried, reset)
    x, t0 = d.unfold(0, 96, 1)[2400:2800:20].transpose(1, 2), t[2400:2800:20]
    sign = torch.ones(len(x), 1, 1)
    sign[::2] = -1
    with torch.no_grad():
        for stream in model.eval().streams:
            assert torch.allclose(stream(x * sign, t0, sign), stream(x, t0) * sign, atol=1e-5)
    assert [len(TMamba(96, 48, 4, 24, **one).streams) for one in (dict(carry=(True,)), dict(carry=(True, True)))] == [1, 2]


def test_fit():
    """The weights that are kept belong to the errors that are reported, and the test part has no influence on them."""
    d, runs = leaders(2400), []
    for test_part in (d[1920:], torch.randn(480, 4)):
        data = Series(torch.cat([d[:1920], test_part]).numpy(), np.arange(2400), 24, 96, 48, (1680, 1920, 2400))
        torch.manual_seed(0)
        model = TMamba(96, 48, 4, 24, **SMALL)
        result = fit(model, data, epochs=2, steps=20, verbose=False)
        for part, told in (("test", result), ("val", result["val"])):
            mse, mae = evaluate(model, data, part)[:, 0].mean(1).tolist()
            assert abs(mse - told["mse"]) < 1e-3 and abs(mae - told["mae"]) < 1e-3, (part, mse, mae, told)
        runs.append((result, model.state_dict()))
    assert all(torch.equal(v, runs[1][1][k]) for k, v in runs[0][1].items())
    assert runs[0][0]["val"] == runs[1][0]["val"] and runs[0][0]["mae"] != runs[1][0]["mae"]
    assert runs[0][0]["mirrored"] == 0.5                                 # room for 47 windows that do not overlap: as many mirrored ones
    assert fit(model, data, epochs=1, steps=1, mirror=5, verbose=False)["mirrored"] == 0.097


def test_step_back():
    """A stream whose trained weights are worse than the closed form goes back to it, a stream that has improved stays where it is."""
    d = leaders(2400)
    data = Series(d.numpy(), np.arange(2400), 24, 96, 48, (1680, 1920, 2400))
    torch.manual_seed(0)
    model = TMamba(96, 48, 4, 24, **SMALL).identify(d[:1680], torch.arange(1680))
    good = copy.deepcopy(model.state_dict())
    first = {k: v + 0.3 * torch.randn_like(v) if k.startswith("streams.1.response.") and v.is_floating_point() else v for k, v in good.items()}
    last = {k: v + 0.3 * torch.randn_like(v) if k.startswith("streams.0.response.") and v.is_floating_point() else v for k, v in good.items()}
    model.load_state_dict(last)                                          # stream 0: spoiled by the training, stream 1: repaired by it
    assert step_back(model, first, data, 1) == [0.0, 1.0]
    assert all(torch.equal(v, good[k]) for k, v in model.state_dict().items())


def test_checkpoint():
    """A training that was interrupted ends with the same weights as one that was not."""
    d, states = leaders(2400), []
    data = Series(d.numpy(), np.arange(2400), 24, 96, 48, (1680, 1920, 2400))
    replace = os.replace

    def interrupt(*paths):
        replace(*paths)
        raise KeyboardInterrupt

    with tempfile.TemporaryDirectory() as folder:
        for path in ("", os.path.join(folder, "run.part")):
            for attempt in range(2 if path else 1):
                torch.manual_seed(0)
                model = TMamba(96, 48, 4, 24, **SMALL)
                train.os.replace = interrupt if path and attempt == 0 else replace
                try:
                    result = fit(model, data, epochs=2, steps=20, verbose=False, checkpoint=path)
                except KeyboardInterrupt:
                    continue
                finally:
                    train.os.replace = replace
                states.append((model.state_dict(), result["mse"], result["found"]))
    assert len(states) == 2 and states[0][1:] == states[1][1:]
    assert all(torch.equal(v, states[1][0][k]) for k, v in states[0][0].items())


def test_repair():
    """The repair is the conditional mean of what is missing; hidden values have no influence, observed values and complete windows stay as they are."""
    torch.manual_seed(0)
    n, size, keep = 20000, 48, 0.9
    e, x = torch.randn(n, 3), torch.zeros(n, 3)
    e[:, 1] = 0.9 * e[:, 0] + 0.19 ** 0.5 * e[:, 1]                      # variates 0 and 1 belong together
    for k in range(1, n):
        x[k] = keep * x[k - 1] + e[k]
    x[16000:, 2] += 10                                                   # a level that moves after the training part
    clock, calendar = torch.arange(n), lambda t: torch.zeros(*t.shape, 3)
    repair = Repair(size, 3, n_neighbours=1, shrink=0.0).identify(x[:16000], clock[:16000], calendar, (x[16000:18000], clock[16000:18000]))
    assert repair.near[0].tolist() == [0, 1] and repair.level[2] > 1 and (repair.level[:2] <= 0.1).all(), repair.level
    starts = torch.arange(18000, n - 2 * size, 3)
    w = x[starts[:, None] + torch.arange(2 * size)]
    seen = torch.ones_like(w, dtype=torch.bool)
    assert torch.equal(repair(w, starts, seen, calendar), w[:, size:])
    seen[:, size + 10: size + 14, 0] = seen[:, -6:, 2] = False           # a gap of variate 0, variate 2 is six steps late
    out = repair(w, starts, seen, calendar)
    assert torch.equal(out, repair(torch.where(seen, w, 1e6), starts, seen, calendar)) and torch.equal(out[seen[:, size:]], w[:, size:][seen[:, size:]])
    # the exact conditional mean of variate 0, from the process itself
    step, u = torch.arange(2 * size).double(), torch.arange(size + 10, size + 14)
    decay = keep ** (step[:, None] - step).abs() / (1 - keep ** 2)
    whole = torch.cat([torch.cat([decay, 0.9 * decay], 1), torch.cat([0.9 * decay, decay], 1)])
    o = torch.cat([seen[0, :, 0], torch.arange(2 * size) >= size]).nonzero()[:, 0]
    exact = w[:, :, :2].transpose(1, 2).flatten(1)[:, o].double() @ torch.linalg.solve(whole[o][:, o], whole[o][:, u])
    truth = w[:, u, 0]
    ratio = (out[:, 10:14, 0] - truth).square().mean() / (exact - truth).square().mean()
    assert ratio < 1.03, ratio
    late = (out[:, -6:, 2] - w[:, -6:, 2]).square().mean() / ((1 - keep ** (2 * torch.arange(1, 7.0))) / (1 - keep ** 2)).mean()
    assert late < 1.25, late                                             # nearly as good as if the new level were known
    # variate 1 reads 50 times as much as before: its gaps are interpolated, and variate 0 does not rely on it any more
    w[:, :, 1] *= 50
    seen[:, size + 20: size + 23, 1] = seen[:, -2:, 1] = False
    out, share = repair(w, starts, seen, calendar), torch.arange(1, 4) / 4
    a, b = w[:, size + 19, 1, None], w[:, size + 23, 1, None]
    assert torch.allclose(out[:, 20:23, 1], a + (b - a) * share, atol=1e-3) and torch.equal(out[:, -2:, 1], w[:, -3, 1, None].expand(-1, 2))
    alone = Repair(size, 3, n_neighbours=0).identify(x[:16000], clock[:16000], calendar, (x[16000:18000], clock[16000:18000]))
    assert torch.allclose(out[:, 10:14, 0], alone(w, starts, seen, calendar)[:, 10:14, 0], atol=1e-4)


def test_model():
    """Selection starts at 0, both back ends agree, and no parameter is left without a gradient."""
    d = leaders(3000)
    t = torch.arange(3000)
    torch.manual_seed(0)
    model = TMamba(96, 48, 4, 24, **SMALL).identify(d[:2400], t[:2400])
    x, t0 = d.unfold(0, 96, 1)[2400:2800:20].transpose(1, 2), t[2400:2800:20]
    y = d.unfold(0, 48, 1)[2496:2896:20].transpose(1, 2)
    model.eval()
    with torch.no_grad():
        for stream in model.streams:
            stream.selective = False
        plain = model(x, t0)
        for stream in model.streams:
            stream.selective = True
        assert torch.equal(plain, model(x, t0))
        known = (plain - y)[:, :5, 1:3].square().mean() / y.square().mean()                             # the leader has shown them
        assert known < 0.2, known
        for stream in model.streams:
            for p in stream.selection.parameters():
                p.add_(0.1 * torch.randn_like(p))
        keep, mamba3.KERNEL = mamba3.KERNEL, None
        closed = model(x, t0)
        mamba3.KERNEL = keep
        assert torch.allclose(closed, model(x, t0), atol=1e-3), (closed - model(x, t0)).abs().max()
    (model(x, t0) - y).abs().mean().backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert not missing, missing


def test_gpu():
    """On a GPU the model is the same function with the same gradients, and the training runs there and reports errors in the same way."""
    if not torch.cuda.is_available():
        return print("no GPU: test_gpu is skipped")
    d, t = leaders(3000), torch.arange(3000)
    torch.manual_seed(0)
    model = TMamba(96, 48, 4, 24, **SMALL).identify(d[:2400], t[:2400])
    for stream in model.streams:                                         # parts that start at zero
        for p in [stream.exchange.size, *stream.selection.parameters()]:
            p.data.add_(0.05 * torch.randn_like(p))
    x, t0, results = d.unfold(0, 96, 1)[2400:2800:20].transpose(1, 2), t[2400:2800:20], []
    for device in ("cpu", "cuda"):
        one = copy.deepcopy(model).to(device).eval()                     # no dropout: the random numbers of the devices differ
        y = one(x.to(device), t0.to(device))
        (y * torch.linspace(-1, 1, y.numel(), device=device).view_as(y)).sum().backward()
        results.append([y.detach().cpu()] + [p.grad.cpu() for p in one.parameters()])
    worst = max((a - b).abs().max().item() / (a.abs().max().item() + 1e-6) for a, b in zip(*results))
    assert worst < 1e-2, worst
    data = Series(d[:2400].numpy(), np.arange(2400), 24, 96, 48, (1680, 1920, 2400))
    model = TMamba(96, 48, 4, 24, **SMALL)
    result = fit(model, data, epochs=2, steps=20, device="cuda", verbose=False)
    mse, mae = evaluate(model.cpu(), data, "test")[:, 0].mean(1).tolist()
    assert abs(mse - result["mse"]) < 1e-3 and abs(mae - result["mae"]) < 1e-3, (mse, mae, result)


def test_constant_window():
    """A sensor that shows the same value for the whole window has an innovation of exactly 0: forecast and gradients stay finite."""
    d = leaders(3000)
    torch.manual_seed(0)
    model = TMamba(96, 48, 4, 24, carry=(False,), **SMALL).identify(d[:2400], torch.arange(2400))
    assert model.streams[0].leadlag.shifted.any()                        # delays are selected by correlations with the window
    x = d[2400:2496][None].repeat(2, 1, 1)
    x[0, :, :3] = 0.5
    y = model(x, torch.tensor([2400, 2400]))
    y.square().mean().backward()
    assert torch.isfinite(y).all() and all(torch.isfinite(p.grad).all() for p in model.parameters())


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
