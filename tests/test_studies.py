"""Self checks of the scripts for the efficiency, robustness and case studies (less than a minute on a CPU):  python tests/test_studies.py"""
import copy
import functools
import os
import sys
import types
from unittest import mock

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..")]
import baselines
from case_study import parts
from efficiency import shares
from robustness import disturbance, evaluate, fill, passed_on
from tmamba import TMamba
from tmamba.data import Series

torch.set_num_threads(1)


def test_mamba1():
    """The compiled scan of Mamba-1 and the one of PyTorch operators are the same function with the same gradients."""
    if baselines.KERNEL is None:
        return print("no C++ kernel (switched off): the PyTorch operators are used everywhere")
    for d_model, d_state, length, d_conv, expand in ((32, 2, 26, 2, 1), (16, 16, 40, 4, 2)):
        torch.manual_seed(0)
        layer, results = baselines.Mamba(d_model, d_state, d_conv, expand), []
        u = torch.randn(3, length, d_model)
        for kernel in (baselines.KERNEL, None):
            keep, baselines.KERNEL = baselines.KERNEL, kernel
            v = u.clone().requires_grad_()
            y = layer(v)
            layer.zero_grad()
            (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
            results.append([y.detach(), v.grad] + [p.grad.clone() for p in layer.parameters()])
            baselines.KERNEL = keep
        worst = max((a - b).abs().max().item() / b.abs().max().item() for a, b in zip(*results))
        assert worst < 1e-5, worst


def test_mamba_package():
    """S-Mamba gets the layers of the official package on a GPU if they are installed with their kernel, otherwise those of this repository."""
    official = types.SimpleNamespace(Mamba=object)
    for device, package, kernel, expected in (("cpu", official, official, baselines.Mamba), ("cuda", None, None, baselines.Mamba),
                                              ("cuda", official, None, baselines.Mamba), ("cuda:1", official, official, object)):
        with mock.patch.dict(sys.modules, mamba_ssm=package, selective_scan_cuda=kernel), mock.patch.dict(baselines.WHERE, device=device):
            found = baselines.mamba_ssm()
            assert found.Mamba is expected and hasattr(found, "missing") == (device == "cuda"), (device, package, kernel)


def test_official_mamba():
    """The layer of baselines.py and the one of the official package are the same function with the same parameters."""
    try:
        import selective_scan_cuda                                       # noqa: F401
        from mamba_ssm import Mamba
    except ImportError as e:
        return print(f"test_official_mamba is skipped: {e}")
    if not torch.cuda.is_available():
        return print("no GPU: test_official_mamba is skipped")
    for d_model, d_state, length in ((32, 2, 26), (256, 32, 321)):
        torch.manual_seed(0)
        own, results = baselines.Mamba(d_model, d_state, 2, 1), []
        u = torch.randn(3, length, d_model)
        for layer, device in ((own, "cpu"), (Mamba(d_model, d_state=d_state, d_conv=2, expand=1), "cuda")):
            layer.load_state_dict(own.state_dict())
            y = layer.to(device)(u.to(device))
            (y * torch.linspace(-1, 1, y.numel(), device=device).view_as(y)).sum().backward()
            results.append([y.detach().cpu()] + [p.grad.cpu() for _, p in sorted(layer.named_parameters())])
        worst = max((a - b).abs().max().item() / a.abs().max().item() for a, b in zip(*results))
        assert worst < 1e-2, (d_model, d_state, worst)


def test_compiled_scan():
    """The scan that CMamba gets is the one of PyTorch operators with the same gradients, on the CPU and, if there is the official package with its kernel, on a GPU."""
    devices = ["cpu"]
    try:
        import selective_scan_cuda                                       # noqa: F401
        import mamba_ssm                                                 # noqa: F401
        devices += ["cuda"] * torch.cuda.is_available()
    except ImportError:
        pass
    torch.manual_seed(0)
    u, dt, b, c = (torch.randn(5, 12, n) for n in (32, 32, 16, 16))
    a = -torch.arange(1.0, 17)[:, None].expand(-1, 32)
    for device in devices:
        with mock.patch.dict(baselines.WHERE, device=device):
            scan = baselines.compiled_scan()
        if scan is None:
            print("no C++ kernel: test_compiled_scan is skipped")
            continue
        results = []
        for way in (scan, baselines.plain_scan):
            inputs = [v.to(device).clone().requires_grad_() for v in (u, dt.abs() / 9, a, b, c)]
            y = way(*inputs)
            (y * torch.linspace(-1, 1, y.numel(), device=device).view_as(y)).sum().backward()
            results.append([y.detach()] + [v.grad for v in inputs])
        worst = max((p - q).abs().max().item() / q.abs().max().item() for p, q in zip(*results))
        assert worst < (1e-5 if device == "cpu" else 1e-2), (device, worst)
    official = types.ModuleType("mamba_ssm.ops.selective_scan_interface")                              # the axes that the official kernel wants: time is the last one
    official.selective_scan_fn = lambda u, dt, a, b, c: baselines.plain_scan(*(v.transpose(1, 2) for v in (u, dt)), a.T, *(v.transpose(1, 2) for v in (b, c))).transpose(1, 2)
    package = types.SimpleNamespace(Mamba=object)
    with mock.patch.dict(sys.modules, {"mamba_ssm": package, "selective_scan_cuda": package, official.__name__: official}), mock.patch.dict(baselines.WHERE, device="cuda"):
        assert torch.allclose(baselines.compiled_scan()(u, dt.abs() / 9, a, b, c), baselines.plain_scan(u, dt.abs() / 9, a, b, c), atol=1e-6)
    with mock.patch.dict(sys.modules, mamba_ssm=None), mock.patch.dict(baselines.WHERE, device="cuda"):
        assert baselines.compiled_scan() is None                         # then CMamba keeps its own


def test_mixing():
    """Channel Mixup adds the same multiple of the same other variate to the window and to the future of a variate, another multiple in every window."""
    torch.manual_seed(0)
    z = torch.randn(64, 30, 5)
    x, y = baselines.mixed(z[:, :20], z[:, 20:], 0.5)
    added = torch.cat([x, y], 1) - z
    other = [max(range(5), key=lambda k: torch.nn.functional.cosine_similarity(added[0, :, n], z[0, :, k], 0).abs()) for n in range(5)]
    part = (added * z[:, :, other]).sum(1) / z[:, :, other].square().sum(1)
    assert sorted(other) == list(range(5)) and torch.allclose(added, part[:, None] * z[:, :, other], atol=1e-5) and abs(part.std() - 0.5) < 0.1


def test_normalized_windows():
    """DLinear gets windows with mean 0 and standard deviation 1, so its forecast follows the level and the scale of a window; without the option the model sees the window as it is."""
    seen = []

    class Net(torch.nn.Module):
        def forward(self, x, *_):
            seen.append(x)
            return x[:, -24:] ** 2, None

    x = torch.randn(2, 96, 3, generator=torch.Generator().manual_seed(0))
    model = baselines.Baseline(Net(), normalize=True)
    assert torch.allclose(model(5 * x + 2, None), 5 * model(x, None) + 2, atol=1e-3)
    assert all(v.mean(1).abs().max() < 1e-5 and (v.std(1, unbiased=False) - 1).abs().max() < 1e-3 for v in seen)
    assert torch.equal(baselines.Baseline(Net())(x, None), x[:, -24:] ** 2)


def test_split_batch():
    """A batch that does not fit into the memory of the GPU is split until it fits, with the same gradient."""
    class Full(torch.nn.Linear):
        def forward(self, x, t):
            if len(x) > room:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return super().forward(x)
    model, loss, x, y = Full(5, 3), lambda e: e.abs().mean(), torch.randn(16, 5), torch.randn(16, 3)
    found = []
    for room, expected in ((16, 1), (4, 4)):
        model.zero_grad()
        assert baselines.gradient(model, loss, x, x[:, 0], y) == expected
        found.append(model.weight.grad.clone())
    assert torch.allclose(*found, atol=1e-6)
    room = 0
    try:
        baselines.gradient(model, loss, x, x[:, 0], y)
    except torch.cuda.OutOfMemoryError:                                  # not even a single window fits: an error, not an endless loop
        return
    raise AssertionError


def test_disturbances():
    """Every model sees the same disturbance, missing values are replaced by the last one before them, never by a later one if there is an earlier one."""
    for kind, level in (("noise", 0.2), ("missing", 0.3), ("spikes", 0.02)):
        (add, gone), again = disturbance(kind, level, (5000, 4)), disturbance(kind, level, (5000, 4))
        assert all(a is b is None or torch.equal(a, b) for a, b in zip((add, gone), again))
        if kind == "noise":
            assert abs(add.std() - level) < 0.01 * level + 1e-3 and gone is None
        else:
            changed = gone if add is None else add != 0
            assert abs(changed.float().mean() - level) < 0.1 * level, (kind, changed.float().mean())
            assert add is None or set(add.unique().tolist()) == {-5.0, 0.0, 5.0}
    x = torch.arange(6.0)[None, :, None].repeat(1, 1, 3)
    gone = torch.tensor([[0, 1, 1], [1, 1, 1], [1, 0, 1], [0, 0, 1], [0, 1, 1], [1, 0, 1]], dtype=torch.bool)[None]
    assert fill(x, gone)[0].T.tolist() == [[0, 0, 0, 3, 4, 4], [2, 2, 2, 3, 3, 5], [0] * 6]


def test_errors():
    """Errors on disturbed windows: those of the variates average to the one of the data set, and both are those of the forecast that repeats the disturbed last value."""
    data = Series(np.random.default_rng(0).standard_normal((900, 3)).cumsum(0), np.arange(900), 24, 96, 48, (500, 650, 900))
    add, _ = disturbance("noise", 0.5, tuple(data.x.shape))
    model = lambda x, t: x[:, -1:].expand(-1, 48, -1)
    whole, each = (evaluate(model, data, add, each=flag) for flag in (False, True))
    assert whole.shape == (2,) and each.shape == (2, 3) and np.allclose(each.mean(1), whole, rtol=1e-5)
    last = [s + 95 for s in data.starts["test"]]
    e = torch.stack([data.x[k + 1: k + 49] - data.x[k] - add[k] for k in last])
    assert np.allclose(whole, [e.square().mean(), e.abs().mean()], rtol=1e-5)


@functools.lru_cache(None)
def example():
    """-> a small T-Mamba in which every part does something, and the series it was identified on"""
    torch.manual_seed(0)
    t = torch.arange(3000)
    x = torch.sin(2 * np.pi * t / 24)[:, None] + torch.randn(3000, 4).cumsum(0) * 0.02 + 0.2 * torch.randn(3000, 4)
    x[5:, 1] += 0.8 * (x[:-5, 0] - torch.sin(2 * np.pi * t[:-5] / 24))
    model = TMamba(96, 48, 4, 24, d_state=4, d_model=32).identify(x[:2400], t[:2400]).eval()
    for stream in model.streams:                                         # parts that start at zero
        torch.nn.init.normal_(stream.exchange.size, 0, 0.1)
        for p in stream.selection.parameters():
            p.data.add_(0.02 * torch.randn_like(p))
    model.belief.copy_(torch.linspace(0, 1, 4)) if isinstance(model.belief, torch.Tensor) and model.belief.numel() == 4 else None
    return model, x


def test_parts():
    """The parts of a forecast add up to the forecast."""
    model, x = example()
    window, clock = torch.stack([x[s: s + 96] for s in (2400, 2500)]), torch.tensor([2400, 2500])
    with torch.no_grad():
        terms, y = parts(model, window, clock), model(window, clock)
    assert set(terms) == {"level", "calendar", "free response", "relations", "selection"} and all(v.abs().max() > 1e-3 for v in terms.values())
    assert (sum(terms.values()) - y).abs().max() < 1e-4


def test_shares():
    """The times of the parts of a forecast add up to at most the time of the forecast, and measuring them does not change it."""
    model, x = example()
    model, window, clock, out = copy.deepcopy(model), torch.stack([x[s: s + 96] for s in (2400, 2500)]), torch.tensor([2400, 2500]), []
    with torch.no_grad():
        y = model(window, clock)
        spent = shares(model, lambda k: out.append(model(window, clock)), 3)
    assert set(spent) == {"all", "carried state", "free response", "leaders", "exchange", "selection", "scan"} and all(v > 0 for v in spent.values())
    assert sum(v for k, v in spent.items() if k != "all") < 1.01 * spent["all"] and all(torch.equal(v, y) for v in out)


def test_passed_on():
    """What the parts pass on of a disturbance adds up to the mean squared change of the forecast of every variate."""
    model, x = example()
    data = Series(x.numpy(), np.arange(3000), 24, 96, 48, (2000, 2400, 3000))
    add, _ = disturbance("noise", 0.5, tuple(data.x.shape))
    shares = passed_on(model, data, add)
    change = 0
    with torch.no_grad():
        for s in data.starts["test"]:
            window, clock = data.x[None, s: s + 96], torch.as_tensor(data.clock[s: s + 1])
            change = change + (model(window + add[None, s: s + 96], clock) - model(window, clock)).square().mean((0, 1))
    assert set(shares) == {"level", "calendar", "free response", "relations", "selection"}
    assert np.allclose(sum(shares.values()), (change / len(data.starts["test"])).numpy(), rtol=1e-3)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
