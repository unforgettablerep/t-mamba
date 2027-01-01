"""Self checks of scripts/relations.py, the lead-lag study with the models of others (a few seconds on a CPU):  python tests/test_relations.py"""
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "scripts"), os.path.join(HERE, "..")]
import baselines
import relations
from tmamba.data import Series

torch.set_num_threads(1)
L, H, LAG = 96, 48, 9


def example(n=4000):
    """variate 1 is the mirrored variate 0, 9 steps later; variate 2 is on its own"""
    z = np.random.default_rng(0).standard_normal((n + LAG, 2))
    return Series(np.stack([z[LAG:, 0], -z[:n, 0], z[:n, 1]], 1), np.arange(n), 24, L, H, (2800, 3200, n))


def test_leaders():
    """The features of a follower continue its window: beyond the forecast origin they are its true future for as many steps as the delay is long, and nothing afterwards."""
    data = example()
    starts = data.starts["test"][::50]
    x, y, _ = data.batch(starts)
    leaders = relations.Leaders(data.x[: data.n_train], H)
    for part in leaders(x)[:, 1].unflatten(-1, (2, 2, L + H)).unbind(1):                               # with the delays of the training part, with those of the window
        forecast, size = part.unbind(1)
        assert (forecast[:, LAG:L] - x[:, LAG:, 1]).abs().max() < 0.1 and (forecast[:, L: L + LAG] - y[:, :LAG, 1]).abs().max() < 0.1
        assert size[:, L: L + LAG].min() > 0.9 and size[:, L + LAG:].max() < 0.5                       # what is left there comes from the variate without a relation
    delay, leader = np.full((len(data.x), 3), LAG), np.array([-1, 0, -1])
    forecast, size = relations.TrueLeaders(data, delay, leader, H)(x, torch.as_tensor(starts)).unflatten(-1, (2, L + H)).unbind(2)
    assert torch.allclose(forecast[:, 1, L: L + LAG], 0.95 * y[:, :LAG, 1], atol=0.05) and forecast[:, 1, L + LAG:].abs().max() == 0
    assert forecast[:, [0, 2]].abs().max() == size[:, [0, 2]].max() == 0


def test_correlation():
    """The correlation inside a window is Pearson's, over the steps that both windows have."""
    data = example()
    leaders, x = relations.Leaders(data.x[: data.n_train], H), data.x[None, 3000: 3000 + L]
    r = leaders.correlation(x)[0]
    for n in range(3):
        for k, j in enumerate(leaders.candidates[n].tolist()):
            for lag in (1, LAG, 48):
                assert abs(r[n, k, lag - 1] - np.corrcoef(x[0, lag:, n], x[0, : L - lag, j])[0, 1]) < 1e-4


def test_steered():
    """The layer with features of the leaders starts as the layer without them, and they reach its output and get gradients."""
    torch.manual_seed(0)
    plain, h, r = baselines.Mamba(16, 4, 2, 1), torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    layer = relations.Steered(16, d_state=4, d_conv=2, expand=1)
    layer.load_state_dict(plain.state_dict(), strict=False)
    layer.features = r
    assert torch.equal(layer(h), plain(h))
    layer(h).square().sum().backward()
    assert layer.extra.weight.grad.abs().max() > 0
    torch.nn.init.normal_(layer.extra.weight)
    assert (layer(h) - plain(h)).abs().max() > 1e-3


def test_regression():
    """Waves are exact linear functions of their window, so the vector autoregression has no error."""
    t = np.arange(3000)
    data = Series(np.stack([np.sin(t / 5), np.sin(t / 7) + np.cos(t / 11)], 1), t, 24, L, H, (2000, 2400, 3000))
    assert max(relations.regression(data, [0, 1])) < 1e-3


def test_runs():
    """every run has its own name; on the air pressure nobody knows the true delays"""
    for model, number in (("host", 176), ("LightMTS", 32), ("VAR", 13)):
        found = list(relations.runs(relations.argparse.Namespace(model=model, data=["fixed", "drift", "NOAA"], places=[], pred_len=[], seeds=[])))
        assert len(found) == len({str(r) for r in found}) == number, (model, len(found))
        assert not any(r["data"] == "NOAA" and "true" in r.get("place", "") for r in found)


def test_borrow():
    """Code of others is imported from its folder, missing packages become mocks, and nothing of it stays behind."""
    with tempfile.TemporaryDirectory() as folder:
        for name, text in (("borrowed_model/net.py", "import not_installed.plots as plots\nfrom borrowed_layers import parts\nvalue = parts.value + 1\n"),
                           ("borrowed_layers/parts.py", "value = 41\n"), ("borrowed_model/broken.py", "import borrowed_layers.missing\n")):
            os.makedirs(os.path.dirname(os.path.join(folder, name)), exist_ok=True)
            with open(os.path.join(folder, name), "w") as f:
                f.write(text)
        before, path = set(sys.modules), list(sys.path)
        net, = baselines.borrow(folder, ("borrowed_model", "borrowed_layers"), "borrowed_model.net")
        assert net.value == 42
        try:
            baselines.borrow(folder, ("borrowed_model", "borrowed_layers"), "borrowed_model.broken")
            raise AssertionError("a missing module of its own must not become a mock")
        except ModuleNotFoundError:
            pass
        assert set(sys.modules) - before <= {"unittest.mock"} and sys.path == path


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name)
