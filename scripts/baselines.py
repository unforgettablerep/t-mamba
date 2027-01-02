"""Trains the baselines of the efficiency, robustness and case studies with the windows and the errors of tmamba.

The model classes are not part of this repository.  They are loaded from local copies of the official code:

    --code      a folder with src/model/{S_Mamba,iTransformer,TimeMixer,PatchTST,DLinear}.py and src/layers (the layout of the
                Time-Series-Library with the package name src)
    --olinear   a clone of github.com/jackyue1994/OLinear
    --cmamba    a clone of github.com/zclzcl0223/CMamba

    python scripts/baselines.py OLinear --data ETTm1 --pred_len 96 --data_dir dataset --olinear ../OLinear --out runs.jsonl --save w.pt

Every model keeps its own loss, learning rate, schedule and early stopping, CMamba also the mixing of channels while it is trained.
OLinear-raw is OLinear without its normalization, for the air pressure, whose level carries information.  The Mamba layers of S-Mamba are
those of the official package mamba_ssm with its CUDA kernel on a GPU.  On the CPU, where this package does not run, they are those of this
file: the same parameters, start values and results, with a compiled scan (mamba1_cpu.cpp).  Weights fit both.  CMamba has layers of its own.
Their scan is done by the same two kernels, which find the same numbers as its PyTorch operators, faster and with less memory.

DLinear and DLinear-raw are no longer part of the comparison, but can still be trained.  DLinear gets windows with mean 0 and standard
deviation 1, as the other models give them to themselves.  DLinear-raw is the official one, without this normalization.
"""
import argparse
import contextlib
import copy
import ctypes
import datetime
import importlib
import io
import json
import math
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tmamba.data import load                                             # noqa: E402
from tmamba.model import TMamba                                          # noqa: E402

NAMES = ("T-Mamba", "OLinear", "S-Mamba", "CMamba", "iTransformer", "TimeMixer", "PatchTST", "OLinear-raw", "DLinear", "DLinear-raw")
START = dict(ETTh1="2016-07-01 00:00", ETTh2="2016-07-01 00:00", ETTm1="2016-07-01 00:00", ETTm2="2016-07-01 00:00", Weather="2020-01-01 00:10",
             ECL="2016-07-01 02:00", Traffic="2016-07-01 02:00", Exchange="1990-01-01 00:00")          # date of the first row
WHERE = dict(code="", olinear="", cmamba="", cache="", device="cpu")     # local copies of the official code; folder for the bases of OLinear


# ---------------------------------------------------------------------------------------------------------------- Mamba-1 on the CPU
def _kernel():
    source, library = os.path.join(HERE, "mamba1_cpu.cpp"), os.path.join(HERE, "_mamba1_cpu.so")
    if not os.path.exists(library) or os.path.getmtime(library) < os.path.getmtime(source):
        temporary = f"{library}.{os.getpid()}"
        try:
            subprocess.run(["g++", "-Ofast", "-march=native", "-fopenmp", "-shared", "-fPIC", "-Wno-psabi", source, "-o", temporary], check=True)
        except (OSError, subprocess.CalledProcessError):                 # no compiler: PyTorch operators do the scan
            return None
        os.replace(temporary, library)
    lib = ctypes.CDLL(library)
    lib.scan_fwd.argtypes = [ctypes.c_long] + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
    lib.scan_bwd.argtypes = [ctypes.c_long] + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 11
    return lib


def _pointers(tensors):
    return [ctypes.c_void_p(t.data_ptr()) for t in tensors]


class Scan(torch.autograd.Function):
    """u, dt [B, L, D], A [S, D], B, C [B, L, S] -> y [B, L, D]"""

    @staticmethod
    def forward(ctx, *inputs):
        inputs = [t.contiguous() for t in inputs]
        y, dims = torch.empty_like(inputs[0]), (*inputs[0].shape, inputs[2].shape[0])
        KERNEL.scan_fwd(*dims, *_pointers([*inputs, y]))
        ctx.saved = dims, inputs
        return y

    @staticmethod
    def backward(ctx, grad):
        dims, inputs = ctx.saved
        out = [torch.zeros_like(t) for t in inputs]
        KERNEL.scan_bwd(*dims, *_pointers([*inputs, grad.contiguous(), *out]))
        return tuple(out)


def plain_scan(u, dt, a, b, c):
    """the same with PyTorch operators only, as the reference implementation of the official code"""
    decay, drive = torch.exp(dt[:, :, None] * a), (dt * u)[:, :, None] * b[..., None]                  # [B, L, S, D]
    x, y = torch.zeros_like(drive[:, 0]), []
    for e, d, w in zip(decay.unbind(1), drive.unbind(1), c.unbind(1)):
        x = e * x + d
        y.append((w[:, None] @ x)[:, 0])
    return torch.stack(y, 1)


class Mamba(nn.Module):
    """h [B, L, d_model] -> [B, L, d_model]"""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_range=(0.001, 0.1), floor=1e-4):
        super().__init__()
        inner, self.rank, self.d_state = expand * d_model, math.ceil(d_model / 16), d_state
        self.in_proj = nn.Linear(d_model, 2 * inner, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, d_conv, groups=inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(inner, self.rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.rank, inner)
        nn.init.uniform_(self.dt_proj.weight, -self.rank ** -0.5, self.rank ** -0.5)
        low, high = map(math.log, dt_range)
        dt = torch.exp(torch.rand(inner) * (high - low) + low).clamp(min=floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, d_model, bias=False)

    def forward(self, h):
        x, z = self.in_proj(h).chunk(2, -1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., : h.shape[1]]).transpose(1, 2)
        dt, b, c = self.x_proj(x).split([self.rank, self.d_state, self.d_state], -1)
        scan = plain_scan if KERNEL is None or h.is_cuda else Scan.apply
        y = scan(x, F.softplus(self.dt_proj(dt)), -torch.exp(self.A_log).T, b, c) + self.D * x
        return self.out_proj(y * F.silu(z))


KERNEL = None if os.environ.get("TMAMBA_NO_CPP") else _kernel()


def mamba_ssm():
    """what the code of S-Mamba imports as mamba_ssm: on a GPU the official package, on the CPU or if it is missing the layer of this file"""
    if WHERE["device"].startswith("cuda"):
        try:
            importlib.import_module("selective_scan_cuda")               # its compiled kernel, the reason for using it
            return importlib.import_module("mamba_ssm")
        except ImportError as e:
            return types.SimpleNamespace(Mamba=Mamba, missing=str(e))
    return types.SimpleNamespace(Mamba=Mamba)


def compiled_scan():
    """-> the scan as a function with the arguments of `plain_scan`: on a GPU the kernel of the official package, on the CPU the one of this file; None if it is missing"""
    if not WHERE["device"].startswith("cuda"):
        return KERNEL and Scan.apply
    if hasattr(mamba_ssm(), "missing"):
        return None
    kernel = importlib.import_module("mamba_ssm.ops.selective_scan_interface").selective_scan_fn

    def scan(u, dt, a, b, c):                                            # its time axis is the last one
        u, dt, b, c = (v.transpose(1, 2).contiguous() for v in (u, dt, b, c))
        return kernel(u, dt, a.T.contiguous(), b, c).transpose(1, 2)
    return scan


# ------------------------------------------------------------------------------------------------------------------------ the models
class Marks(nn.Module):
    """time features of the usual loader: minute of the hour (data finer than hourly), hour, day of the week, of the month, of the year"""

    def __init__(self, name, data):
        super().__init__()
        first, minutes, rows = datetime.datetime.strptime(START[name], "%Y-%m-%d %H:%M"), 1440 // data.day_len, []
        for k in range(int(data.clock[-1]) + data.seq_len + data.pred_len + 1):
            d = first + datetime.timedelta(minutes=minutes * k)
            rows.append([d.minute / 59 - 0.5, d.hour / 23 - 0.5, d.weekday() / 6 - 0.5, (d.day - 1) / 30 - 0.5, (d.timetuple().tm_yday - 1) / 365 - 0.5][minutes >= 60:])
        self.register_buffer("table", torch.tensor(rows), persistent=False)
        self.seq_len = data.seq_len

    def forward(self, t0):
        return self.table[t0[:, None] + torch.arange(self.seq_len, device=t0.device)]


class Baseline(nn.Module):
    """the interface of T-Mamba: window [B, L, N], clock of its first row [B] -> forecast [B, H, N].  With `normalize` the model gets windows with mean 0 and standard deviation 1"""

    def __init__(self, net, marks=None, normalize=False):
        super().__init__()
        self.net, self.marks, self.normalize = net, marks, normalize

    def forward(self, x, t0):
        if self.normalize:
            mean, std = x.mean(1, keepdim=True), (x.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            x = (x - mean) / std
        y = self.net(x, None if self.marks is None else self.marks(t0), None, None)
        y = y[0] if isinstance(y, tuple) else y
        return y * std + mean if self.normalize else y


def basis(data, size, name):
    """The orthogonal basis of OLinear: eigenvectors of the temporal correlation of the training part, mean of the variates (one per row)"""
    path = os.path.join(WHERE["cache"] or os.path.join(HERE, "_bases"), f"{name}_{size}.npy")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        x, parts = data.x[: data.n_train].double().numpy(), []
        for column in x.T:
            c = np.cov(np.lib.stride_tricks.sliding_window_view(column, size).T)
            if (c.diagonal() >= 1e-4).all():
                parts.append(c / c.diagonal())
        mean = np.mean(parts, 0)
        q = np.linalg.eigh((mean + mean.T) / 2)[1][:, ::-1].T.astype("float32")
        np.save(f"{path}.{os.getpid()}.npy", q)
        os.replace(f"{path}.{os.getpid()}.npy", path)
    return path


def borrow(folder, packages, *names):
    """-> the modules `names` from a folder with the code of others.  Its own `packages` are forgotten afterwards, because their names are too common,
    and what it imports for plots only and is missing here is replaced by mocks"""
    from unittest.mock import MagicMock
    mocks = []

    def forget():
        for k in [k for k in sys.modules if k.split(".")[0] in packages]:
            del sys.modules[k]
    sys.path.insert(0, folder)
    try:
        while True:
            forget()
            try:
                return [importlib.import_module(n) for n in names]
            except ModuleNotFoundError as e:
                if e.name.split(".")[0] in packages:
                    raise
                sys.modules[e.name] = MagicMock()
                mocks.append(e.name)
    finally:
        forget()
        for k in mocks:
            del sys.modules[k]
        sys.path.remove(folder)


class Unchanged(nn.Module):
    """in place of a normalization"""

    def forward(self, x, *_, **__):
        return x


def olinear(data, name, raw=False, **options):
    net, = borrow(WHERE["olinear"], ("model", "layers", "utils"), "model.OLinear")
    c = types.SimpleNamespace(seq_len=data.seq_len, pred_len=data.pred_len, enc_in=data.n_vars, d_ff=options["d_model"], embed_size=16, activation="gelu",
                              Q_chan_indep=0, q_mat_file=basis(data, data.seq_len, name), q_out_mat_file=basis(data, data.pred_len, name), Q_MAT_file="",
                              Q_OUT_MAT_file="", root_path="", temp_patch_len=16, temp_stride=8, CKA_flag=0, **options)
    model = net.Model(c)
    for key in ("Q_mat", "Q_out_mat"):                                   # its code puts them on the first GPU of the machine, whatever the device is; as buffers they follow the model
        model.register_buffer(key, model.__dict__.pop(key).cpu(), persistent=False)
    if raw:
        model.revin_layer = Unchanged()
    model.forward = (lambda f: lambda x, *_: f(x))(model.forward)
    return Baseline(model)


def cmamba(data, **options):
    net, encoder = borrow(WHERE["cmamba"], ("models", "layers"), "models.CMamba", "layers.CMambaEncoder")
    scan = compiled_scan()
    if scan:                                                             # its parallel scan in PyTorch operators finds the same numbers, but needs several times the time and the memory
        encoder.MambaBlock.selective_scan = lambda self, x, dt, a, b, c, d: scan(x, dt, a.T.expand(-1, x.shape[-1]), b, c) + d * x
    c = types.SimpleNamespace(task_name="long_term_forecast", seq_len=data.seq_len, pred_len=data.pred_len, enc_in=data.n_vars, c_out=data.n_vars, d_model=128, d_ff=128, d_state=16,
                              dt_rank=32, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4, bias=True, pscan=True, gddmlp=True, avg=True, max=True,
                              head_dropout=options["dropout"], **options)
    with contextlib.redirect_stdout(io.StringIO()):                      # it prints a line for every layer
        return Baseline(net.Model(c))


def recipe(name, data, data_name, large=None):
    """-> (options of the model, options of its training).  OLinear and CMamba: their official scripts.  The others: one setting, not tuned, with other layers, learning rate and batch size above 100 variables"""
    large = data.n_vars > 100 if large is None else large                # three layers there
    k = {96: 0, 192: 1, 336: 2, 720: 3}.get(data.pred_len, 0)
    train = dict(lr=1e-4, batch=16 if large else 32, epochs=10, patience=3, schedule="half", loss="mse")
    if name == "iTransformer":
        return dict(d_model=256, d_ff=512, e_layers=3 if large else 2, n_heads=8, dropout=0.1), dict(train, lr=5e-4 if large else 1e-4)
    if name == "S-Mamba":
        return dict(d_model=256, d_ff=512, e_layers=3 if large else 2, d_state=32 if large else 2, dropout=0.1), dict(train, lr=5e-4 if large else 5e-5)
    if name == "PatchTST":
        return (dict(d_model=128, d_ff=256, e_layers=3 if large else 2, n_heads=16 if large else 8, dropout=0.2, fc_dropout=0.2, head_dropout=0.0),
                dict(train, schedule="onecycle", rise=0.2 if large else 0.4))
    if name == "TimeMixer":
        return dict(d_model=16, d_ff=32, e_layers=2, dropout=0.1), dict(train, lr=1e-2)
    if name in ("DLinear", "DLinear-raw"):
        return dict(revin=0), dict(train, lr=1e-3)                       # revin: for copies of the class that can normalize the windows themselves
    if name in ("OLinear", "OLinear-raw"):                               # its scripts: width, layers, learning rate and dropout by data set and horizon
        width, layers, lr, dropout = {"ETTm1": (512, 2, 1e-4, (0.1, 0.1, 0.1, 0.2)[k]), "ETTm2": (512, 1, 1e-4, (0.2, 0.2, 0.2, 0.3)[k]),
                                      "Weather": (512, 2, 1e-3, 0.0), "Exchange": ((256, 128, 256, 256)[k], 2, 1e-4, 0.0),
                                      "NOAA": (256, 2, 5e-4, 0.1)}.get(data_name, (512, 3, 5e-4, 0.0))                     # NOAA is not among its data sets
        train.update(lr=lr, loss="weighted l1", batch=(64, 32, 64, 32)[k] if data_name == "Exchange" else 32, epochs={"Exchange": 1, "NOAA": 10}.get(data_name, 30),
                     patience=8 if data_name.startswith("ETT") else 5, schedule={"Weather": "slow", "ECL": "cosine", "Traffic": "cosine"}.get(data_name, "half"))
        return dict(d_model=width, e_layers=layers, dropout=dropout), train
    if name == "CMamba":                                                 # its scripts: layers, dropout, learning rate and mixing by data set and horizon.  They have none for
        known = "ETTh1" if data_name == "Exchange" else data_name         # Exchange: of its settings for the four ETT sets, that of ETTh1 has the lowest validation error there
        layers, dropout, lr, mixing = {"ETTh1": ((3, 2, 3, 3)[k], 0.1, 5e-4, 1.0), "ETTh2": ((4, 4, 3, 3)[k], 0.1, (1e-4, 1e-4, 5e-4, 1e-4)[k], (1.0, 1.0, 3.0, 3.0)[k]),
                                       "ETTm1": (4, 0.0, (5e-4, 5e-4, 1e-3, 1e-3)[k], 1.0), "ETTm2": ((4, 4, 3, 3)[k], (0.0, 0.0, 0.1, 0.0)[k], (1e-3, 1e-3, 1e-3, 1e-4)[k], 1.0),
                                       "Weather": (3, 0.0, (1e-3, 1e-4, 1e-3, 1e-4)[k], 0.1), "ECL": (5, 0.0, (1e-3, 1e-3, 5e-4, 5e-4)[k], 1.0),
                                       "Traffic": (4, 0.0, (1e-3, 2e-3, 2e-3, 2e-3)[k], (4.0, 1.0, 3.0, 1.0)[k])}[known]
        train.update(lr=lr, loss="l1", batch=8 if data_name in ("ECL", "Traffic") else 64, epochs=100, patience=5 if data_name == "Traffic" else 3, schedule="slow", mixing=mixing)
        return dict(e_layers=layers, dropout=dropout, reduction={"ECL": 4, "Traffic": 8}.get(data_name, 2)), train
    raise KeyError(name)


def build(name, data, data_name, large=None, **change):
    """one of NAMES for a tmamba.data.Series"""
    if name == "T-Mamba":
        return TMamba(data.seq_len, data.pred_len, data.n_vars, data.day_len, **change)
    options = dict(recipe(name, data, data_name, large)[0], **change)
    if name.startswith("OLinear"):
        return olinear(data, data_name, raw=name == "OLinear-raw", **options)
    if name == "CMamba":
        return cmamba(data, **options)
    if "mamba_ssm" not in sys.modules:                                   # before the first model: importing one of them may import all
        sys.modules["mamba_ssm"] = mamba_ssm()
    if name == "S-Mamba" and hasattr(sys.modules["mamba_ssm"], "missing"):
        print("S-Mamba runs without the CUDA kernel of mamba_ssm:", sys.modules["mamba_ssm"].missing, "\nIts errors are valid, but its time and memory are those of a loop of PyTorch operators", file=sys.stderr, flush=True)
    sys.modules.setdefault("reformer_pytorch", types.SimpleNamespace(LSHSelfAttention=None))           # imported there, but not used here
    if WHERE["code"] not in sys.path:
        sys.path.append(WHERE["code"])
    common = dict(seq_len=data.seq_len, pred_len=data.pred_len, label_len=0, enc_in=data.n_vars, dec_in=data.n_vars, c_out=data.n_vars, embed="timeF",
                  freq="t" if data.day_len > 24 else "h", factor=1, output_attention=False, use_norm=1, class_strategy="projection", activation="gelu", revin=1,
                  affine=0, individual=False, moving_avg=25, patch_len=16, stride=8, padding_patch="end", decomposition=0, kernel_size=25, down_sampling_layers=3,
                  down_sampling_window=2, down_sampling_method="avg", channel_independence=1, decomp_method="moving_avg", use_future_temporal_feature=0)
    net = importlib.import_module("src.model." + name.replace("-raw", "").replace("-", "_")).Model(types.SimpleNamespace(**dict(common, **options)))
    dated = name in ("iTransformer", "S-Mamba", "TimeMixer") and data_name in START                    # the others have no time stamps
    return Baseline(net, Marks(data_name, data) if dated else None, normalize=name == "DLinear")


# ---------------------------------------------------------------------------------------------------------------------- the training
def windows(data, starts, device="cpu"):
    """-> which windows, their batch"""
    size = min(64, max(1, int(2e7 / data.n_vars / data.pred_len)), 64 * 96 // data.seq_len)
    for some in np.array_split(starts, max(1, len(starts) // size)):
        yield some, *data.batch(some, device)


@torch.no_grad()
def errors(model, data, starts, loss=None, device="cpu"):
    """-> MSE, MAE and `loss` of the windows (every window counts, also those of an incomplete last batch)"""
    model.eval()
    total = np.zeros(3)
    for some, x, y, t in windows(data, starts, device):
        e = model(x, t) - y
        total += [e.square().mean((1, 2)).double().sum().item(), e.abs().mean((1, 2)).double().sum().item(), len(some) * loss(e).item() if loss else 0]
    model.train()
    return total / len(starts)


def objective(plan, horizon, device="cpu"):
    """-> the loss of a forecast as a function of its error [B, H, N]"""
    weight = torch.arange(1, horizon + 1, device=device).float().rsqrt()[:, None]
    return {"mse": lambda e: e.square().mean(), "l1": lambda e: e.abs().mean(), "weighted l1": lambda e: (e.abs() * weight).mean()}[plan["loss"]]


def mixed(x, y, size):
    """the Channel Mixup of CMamba: every variate gets a random multiple of another one, the same in the window and in the future"""
    other, part = torch.randperm(x.shape[2], device=x.device), size * torch.randn(len(x), 1, x.shape[2], device=x.device)
    return x + part * x[:, :, other], y + part * y[:, :, other]


def gradient(model, loss, x, t, y, parts=1):
    """The gradient of the mean loss of a batch.  A batch that does not fit into the memory of the GPU (PatchTST with long windows) is split
    into more parts; only batch normalization notices the difference -> number of parts"""
    while True:
        try:
            for some in zip(x.chunk(parts), t.chunk(parts), y.chunk(parts)):
                (loss(model(*some[:2]) - some[2]) * (len(some[0]) / len(x))).backward()
            return parts
        except torch.cuda.OutOfMemoryError:
            if parts >= len(x):
                raise
        model.zero_grad()                                                # not in the except block, where the exception keeps the tensors alive
        torch.cuda.empty_cache()
        parts *= 2


def train(name, data, data_name, seed=0, checkpoint="", device="cpu", **change):
    """-> trained model, record.  With `checkpoint` the state is saved after every epoch, and an interrupted run goes on from there."""
    torch.manual_seed(seed)
    model, plan, rng = build(name, data, data_name).to(device), dict(recipe(name, data, data_name)[1], **change), np.random.default_rng(seed)
    optimizer, starts, size, epochs = torch.optim.Adam(model.parameters(), lr=plan["lr"]), data.starts["train"], plan["batch"], plan["epochs"]
    steps = min(plan.get("steps", len(starts)), len(starts) // size)
    one = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=plan["lr"], epochs=epochs, steps_per_epoch=steps, pct_start=plan["rise"]) if plan["schedule"] == "onecycle" else None
    rate = {"half": lambda e: 0.5 ** max(e - 2, 0), "slow": lambda e: 0.9 ** max(e - 4, 0), "cosine": lambda e: 0.5 * (1 + math.cos(math.pi * max(e - 1, 0) / epochs))}.get(plan["schedule"])
    loss = objective(plan, data.pred_len, device)
    stride = max(1, math.ceil(len(data.starts["val"]) * data.n_vars / 2e5))                            # as for T-Mamba
    best, epoch, bad, spent, begin, parts = (math.inf, 0, None), 0, 0, 0.0, time.time(), 1
    if checkpoint and os.path.exists(checkpoint):
        c = torch.load(checkpoint, weights_only=False, map_location=device)
        model.load_state_dict(c["model"]), optimizer.load_state_dict(c["optimizer"]), torch.set_rng_state(c["torch"].cpu()), one and one.load_state_dict(c["one"])
        best, epoch, bad, spent, rng.bit_generator.state = c["best"], c["epoch"], c["bad"], c["spent"], c["numpy"]
        print("resumed after epoch", epoch, flush=True)
    while epoch < epochs and bad < plan["patience"]:
        epoch += 1
        if rate:
            optimizer.param_groups[0]["lr"] = plan["lr"] * rate(epoch)
        order = rng.permutation(starts)[: steps * size]
        for k in range(steps):
            x, y, t = data.batch(order[k * size: (k + 1) * size], device)
            if "mixing" in plan:
                x, y = mixed(x, y, plan["mixing"])
            optimizer.zero_grad()
            parts = gradient(model, loss, x, t, y, parts)
            optimizer.step()
            one and one.step()
        error = errors(model, data, data.starts["val"][::stride], loss, device)[2]
        best, bad = ((error, epoch, copy.deepcopy(model.state_dict())), 0) if error < best[0] else (best, bad + 1)
        print(f"{name} {data_name}:{data.pred_len} seed {seed} epoch {epoch}: validation {error:.4f} [{spent + time.time() - begin:.0f} s]", flush=True)
        if checkpoint:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), best=best, epoch=epoch, bad=bad, spent=spent + time.time() - begin, torch=torch.get_rng_state(),
                            numpy=rng.bit_generator.state, one=one and one.state_dict()), checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)
    model.load_state_dict(best[2])
    mse, mae, _ = errors(model, data, data.starts["test"], device=device)
    return model, dict(model=name, data=data_name, n_vars=data.n_vars, seq_len=data.seq_len, pred_len=data.pred_len, seed=seed, mse=round(mse, 4), mae=round(mae, 4), val=round(best[0], 4),
                       epoch=best[1], epochs=epoch, steps=epoch * steps, batch=size, **(dict(parts=parts) if parts > 1 else {}), params=sum(p.numel() for p in model.parameters() if p.grad is not None), seconds=round(spent + time.time() - begin))


def places(parser):
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--code", default="", help="folder with src/model and src/layers of the baselines")
    parser.add_argument("--olinear", default="", help="clone of the official OLinear repository")
    parser.add_argument("--cmamba", default="", help="clone of the official CMamba repository")
    parser.add_argument("--cache", default="", help="folder for the bases of OLinear")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cpu")


def prepare(args):
    WHERE.update(code=args.code, olinear=args.olinear, cmamba=args.cmamba, cache=args.cache, device=args.device)
    torch.set_num_threads(args.threads)
    torch.set_flush_denormal(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=NAMES[1:])
    parser.add_argument("--data", required=True)
    parser.add_argument("--pred_len", type=int, required=True)
    parser.add_argument("--seq_len", type=int, default=96, help="length of the window; the settings of the model stay the same")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plan", default="", help='changes the training, e.g. "epochs=5"')
    parser.add_argument("--out", default="", help="append the result to this file; nothing is done if it is there already")
    parser.add_argument("--save", default="", help="write the weights to this file")
    parser.add_argument("--checkpoint", default="", help="file for the state after every epoch")
    places(parser)
    args = parser.parse_args()
    prepare(args)
    if args.out and os.path.exists(args.out):
        with open(args.out) as f:
            if any((r["model"], r["data"], r["seq_len"], r["pred_len"], r["seed"]) == (args.model, args.data, args.seq_len, args.pred_len, args.seed) for r in map(json.loads, f)):
                return print("skipped", args.model, args.data, args.seq_len, args.pred_len, args.seed)
    data = load(args.data, args.data_dir, args.seq_len, args.pred_len)
    change = {k: float(v) if "." in v or "e" in v else int(v) for k, v in (item.split("=") for item in args.plan.split(";") if item)}
    model, record = train(args.model, data, args.data, args.seed, args.checkpoint, args.device, **change)
    print(json.dumps(record))
    if args.save:
        torch.save(model.state_dict(), args.save)
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(record) + "\n")
    if args.checkpoint and os.path.exists(args.checkpoint):
        os.remove(args.checkpoint)


if __name__ == "__main__":
    main()
