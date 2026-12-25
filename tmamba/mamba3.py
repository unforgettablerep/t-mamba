"""Mamba-3 mixer (arXiv 2603.15569) that runs on CPU and GPU without extra packages.

Same parameterization as ``mamba_ssm.modules.mamba3.Mamba3`` (SISO, rope_fraction=1):

    state_t = exp(A_t dt_t) R(w_t dt_t) state_{t-1}                       decay + rotation (complex state)
              + dt_t [(1 - l_t) exp(A_t dt_t) R(.) B_{t-1} x_{t-1}        exponential-trapezoidal input: both ends
                      + l_t B_t x_t]                                      of the step enter
    y_t     = C_t state_t + D x_t,      output = y_t * SiLU(z_t)

All of A, B, C, dt, w, l depend on the token (selection).  Two equivalent back ends:

* closed form: the token-to-token kernel of the recurrence (the "SSD dual"), good for GPUs and short sequences;
* mamba3_cpu.cpp: a fused CPU scan with a hand-written adjoint, compiled on first use when g++ is available.
"""
import ctypes
import math
import os
import subprocess

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_kernel():
    """Compile (once) and load the CPU kernel; returns None when that is not possible."""
    if os.environ.get("TMAMBA_NO_CPP"):
        return None
    source, library = os.path.join(HERE, "mamba3_cpu.cpp"), os.path.join(HERE, "_mamba3_cpu.so")
    try:
        if not os.path.exists(library) or os.path.getmtime(library) < os.path.getmtime(source):
            temporary = f"{library}.{os.getpid()}"
            subprocess.run(
                ["g++", "-Ofast", "-march=native", "-fopenmp", "-shared", "-fPIC",
                 "-Wno-psabi", source, "-o", temporary], check=True, capture_output=True)
            os.replace(temporary, library)
        lib = ctypes.CDLL(library)
    except (OSError, subprocess.CalledProcessError):
        return None
    head = [ctypes.c_long] + [ctypes.c_int] * 5 + [ctypes.c_float]
    lib.mixer_fwd.argtypes = head + [ctypes.c_void_p] * 12
    lib.mixer_bwd.argtypes = head + [ctypes.c_void_p] * 22
    return lib


KERNEL = _load_kernel()


def _pointer(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


class _CpuCore(torch.autograd.Function):
    """Everything between the input and the output projection of the mixer, one fused C++ loop per sequence."""

    @staticmethod
    def forward(ctx, dims, p, *params):
        heads, head_dim, d_state, floor = dims
        p = p.float().contiguous()
        params = [t.contiguous() for t in params]
        n_seq, n_tok = p.shape[:2]
        out = torch.empty(n_seq, n_tok, heads * head_dim)
        KERNEL.mixer_fwd(n_seq, n_tok, heads, head_dim, d_state, 1, floor, _pointer(p), *map(_pointer, params), None,
                         _pointer(out), None)
        ctx.saved = (n_seq, n_tok, heads, head_dim, d_state, floor, p, params)
        return out

    @staticmethod
    def backward(ctx, grad):
        n_seq, n_tok, heads, head_dim, d_state, floor, p, params = ctx.saved
        grad = grad.float().contiguous()
        dp, dparams = torch.empty_like(p), [torch.zeros_like(t) for t in params]
        KERNEL.mixer_bwd(n_seq, n_tok, heads, head_dim, d_state, 1, floor, _pointer(p), *map(_pointer, params), None,
                         _pointer(grad), None, _pointer(dp), *map(_pointer, dparams), None)
        return (None, dp, *dparams)


def _rotate(k, angle):
    """k [..., 2m] is read as m complex numbers; each is rotated by angle [..., m]."""
    a, b = k[..., 0::2], k[..., 1::2]
    c, s = angle.cos(), angle.sin()
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


def token_kernel(c, b, adt, dt, trap, speed):
    """Weights with which the recurrence maps token s to token t.

    c, b [M, heads, T, S]; adt = A * dt, dt, trap [M, heads, T]; speed [M, heads, T, S / 2] -> [M, heads, T, T]
    """
    angle = (speed * dt[..., None]).cumsum(-2)
    decay = adt.cumsum(-1)
    size = decay.shape[-1]
    now = trap * dt                                                      # weight of x_t at its own step
    later = F.pad((dt * (1 - trap))[..., 1:], (0, 1))                    # weight of x_t at the start of the next step
    weight = (now + later)[..., None, :].expand(*now.shape, size)
    eye = torch.eye(size, dtype=torch.bool, device=dt.device)
    weight = torch.where(eye, now[..., None, :], weight)
    forget = (decay[..., :, None] - decay[..., None, :]).clamp(max=0).exp().tril()
    return (_rotate(c, angle) @ _rotate(b, angle).transpose(-1, -2)) * forget * weight


class Mamba3Mixer(nn.Module):
    """u [M, T, d_model] -> [M, T, d_model], causal.

    mode: "full"   Mamba-3
          "norot"  real state, no rotation (what Mamba-1/2 can do)
          "static" selection does not look at the data (S4-like)
          "none"   no state at all: a gated layer that sees one token at a time
    """

    def __init__(self, d_model, d_state=16, expand=2, head_dim=16, dt_range=(0.05, 1.0), max_speed=0.95, floor=1e-4,
                 mode="full"):
        super().__init__()
        self.inner = expand * d_model
        self.heads, self.head_dim, self.d_state, self.floor, self.mode = (
            self.inner // head_dim, head_dim, d_state, floor, mode)
        n_modes = d_state // 2
        self.n_modes = n_modes
        self.in_proj = nn.Linear(d_model, 2 * self.inner + 2 * d_state + 3 * self.heads + n_modes, bias=False)
        self.out_proj = nn.Linear(self.inner, d_model, bias=False)
        # Clocks for time series: log-spaced step sizes over the heads, rotation speeds spread over the modes.
        dt = torch.logspace(math.log10(dt_range[0]), math.log10(dt_range[1]), self.heads)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.speed_bias = nn.Parameter(torch.atanh(torch.linspace(0, max_speed, n_modes)))
        self.decay_bias = nn.Parameter(torch.zeros(self.heads))
        self.b_scale, self.c_scale = nn.Parameter(torch.ones(d_state)), nn.Parameter(torch.ones(d_state))
        self.b_bias = nn.Parameter(torch.ones(self.heads, d_state))
        self.c_bias = nn.Parameter(torch.ones(self.heads, d_state))
        self.skip = nn.Parameter(torch.ones(self.heads))

    def forward(self, u):
        p, speed_bias, e = self.in_proj(u), self.speed_bias, self.inner
        if self.mode == "none":
            return self.out_proj(p[..., e:2 * e] * self.skip.repeat_interleave(self.head_dim) * F.silu(p[..., :e]))
        if self.mode == "norot":
            p = torch.cat([p[..., :-self.n_modes], torch.zeros_like(p[..., -self.n_modes:])], -1)
            speed_bias = torch.zeros_like(speed_bias)
        if self.mode == "static":
            p = torch.cat([p[..., :2 * e], torch.zeros_like(p[..., 2 * e:])], -1)
        if KERNEL is not None and u.device.type == "cpu" and self.head_dim % 16 == 0:
            out = _CpuCore.apply((self.heads, self.head_dim, self.d_state, self.floor), p, self.b_scale, self.c_scale,
                                 self.b_bias, self.c_bias, self.dt_bias, self.decay_bias, speed_bias, self.skip)
            return self.out_proj(out)
        return self.out_proj(self._closed_form(p.float(), speed_bias))

    def _closed_form(self, p, speed_bias):
        s, h = self.d_state, self.heads
        z, x, b, c, dt, decay, trap, speed = p.split([self.inner, self.inner, s, s, h, h, h, self.n_modes], -1)

        def direction(t, scale, bias):
            t = t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-5) * scale
            return t[:, None] + bias[:, None]

        x = x.unflatten(-1, (h, self.head_dim)).transpose(1, 2)
        dt = F.softplus(dt + self.dt_bias).transpose(1, 2)
        adt = -F.softplus(decay + self.decay_bias).clamp(min=self.floor).transpose(1, 2) * dt
        speed = (torch.tanh(speed + speed_bias) * math.pi)[:, None].expand(-1, h, -1, -1)
        k = token_kernel(direction(c, self.c_scale, self.c_bias), direction(b, self.b_scale, self.b_bias), adt, dt,
                         trap.sigmoid().transpose(1, 2), speed)
        y = k @ x + self.skip[:, None, None] * x
        return y.transpose(1, 2).flatten(2) * F.silu(z)
