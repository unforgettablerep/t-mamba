"""The nonlinear part: a Mamba-3 scan that decides how every variate responds after the forecast origin."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba3 import Mamba3Mixer


class Block(nn.Module):
    """Variate coupling (who drives whom), then the Mamba-3 scan along time (how the state evolves)."""

    def __init__(self, n_vars, d_model, d_state, expand, dropout, scan):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.weight = nn.Parameter(torch.eye(n_vars) + torch.randn(n_vars, n_vars))
        self.value, self.out = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.scan = Mamba3Mixer(d_model, d_state, expand, mode=scan)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):                                                # [B, N, tokens, d]
        b, n, t, d = h.shape
        a = self.dropout(F.normalize(F.softplus(self.weight), p=1, dim=-1))                             # rows sum to 1
        h = h + self.dropout(self.out((a @ self.value(self.norm1(h)).reshape(b, n, t * d)).reshape(b, n, t, d)))
        return h + self.dropout(self.scan(self.norm2(h).flatten(0, 1)).view_as(h))


class Trunk(nn.Module):
    """Tokens of every variate: [patches of the window | segments of the horizon].  The scan runs over the forecast origin
    into the horizon, where the only input is the carried state; its states at the horizon segments are the output."""

    def __init__(self, n_vars, seq_len, pred_len, n_clock, d_model, d_state, expand, n_layers, patch_len, n_future, dropout, scan):
        super().__init__()
        self.patch_len, self.n_past, self.seg_len = patch_len, seq_len // patch_len, math.ceil(pred_len / n_future)
        self.n_seg = math.ceil(pred_len / self.seg_len)
        self.embed_past = nn.Linear(2 * patch_len, d_model)
        self.embed_window = nn.Linear(2 * seq_len, d_model)
        self.embed_future = nn.Linear(self.seg_len, d_model)
        self.embed_clock = nn.Linear(n_clock, d_model)
        self.position = nn.Parameter(torch.randn(self.n_past + self.n_seg, d_model) * 0.02)
        self.identity = nn.Parameter(torch.randn(n_vars, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList(Block(n_vars, d_model, d_state, expand, dropout, scan) for _ in range(n_layers))
        self.norm, self.dropout = nn.LayerNorm(d_model), nn.Dropout(dropout)

    def forward(self, x, c, clock):
        """window x [B, N, L], carried state c [B, N, L + H], clock features [B, n_clock] -> [B, N, segments, d]"""
        b, n, size = x.shape
        past = torch.cat([v.reshape(b, n, self.n_past, self.patch_len) for v in (x, c[..., :size])], -1)
        rest = self.n_seg * self.seg_len - (c.shape[-1] - size)
        future = self.embed_future(F.pad(c[..., size:], (0, rest)).reshape(b, n, self.n_seg, self.seg_len))
        future = future + self.embed_window(torch.cat([x, c[..., :size]], -1))[:, :, None]
        h = torch.cat([self.embed_past(past), future], 2) + self.position + self.identity + self.embed_clock(clock)[:, None, None]
        for block in self.blocks:
            h = block(h)
        return self.dropout(self.norm(h))[:, :, self.n_past:]


class FreeModes(nn.Module):
    """What a state does without input: damped rotating modes exp(-h / tau_k) cos(w_k h - phase_k), k = 1 .. M."""

    def __init__(self, pred_len, day_len, n_decay=6, n_day=4):
        super().__init__()
        day = torch.arange(1, n_day + 1).repeat_interleave(4)
        speed = torch.cat([torch.zeros(n_decay), 2 * math.pi * day / day_len])
        phase = torch.cat([torch.zeros(n_decay), torch.tensor([0.0, 0.5, 0.0, 0.5]).repeat(n_day) * math.pi])
        tau = torch.cat([torch.logspace(math.log10(2.0), math.log10(4.0 * pred_len), n_decay),
                         torch.tensor([0.5, 0.5, 8.0, 8.0]).repeat(n_day) * day_len])
        keep = speed <= math.pi                                          # up to the Nyquist frequency
        self.log_tau, self.speed = nn.Parameter(tau[keep].log()), nn.Parameter(speed[keep])
        self.register_buffer("phase", phase[keep])
        self.register_buffer("steps", torch.arange(1, pred_len + 1).float()[:, None])

    def forward(self):                                                   # [H, M]
        return torch.exp(-self.steps * torch.exp(-self.log_tau)) * torch.cos(self.steps * self.speed - self.phase)


class Selection(nn.Module):
    """y_n(h) = sum_k a_nk(h) g(h) . R_k e_n + correction_n(h),     a = tanh(linear map of the scan)

    R_k are `n_responses` free responses of the innovation, shared by all variates and written in damped rotating modes g(h).
    The scan sees window, calendar and clock of all variates and selects the responses for every segment of the horizon.
    """

    def __init__(self, n_vars, seq_len, pred_len, day_len, n_clock, n_in, d_model, d_state, expand, n_layers, patch_len, n_future,
                 n_responses, dropout, scan, min_var=0.01):
        super().__init__()
        self.seq_len, self.pred_len, self.min_var = seq_len, pred_len, min_var
        self.trunk = Trunk(n_vars, seq_len, pred_len, n_clock, d_model, d_state, expand, n_layers, patch_len, n_future, dropout, scan)
        self.modes = FreeModes(pred_len, day_len)
        self.responses = nn.Parameter(torch.randn(n_responses, len(self.modes.speed), n_in) * 0.01)
        self.choice, self.correct = nn.Linear(d_model, n_responses), nn.Linear(d_model, self.trunk.seg_len)
        for layer in (self.choice, self.correct):                        # at the start the selection adds nothing
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, c, e, phi):
        """window without its mean x [B, L, N], calendar c [B, L + H, N], features of the innovation e [B, F, N], clock phi"""
        std = (x.square().mean(1) + self.min_var).sqrt()[..., None]      # [B, N, 1]
        h = self.trunk(x.transpose(1, 2) / std, c.transpose(1, 2) / std, phi)                          # [B, N, segments, d]
        states = torch.einsum("kmf,bfn->bnkm", self.responses, e)        # at the origin, one per response
        states = torch.tanh(self.choice(h)) @ states                     # what is selected for every segment [B, N, segments, M]
        seg, rest = self.trunk.seg_len, h.shape[2] * self.trunk.seg_len - self.pred_len
        modes = F.pad(self.modes(), (0, 0, 0, rest)).unflatten(0, (-1, seg))                           # [segments, steps, M]
        y = torch.einsum("bnsm,shm->bnsh", states, modes) + self.correct(h) * std[..., None]
        return y.flatten(2)[..., : self.pred_len].transpose(1, 2)
