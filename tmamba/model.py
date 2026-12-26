"""T-Mamba: a time-lag aware selective state-space forecaster.  One architecture and one configuration for every data set.

A state-space model has to start its state somewhere.  T-Mamba runs two streams that differ in this one point: the first carries
the state over from the training part, where the calendar of every variate keeps running; the second resets it at the start of the
window.  Each stream learns to forecast on its own, the forecast of the model is their mean, weighted with a belief.  A stream has

    carried state   calendar and level of every variate; they keep running over the forecast origin          carried.py
    lead-lag        the leaders write their state into the running states of their followers, and all
                    variates exchange what they have in common                                               leadlag.py
    free response   what is left, the innovation, continues as the response of a linear system               response.py
    selection       a Mamba-3 scan over [window | horizon] selects responses and adds a correction           selection.py

The first three are linear in the window for a given clock and delay.  They are identified in closed form on the training part
(except for the exchange); then everything is trained by gradient descent.

    x [B, L, N] standardized window, t0 [B] clock of its first row  ->  forecast [B, H, N]
"""
import math

import torch
import torch.nn as nn

from .carried import CarriedState
from .leadlag import Exchange, LeadLag
from .response import Response
from .selection import Selection


class Stream(nn.Module):
    """One forecaster.  carry: the calendar runs on from the training part, otherwise the stream knows the window and the clock only.
    The switches `clocked` ... `floor` are for ablations."""

    def __init__(self, seq_len, pred_len, n_vars, day_len, carry=True, n_day=4, n_week=2, rank=16, saturation=1.0, n_leaders=8, max_lag=48,
                 d_model=32, d_state=8, expand=1, n_layers=1, patch_len=12, n_future=4, n_responses=8, dropout=0.1,
                 clocked=True, exchange=True, leadlag=True, delay=True, selection=True, scan="full", floor=True):
        super().__init__()
        self.seq_len, self.pred_len, self.week = seq_len, pred_len, 7 * day_len
        cycles = [k / day_len for k in range(1, n_day + 1)] + [k / (7 * day_len) for k in range(1, n_week + 1)]
        self.register_buffer("cycles", 2 * math.pi * torch.tensor(cycles), persistent=False)
        self.register_buffer("floor", torch.full((n_vars,), -1e6))
        self.use_floor, self.selective = floor, True
        self.carried = CarriedState(n_vars, seq_len, pred_len, day_len, calendar=carry)
        self.response = Response(seq_len, pred_len, 2 * len(cycles), rank if clocked else 0, saturation)
        self.exchange = Exchange(n_vars, seq_len, pred_len) if exchange else None
        self.leadlag = LeadLag(n_vars, seq_len, pred_len, n_leaders, rank, max_lag, delay=delay) if leadlag else None
        self.selection = Selection(n_vars, seq_len, pred_len, day_len, 2 * len(cycles), self.response.n_in, d_model, d_state, expand,
                                   n_layers, patch_len, n_future, n_responses, dropout, scan) if selection else None

    def clock(self, t0):
        angle = ((t0[:, None] + self.seq_len) % self.week).float() * self.cycles
        return torch.cat([angle.cos(), angle.sin()], -1)                 # [B, C]

    def free(self, z, phi, n=slice(None), shapes=None):
        """innovation z [B, L, .] of the variates n, clock phi -> how it goes on by itself [B, H, .] (shapes: see Response)"""
        relax = self.carried.relax if shapes is None else shapes.T @ self.carried.relax
        return relax[:, n] * z.mean(1, keepdim=True) + self.response(self.response.features(z), phi, shapes)

    def linear(self, z, phi):
        """innovation z [B, L, N], clock phi -> its forecast, as far as the carried state does not contain it [B, H, N], and
        the features of the part that runs free.  The leaders come first, what they do not explain runs free."""
        if self.leadlag is None:
            e = self.response.features(z)
            return self.response(e, phi), e
        seen = z.clamp(-5, 5)
        led, known = self.leadlag(seen, lambda: self.free(seen, phi))
        e = self.response.features(z - known)
        return led + self.response(e, phi) + self.carried.relax * (e[:, -1:] - z.mean(1, keepdim=True)), e

    def forward(self, x, t0, sign=None):
        """sign [B, 1, 1]: the windows are mirrored, x -> -x, and so are the calendar and the floor (for the training)"""
        phi = self.clock(t0)
        y, z, c = self.carried(x, t0, sign)
        ahead, e = self.linear(z, phi)
        y = y + ahead
        if self.exchange is not None:
            y = y + self.exchange(z.clamp(-5, 5))
        if self.selection is not None and self.selective:
            x = x - x.mean(1, keepdim=True)
            most = 5 * x.square().mean(1, keepdim=True).sqrt().clamp(min=1)
            y = y + self.selection(x, c, e.clamp(-most, most), phi)
        y = y if sign is None else y * sign
        leak = 0.05 * (y - self.floor) if self.training else torch.zeros_like(y)
        y = torch.where(y >= self.floor, y, self.floor + leak)           # the state may go below the floor, the observation cannot
        return y if sign is None else y * sign

    def penalty(self, weight):
        """The priors that the identification has chosen stay in force while everything is trained.  weight [H]: of the absolute errors"""
        return self.response.penalty(weight) + (self.leadlag.penalty(weight) if self.leadlag is not None else 0)

    @torch.no_grad()
    def identify(self, x, clock, n_series=1e6, n_blocks=5):
        """x [T, N]: the training part, clock [T].  Everything that is linear, in the order in which the parts act, from evenly
        spaced windows with about `n_series` series altogether."""
        size, total = self.seq_len, self.seq_len + self.pred_len
        low = x.min(0).values                                            # variates that rest at their minimum
        if self.use_floor:
            self.floor.copy_(torch.where(((x - low).abs() < 1e-3).float().mean(0) > 0.02, low, self.floor))
        self.carried.identify(x, clock)
        view, chunk = x.unfold(0, total, 1), min(64, max(4, 8192 // x.shape[1]))

        def windows(starts):
            for s in starts.split(chunk):
                v = view[s].transpose(1, 2)
                y, z, _ = self.carried(v[:, :size], clock[s])
                yield z, self.clock(clock[s]), v[:, size:] - y

        starts = torch.linspace(0, len(view) - 1, min(len(view), int(n_series / x.shape[1]))).long()
        blocks = []                                                      # inside of a block, reaching into the next block
        for part in starts.chunk(n_blocks):
            blocks += [part[part <= part[-1] - total], part[part > part[-1] - total]]
        self.response.identify([((self.response.features(z), phi, y) for z, phi, y in windows(part)) for part in blocks])
        if self.leadlag is None:
            return self

        def left(part):                                                  # what the parts identified so far leave over
            for z, phi, y in windows(part):
                yield z.clamp(-5, 5), y - self.linear(z, phi)[0], phi

        self.leadlag.find_leaders(x - self.carried.at(clock))
        if self.leadlag.delay:
            self.leadlag.find_delays([z.clamp(-5, 5) for z, *_ in windows(starts[::8])])
        self.leadlag.identify([lambda part=part: left(part) for part in blocks], self.free)
        return self

    def found(self):
        """what the identification has found: the share of the variance that the persistent calendar explains, the number of variates
        whose level returns, the strengths of the priors of the free response, and how many variates are driven by own states, by
        leaders and by delayed leaders"""
        out = dict(calendar=round(self.carried.calendar[-1].var(0, unbiased=False).mean().item(), 3),
                   returns=int((self.carried.rate > 0).sum()), prior=[float(f"{v:.4g}") for v in self.response.prior.tolist()])
        if self.leadlag is not None:
            out.update(own=int(self.leadlag.driven[:, 0].sum()), led=int(self.leadlag.driven[:, 1].sum()))
            if self.leadlag.delay:
                out.update(delayed=int(self.leadlag.shifted.sum()))
        return out


class TMamba(nn.Module):
    """The two streams.  The defaults are the configuration of every data set; `carry` (one entry per stream, one or two) and the switches
    of Stream are for ablations."""

    def __init__(self, seq_len, pred_len, n_vars, day_len, carry=(True, False), **options):
        super().__init__()
        self.seq_len, self.pred_len = seq_len, pred_len
        self.streams = nn.ModuleList(Stream(seq_len, pred_len, n_vars, day_len, carry=how, **options) for how in carry)
        self.register_buffer("belief", torch.full((n_vars,), 1 / len(self.streams)))                   # in the first stream, see `weigh`

    def forward(self, x, t0, each=False):
        """each: the forecasts of the streams [streams, B, H, N] instead of their mean"""
        y = torch.stack([stream(x, t0) for stream in self.streams])
        return y if each else self.belief * y[0] + (1 - self.belief) * y[-1]

    def penalty(self, weight):
        return sum(stream.penalty(weight) for stream in self.streams)

    def identify(self, x, clock, **options):
        for stream in self.streams:
            stream.identify(x, clock, **options)
        return self

    @torch.no_grad()
    def weigh(self, blocks):
        """blocks: iterables of (window [B, L, N], clock [B], truth [B, H, N]) from a part that the streams were not fitted to -> how much
        every variate relies on the first stream.  The least squares weight of a variate counts as far as it differs from the weight of
        all variates by more than it scatters between the blocks (empirical Bayes, a random effects model)."""
        if len(self.streams) == 1:
            return self
        sums = []
        for block in blocks:
            total = 0
            for x, t, y in block:
                first, second = self(x, t, each=True).double()
                gap = first - second
                total = total + torch.stack([gap.square().sum((0, 1)), (gap * (y - second)).sum((0, 1))])
            sums.append(total)
        power, cross = torch.stack(sums, 1)                              # [blocks, N] each
        size = power.sum(0).clamp(min=1e-9)
        own = (cross.sum(0) / size).clamp(0, 1)
        noise = len(sums) * ((cross - own * power).var(0) + 1e-12) / size ** 2                          # variance of the own weights
        spread = noise.new_tensor(1e-4)
        for _ in range(50):                                              # common weight, variance of the true weights around it
            count = 1 / (spread + noise)
            common = (count * own).sum() / count.sum()
            spread = ((count ** 2 * ((own - common) ** 2 - noise)).sum() / (count ** 2).sum()).clamp(min=1e-4)
        self.belief.copy_(common + (own - common) * spread / (spread + noise))
        return self

    def found(self):
        return self.streams[0].found()
