"""The carried state: calendar, level and the same season of the year before, for every variate.

Calendar and level are states of a linear system that keep running over the forecast origin.  They are identified in closed form
on the training part and always out of sample: what was fitted to the first blocks of the training part has to forecast the next
block.  A calendar that does not persist gets the gain 0, a level that never returns gets the decay 0.  This one rule holds
for every variate of every data set; series without a calendar or with drifting levels need no switch.

If the training part is longer than a year, the state also remembers how the series differed from its calendar in the same season
of the year before (`remember`).  This memory is a table of the training part; it is never updated with later values.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CarriedState(nn.Module):
    """calendar   c_n(t) = Re sum_k c_kn exp(i w_k t),  w_k = 2 pi k / week      modes that rotate and never decay
    level      l_n(t + h) = exp(-rate_n h / L) l_n(t)                           a mode that decays and never rotates

    The level is the distance between the mean of the window and the mean of the calendar.  What the calendar does not
    explain is the innovation z.  It contains the level only as far as the level returns within the horizon: a level that
    stays where it is (rate 0) belongs to the reference point of the series and carries no information.
    """

    def __init__(self, n_vars, seq_len, pred_len, day_len, n_harmonics=84, n_blocks=5, ridge=1e-3, resolve=2.0,
                 calendar=True):
        super().__init__()
        week = 7 * day_len
        k = torch.arange(1, n_harmonics + 1)
        k = k[2 * k <= week]                                             # up to the Nyquist frequency
        angle = 2 * math.pi * torch.arange(week)[:, None] * k / week
        self.week, self.seq_len, self.pred_len = week, seq_len, pred_len
        self.n_blocks, self.ridge, self.resolve, self.use_calendar = n_blocks, ridge, resolve, calendar
        self.register_buffer("modes", torch.cat([angle.cos(), angle.sin()], 1), persistent=False)      # [week, 2 K]
        # Cross-fitting: calendar k is fitted without block k of the training part, the last one to the whole training
        # part.  A training window sees a calendar that does not know this window, exactly as a test window does.
        self.register_buffer("calendar", torch.zeros(n_blocks + 1, week, n_vars))
        self.register_buffer("ends", torch.zeros(n_blocks, dtype=torch.long))                          # clock at the ends of the blocks
        self.register_buffer("persistence", torch.zeros(2 * len(k), n_vars))                           # of every mode, 0 .. 1
        self.tune = nn.Parameter(torch.zeros(2 * len(k), n_vars))        # what training adds to the modes that persist
        self.gain = nn.Parameter(torch.ones(n_vars))                     # amplitude that is expected before the window is seen
        self.trust = nn.Parameter(torch.zeros(n_vars))                   # how much this expectation counts
        self.register_buffer("rate", torch.zeros(n_vars))                # decay of the level
        self.register_buffer("relax", torch.ones(pred_len, n_vars))      # how the level in the innovation goes on, 1 -> 0
        self.register_buffer("range", torch.ones(n_vars))                # largest level of the training part
        self.register_buffer("steps", torch.arange(1, pred_len + 1)[:, None] / seq_len)
        self.year = 52 * week                                            # so many steps ago it was the same day of the week and the same season
        self.register_buffer("memory", torch.zeros(0, n_vars))           # [clock, N] what did not follow the calendar a year before, or empty
        self.register_buffer("recall", torch.zeros(pred_len))            # how much of it returns, see `remember`

    def forward(self, x, t0, sign=None):
        """window x [B, L, N], clock of its first row t0 [B], sign [B, 1, 1] of mirrored windows
        -> forecast of the carried state y [B, H, N], innovation z [B, L, N], calendar c [B, L + H, N]"""
        size = self.seq_len
        t = t0[:, None] + torch.arange(size + self.pred_len, device=x.device)
        c = self.at(t) + (self.modes @ (self.persistence * self.tune))[t % self.week]
        c = c if sign is None else c * sign
        mean, base = x.mean(1, keepdim=True), c[:, :size].mean(1, keepdim=True)
        x, c, level = x - mean, c - base, mean - base
        c = c * self.amplitude(x, c[:, :size], F.softplus(5 * self.trust) / 5)
        inside = (2 - level.abs() / self.range).clamp(0, 1)              # a level beyond the training part has moved for good
        back = inside * (1 - torch.exp(-self.rate * self.steps)) * level                               # the way back [B, H, N]
        last = self.last_year(t0)
        if last is not None:
            c = torch.cat([c[:, :size], c[:, size:] + self.recall[:, None] * (last if sign is None else last * sign)], 1)
        return mean + c[:, size:] - back, x - c[:, :size] + back[:, -1:], c

    def _load_from_state_dict(self, state, prefix, *args):
        if prefix + "memory" in state:                                   # its length depends on the training part
            self.memory = self.memory.new_empty(state[prefix + "memory"].shape)
        super()._load_from_state_dict(state, prefix, *args)

    def last_year(self, t0):
        """clock of the windows [B] -> what followed a year before, relative to the window a year before [B, H, N]; 0 without a memory"""
        if not len(self.memory):
            return None
        t = t0[:, None] + torch.arange(self.seq_len + self.pred_len, device=t0.device)
        m = self.memory[t.clamp(max=len(self.memory) - 1)] * ((t0 >= self.year) & (t[:, -1] < len(self.memory)))[:, None, None]
        return m[:, self.seq_len:] - m[:, : self.seq_len].mean(1, keepdim=True)

    @torch.no_grad()
    def remember(self, x, t, weeks=4):
        """x [T, N]: the training part, t [T]: its clock.  Same week of the previous year: the weighted mean over this week and the `weeks` before
        and after it, all of them long past, of the distance between the series and its calendar."""
        if t[-1] < self.year + self.seq_len + self.pred_len:             # no window of the training part has a memory
            return False
        size = int(t[-1]) + 1
        rest, seen = x.new_zeros(size, x.shape[1]), x.new_zeros(size, 1)
        rest[t], seen[t] = x - self.calendar[-1][t % self.week], 1.0
        total, count = x.new_zeros(size + self.year, x.shape[1]), x.new_zeros(size + self.year, 1)
        for k in range(-weeks, weeks + 1):
            shift = self.year + k * self.week
            some, weight = slice(shift, min(size + shift, len(total))), weeks + 1 - abs(k)
            total[some] += weight * rest[: some.stop - some.start]
            count[some] += weight * seen[: some.stop - some.start]
        self.memory = total / count.clamp(min=1)
        return True

    def at(self, t):
        """clock t [...] -> calendar [..., N]"""
        return self.calendar[torch.bucketize(t, self.ends, right=True), t % self.week]

    def amplitude(self, x, c, trust):
        """The window corrects the expected amplitude of the calendar: posterior mean of a Gaussian model."""
        return ((x * c).mean(1, keepdim=True) + trust * self.gain) / (c.square().mean(1, keepdim=True) + trust)

    # identification -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def identify(self, x, t, n_windows=2000):
        """x [T, N]: the training part, t [T]: its clock"""
        b = torch.cat([self.modes[t % self.week], torch.ones(len(t), 1)], 1)
        cut = torch.linspace(0, len(x), self.n_blocks + 1).long().tolist()
        blocks = [slice(i, j) for i, j in zip(cut[:-1], cut[1:])]
        gram, load = torch.stack([b[s].T @ b[s] for s in blocks]), torch.stack([b[s].T @ x[s] for s in blocks])

        def fit(some):                                                   # ridge regression on some of the blocks
            some = list(some)
            prior = self.ridge * gram[some, -1, -1].sum() * torch.eye(b.shape[1])
            return torch.linalg.solve(gram[some].sum(0) + prior, load[some].sum(0))                    # [2 K + 1, N]

        later = range(1, self.n_blocks)
        before, alone = [fit(range(k)) for k in later], [fit([k]) for k in later]
        inner = lambda u, v: (u * v)[:-1].unflatten(0, (2, -1)).sum(0)   # cos and sin of a mode belong together
        keep = self._persistence(torch.stack([inner(u, v) for u, v in zip(before, alone)]), torch.stack([inner(u, u) for u in before]))
        keep = keep.repeat(2, 1) * self.use_calendar
        self.persistence.copy_(keep)
        for k in range(self.n_blocks):
            self.calendar[k] = self.modes @ (keep * fit(j for j in range(self.n_blocks) if j != k)[:-1])
        self.calendar[-1] = self.modes @ (keep * fit(range(self.n_blocks))[:-1])
        self.ends.copy_(torch.stack([t[s.stop - 1] + 1 for s in blocks]))

        # windows of block k, seen with the calendar of the blocks before k
        size, total = self.seq_len, self.seq_len + self.pred_len
        amplitudes, rates, largest = [], [], torch.zeros(x.shape[1])
        for coef, s in zip(before, blocks[1:]):
            if s.stop - s.start <= total:
                continue
            c, v = self.modes[t[s] % self.week] @ (keep * coef[:-1]), x[s] - coef[-1]
            load, power = 0, 0
            for start in torch.linspace(0, len(v) - total, n_windows // len(later)).long().split(100):
                w, m = v.unfold(0, total, 1)[start], c.unfold(0, total, 1)[start]                      # [windows, N, L + H]
                level = (w - m)[..., :size].mean(-1, keepdim=True)
                load, power = load + (level * (w - m)[..., size:]).sum(0), power + level.square().sum((0, 2))
                largest = torch.maximum(largest, level.abs().amax((0, 2)))
                halves = [(u - u.mean(-1, keepdim=True)) for h in (slice(0, size), slice(size, None)) for u in (w[..., h], m[..., h])]
                amplitudes.append(torch.stack([(halves[0] * halves[1]).mean(-1), halves[1].square().mean(-1),
                                               (halves[2] * halves[3]).mean(-1), halves[3].square().mean(-1)]))
            rates.append(self._decay(load / (power[:, None] + 1e-6), len(v)))
        if rates:
            self._observer(*torch.cat(amplitudes, 1))
            self.rate.copy_(torch.stack(rates).min(0).values)            # the level has to return in every block
            keep = torch.exp(-self.rate * self.steps)
            self.relax.copy_(torch.where(self.rate > 0, (keep - keep[-1:]) / (1 - keep[-1:]).clamp(min=1e-6), 1.0))
            self.range.copy_(largest)

    def _persistence(self, cross, power):
        """Regression of the coefficient of a mode in a block on its coefficient in the blocks before it, 0 .. 1; cross, power
        [blocks, K, N]: products of the two and of the latter with itself.  The slope of a single mode of a single variate is noisy.  It is
        drawn towards the common slope of its group (harmonics of the day, all other modes) as far as the slopes of the group do
        not scatter more than their noise explains (empirical Bayes, a random effects model)."""
        total, base = cross.sum(0), power.sum(0).clamp(min=1e-9)
        slope, keep = total / base, torch.zeros_like(total)
        daily = torch.arange(1, len(slope) + 1) % 7 == 0
        for group in (daily, ~daily):
            if not group.any():
                continue
            new = ((cross - slope * power)[:, group].square() / power[:, group].clamp(min=1e-9)).sum(0) / (len(cross) - 1)
            noise = new.mean(0, keepdim=True) * new.mean(1, keepdim=True) / new.mean().clamp(min=1e-12) / base[group]
            common, spread = total[group].sum() / base[group].sum(), noise.new_tensor(1e-2)
            for _ in range(100):                                         # common slope, variance of the true slopes around it
                count = 1 / (spread + noise)
                common = (count * slope[group]).sum() / count.sum()
                spread = ((count ** 2 * ((slope[group] - common) ** 2 - noise)).sum() / (count ** 2).sum()).clamp(min=1e-5)
            keep[group] = common + (slope[group] - common) * spread / (spread + noise)
        return keep.clamp(0, 1)

    def _decay(self, kept, n):
        """kept [N, H]: regression of the innovation after h steps on the level of the window -> rate of the decay, 0 for a decay
        that cannot be told from a drift.  A decay rate that is observed for the time T has the standard error sqrt(2 rate / T);
        the rate has to be `resolve` standard errors away from 0, for two of them the block contains eight time constants."""
        rate = torch.cat([torch.zeros(1), torch.logspace(-2, 3, 501)])
        error = (torch.exp(-rate[:, None] * self.steps[:, 0])[:, :, None] - kept.T).square().sum(1)     # [rates, N]
        best = rate[error.argmin(0)]
        return torch.where(best * n / self.seq_len >= 2 * self.resolve ** 2, best, 0.0)

    def _observer(self, past, power, ahead, power_ahead):
        """[windows, N] each.  Gain: amplitude of the calendar in the horizons, at most the one that was seen before.  Trust: the
        weight of this gain against the amplitude in the window that forecasts the horizons best."""
        gain = (ahead.sum(0) / (power_ahead.sum(0) + 1e-6)).clamp(0, 1)
        trust = torch.logspace(-3, 3, 61)[:, None] * (power.mean(0) + 1e-6)
        error = torch.stack([(power_ahead * (ahead / (power_ahead + 1e-6) - (past + v * gain) / (power + v)).square()).sum(0) for v in trust])
        trust = trust.gather(0, error.argmin(0, keepdim=True))[0]
        self.gain.copy_(gain)
        self.trust.copy_(torch.where(trust > 4, trust, torch.log(torch.expm1((5 * trust).clamp(1e-4, 20))) / 5))
