"""Windows with missing entries: repair the window, keep the forecaster.

For a forecaster that is linear in its window the law of iterated expectations says: the best forecast from what was observed is the
forecast of the window in which every missing entry is replaced by its conditional mean.  No retraining, no mask as an additional input,
and a complete window stays as it is.  The conditional mean has a closed form in the second moments of the training part:

    r = x - calendar,   r_missing = S[missing, observed] S[observed, observed]^-1 r_observed

S contains the lag covariances of the variate and of its nearest neighbours.  Gaps, single values, late arrival, different delays of the
variates and variates that are out of order are one and the same formula; only the set of observed entries differs.

A sensor that has been recalibrated or replaced no longer follows the training part, and its old statistics would pull the fills to the old
values.  So a variate is checked before it is repaired: if what was observed is farther from the calendar than `limit` standard deviations (root
mean square), its gaps are interpolated, which is the conditional mean for a random walk, and no other variate relies on it.
"""
import torch
import torch.nn as nn


def interpolate(x, seen):
    """x, seen [M, T] -> straight lines between the observed values, constant before the first and after the last one"""
    end = x.shape[1]
    step = torch.arange(end, device=x.device).expand_as(x)
    before = torch.where(seen, step, -1).cummax(1).values
    after = torch.where(seen, step, end).flip(1).cummin(1).values.flip(1)
    a, b = torch.where(before < 0, after, before), torch.where(after == end, before, after)
    share = torch.where(b > a, (step - a) / (b - a).clamp(min=1), 0.0)
    return x.gather(1, a) * (1 - share) + x.gather(1, b) * share


class Repair(nn.Module):
    """One configuration for every data set.

    history       so many steps before the window may help, but only those of the variate itself (default: the length of the window)
    n_neighbours  most correlated variates that help, inside of the window
    shrink        covariances between different variates are less certain than those within a variate: they are multiplied by 1 - shrink
    ridge         variance of the noise of single values
    limit         a variate that is farther from its calendar than so many standard deviations has left the statistics of the training part
    LEVELS        candidates for the variance by which the level of a variate moves after the training part, in addition to how it moved
                  within it.  Every variate takes the one that repairs hidden gaps of later data best, see `_choose_level`
    """
    LEVELS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)

    def __init__(self, seq_len, n_vars, n_neighbours=7, history=None, shrink=0.3, ridge=1e-3, limit=3.0):
        super().__init__()
        near, history = 1 + min(n_neighbours, n_vars - 1), seq_len if history is None else history
        size = history + seq_len
        self.seq_len, self.size, self.shrink, self.ridge, self.limit = seq_len, size, shrink, ridge, limit
        self.register_buffer("near", torch.zeros(n_vars, near, dtype=torch.long))                      # the variate itself comes first
        self.register_buffer("cov", torch.zeros(n_vars, near, near, 2 * size - 1))                     # E r_i(t) r_j(t + lag), lag = 1 - size .. size - 1
        self.register_buffer("level", torch.zeros(n_vars))
        step = torch.arange(size)
        self.register_buffer("lag", step[None, :] - step[:, None] + size - 1, persistent=False)
        self.register_buffer("useful", torch.ones(near, size, dtype=torch.bool), persistent=False)
        self.useful[1:, :history] = False

    @torch.no_grad()
    def identify(self, x, clock, calendar, later=None):
        """x [T, N]: the training part, clock [T]; calendar: function clock [...] -> values [..., N] that are expected at this time;
        later: (series [T', N], clock [T']) of the validation part, for the choice of the level variance (default: 0)"""
        r = (x - calendar(clock)).double()
        length, n = len(r), self.size
        r0 = r - r.mean(0)
        power = r0.square().sum(0).sqrt() + 1e-9
        corr = (r0.T @ r0 / power[:, None] / power).abs().fill_diagonal_(2)
        self.near.copy_(corr.sort(dim=1, descending=True, stable=True).indices[:, : self.near.shape[1]])
        wave = torch.fft.rfft(r.T, n=2 * length)
        lags = torch.arange(1 - n, n, device=x.device)
        scale = torch.full((self.near.shape[1],) * 2, 1 - self.shrink, device=x.device).fill_diagonal_(1)
        for i, near in enumerate(self.near):
            some = wave[near]
            cov = torch.fft.irfft(some[:, None].conj() * some[None], n=2 * length)
            self.cov[i] = torch.cat([cov[..., 1 - n:], cov[..., :n]], -1) / (length - lags.abs()) * scale[..., None]
        if later is not None:
            self._choose_level(torch.cat([r[1 - n:], (later[0] - calendar(later[1])).double()]))
        return self

    def _choose_level(self, r, n_windows=400):
        """r [T', N]: later data without the calendar.  Hides the last L/8, L/4, L/2 and L values of its windows and repairs them"""
        n, eye = self.size, self.ridge * torch.eye(self.size, dtype=r.dtype, device=r.device)
        starts = torch.linspace(0, len(r) - n, min(n_windows, len(r) - n + 1)).long().to(r.device)
        for some in torch.arange(r.shape[1], device=r.device).split(32):
            w = r[starts[:, None] + torch.arange(n, device=r.device)][..., some].permute(2, 0, 1)      # [N, windows, n]
            own, error = self.cov[some, 0, 0][:, self.lag].double() + eye, []
            for level in self.LEVELS:
                s = own + level
                error.append(sum((w[..., n - g:] - w[..., : n - g] @ torch.linalg.solve(s[:, : n - g, : n - g], s[:, : n - g, n - g:])).square().mean((1, 2))
                                 for g in (self.seq_len // 8, self.seq_len // 4, self.seq_len // 2, self.seq_len)))
            self.level[some] = torch.tensor(self.LEVELS, device=r.device)[torch.stack(error).argmin(0)]

    def strange(self, r, seen):
        """r [B, size, N]: deviations from the calendar, 0 where nothing was observed -> [B, N], True if the variate has left its statistics"""
        power = self.cov[:, 0, 0, self.size - 1].double() + self.level
        return r.square().sum(1) > self.limit ** 2 * power * seen.sum(1)

    def moments(self, i):
        """second moments of [variate i and its neighbours, history and window each], flattened"""
        level = torch.diag(self.level[self.near[i]]).repeat_interleave(self.size, 0).repeat_interleave(self.size, 1)
        s = self.cov[i][:, :, self.lag].transpose(1, 2).flatten(2).flatten(0, 1).double() + level
        return s + self.ridge * torch.eye(len(s), dtype=s.dtype, device=s.device)

    def weights(self, s, o, u):
        """missing entries u from observed entries o -> [observed, missing]"""
        a = s[o][:, o]
        for power in range(6):                                           # estimated moments may miss positive definiteness by a hair
            root, failed = torch.linalg.cholesky_ex(a + (10 ** power - 1) * self.ridge * torch.eye(len(a), dtype=a.dtype, device=a.device))
            if not failed:
                break
        return torch.cholesky_solve(s[o][:, u], root)

    @torch.no_grad()
    def forward(self, x, t0, seen, calendar):
        """x [B, history + L, N]: the window and the steps before it, clock of the first row t0 [B], seen [B, history + L, N]: True where a value
        was observed -> the window without gaps [B, L, N]"""
        window = slice(self.size - self.seq_len, None)
        if seen[:, window].all():
            return x[:, window]
        c = calendar(t0[:, None] + torch.arange(self.size, device=x.device))
        r = torch.where(seen, x - c, 0.0).double()
        out = r[:, window].clone()
        strange = self.strange(r, seen)
        trusted = seen & ~strange[:, None]
        for i in (~seen[:, window]).flatten(0, 1).any(0).nonzero()[:, 0].tolist():
            s, near = self.moments(i), self.near[i]
            known, value = (v[:, :, near].transpose(1, 2).flatten(1) for v in (trusted, r))
            known = known & self.useful.flatten()
            patterns, which = known.unique(dim=0, return_inverse=True)   # one system of equations per pattern, not per window
            for k, o in enumerate(patterns):
                u = (~o[: self.size][window]).nonzero()[:, 0]
                if len(u) and o.any():                                   # otherwise nothing is missing, or nothing is known: the calendar
                    o, rows = o.nonzero()[:, 0], (which == k).nonzero()[:, 0]
                    out[rows[:, None], u, i] = value[rows][:, o] @ self.weights(s, o, u + self.size - self.seq_len)
        out = (out + c[:, window]).to(x.dtype)
        if strange.any():
            b, i = strange.nonzero(as_tuple=True)
            out[b, :, i] = interpolate(x[b, :, i], seen[b, :, i])[:, window]
        return torch.where(seen[:, window], x[:, window], out)
