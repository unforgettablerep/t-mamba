"""Relations between the variates, written into their states at the forecast origin.

A follower n repeats a leader j some steps later: z_n(t) = a z_j(t - tau).  At the forecast origin the last tau steps of the
leader are the next tau steps of the follower.  They are known, and only this part of a lag relation can improve a forecast:
it has to enter a state that keeps running after the origin, not the inputs of the window.  Two forms are used:

    transfer   the state of the leader at the origin drives the horizon of the follower through a transfer function;
               one fixed response per pair, which covers all delays at the resolution of the state
    delay      the leader itself, delayed by tau, is the forecast; tau is selected for every window.  In the spectrum of
               the leader, i.e. in the basis of its rotating modes, a delay is a rotation by exp(-i w tau)

Both are identified in closed form on the training part.  How strong the prior against a lag relation is, up to "there is
none", is decided for every follower by the errors on unseen blocks of the training part.

What all variates have in common, a front of clouds over many solar plants, has no single leader.  It is exchanged between
all of them through one shared response (class Exchange), which starts at zero and is trained.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .identification import PRIORS, cross_validate, significant, simplest

LAGS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)                            # at which leaders are looked for


class Exchange(nn.Module):
    """y_n(h) += a_n sum_j P_nj g(h) . z_j       P: rows with positive entries that sum to 1, g: one response for all pairs"""

    UNIT = 4.0                                                           # of the weights: Adam moves all of them by similar steps, these have to go further

    def __init__(self, n_vars, seq_len, pred_len):
        super().__init__()
        self.partner = nn.Parameter(torch.randn(n_vars, n_vars) / self.UNIT)
        self.size = nn.Parameter(torch.zeros(n_vars))                    # at the start nothing is exchanged
        response = torch.randn(pred_len, seq_len) * 0.01
        response[:, -1] += 0.5
        self.response = nn.Parameter(response / self.UNIT)

    def forward(self, z):
        """innovation z [B, L, N] -> [B, H, N]"""
        share = F.normalize(F.softplus(self.UNIT * self.partner), p=1, dim=-1)
        return self.UNIT * self.size * (self.UNIT * self.response @ (z @ share.T))


class LeadLag(nn.Module):
    """transfer   y_n(h) += sum_i g_i(h) sum_js W_njsi s_js          j: the variate itself and its K leaders
                  s_j: mean of the last step of z_j, of the 2 steps before it, the 3, 6, 12, 24 and 48 steps before these
    delay      d_n(t) = sum_k a_nk sum_tau p_nk(tau) z_j(t - tau)

    p_nk is the posterior of the delay given the window: p = softmax_tau(prior_nk(tau) - m/2 log(1 - rho_nk(tau)^2)), the
    likelihood of m steps under a linear regression of the follower on the delayed leader.  Their correlation rho is a state
    with a forgetting time of `memory` steps, m the number of steps it remembers.  z_j goes on over the origin by itself.
    """

    def __init__(self, n_vars, seq_len, pred_len, n_leaders=8, rank=16, max_lag=48, memory=48, delay=True):
        super().__init__()
        k = min(n_leaders, n_vars - 1)
        self.edges = [0, 1, 3] + [3 * 2 ** i for i in range(1, 20) if 3 * 2 ** i <= seq_len]
        self.seq_len, self.pred_len, self.reach = seq_len, pred_len, min(seq_len, pred_len)
        self.max_lag, self.memory, self.delay = max_lag, memory, delay and k > 0
        self.register_buffer("leader", torch.zeros(n_vars, k, dtype=torch.long))
        self.register_buffer("driven", torch.zeros(n_vars, 2, dtype=torch.bool))                       # by its own states, by its leaders
        self.register_buffer("ridge", torch.zeros(n_vars))               # penalty of the weights, per window
        self.write = nn.Parameter(torch.zeros(n_vars, 1 + k, len(self.edges) - 1, min(rank, pred_len)))
        self.read = nn.Parameter(torch.zeros(pred_len, min(rank, pred_len)))
        if self.delay:
            self.register_buffer("shifted", torch.zeros(n_vars, dtype=torch.bool))                     # by delayed leaders, too
            self.gain = nn.Parameter(torch.zeros(n_vars, k))
            self.match = nn.Parameter(torch.zeros(n_vars, k))            # +- m/2, the sign is the sign of the relation
            self.prior = nn.Parameter(torch.zeros(n_vars, k, max_lag + 1))

    # transfer -------------------------------------------------------------------------------------------------------
    def states(self, z):
        """[B, L, N] -> [B, N, S]"""
        size = z.shape[1]
        return torch.stack([z[:, size - b: size - a].mean(1) for a, b in zip(self.edges[:-1], self.edges[1:])], -1)

    # delay ----------------------------------------------------------------------------------------------------------
    def correlation(self, z, n=slice(None)):
        """[B, L, N] -> correlation of the followers n with their leaders `lag` steps earlier [B, n, K, max_lag + 1]"""
        size = z.shape[1] + self.max_lag
        weight = torch.exp(torch.arange(1 - z.shape[1], 1, device=z.device) / self.memory)[:, None]
        power = (weight * z.square()).sum(1).clamp(min=1e-20).sqrt() + 1e-4      # [B, N], a constant window has no gradient
        follower, leader = (torch.fft.rfft(v.transpose(1, 2), n=size) for v in (weight * z, z))
        c = torch.fft.irfft(follower[:, n, None] * leader[:, self.leader[n]].conj(), n=size)[..., : self.max_lag + 1]
        return c / (power[:, n, None] * power[:, self.leader[n]])[..., None]

    def likelihood(self, rho, n=slice(None)):
        match = self.match[n][..., None]
        return -match.abs() * torch.log1p(-(match.sign() * rho).clamp(0, 0.999).square())

    def delayed(self, z, future, n=slice(None)):
        """window [B, L, N] and its continuation [B, H, N] -> spectra of the delayed leaders of the followers n"""
        p = (self.prior[n] + self.likelihood(self.correlation(z, n), n)).softmax(-1)
        z = torch.cat([z, future[:, : self.reach]], 1).transpose(1, 2)
        size = z.shape[-1] + self.max_lag
        return torch.fft.rfft(p, n=size) * torch.fft.rfft(z, n=size)[:, self.leader[n]]                # every mode is rotated

    def back(self, spectrum):
        """spectra -> the delayed leaders in the window [..., L] and in the horizon [..., H]"""
        size = self.seq_len + self.reach
        led = torch.fft.irfft(spectrum, n=size + self.max_lag)[..., : size]
        return led[..., : self.seq_len], F.pad(led[..., self.seq_len:], (0, self.pred_len - self.reach))

    def forward(self, z, free):
        """innovation z [B, L, N], free(): how it goes on by itself [B, H, N] -> what the states of the leaders and the own
        state add to the forecast [B, H, N], and the part of the window that the delayed leaders explain [B, L, N]"""
        s, driven = self.states(z), z.new_zeros(len(z), self.read.shape[1], z.shape[2])
        for n, k, sources in ((self.driven[:, 0], slice(0, 1), None), (self.driven[:, 1], slice(1, None), self.leader)):
            if n.any():                                                  # the own states, then those of the leaders
                n = n.nonzero()[:, 0]
                source = n[:, None] if sources is None else sources[n]
                driven = driven.index_add(2, n, torch.einsum("bnks,nksr->brn", s[:, source], self.write[n][:, k]))
        y, known = self.read @ driven, torch.zeros_like(z)
        if self.delay and self.shifted.any():
            n = self.shifted.nonzero()[:, 0]
            led = torch.einsum("bnkf,nk->bnf", self.delayed(z, free(), n), self.gain[n].to(torch.complex64))
            past, future = (v.transpose(1, 2) for v in self.back(led))
            y, known = y.index_add(2, n, future), known.index_add(2, n, past)
        return y, known

    def penalty(self, weight):
        """the priors of the identification for the training with weighted absolute errors, weight [H] (see Response.penalty)"""
        shapes = (self.read * weight[:, None]).T @ self.read             # [R, R]
        return (self.ridge * torch.einsum("nksr,rq,nksq->n", self.write, shapes, self.write)).mean() / len(weight)

    # identification -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def find_leaders(self, z):
        """z [T, N]: innovations of the training part.  Leaders of n: the variates with the largest partial correlation of
        z_n(t) with z_j(t - lag) given z_n(t - lag); what the follower knows by itself does not count."""
        z = z.clamp(-5, 5)
        z = (z - z.mean(0)) / (z.std(0) + 1e-4)
        now, score = z.T @ z / len(z), torch.zeros(z.shape[1], z.shape[1])
        for lag in LAGS:
            c = z[lag:].T @ z[:-lag] / (len(z) - lag)                    # [follower, leader]
            own = c.diagonal()[:, None]
            partial = (c - own * now) / ((1 - own ** 2) * (1 - now ** 2)).clamp(min=1e-3).sqrt()
            score = torch.maximum(score, partial.abs())
        self.leader.copy_(score.fill_diagonal_(-1).topk(self.leader.shape[1], 1).indices)

    @torch.no_grad()
    def find_delays(self, windows):
        """windows: list of innovations [B, L, N].  Prior of the delays: mean of the posteriors of single windows."""
        rho = torch.cat([self.correlation(z) for z in windows])
        mean = rho.mean(0)
        steps = self.memory * (1 - math.exp(-self.seq_len / self.memory))
        self.match.copy_(steps / 2 * mean.gather(-1, mean.abs().argmax(-1, keepdim=True))[..., 0].sign())
        self.prior.copy_(self.likelihood(rho).softmax(-1).mean(0).clamp(min=1e-4).log())

    @torch.no_grad()
    def identify(self, blocks, free):
        """blocks: functions, one per part of the windows (see cross_validate), that yield (innovation z [B, L, N], what is to be
        explained y [B, H, N], clock phi).  free(z, phi, n): how the innovations of the variates n go on by themselves.  Joint ridge
        regression of y on the states of the leaders (weights W, a transfer function per pair) and on the delayed leaders
        (one gain a per pair)."""
        def states(z):                                                   # of every variate and its leaders [B, N, (1 + K) S]
            s = self.states(z)
            return torch.cat([s[:, :, None], s[:, self.leader]], 2).flatten(2)

        cross = sum(torch.einsum("bni,bhn->nih", states(z), y) for block in blocks for z, y, _ in block())
        basis = torch.linalg.eigh(torch.einsum("nih,nig->hg", cross, cross)).eigenvectors[:, -self.read.shape[1]:]
        self.read.copy_(basis)                                           # the responses of all pairs share these shapes

        def moments(block):
            total = 0
            for z, y, phi in block():
                energy, count = y.square().sum((0, 1)), torch.full((z.shape[2],), float(len(z)))
                s, y = states(z).double(), (y.transpose(1, 2) @ basis).double()                        # [B, N, I], [B, N, R]
                m = [torch.einsum("bni,bnj->nij", s, s), torch.einsum("bni,bnr->nir", s, y)]
                if self.delay:
                    past, ahead = self.back(self.delayed(z, free(z, phi)))                             # [B, N, K, L], [B, N, K, H]
                    n = torch.arange(z.shape[2]).repeat_interleave(past.shape[2])
                    own = free(past.flatten(1, 2).transpose(1, 2), phi, n, basis).transpose(1, 2).unflatten(1, past.shape[1:3])
                    g = (ahead @ basis - own).double()                   # change of the forecast [B, N, K, R]
                    m += [torch.einsum("bni,bnkr->nikr", s, g), torch.einsum("bnkr,bnlr->nkl", g, g), torch.einsum("bnkr,bnr->nk", g, y)]
                m += [energy, count]
                total = m if not total else [u + v for u, v in zip(total, m)]
            return total

        *moments, energy, count = [torch.stack(m) for m in zip(*[moments(block) for block in blocks])]
        own, everything = self.write.shape[2], self.write.shape[1] * self.write.shape[2]
        kinds = [(own, False), (everything, False), (everything, True)][: 2 + self.delay]              # own states, leaders, delays
        weight, gain, chosen = select([lambda m, prior=prior, kind=kind: regress(m, prior, *kind) for kind in kinds for prior in PRIORS], moments)
        self.write.copy_(weight.view_as(self.write))
        self.driven.copy_(torch.stack([(w != 0).flatten(1).any(1) for w in (self.write[:, 0], self.write[:, 1:])], 1))
        if self.delay:
            self.gain.copy_(gain)
            self.shifted.copy_((self.gain != 0).any(1))
        total, energy, count = [m.sum(0) for m in moments], energy.sum(0), count.sum(0)
        size = 0.8 * ((energy + change(total, weight, gain if self.delay else None)) / count / self.pred_len).clamp(min=1e-6).sqrt()
        prior = torch.tensor(PRIORS)[chosen % len(PRIORS)] * (chosen >= 0)                             # size: of the error of every variate
        self.ridge.copy_(prior * total[0].diagonal(dim1=1, dim2=2).mean(1) / count / (2 * size))


def regress(moments, prior, n_states, delay):
    """-> W [N, I, R], a [N, K] from the moments (states x states, states x y, states x delayed, delayed x delayed, delayed x y),
    using the first `n_states` states"""
    ss, sy, *rest = moments
    lift = lambda m: (prior * m.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] + 1e-6) * torch.eye(m.shape[1]).to(m)
    if not delay:
        ss = ss[:, :n_states, :n_states]
        return F.pad(torch.linalg.solve(ss + lift(ss), sy[:, :n_states]), (0, 0, 0, sy.shape[1] - n_states)), None
    sg, gg, gy = rest                                                    # [N, I, K, R], [N, K, K], [N, K]
    n, i, k, r = sg.shape
    solved = torch.linalg.solve(ss + lift(ss), torch.cat([sy, sg.flatten(2)], 2))
    w, v = solved[..., :r], solved[..., r:].unflatten(2, (k, r))         # W = w - sum_k a_k v_k
    inner = gg + lift(gg) - torch.einsum("nikr,nilr->nkl", sg, v)
    a = torch.linalg.solve(inner, (gy - torch.einsum("nikr,nir->nk", sg, w))[..., None])[..., 0]
    return w - torch.einsum("nk,nikr->nir", a, v), a


def change(moments, w, a):
    """squared error of the forecasts W s + a g minus the squared error of the forecast 0 [N]"""
    ss, sy, *rest = moments
    e = torch.einsum("nir,nij,njr->n", w, ss, w) - 2 * (w * sy).sum((1, 2))
    if a is not None:
        sg, gg, gy = rest
        e = e + torch.einsum("nk,nkl,nl->n", a, gg, a) - 2 * (a * gy).sum(1) + 2 * torch.einsum("nir,nk,nikr->n", w, a, sg)
    return e


def select(fits, moments):
    """fits: ordered from simple to complex -> for every variate the weights of the simplest fit that is good enough, and which fit it
    is; 0 and -1 if the fit does not reduce the error by more than two standard errors over the blocks"""
    errors = cross_validate(fits, lambda m, w: change(m, *w), moments)   # [fits, blocks, N]
    chosen = simplest(errors)
    gain = errors.gather(0, chosen.expand_as(errors[:1]))[0]             # [blocks, N]
    chosen[~significant(gain)] = -1
    total = [m.sum(0) for m in moments]
    weight, share = torch.zeros_like(total[1]), total[1].new_zeros(())
    for k, fit in enumerate(fits):
        w, a = fit(total)
        weight = torch.where((chosen == k)[:, None, None], w, weight)
        share = torch.where((chosen == k)[:, None], share.new_zeros(()) if a is None else a, share)
    return weight, share, chosen
