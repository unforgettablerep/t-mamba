"""The free response of the innovation: a linear system, shared by all variates, that changes with the clock."""
import torch
import torch.nn as nn

from .identification import PRIORS, cross_validate, simplest


class Response(nn.Module):
    """y(h) = w(h) . e + sum_i c_i(h) s_i,     s_i = sum_k phi_k b_ik . e,     e = [z - level, saturated copy, level]

    phi: cos and sin of the first harmonics of the day and the week at the forecast origin.  The constant system w continues
    the innovation in the same way at any time; the second system of `rank` states reads the window through input weights
    that rotate with the clock (what follows a deviation at noon is not what follows it at midnight).  Both are ridge
    regressions on the training part; the prior keeps the clock-dependent part small unless the data ask for it.
    """

    def __init__(self, seq_len, pred_len, n_clock, rank=16, saturation=1.0):
        super().__init__()
        self.saturation, self.rank, self.n_in = saturation, rank, 2 * seq_len + 1
        self.constant = nn.Parameter(torch.zeros(pred_len, self.n_in))
        self.register_buffer("prior", torch.zeros(2 if rank else 1))     # strengths of the priors of the two parts, see PRIORS
        self.register_buffer("ridge", torch.zeros(2))                    # the penalties that follow, per window and variate
        self.register_buffer("scale", torch.ones(pred_len))              # typical size of the error of every step
        if rank:
            self.read = nn.Parameter(torch.zeros(pred_len, rank))
            self.write = nn.Parameter(torch.zeros(rank, n_clock, self.n_in))

    def features(self, z):
        """innovation [B, L, N] -> [B, F, N].  The saturated copy tells a persistent deviation from a single peak."""
        level = z.mean(1, keepdim=True)
        z = z - level
        size = self.saturation * z.abs().mean(1, keepdim=True) + 1e-4
        return torch.cat([z, z.minimum(size).maximum(-size), level], 1)

    def forward(self, e, phi, shapes=None):
        """shapes [H, R]: return the products of the response with these curves instead of the response itself"""
        project = (lambda v: v) if shapes is None else (lambda v: shapes.T @ v)
        y = project(self.constant) @ e
        if self.rank:
            y = y + project(self.read) @ (torch.einsum("ikf,bk->bif", self.write, phi) @ e)
        return y

    def penalty(self, weight):
        """The priors of the identification for the training with weighted absolute errors, weight [H]: near an error of the size s,
        |e| changes like e^2 / 2 s, and so does the ridge penalty that belongs to e^2."""
        size = self.ridge[0] * self.constant.square().sum(1)
        if self.rank:
            write = self.write.flatten(1)
            size = size + self.ridge[1] * (self.read @ (write @ write.T) * self.read).sum(1)           # of the product read @ write
        return (weight * size / (2 * self.scale)).mean()

    @torch.no_grad()
    def identify(self, blocks):
        """blocks: for every part of the windows (see cross_validate) an iterable of (features [B, F, N], clock [B, C], what the
        carried state leaves over [B, H, N]).  The strengths of the two priors are chosen by cross-validation over the blocks: first the
        constant part alone, then the clock-dependent part."""
        f = self.n_in
        *moments, energy, count = [torch.stack(m) for m in zip(*[self._moments(block) for block in blocks])]
        constant = [moments[0][:, :f, :f], moments[1][:, :f]]            # moments: [parts, k F, k F], [parts, k F, H]

        def fit(moments, *priors):
            gram, load = moments
            power = gram.diagonal()[: f // 2].mean()                     # of the innovation
            prior = torch.tensor(priors).repeat_interleave(torch.tensor([f, len(gram) - f])[: len(priors)])
            return torch.cholesky_solve(load, torch.linalg.cholesky(gram + torch.diag(power * prior)))

        def error(moments, w):
            return ((moments[0] @ w - 2 * moments[1]) * w).sum()

        def best(moments, *known):
            fits = [lambda m, prior=prior: fit(m, *known, prior) for prior in PRIORS]
            return PRIORS[simplest(cross_validate(fits, error, moments))]

        priors = [best(constant)]
        if self.rank:
            priors.append(best(moments, *priors))
        self.prior.copy_(torch.tensor(priors))
        gram, load = [m.sum(0) for m in (moments if self.rank else constant)]
        weight = fit([gram, load], *priors).T                            # [H, (1 + C) F]
        self.constant.copy_(weight[:, :f])
        energy, count = energy.sum(0), count.sum()
        self.ridge[: len(priors)] = gram.diagonal()[: f // 2].mean() / count * self.prior
        self.scale.copy_(0.8 * ((energy + ((weight @ gram - 2 * load.T) * weight).sum(1)) / count).clamp(min=1e-6).sqrt())
        if self.rank:
            u, d, v = torch.linalg.svd(weight[:, f:], full_matrices=False)
            n = min(self.rank, len(d))
            self.read[:, :n] = u[:, :n] * d[:n].sqrt()
            self.write[:n] = (d[:n, None].sqrt() * v[:n]).unflatten(1, (-1, f))

    def _moments(self, block):
        """sums of (phi phi') x (e e'), phi x (e y') and y^2 over the windows and the variates of a block, and their number"""
        k, f = 1 + (self.write.shape[1] if self.rank else 0), self.n_in
        i, j = torch.triu_indices(k, k)
        pairs = load = energy = count = 0
        for e, phi, y in block:
            phi = torch.cat([torch.ones(len(phi), 1), phi], 1)[:, :k]                                  # [B, k]
            pairs = pairs + ((phi[:, i] * phi[:, j]).T @ (e @ e.transpose(1, 2)).flatten(1)).double()  # the sums need the precision
            load = load + (phi.T @ (e @ y.transpose(1, 2)).flatten(1)).double()
            energy, count = energy + y.square().sum((0, 2)), count + len(y) * y.shape[2]
        gram = pairs.new_zeros(k, k, f, f)
        gram[i, j] = gram[j, i] = pairs.view(-1, f, f)
        return gram.transpose(1, 2).reshape(k * f, k * f), load.view(k * f, -1), energy, torch.tensor(float(count))
