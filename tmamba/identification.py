"""How the data decide on the strength of every part: errors on blocks that were not used for the fit.  One rule for every data set."""
import math

import torch

PRIORS = (100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001)             # penalties, in units of the power of the regressors


def cross_validate(fits, error, moments):
    """Errors on blocks of the training part that the weights have not seen [fits, blocks, ...].

    fits: functions moments -> weights, error(moments, weights): squared error on these moments, moments: tensors with two
    entries per block, for the windows inside the block and for the windows that reach into the next block.  The latter are
    not used when they overlap with the block that is left out."""
    total, errors = [m.sum(0) for m in moments], []
    for k in range(0, len(moments[0]), 2):
        rest = [t - m[max(k - 1, 0): k + 2].sum(0) for t, m in zip(total, moments)]
        errors.append(torch.stack([error([m[k] for m in moments], fit(rest)) for fit in fits]))
    return torch.stack(errors, 1)


def simplest(errors):
    """errors [fits, blocks, ...], the fits ordered from simple to complex -> index of the simplest fit that is not worse than
    the best one by more than one standard error over the blocks (one-standard-error rule of Breiman et al.)"""
    best = errors.mean(1).argmin(0, keepdim=True)
    gap = errors - errors.gather(0, best[:, None].expand_as(errors[:1]))
    good = gap.mean(1) <= gap.std(1) / math.sqrt(errors.shape[1])
    return good.float().argmax(0)                                        # the first one that is good enough


def significant(gain):
    """gain [blocks, ...]: change of the error in every block -> whether it falls by more than two standard errors"""
    return gain.mean(0) < -2 * gain.std(0) / math.sqrt(len(gain)) if len(gain) > 1 else torch.zeros_like(gain[0], dtype=torch.bool)
