import torch
from torch import Tensor

from ._histogram import HistogramAM


class KLD(HistogramAM):
    r"""Kullback–Leibler divergence between current and template intensity histograms.

    $$
    d(T,C) = \sum_j p_C(j)\log\frac{p_C(j)}{p_T(j)}.
    $$
    """

    def _histograms(self, template, current):
        weights, slopes = self._assign(template, current)
        reference, candidate = weights.mean(1)
        # Compute log(p/q) without losing small differences or evaluating log1p(-1).
        difference = candidate - reference
        sign = torch.where(difference >= 0, 1., -1.)
        log_ratio = sign * (sign * difference / torch.minimum(candidate, reference)).log1p()
        return candidate, difference, log_ratio, slopes[1] / len(template)

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        candidate, difference, log_ratio, _ = self._histograms(template, current)
        # The differences sum to zero; cancel the linear term within each bin.
        return (candidate * log_ratio - difference).sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        candidate, _, log_ratio, slopes = self._histograms(template, current)
        # Fisher scoring: Jᵀr gives the KL gradient, JᵀJ weights bins by 1/p.
        scale = candidate.sqrt()
        residual = scale * log_ratio
        if pixel_jacobian is None:
            return residual, None
        return residual, (slopes.T @ pixel_jacobian) / scale[:, None]
