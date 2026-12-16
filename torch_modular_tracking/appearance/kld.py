import torch
from torch import Tensor

from ._histogram import HistogramAppearance


class KLD(HistogramAppearance):
    r"""Kullback–Leibler divergence between current and template intensity histograms.

    $$
    d(T,C) = \sum_j p_C(j)\log\frac{p_C(j)}{p_T(j)}.
    $$
    """

    @staticmethod
    def _histograms(weights):
        reference, candidate = weights.mean(1)
        # Compute log(p/q) without losing small differences or evaluating log1p(-1).
        difference = candidate - reference
        sign = torch.where(difference >= 0, 1., -1.)
        log_ratio = sign * (sign * difference / torch.minimum(candidate, reference)).log1p()
        return candidate, difference, log_ratio

    def cost(self, template: Tensor, current: Tensor) -> Tensor:
        weights, _ = self._soft_bins(template, current)
        candidate, difference, log_ratio = self._histograms(weights)
        # The differences sum to zero; cancel the linear term within each bin.
        return (candidate * log_ratio - difference).sum()

    def linearize(self, template, current, J_image=None, *, template_units=False):
        weights, slopes = self._soft_bins(template, current, derivatives=J_image is not None)
        candidate, _, log_ratio = self._histograms(weights)
        # Fisher scoring: Jᵀr gives the KL gradient, JᵀJ weights bins by 1/p.
        scale = candidate.sqrt()
        residual = scale * log_ratio
        if J_image is None:
            return residual, None
        J_histogram = (slopes[1].T @ J_image) / len(current)
        return residual, J_histogram / scale[:, None]
