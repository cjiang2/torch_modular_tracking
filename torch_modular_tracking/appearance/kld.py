import torch
from torch import Tensor

from ._histogram import HistogramAppearance
from .base import check_patches, jacobian_rows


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

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        weights, _ = self._soft_bins(template, current)
        candidate, difference, log_ratio = self._histograms(weights)
        # The differences sum to zero; cancel the linear term within each bin.
        return (candidate * log_ratio - difference).sum()

    def local_system(self, template, current, J_image):
        weights, slopes = self._soft_bins(template, current, derivatives=True)
        candidate, _, log_ratio = self._histograms(weights)
        # Fisher scoring: Jᵀr gives the KL gradient, JᵀJ weights bins by 1/p.
        scale = candidate.sqrt()
        residual = scale * log_ratio
        J_histogram = (slopes[1].T @ jacobian_rows(J_image)) / current.numel()
        return residual, J_histogram / scale[:, None]
