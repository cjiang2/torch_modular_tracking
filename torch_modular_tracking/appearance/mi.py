import torch
from torch import Tensor

from ._histogram import HistogramAppearance
from .base import check_patches, jacobian_rows


class MI(HistogramAppearance):
    r"""Negative mutual information in nats, with rows indexed by current intensity.

    $$
    d(T,C) = -\sum_{ij} p_{CT}(i,j)\log\frac{p_{CT}(i,j)}{p_C(i)p_T(j)}.
    $$
    """

    cumulative = False

    def _statistics(self, reference, candidate):
        joint = candidate.T @ reference / len(reference)
        marginal_T = joint.sum(0)
        if self.cumulative:
            # CCRE uses P(C ≥ i, T = j) instead of P(C = i, T = j).
            joint = joint.flip(0).cumsum(0).flip(0)
        independent = joint.sum(1, keepdim=True) * marginal_T
        return joint, (joint / independent).log()

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        bins, _ = self._soft_bins(template, current)
        joint, log_ratio = self._statistics(*bins)
        return -(joint * log_ratio).sum()

    def local_system(self, template, current, J_image):
        (reference, candidate), (dt, dc) = self._soft_bins(template, current, derivatives=True)
        _, log_ratio = self._statistics(reference, candidate)
        if self.cumulative:
            # A current bin contributes to all thresholds at or below it.
            log_ratio = log_ratio.cumsum(0)
        # The kernels have constant mass; only the log-ratio weights contribute.
        weights = log_ratio / len(reference)
        gradient = -(dc * (reference @ weights.T)).sum(1)
        # Estimate positive curvature from the mixed intensity derivative
        # with the density held fixed. Keep Jᵀr equal to the score gradient.
        curvature = (dc * (dt @ weights.T)).sum(1).abs().mean()
        scale = curvature.sqrt()
        residual = gradient / scale.clamp_min(torch.finfo(current.dtype).tiny)
        return residual, scale * jacobian_rows(J_image)
