import torch
from torch import Tensor

from ._histogram import HistogramAM


class MI(HistogramAM):
    r"""Negative mutual information in nats, with rows indexed by current intensity.

    $$
    d(T,C) = -\sum_{ij} p_{CT}(i,j)\log\frac{p_{CT}(i,j)}{p_C(i)p_T(j)}.
    $$
    """

    def _information(self, joint):
        independent = joint.sum(1, keepdim=True) * joint.sum(0)
        log_ratio = (joint / independent).log()
        return (joint * log_ratio).sum(), log_ratio

    def _joint(self, reference, candidate):
        total = len(reference)
        joint = candidate.T @ reference / total
        score, log_ratio = self._information(joint)
        return score, log_ratio / total

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        weights, _ = self._assign(template, current)
        score, _ = self._joint(*weights)
        return -score

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        (reference, candidate), (dt, dc) = self._assign(template, current)
        _, log_ratio = self._joint(reference, candidate)
        # Each kernel has constant mass. Only the log ratio contributes to
        # the intensity derivative of negative information.
        gradient = -(dc * (reference @ log_ratio.T)).sum(1)
        # Estimate positive curvature from the mixed intensity derivative
        # with the density held fixed. Keep Jᵀr equal to the score gradient.
        curvature = (dc * (dt @ log_ratio.T)).sum(1).abs().mean()
        scale = curvature.sqrt()
        residual = gradient / scale.clamp_min(torch.finfo(current.dtype).tiny)
        return residual, None if pixel_jacobian is None else scale * pixel_jacobian
