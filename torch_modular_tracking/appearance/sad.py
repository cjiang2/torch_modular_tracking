import torch
from torch import Tensor

from .base import BaseAM


class SAD(BaseAM):
    r"""Sum of absolute differences.

    $$
    d(T,C) = \sum_i |C_i-T_i|.
    $$
    """

    reweight = True

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        return (current - template).abs().sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        error = current - template
        # Iteratively reweighted least squares: w = rho'(e)/e, bounded at zero.
        scale = error.abs().clamp_min(torch.finfo(error.dtype).eps).rsqrt()
        if pixel_jacobian is not None:
            pixel_jacobian = scale[:, None] * pixel_jacobian
        return scale * error, pixel_jacobian
