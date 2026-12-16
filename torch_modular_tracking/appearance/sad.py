import torch
from torch import Tensor

from .base import Appearance


class SAD(Appearance):
    r"""Sum of absolute differences.

    $$
    d(T,C) = \sum_i |C_i-T_i|.
    $$
    """

    def cost(self, template: Tensor, current: Tensor) -> Tensor:
        return (current - template).abs().sum()

    def linearize(self, template, current, J_image=None, *, template_units=False):
        error = current - template
        weight = error.abs().clamp_min(torch.finfo(error.dtype).eps).rsqrt()
        residual = weight * error
        J_residual = None if J_image is None else weight[:, None] * J_image
        return residual, J_residual
