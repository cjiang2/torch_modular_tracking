import torch
from torch import Tensor

from .base import Appearance, check_patches, jacobian_rows


class SAD(Appearance):
    r"""Sum of absolute differences.

    $$
    d(T,C) = \sum_i |C_i-T_i|.
    $$
    """

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        return (current - template).abs().sum()

    def local_system(self, template, current, J_image):
        error = current - template
        sqrt_weight = error.abs().clamp_min(torch.finfo(error.dtype).eps).rsqrt()
        residual = (sqrt_weight * error).flatten()
        return residual, jacobian_rows(sqrt_weight[..., None] * J_image)
