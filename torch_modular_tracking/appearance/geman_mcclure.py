from math import isfinite, sqrt

from torch import Tensor

from .base import Appearance, check_patches, jacobian_rows


class GemanMcClure(Appearance):
    r"""Bounded robust penalty with scale $\sigma$ in intensity units.

    $$
    d(T,C) = \sum_i \frac{(C_i-T_i)^2}{(C_i-T_i)^2+\sigma^2}.
    $$
    """

    def __init__(self, scale: float = 0.1):
        super().__init__()
        if not isfinite(scale) or scale <= 0:
            raise ValueError("scale must be positive and finite")
        self.scale = scale

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        squared = (current - template).square()
        return (squared / (squared + self.scale**2)).sum()

    def local_system(self, template, current, J_image):
        error = current - template
        sqrt_weight = sqrt(2) * self.scale / (error.square() + self.scale**2)
        residual = (sqrt_weight * error).flatten()
        return residual, jacobian_rows(sqrt_weight[..., None] * J_image)
