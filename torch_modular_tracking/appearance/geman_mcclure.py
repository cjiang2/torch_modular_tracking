from math import isfinite, sqrt

from torch import Tensor

from .base import BaseAM


class GemanMcClure(BaseAM):
    r"""Bounded robust penalty with scale $\sigma$ in intensity units.

    $$
    d(T,C) = \sum_i \frac{(C_i-T_i)^2}{(C_i-T_i)^2+\sigma^2}.
    $$
    """

    reweight = True

    def __init__(self, scale: float = 0.1):
        super().__init__()
        if not isfinite(scale) or scale <= 0:
            raise ValueError("scale must be positive and finite")
        self.scale = scale

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        squared = (current - template).square()
        return (squared / (squared + self.scale**2)).sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        error = current - template
        scale = sqrt(2) * self.scale / (error.square() + self.scale**2)
        if pixel_jacobian is not None:
            pixel_jacobian = scale[:, None] * pixel_jacobian
        return scale * error, pixel_jacobian
