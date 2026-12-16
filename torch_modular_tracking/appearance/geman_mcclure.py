from math import isfinite, sqrt

from torch import Tensor

from .base import Appearance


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

    def cost(self, template: Tensor, current: Tensor) -> Tensor:
        squared = (current - template).square()
        return (squared / (squared + self.scale**2)).sum()

    def linearize(self, template, current, J_image=None, *, template_units=False):
        error = current - template
        weight = sqrt(2) * self.scale / (error.square() + self.scale**2)
        residual = weight * error
        J_residual = None if J_image is None else weight[:, None] * J_image
        return residual, J_residual
