from math import isfinite

from torch import Tensor

from .base import BaseAM


class Charbonnier(BaseAM):
    r"""Smooth absolute error with transition width $\epsilon$ in intensity units.

    $$
    d(T,C) = \sum_i \left(\sqrt{(C_i-T_i)^2+\epsilon^2}-\epsilon\right).
    $$
    """

    reweight = True

    def __init__(self, epsilon: float = 1e-3):
        super().__init__()
        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        self.epsilon = epsilon

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        squared = (current - template).square()
        # Rationalize the difference to retain small errors near a match.
        return (squared / ((squared + self.epsilon**2).sqrt() + self.epsilon)).sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        error = current - template
        scale = (error.square() + self.epsilon**2).pow(-0.25)
        if pixel_jacobian is not None:
            pixel_jacobian = scale[:, None] * pixel_jacobian
        return scale * error, pixel_jacobian
