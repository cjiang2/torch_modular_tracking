from math import isfinite

from torch import Tensor

from .base import Appearance


class Charbonnier(Appearance):
    r"""Smooth absolute error with transition width $\epsilon$ in intensity units.

    $$
    d(T,C) = \sum_i \left(\sqrt{(C_i-T_i)^2+\epsilon^2}-\epsilon\right).
    $$
    """

    def __init__(self, epsilon: float = 1e-3):
        super().__init__()
        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        self.epsilon = epsilon

    def cost(self, template: Tensor, current: Tensor) -> Tensor:
        squared = (current - template).square()
        # Rationalize the difference to retain small errors near a match.
        return (squared / ((squared + self.epsilon**2).sqrt() + self.epsilon)).sum()

    def linearize(self, template, current, J_image=None, *, template_units=False):
        error = current - template
        weight = (error.square() + self.epsilon**2).pow(-0.25)
        residual = weight * error
        J_residual = None if J_image is None else weight[:, None] * J_image
        return residual, J_residual
