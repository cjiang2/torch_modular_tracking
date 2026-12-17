from math import isfinite

from torch import Tensor

from .base import Appearance, check_patches, jacobian_rows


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

    def forward(self, template: Tensor, current: Tensor) -> Tensor:
        check_patches(template, current)
        squared = (current - template).square()
        smooth = (squared + self.epsilon**2).sqrt()
        # Rationalize the difference to retain small errors near a match.
        return (squared / (smooth + self.epsilon)).sum()

    def local_system(self, template, current, J_image):
        error = current - template
        sqrt_weight = (error.square() + self.epsilon**2).pow(-0.25)
        residual = (sqrt_weight * error).flatten()
        return residual, jacobian_rows(sqrt_weight[..., None] * J_image)
