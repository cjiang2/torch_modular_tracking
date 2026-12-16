from math import isfinite

from torch import Tensor

from .base import BaseAM


class SPSS(BaseAM):
    r"""Sum of pixelwise structural dissimilarities, with intensity range $L$.

    $$
    d(T,C) = \sum_i \frac{(C_i-T_i)^2}{T_i^2+C_i^2+(kL)^2}.
    $$
    """

    def __init__(self, data_range: float = 1.0, k: float = 0.01):
        super().__init__()
        if not all(isfinite(x) and x > 0 for x in (data_range, k)):
            raise ValueError("data_range and k must be positive and finite")
        self.stabilizer = (k * data_range) ** 2

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        denominator = template.square() + current.square() + self.stabilizer
        return ((current - template).square() / denominator).sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        error = current - template
        denominator = template.square() + current.square() + self.stabilizer
        scale = (2 / denominator).sqrt()
        if pixel_jacobian is not None:
            slope = scale * (1 - error * current / denominator)
            pixel_jacobian = slope[:, None] * pixel_jacobian
        return scale * error, pixel_jacobian
