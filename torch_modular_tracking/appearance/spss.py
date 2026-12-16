from math import isfinite

from torch import Tensor

from .base import Appearance


class SPSS(Appearance):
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

    def template_jacobian(self, template: Tensor, J_image_T: Tensor) -> Tensor:
        # At a match the error multiplying the derivative of the scale is zero.
        scale = (template.square() + self.stabilizer / 2).rsqrt()
        return scale[:, None] * J_image_T

    def linearize(self, template, current, J_image=None, *, template_units=False):
        error = current - template
        denominator = template.square() + current.square() + self.stabilizer
        scale = (2 / denominator).sqrt()
        if J_image is None:
            return scale * error, None
        slope = scale * (1 - error * current / denominator)
        return scale * error, slope[:, None] * J_image
