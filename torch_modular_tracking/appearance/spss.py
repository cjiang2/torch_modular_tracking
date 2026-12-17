from math import isfinite

from torch import Tensor

from .base import Appearance


class SPSS(Appearance):
    r"""Sum of pixelwise structural dissimilarities, with intensity range $L$.

    $$
    d(T,C) = \sum_i \frac{(C_i-T_i)^2}{T_i^2+C_i^2+(kL)^2}.
    $$
    """

    template_linearization = "at_match"

    def __init__(self, data_range: float = 1.0, k: float = 0.01):
        super().__init__()
        if not all(isfinite(x) and x > 0 for x in (data_range, k)):
            raise ValueError("data_range and k must be positive and finite")
        self.stabilizer = (k * data_range) ** 2

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        denominator = template.square() + current.square() + self.stabilizer
        scale = (2 / denominator).sqrt()
        return scale * (current - template)
