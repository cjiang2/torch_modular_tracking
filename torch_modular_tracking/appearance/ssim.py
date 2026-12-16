from math import isfinite

import torch
from torch import Tensor

from .base import BaseAM


class SSIM(BaseAM):
    r"""One minus structural similarity over the whole patch, using sample variances.

    $$
    d(T,C) = 1 -
    \frac{2\mu_T\mu_C+c_1}{\mu_T^2+\mu_C^2+c_1}
    \frac{2\sigma_{TC}+c_2}{\sigma_T^2+\sigma_C^2+c_2}.
    $$
    """

    def __init__(self, data_range: float = 1.0, k1: float = 0.01, k2: float = 0.03):
        super().__init__()
        if not all(isfinite(x) and x > 0 for x in (data_range, k1, k2)):
            raise ValueError("data_range, k1 and k2 must be positive and finite")
        self.c1 = (k1 * data_range) ** 2
        self.c2 = (k2 * data_range) ** 2

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        residual, _ = self.linearize(template, current)
        return 0.5 * residual.square().sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        a, b = template.mean(), current.mean()
        x, y = template - a, current - b
        noise = max(len(template) - 1, 1) * self.c2
        mean_den = a.square() + b.square() + self.c1
        detail_den = x @ x + y @ y + noise

        # 2(1-LS) = (1-L)(1+S) + (1+L)(1-S). Both terms are nonnegative
        # even when the luminance L or the structure S is negative.
        mean_sum = (a + b).square() + 2 * self.c1
        detail_sum = (x + y).square().sum() + 2 * noise
        mean_scale = (detail_sum / (mean_den * detail_den)).sqrt()
        detail_scale = (mean_sum / (mean_den * detail_den)).sqrt()
        residual = torch.cat(((mean_scale * (b - a))[None], detail_scale * (y - x)))
        if pixel_jacobian is None:
            return residual, None

        db = pixel_jacobian.mean(0)
        dy = pixel_jacobian - db
        # Log derivatives of the square-root scales share a denominator term.
        common = b * db / mean_den + (y @ dy) / detail_den
        mean_row = mean_scale * db + residual[0] * (((x + y) @ dy) / detail_sum - common)
        detail_rows = detail_scale * dy + residual[1:, None] * ((a + b) * db / mean_sum - common)
        return residual, torch.cat((mean_row[None], detail_rows))
