from math import isfinite

import torch
from torch import Tensor

from .base import Appearance


class SSIM(Appearance):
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

    def template_jacobian(self, template: Tensor, J_image_T: Tensor) -> Tensor:
        # At a match L = S = 1 and only the mean and detail differences vary.
        mean = template.mean()
        detail = template - mean
        noise = max(len(template) - 1, 1) * self.c2
        mean_scale = (mean.square() + self.c1 / 2).rsqrt()
        detail_scale = (detail @ detail + noise / 2).rsqrt()
        J_mean = J_image_T.mean(0)
        return torch.cat(((mean_scale * J_mean)[None], detail_scale * (J_image_T - J_mean)))

    def linearize(self, template, current, J_image=None, *, template_units=False):
        mean_T, mean_C = template.mean(), current.mean()
        detail_T, detail_C = template - mean_T, current - mean_C
        noise = max(len(template) - 1, 1) * self.c2
        mean_den = mean_T.square() + mean_C.square() + self.c1
        detail_den = detail_T @ detail_T + detail_C @ detail_C + noise

        # 2(1-LS) = (1-L)(1+S) + (1+L)(1-S). Both terms are nonnegative
        # even when the luminance L or the structure S is negative.
        mean_sum = mean_T + mean_C
        detail_sum = detail_T + detail_C
        mean_num = mean_sum.square() + 2 * self.c1
        detail_num = detail_sum @ detail_sum + 2 * noise
        denominator = mean_den * detail_den
        mean_scale = (detail_num / denominator).sqrt()
        detail_scale = (mean_num / denominator).sqrt()
        mean_error = mean_scale * (mean_C - mean_T)
        detail_error = detail_scale * (detail_C - detail_T)
        residual = torch.cat((mean_error[None], detail_error))
        if J_image is None:
            return residual, None

        J_mean = J_image.mean(0)
        J_detail = J_image - J_mean
        # Log derivatives of the square-root scales share a denominator term.
        common = mean_C * J_mean / mean_den + (detail_C @ J_detail) / detail_den
        d_log_mean_scale = (detail_sum @ J_detail) / detail_num - common
        d_log_detail_scale = mean_sum * J_mean / mean_num - common
        mean_row = mean_scale * J_mean + mean_error * d_log_mean_scale
        detail_rows = detail_scale * J_detail + detail_error[:, None] * d_log_detail_scale
        return residual, torch.cat((mean_row[None], detail_rows))
