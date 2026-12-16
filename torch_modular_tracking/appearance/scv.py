import torch
from torch import Tensor

from .base import BaseAM


class SCV(BaseAM):
    r"""Sum of conditional variance, mapping template intensities to current ones.

    $$
    d(T,C) = \tfrac12\sum_i (e_i - E[e \mid \mathrm{bin}(T_i)])^2,\quad e=C-T.
    $$

    Fit a mean offset per bin so an identity map preserves sub-bin intensities.
    """

    def __init__(self, bins: int = 64):
        super().__init__()
        if type(bins) is not int or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        self.bins = bins

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        residual, _ = self.linearize(template, current)
        return 0.5 * residual.square().sum()

    def _condition(self, source, error, pixel_jacobian):
        lo, hi = source.aminmax()
        span = (hi - lo).clamp_min(torch.finfo(source.dtype).eps)
        index = ((source - lo) / span * (self.bins - 1)).round().long()

        # Within a fixed bin assignment the same centering applies to every
        # derivative column. No joint histogram or empty-bin lookup is needed.
        def center(values):
            means = values.new_zeros(self.bins, values.shape[1])
            means.scatter_reduce_(0, index[:, None].expand_as(values), values, "mean", include_self=False)
            return values - means[index]

        residual = center(error[:, None]).squeeze(1)
        return residual, None if pixel_jacobian is None else center(pixel_jacobian)

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        return self._condition(template, current - template, pixel_jacobian)
