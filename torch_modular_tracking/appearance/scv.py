import torch
from torch import Tensor

from .base import Appearance


class SCV(Appearance):
    r"""Sum of conditional variance, mapping template intensities to current ones.

    $$
    d(T,C) = \tfrac12\sum_i (e_i - E[e \mid \mathrm{bin}(T_i)])^2,\quad e=C-T.
    $$

    Fit a mean offset per bin so an identity map preserves sub-bin intensities.
    """

    template_linearization = "at_match"

    def __init__(self, bins: int = 64):
        super().__init__()
        if type(bins) is not int or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        self.bins = bins

    def _center(self, source: Tensor, error: Tensor) -> Tensor:
        """Subtract the mean error within each intensity bin."""
        # Bin assignments are discrete; only the errors within a bin vary locally.
        source = source.detach().flatten()
        error = error.flatten()
        lo, hi = source.aminmax()
        span = (hi - lo).clamp_min(torch.finfo(source.dtype).eps)
        index = ((source - lo) / span * (self.bins - 1)).round().long()
        means = error.new_zeros(self.bins)
        means.scatter_reduce_(0, index, error, "mean", include_self=False)
        return error - means[index]

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        return self._center(template, current - template)
