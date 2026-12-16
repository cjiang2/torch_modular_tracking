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

    condition_on_current = False

    def __init__(self, bins: int = 64):
        super().__init__()
        if type(bins) is not int or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        self.bins = bins

    def _center(self, source: Tensor, values: Tensor) -> Tensor:
        """Subtract the conditional mean of each column within each intensity bin."""
        lo, hi = source.aminmax()
        span = (hi - lo).clamp_min(torch.finfo(source.dtype).eps)
        index = ((source - lo) / span * (self.bins - 1)).round().long()
        means = values.new_zeros(self.bins, values.shape[1])
        means.scatter_reduce_(0, index[:, None].expand_as(values), values, "mean", include_self=False)
        return values - means[index]

    def template_jacobian(self, template, J_image_T):
        if self.condition_on_current:
            return None
        return self._center(template, J_image_T)

    def linearize(self, template, current, J_image=None, *, template_units=False):
        source = current if self.condition_on_current else template
        error = (current - template)[:, None]
        # For fixed bin assignments, the error and all its derivatives center alike.
        columns = error if J_image is None else torch.cat((error, J_image), dim=1)
        centered = self._center(source, columns)
        return centered[:, 0], None if J_image is None else centered[:, 1:]
