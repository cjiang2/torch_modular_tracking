from math import isfinite

import torch
from torch import Tensor

from .base import Appearance


class HistogramAppearance(Appearance):
    """Cubic B-spline bin assignments shared by KLD, MI and CCRE."""

    def __init__(self, bins: int = 24, value_range: tuple[float, float] | None = None):
        super().__init__()
        if type(bins) is not int or bins < 4:
            raise ValueError("bins must be an integer >= 4")
        if value_range is not None:
            lo, hi = value_range
            if not (isfinite(lo) and isfinite(hi) and lo < hi):
                raise ValueError("value_range must have finite, increasing bounds")
        self.bins = bins
        self.value_range = value_range

    def _soft_bins(
        self, template: Tensor, current: Tensor, *, derivatives=False
    ) -> tuple[Tensor, Tensor | None]:
        """Return (2, N*C, bins) weights and optional slopes on a common intensity axis."""
        values = torch.stack((template.flatten(), current.flatten()))
        if self.value_range is None:
            # Use the same bins in either order. Whole-unit bounds stay fixed
            # under small intensity changes and give [0, 1] for unit images.
            lo = values.amin().floor()
            hi = values.amax().ceil().maximum(lo + 1)
        else:
            lo, hi = self.value_range
        # Leave a bin on either side so each cubic kernel sums to one.
        scale = (self.bins - 3) / (hi - lo)
        positions = 1 + (values.clamp(lo, hi) - lo) * scale
        centers = torch.arange(self.bins, device=values.device, dtype=values.dtype)
        offset = positions[..., None] - centers
        radius = offset.abs()
        tail = (2 - radius).clamp_min(0)
        inner = radius < 1
        weights = torch.where(inner, 2 / 3 - radius.square() + radius**3 / 2, tail**3 / 6)
        # Smooth each marginal before forming products. Empty bins stay finite
        # without introducing spurious dependence between constant patches.
        floor = 1e-8
        mass = 1 + self.bins * floor
        weights = (weights + floor) / mass
        if not derivatives:
            return weights, None

        slope = torch.where(inner, (1.5 * radius - 2) * offset, -0.5 * offset.sign() * tail.square())
        inside = (values >= lo) & (values <= hi)
        return weights, slope * scale * inside[..., None] / mass
