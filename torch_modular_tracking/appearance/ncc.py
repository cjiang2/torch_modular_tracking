import torch
from torch import Tensor

from ..errors import TrackingError
from .base import Appearance


class NCC(Appearance):
    r"""One minus normalized cross-correlation over $N$ aligned samples.

    Center and normalize each nonconstant patch $X$:

    $$
    \bar{X} = \frac{1}{N}\sum_{i=1}^{N} X_i, \qquad
    \hat{X} = \frac{X - \bar{X}}{\lVert X - \bar{X} \rVert_2}.
    $$

    For template $T$ and current patch $C$:

    $$
    d_{\mathrm{NCC}}(T, C) = 1 - \hat{T}^{\top}\hat{C}
    = \frac{1}{2}\lVert \hat{C} - \hat{T} \rVert_2^2.
    $$
    """

    reuse_template_jacobian = True

    def _columns(self, pixels: Tensor) -> Tensor:
        """Joint NCC normalizes all intensities together in one column."""
        return pixels.reshape(-1, 1)

    def _normalize(self, pixels: Tensor) -> Tensor:
        values = self._columns(pixels)
        centered = values - values.mean(0)
        norm = centered.norm(dim=0)
        noise = 2 * torch.finfo(values.dtype).eps * values.abs().amax(0)
        if (norm <= noise * len(values) ** 0.5).any():
            raise TrackingError("NCC needs a patch with nonzero contrast")
        return centered / norm

    def _scale(self, unit: Tensor) -> float:
        # Average the squared distances across independently normalized columns.
        return unit.shape[1] ** -0.5

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        reference = self._normalize(template)
        unit = self._normalize(current)
        return self._scale(unit) * (unit - reference)

    def contrast_ratio(self, template: Tensor, current: Tensor) -> Tensor:
        """Convert template intensity changes to current units, one gain per column."""
        # Equal patch sizes make the ratio of standard deviations the ratio of centered norms.
        template_std = self._columns(template).std(dim=0, correction=0)
        current_std = self._columns(current).std(dim=0, correction=0)
        return current_std / template_std
