import torch
from torch import Tensor

from ..errors import TrackingError
from .base import Appearance, jacobian_rows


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

    template_linearization = "at_match"

    def _columns(self, pixels: Tensor) -> Tensor:
        """Joint NCC normalizes all intensities together in one column."""
        return pixels.reshape(-1, 1)

    def _scale(self, unit: Tensor) -> float:
        # Average the squared distances across independently normalized columns.
        return unit.shape[1] ** -0.5

    def _residual_terms(self, template, current):
        # Normalize both patches along the sample axis and check contrast once.
        values = torch.stack((self._columns(template), self._columns(current)))
        centered = values - values.mean(1, keepdim=True)
        norms = centered.norm(dim=1)
        noise = 2 * torch.finfo(values.dtype).eps * values.abs().amax(1)
        if (norms <= noise * values.shape[1] ** 0.5).any():
            raise TrackingError("NCC needs a patch with nonzero contrast")
        reference, unit = centered / norms[:, None]
        return self._scale(unit) * (unit - reference), unit, norms[1]

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        return self._residual_terms(template, current)[0]

    def local_system(self, template, current, J_image):
        residual, unit, norm = self._residual_terms(template, current)
        # Differentiate centering, then project each direction onto the unit sphere's tangent.
        J = J_image.reshape(*unit.shape, -1)
        J = J - J.mean(0)
        u = unit[..., None]
        tangent = J - u * (u * J).sum(0)
        return residual.flatten(), self._scale(unit) * jacobian_rows(tangent / norm[:, None])

    def contrast_ratio(self, template: Tensor, current: Tensor) -> Tensor:
        """Convert template intensity changes to current units, one gain per column."""
        # Equal patch sizes make the ratio of standard deviations the ratio of centered norms.
        template_std = self._columns(template).std(dim=0, correction=0)
        current_std = self._columns(current).std(dim=0, correction=0)
        return current_std / template_std
