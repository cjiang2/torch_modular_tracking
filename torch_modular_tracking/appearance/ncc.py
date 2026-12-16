import torch
from torch import Tensor

from ..errors import TrackingError
from .base import BaseAM


class NCC(BaseAM):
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

    @staticmethod
    def _normalize(values: Tensor) -> tuple[Tensor, Tensor]:
        # PerChannelNCC supplies one column per channel instead of a vector.
        centered = values - values.mean(0)
        norm = centered.norm(dim=0)
        noise = 2 * torch.finfo(values.dtype).eps * values.abs().amax(0)
        if (norm <= noise * len(values) ** 0.5).any():
            raise TrackingError("NCC needs a patch with nonzero contrast")
        return centered / norm, norm

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        reference, _ = self._normalize(template)
        unit, _ = self._normalize(current)
        # Near alignment, subtracting a rounded correlation from 1 loses precision.
        return 0.5 * (unit - reference).square().sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        reference, reference_norm = self._normalize(template)
        unit, norm = self._normalize(current)
        residual = unit - reference
        if pixel_jacobian is None:
            return residual, None

        centered = pixel_jacobian - pixel_jacobian.mean(0)
        # Differentiating normalization removes the change along the unit vector.
        tangent = centered - unit[..., None] * (unit[..., None] * centered).sum(0)
        # If C ≈ aT + b, IALK's template gradient lacks the factor a.
        # Dividing by ‖T − mean(T)‖ instead cancels that gain.
        scale = reference_norm if template_gradient else norm
        return residual, tangent / scale[..., None]
