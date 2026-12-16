import torch
from torch import Tensor

from ..errors import TrackingError
from .base import BaseAM


class NCC(BaseAM):
    """One minus normalized cross-correlation over the selected samples."""

    @staticmethod
    def _normalize(values: Tensor) -> tuple[Tensor, Tensor]:
        centered = values - values.mean()
        norm = centered.norm()
        noise = 2 * torch.finfo(values.dtype).eps * values.abs().max()
        if norm <= noise * values.numel() ** 0.5:
            raise TrackingError("NCC needs a patch with nonzero contrast")
        return centered / norm, norm

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        # Half the squared distance between unit vectors is 1 − their dot product.
        return self._normalize(current)[0] - self._normalize(template)[0]

    def linearize(self, template, current, pixel_jacobian, *, template_gradient=False):
        reference, reference_norm = self._normalize(template)
        unit, norm = self._normalize(current)
        centered = pixel_jacobian - pixel_jacobian.mean(0)
        # Differentiating normalization removes the change along the unit vector.
        tangent = centered - unit[:, None] * (unit @ centered)
        # If C ≈ aT + b, IALK's template gradient lacks the factor a.
        # Dividing by ‖T − mean(T)‖ instead cancels that gain.
        return unit - reference, tangent / (reference_norm if template_gradient else norm)
