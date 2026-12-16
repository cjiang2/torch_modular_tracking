import torch
from torch import Tensor

from ..errors import TrackingError
from .base import Appearance


def project(unit: Tensor, norm: Tensor, J_image: Tensor) -> Tensor:
    """Center each derivative column and remove its component along the unit vector."""
    columns = J_image.reshape(*unit.shape, -1)
    Q = columns - columns.mean(0)
    tangent = Q - unit[..., None] * (unit[..., None] * Q).sum(0)
    return (tangent / norm[:, None]).flatten(0, 1)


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

    # Joint NCC treats all intensities as one vector. PerChannelNCC uses K columns.
    channels = 1

    def _normalize(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        values = pixels.reshape(-1, self.channels)
        centered = values - values.mean(0)
        norm = centered.norm(dim=0)
        noise = 2 * torch.finfo(values.dtype).eps * values.abs().amax(0)
        if (norm <= noise * len(values) ** 0.5).any():
            raise TrackingError("NCC needs a patch with nonzero contrast")
        return centered / norm, norm

    def _scale(self, count: int) -> float:
        # Averaging K squared distances scales each residual by 1/√K.
        return self.channels ** -0.5

    def template_jacobian(self, template, J_image_T):
        unit, norm = self._normalize(template)
        return self._scale(len(template)) * project(unit, norm, J_image_T)

    def linearize(self, template, current, J_image=None, *, template_units=False):
        reference, template_norm = self._normalize(template)
        unit, current_norm = self._normalize(current)
        scale = self._scale(len(template))
        residual = scale * (unit - reference).flatten()
        if J_image is None:
            return residual, None

        # IALK still projects onto the current tangent, but in template intensity units.
        norm = template_norm if template_units else current_norm
        return residual, scale * project(unit, norm, J_image)
