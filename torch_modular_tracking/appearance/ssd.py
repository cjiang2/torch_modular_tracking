from torch import Tensor

from .base import BaseAM


class SSD(BaseAM):
    """Half the sum of squared differences between corresponding samples."""

    def residual(self, template: Tensor, current: Tensor) -> Tensor:
        return current - template

    def linearize(self, template, current, pixel_jacobian, *, template_gradient=False):
        return self.residual(template, current), pixel_jacobian
