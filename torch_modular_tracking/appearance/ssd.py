from torch import Tensor

from .base import BaseAM


class SSD(BaseAM):
    r"""Half the sum of squared differences over $N$ aligned samples.

    For template $T$ and current patch $C$:

    $$
    d_{\mathrm{SSD}}(T, C) = \frac{1}{2}\sum_{i=1}^{N}(C_i - T_i)^2.
    $$
    """

    def compute_mat(self, template: Tensor, current: Tensor) -> Tensor:
        return 0.5 * (current - template).square().sum()

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        return current - template, pixel_jacobian
