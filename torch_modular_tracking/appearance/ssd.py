from .base import Appearance


class SSD(Appearance):
    r"""Half the sum of squared differences over $N$ aligned samples.

    For template $T$ and current patch $C$:

    $$
    d_{\mathrm{SSD}}(T, C) = \frac{1}{2}\sum_{i=1}^{N}(C_i - T_i)^2.
    $$
    """

    def template_jacobian(self, template, J_image_T):
        return J_image_T

    def linearize(self, template, current, J_image=None, *, template_units=False):
        return current - template, J_image
