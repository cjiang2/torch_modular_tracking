from .base import Appearance, jacobian_rows


class SSD(Appearance):
    r"""Half the sum of squared differences over $N$ aligned samples.

    For template $T$ and current patch $C$:

    $$
    d_{\mathrm{SSD}}(T, C) = \frac{1}{2}\sum_{i=1}^{N}(C_i - T_i)^2.
    $$
    """

    template_linearization = "at_match"

    def residual(self, template, current):
        return current - template

    def local_system(self, template, current, J_image):
        return self.residual(template, current).flatten(), jacobian_rows(J_image)
