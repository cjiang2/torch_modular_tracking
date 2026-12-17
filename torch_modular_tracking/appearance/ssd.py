from .base import Appearance


class SSD(Appearance):
    r"""Half the sum of squared differences over $N$ aligned samples.

    For template $T$ and current patch $C$:

    $$
    d_{\mathrm{SSD}}(T, C) = \frac{1}{2}\sum_{i=1}^{N}(C_i - T_i)^2.
    $$
    """

    reuse_template_jacobian = True

    def residual(self, template, current):
        return current - template
