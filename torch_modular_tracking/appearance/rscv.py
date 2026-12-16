from .scv import SCV


class RSCV(SCV):
    r"""Reversed SCV, mapping current intensities back to the template.

    $$
    d(T,C) = \tfrac12\sum_i (e_i - E[e \mid \mathrm{bin}(C_i)])^2,\quad e=C-T.
    $$
    """

    reweight = True

    def linearize(self, template, current, pixel_jacobian=None, *, template_gradient=False):
        return self._condition(current, current - template, pixel_jacobian)
