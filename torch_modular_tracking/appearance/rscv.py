from .scv import SCV


class RSCV(SCV):
    r"""Reversed SCV, mapping current intensities back to the template.

    $$
    d(T,C) = \tfrac12\sum_i (e_i - E[e \mid \mathrm{bin}(C_i)])^2,\quad e=C-T.
    $$
    """

    # Bin assignments depend on the current patch.
    template_linearization = "per_pair"

    def residual(self, template, current):
        return self._center(current, current - template)
