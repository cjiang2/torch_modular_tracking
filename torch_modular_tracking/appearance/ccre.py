from .mi import MI


class CCRE(MI):
    r"""Negative cross cumulative residual entropy, cumulative on the current side.

    $$
    d(T,C) = -\sum_{ij} P(C\ge i,T=j)
    \log\frac{P(C\ge i,T=j)}{P(C\ge i)p_T(j)}.
    $$
    """

    cumulative = True
