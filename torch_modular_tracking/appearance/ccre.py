from .mi import MI


class CCRE(MI):
    r"""Negative cross cumulative residual entropy, cumulative on the current side.

    $$
    d(T,C) = -\sum_{ij} P(C\ge i,T=j)
    \log\frac{P(C\ge i,T=j)}{P(C\ge i)p_T(j)}.
    $$
    """

    def _information(self, joint):
        survival = joint.flip(0).cumsum(0).flip(0)
        independent = survival.sum(1, keepdim=True) * joint.sum(0)
        log_ratio = (survival / independent).log()
        # A current bin contributes to all thresholds at or below it.
        return (survival * log_ratio).sum(), log_ratio.cumsum(0)
