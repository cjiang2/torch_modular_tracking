import torch
from torch import Tensor

from .base import Warp, rows


class AST(Warp):
    r"""Anisotropic scaling and translation with state $p = (t_x, t_y, a, c)$.

    $$
    W(x,y) = ((1+a)x + t_x,\ (1+c)y + t_y).
    $$
    """

    dof = 4

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = super().to_matrix(state)
        matrix.diagonal()[:2] += state[2:]
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return torch.cat((matrix[:2, 2], matrix.diagonal()[:2] - 1))

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        x, y = points.T
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        return rows((one, zero, x, zero), (zero, one, zero, y))
