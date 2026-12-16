import torch
from torch import Tensor

from .base import Warp, rows


class IST(Warp):
    r"""Isotropic scaling and translation with state $p = (t_x, t_y, a)$.

    $$
    W(x,y) = ((1+a)x + t_x,\ (1+a)y + t_y).
    $$
    """

    dof = 3

    def to_matrix(self, state: Tensor) -> Tensor:
        matrix = super().to_matrix(state)
        matrix.diagonal()[:2] += state[2]
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1))

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        x, y = points.T
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        return rows((one, zero, x), (zero, one, y))
