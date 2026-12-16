import torch
from torch import Tensor

from .base import BaseSSM


class AST(BaseSSM):
    r"""Anisotropic scaling and translation with state $p = (t_x, t_y, a, c)$.

    $$
    W(x,y) = ((1+a)x + t_x,\ (1+c)y + t_y).
    $$
    """

    size = 4

    def state_to_matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[0, 0] = 1 + state[2]
        matrix[1, 1] = 1 + state[3]
        matrix[:2, 2] = state[:2]
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1, matrix[1, 1] - 1))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        return torch.cat((gradient, gradient * points), 1)
