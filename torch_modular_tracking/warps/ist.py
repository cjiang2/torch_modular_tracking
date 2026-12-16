import torch
from torch import Tensor

from .base import BaseSSM


class IST(BaseSSM):
    r"""Isotropic scaling and translation with state $p = (t_x, t_y, a)$.

    $$
    W(x,y) = ((1+a)x + t_x,\ (1+a)y + t_y).
    $$
    """

    size = 3

    def state_to_matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[0, 0] = matrix[1, 1] = 1 + state[2]
        matrix[:2, 2] = state[:2]
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        gx, gy = gradient.T
        return torch.stack((gx, gy, (gradient * points).sum(1)), 1)
