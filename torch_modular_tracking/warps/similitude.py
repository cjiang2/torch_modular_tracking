import torch
from torch import Tensor

from .base import BaseSSM


class Similitude(BaseSSM):
    """(tx, ty, a, b), where (1+a, b) = scale × (cos θ, sin θ)."""

    size = 4

    def matrix(self, state: Tensor) -> Tensor:
        tx, ty, a, b = state
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[0] = torch.stack((1 + a, -b, tx))
        matrix[1] = torch.stack((b, 1 + a, ty))
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return torch.stack((matrix[0, 2], matrix[1, 2], matrix[0, 0] - 1, matrix[1, 0]))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        x, y = points.T
        gx, gy = gradient.T
        # Scale and rotation directions at identity are (x, y) and (−y, x).
        return torch.stack((gx, gy, gx * x + gy * y, gy * x - gx * y), 1)
