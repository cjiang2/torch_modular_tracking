import torch
from torch import Tensor

from .base import BaseSSM


class Affine(BaseSSM):
    """(tx, ty, a00, a01, a10, a11) maps x to (I + A)x + t."""

    size = 6

    def matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[:2, :2] += state[2:].reshape(2, 2)
        matrix[:2, 2] = state[:2]
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        delta = matrix[:2, :2] - torch.eye(2, device=matrix.device, dtype=matrix.dtype)
        return torch.cat((matrix[:2, 2], delta.flatten()))

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        x, y = points.T
        gx, gy = gradient.T
        return torch.stack((gx, gy, gx * x, gx * y, gy * x, gy * y), 1)
