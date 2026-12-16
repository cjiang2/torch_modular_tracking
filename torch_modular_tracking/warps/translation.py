import torch
from torch import Tensor

from .base import BaseSSM


class Translation(BaseSSM):
    """Displacement (tx, ty) in pixels relative to the first frame."""

    size = 2

    def matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[:2, 2] = state
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        return matrix[:2, 2]

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        return points + state

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        # dW/d(tx, ty) is the identity at every reference point.
        return gradient

    def compose(self, state: Tensor, delta: Tensor) -> Tensor:
        return state + delta

    def inverse(self, state: Tensor) -> Tensor:
        return -state
