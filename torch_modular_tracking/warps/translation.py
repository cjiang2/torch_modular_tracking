import torch
from torch import Tensor

from .base import BaseSSM


class Translation(BaseSSM):
    r"""Translation by $p = (t_x, t_y)$ pixels relative to the first frame.

    $$
    H(p) = \begin{bmatrix}
        1 & 0 & t_x \\
        0 & 1 & t_y \\
        0 & 0 & 1
    \end{bmatrix}
    $$
    """

    size = 2

    def state_to_matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[:2, 2] = state
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        return matrix[:2, 2]

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        return points + state

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        # dW/d(tx, ty) is the identity at every reference point.
        return gradient

    def compositional_update(self, state: Tensor, delta: Tensor) -> Tensor:
        """Composing two translations just adds their displacement vectors."""
        return self.additive_update(state, delta)

    def inverse(self, state: Tensor) -> Tensor:
        return -state
