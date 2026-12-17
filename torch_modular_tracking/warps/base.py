from math import isfinite

import torch
from torch import Tensor, nn

from ..errors import TrackingError


def valid_scale(scale: Tensor) -> bool:
    """Read the scalar once for both checks, leaving the tensor in the graph."""
    value = scale.item()
    return isfinite(value) and abs(value) > 1e-8


def rows(dx: tuple[Tensor, ...], dy: tuple[Tensor, ...]) -> Tensor:
    """Stack the two coordinate derivatives as one 2×D matrix per site."""
    return torch.stack(dx + dy, dim=1).unflatten(1, (2, len(dx)))


class Warp(nn.Module):
    """Map reference points to image coordinates. The zero state is identity."""

    dof: int

    def identity(self, points: Tensor) -> Tensor:
        return points.new_zeros(self.dof)

    def to_matrix(self, state: Tensor) -> Tensor:
        """Build the homogeneous matrix, starting with the common translation.

        Affine models fill in the linear block. Homography has its own parameter order.
        """
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix[:2, 2] = state[:2]
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        """Extract this warp's state vector from its 3×3 homogeneous matrix."""
        raise NotImplementedError

    def compose(self, state: Tensor, delta: Tensor) -> Tensor:
        """Apply the local warp to reference points first, then the current warp."""
        return self.from_matrix(self.to_matrix(state) @ self.to_matrix(delta))

    def inverse(self, state: Tensor) -> Tensor:
        """Return the state that undoes the current warp."""
        matrix = self.to_matrix(state)
        self._validate(matrix)
        try:
            return self.from_matrix(torch.linalg.inv(matrix))
        except torch.linalg.LinAlgError as exc:
            raise TrackingError("cannot invert a singular warp") from exc

    @staticmethod
    def _validate(matrix: Tensor):
        if not valid_scale(torch.linalg.det(matrix)):
            raise TrackingError("singular or nonfinite warp")

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        """Apply the affine map to N rows of (x, y) coordinates."""
        matrix = self.to_matrix(state)
        self._validate(matrix)
        return points @ matrix[:2, :2].T + matrix[:2, 2]

    def spatial_jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        """dW/d(x, y): one 2×2 matrix, or one per point for a homography."""
        return self.to_matrix(state)[:2, :2]

    def jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        """dW/dstate, shape (N, 2, D), in the order of the state parameters."""
        raise NotImplementedError

    def right_jacobian(
        self, points: Tensor, state: Tensor, J_identity: Tensor | None = None
    ) -> Tensor:
        """Differentiate W_state(W_delta(x)) using the increment's pixel derivative at zero."""
        if J_identity is None:
            J_identity = self.jacobian(points, self.identity(points))
        return self.spatial_jacobian(points, state) @ J_identity
