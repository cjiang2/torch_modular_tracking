import torch
from torch import Tensor

from ..errors import TrackingError
from .base import BaseSSM


class Homography(BaseSSM):
    """First eight entries of H − I in row-major order, with H[2, 2] = 1."""

    size = 8

    def matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix.view(-1)[:8] += state
        return matrix

    def from_matrix(self, matrix: Tensor) -> Tensor:
        # Composition and inversion can change the arbitrary projective scale.
        if not torch.isfinite(matrix[2, 2]) or matrix[2, 2].abs() <= 1e-8:
            raise TrackingError("cannot normalize the homography")
        identity = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
        return (matrix / matrix[2, 2] - identity).flatten()[:8]

    @staticmethod
    def _project(points: Tensor, matrix: Tensor) -> tuple[Tensor, Tensor]:
        z = points @ matrix[2, :2] + 1
        # A sign change puts the projective horizon inside the convex region.
        if not ((z > 1e-6).all() or (z < -1e-6).all()):
            raise TrackingError("homography crosses or approaches the projective horizon")
        xy = (points @ matrix[:2, :2].T + matrix[:2, 2]) / z[:, None]
        return xy, z

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        matrix = self.matrix(state)
        self._validate(matrix)
        return self._project(points, matrix)[0]

    def spatial_jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        matrix = self.matrix(state)
        xy, z = self._project(points, matrix)
        return (matrix[:2, :2] - xy[:, :, None] * matrix[2, :2]) / z[:, None, None]

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        xy, z = self._project(points, self.matrix(state))
        x, y = points.T
        gx, gy = gradient.T
        # The last two parameters change the denominator of both coordinates.
        h = -(gradient * xy).sum(1)
        rows = torch.stack((gx * x, gx * y, gx, gy * x, gy * y, gy, h * x, h * y), 1)
        return rows / z[:, None]
