import torch
from torch import Tensor

from ..errors import TrackingError
from .base import BaseSSM


class Homography(BaseSSM):
    r"""Projective warp with state $p = (p_0, \ldots, p_7)$ in row-major order.

    $$
    H(p) = \begin{bmatrix}
        1 + p_0 & p_1     & p_2 \\
        p_3     & 1 + p_4 & p_5 \\
        p_6     & p_7     & 1
    \end{bmatrix}
    $$

    For each pixel $(x, y)$, divide both transformed coordinates by
    $z = p_6 x + p_7 y + 1$.
    """

    size = 8

    def state_to_matrix(self, state: Tensor) -> Tensor:
        matrix = torch.eye(3, device=state.device, dtype=state.dtype)
        matrix.view(-1)[:8] += state
        return matrix

    def matrix_to_state(self, matrix: Tensor) -> Tensor:
        # Composition and inversion can change the arbitrary projective scale.
        if not torch.isfinite(matrix[2, 2]) or matrix[2, 2].abs() <= 1e-8:
            raise TrackingError("cannot normalize the homography")
        identity = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
        return (matrix / matrix[2, 2] - identity).flatten()[:8]

    def exponential_update(self, state: Tensor, delta: Tensor) -> Tensor:
        """Right-compose exp(A) while keeping the stored pose in pixel coordinates."""
        # The eight Jacobian columns are the entries of A except A[2,2].
        # Removing trace(A)/3 times I changes only projective scale, so at
        # identity this has exactly the same pixel derivatives as I + A.
        tangent = torch.cat((delta, delta.new_zeros(1))).reshape(3, 3)
        identity = torch.eye(3, device=delta.device, dtype=delta.dtype)
        generator = tangent - (tangent.trace() / 3) * identity
        return self.matrix_to_state(self.state_to_matrix(state) @ torch.linalg.matrix_exp(generator))

    @staticmethod
    def _project(points: Tensor, matrix: Tensor) -> tuple[Tensor, Tensor]:
        z = points @ matrix[2, :2] + 1
        # A sign change puts the projective horizon inside the convex region.
        if not ((z > 1e-6).all() or (z < -1e-6).all()):
            raise TrackingError("homography crosses or approaches the projective horizon")
        xy = (points @ matrix[:2, :2].T + matrix[:2, 2]) / z[:, None]
        return xy, z

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        matrix = self.state_to_matrix(state)
        self._validate(matrix)
        return self._project(points, matrix)[0]

    def spatial_jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        matrix = self.state_to_matrix(state)
        xy, z = self._project(points, matrix)
        return (matrix[:2, :2] - xy[:, :, None] * matrix[2, :2]) / z[:, None, None]

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        xy, z = self._project(points, self.state_to_matrix(state))
        x, y = points.T
        gx, gy = gradient.T
        # The last two parameters change the denominator of both coordinates.
        h = -(gradient * xy).sum(1)
        rows = torch.stack((gx * x, gx * y, gx, gy * x, gy * y, gy, h * x, h * y), 1)
        return rows / z[:, None]
