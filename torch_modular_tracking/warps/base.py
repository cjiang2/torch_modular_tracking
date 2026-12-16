import torch
from torch import Tensor, nn

from ..errors import TrackingError


class BaseSSM(nn.Module):
    """Direct motion parameters. The zero state maps reference pixels to themselves."""

    size: int

    def identity(self, points: Tensor) -> Tensor:
        return points.new_zeros(self.size)

    def additive_update(self, state: Tensor, delta: Tensor) -> Tensor:
        return state + delta

    def matrix(self, state: Tensor) -> Tensor:
        """Return a 3×3 homogeneous matrix acting on column vectors."""
        raise NotImplementedError

    def from_matrix(self, matrix: Tensor) -> Tensor:
        raise NotImplementedError

    def compose(self, state: Tensor, delta: Tensor) -> Tensor:
        # The local increment acts on reference points first.
        return self.from_matrix(self.matrix(state) @ self.matrix(delta))

    def inverse(self, state: Tensor) -> Tensor:
        matrix = self.matrix(state)
        self._validate(matrix)
        try:
            return self.from_matrix(torch.linalg.inv(matrix))
        except torch.linalg.LinAlgError as exc:
            raise TrackingError("cannot invert a singular warp") from exc

    @staticmethod
    def _validate(matrix: Tensor):
        det = torch.linalg.det(matrix)
        if not torch.isfinite(det) or det.abs() <= 1e-8:
            raise TrackingError("singular or nonfinite warp")

    def forward(self, points: Tensor, state: Tensor) -> Tensor:
        """Warp N rows of (x, y) pixels. Affine models have a constant last row."""
        matrix = self.matrix(state)
        self._validate(matrix)
        return points @ matrix[:2, :2].T + matrix[:2, 2]

    def spatial_jacobian(self, points: Tensor, state: Tensor) -> Tensor:
        """dW/d(x, y): one 2×2 matrix, or one per point for a homography."""
        return self.matrix(state)[:2, :2]

    def pixel_jacobian(self, points: Tensor, state: Tensor, gradient: Tensor) -> Tensor:
        """Project N image gradients through dW/dstate, returning N×D."""
        raise NotImplementedError
