"""Projective maps on rows of (x, y) points."""

import torch
from torch import Tensor

from ..errors import TrackingError


def shift_origin(H: Tensor, center: Tensor) -> Tensor:
    """Express H about a new pixel origin c: T(−c) H T(c)."""
    T = torch.eye(3, dtype=H.dtype, device=H.device)
    T_inv = T.clone()
    T[:2, 2] = center
    T_inv[:2, 2] = -center
    return T_inv @ H @ T


def project_points(points: Tensor, H: Tensor) -> tuple[Tensor, Tensor]:
    """Apply H and return both the projected points and their homogeneous denominators."""
    z = points @ H[2, :2] + H[2, 2]
    # A sign change puts the projective horizon inside the convex region.
    if not ((z > 1e-6).all() or (z < -1e-6).all()):
        raise TrackingError("homography crosses or approaches the projective horizon")
    xy = (points @ H[:2, :2].T + H[:2, 2]) / z[:, None]
    return xy, z
