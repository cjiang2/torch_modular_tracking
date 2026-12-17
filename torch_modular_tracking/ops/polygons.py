"""Polygon geometry and reference grids in pixel-center (x, y) coordinates."""

from math import isfinite

import torch
from torch import Tensor


def _roundoff(points: Tensor) -> float:
    """Relative tolerance for deciding when a point lies on an edge."""
    return 2 * torch.finfo(points.dtype).eps if points.is_floating_point() else 0.0


def _edge_sides(vertices: Tensor, points: Tensor) -> Tensor:
    """Signed cross products of every directed edge with every point."""
    edges = vertices.roll(-1, 0) - vertices
    offsets = points[:, None] - vertices
    cross = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
    # A fractional grid point on a sloped edge may round to either side.
    # Convert coordinate roundoff to cross-product units for each edge.
    tolerance = _roundoff(vertices) * vertices.abs().amax() * edges.abs().sum(1)
    return torch.where(cross.abs() <= tolerance, 0.0, cross)


def is_convex(vertices: Tensor) -> bool:
    """Check a V×2 outline in either winding, rejecting crossed or repeated edges."""
    if len(vertices) < 3 or len(vertices.unique(dim=0)) != len(vertices):
        return False
    # All vertices must lie on the same side of every directed edge.
    # Both signs mean a crossing or indentation; neither means zero area.
    sides = _edge_sides(vertices, vertices)
    return bool((sides < 0).any() != (sides > 0).any())


def inside_polygon(vertices: Tensor, points: Tensor) -> Tensor:
    """Include the boundary for either winding of an ordered convex polygon."""
    sides = _edge_sides(vertices, points)
    return (sides >= 0).all(1) | (sides <= 0).all(1)


def convex_hull(points: Tensor) -> Tensor:
    """Andrew's monotone chain, omitting duplicates and intermediate edge points."""
    # Make one host copy for sorting and branching, even for a CUDA selection.
    coordinates = points.tolist()
    if not all(isfinite(x) and isfinite(y) for x, y in coordinates):
        raise ValueError("polygon coordinates must be finite")
    ordered = sorted(set(map(tuple, coordinates)))
    if len(ordered) <= 1:
        return points[:1]

    # Use the same edge tolerance as the mask: roundoff on a fractional line
    # must not turn three collinear points into a very thin triangle.
    tolerance = _roundoff(points) * max(max(abs(x), abs(y)) for x, y in ordered)

    def left_turn(a, b, c):
        dx, dy = c[0] - a[0], c[1] - a[1]
        cross = (b[0] - a[0]) * dy - (b[1] - a[1]) * dx
        return cross > tolerance * (abs(dx) + abs(dy))

    def chain(sequence):
        hull = []
        for point in sequence:
            while len(hull) >= 2 and not left_turn(hull[-2], hull[-1], point):
                hull.pop()
            hull.append(point)
        return hull

    # Each chain ends where the other begins.
    lower = chain(ordered)
    upper = chain(reversed(ordered))
    return points.new_tensor(lower[:-1] + upper[:-1])


@torch.no_grad()
def prepare_region(region: Tensor, padding: float = 0) -> tuple[Tensor, Tensor]:
    """Return the points to track and the convex polygon to sample.

    Two unpadded points denote opposite rectangle corners. Otherwise preserve
    every input row, including interior points, in the caller's order.
    """
    if type(padding) not in (int, float) or not isfinite(padding) or padding < 0:
        raise ValueError("padding must be a finite nonnegative pixel distance")
    if region.ndim != 2 or region.shape[1] != 2 or len(region) == 0:
        raise ValueError("region must contain at least one (x, y) point")

    vertices = region.clone() if region.is_floating_point() else region.float()
    if len(vertices) == 2 and padding == 0:
        lo, hi = vertices.amin(0), vertices.amax(0)
        top_right = torch.stack((hi[0], lo[1]))
        bottom_left = torch.stack((lo[0], hi[1]))
        vertices = torch.stack((lo, top_right, hi, bottom_left))

    # The padded support is the hull of a square around each selected point.
    corners = vertices
    if padding:
        offsets = vertices.new_tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * padding
        corners = (vertices[:, None] + offsets).reshape(-1, 2)
    polygon = convex_hull(corners)
    if len(polygon) < 3:
        raise ValueError("degenerate region: add positive padding or select a larger area")
    return vertices, polygon


def masked_grid(
    vertices: Tensor, resolution: tuple[int, int], *, image_shape: tuple[int, int] | None = None
) -> Tensor:
    """Span the in-image bounding box and keep sites inside or on the polygon."""
    lo, hi = vertices.amin(0), vertices.amax(0)
    if image_shape is not None:
        # Clip the grid extent, not the vertices: sloped edges must stay put.
        height, width = image_shape
        if height < 2 or width < 2:
            raise ValueError("a sampling region needs at least two image rows and columns")
        lo = lo.clamp_min(0)
        hi = hi.minimum(hi.new_tensor([width - 1, height - 1]))
    cols, rows = resolution
    xs = torch.linspace(lo[0], hi[0], cols, device=lo.device, dtype=lo.dtype)
    ys = torch.linspace(lo[1], hi[1], rows, device=lo.device, dtype=lo.dtype)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    points = torch.stack((x, y), dim=-1).reshape(-1, 2)
    return points[inside_polygon(vertices, points)]
