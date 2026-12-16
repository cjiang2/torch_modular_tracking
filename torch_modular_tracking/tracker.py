import torch
from torch import Tensor, nn

from .appearance import (
    CCRE, KLD, MI, NCC, RSCV, SAD, SCV, SPSS, SSD, SSIM, ZNCC,
    Charbonnier, GemanMcClure, PerChannelNCC,
)
from .errors import TrackingError
from .ops.sampling import in_frame, reference_grid
from .solvers import ESM, FALK, FCLK, IALK, ICLK
from .warps import ASRT, AST, IST, Affine, Homography, Isometry, Similitude, Translation


_APPEARANCE = {
    "ssd": SSD,
    "ncc": NCC,
    "per_channel_ncc": PerChannelNCC,
    "zncc": ZNCC,
    "spss": SPSS,
    "ssim": SSIM,
    "scv": SCV,
    "rscv": RSCV,
    "sad": SAD,
    "charbonnier": Charbonnier,
    "geman_mcclure": GemanMcClure,
    "kld": KLD,
    "mi": MI,
    "ccre": CCRE,
}
_WARPS = {
    "translation": Translation,
    "isometry": Isometry,
    "ist": IST,
    "similitude": Similitude,
    "ast": AST,
    "asrt": ASRT,
    "affine": Affine,
    "homography": Homography,
}
_SOLVERS = {"falk": FALK, "ialk": IALK, "fclk": FCLK, "iclk": ICLK, "esm": ESM}


def _build(kind, spec, choices, *dependencies):
    if isinstance(spec, str):
        spec = {"name": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
        raise ValueError(f"{kind} must be a name or a dictionary with a string 'name'")
    options = spec.copy()
    name = options.pop("name")
    if name not in choices:
        raise ValueError(f"unknown {kind} {name!r}; available: {', '.join(choices)}")
    return choices[name](*dependencies, **options)


class Tracker(nn.Module):
    """Track a fixed grayscale or RGB template. Coordinates are rows of (x, y) pixels.

    Pass one (1, H, W) or (3, H, W) frame at a time, preprocessed consistently.
    Coordinates refer to the processed image. Intensities are cast without rescaling.

    Pass component names or dictionaries such as {"name": "falk", "max_iters": 10}.
    Resolution is (columns, rows). The module's device and dtype control sampling.
    """

    def __init__(self, appearance="ssd", solver="falk", warp="translation", *, resolution=(50, 50)):
        super().__init__()
        if (
            not isinstance(resolution, (tuple, list))
            or len(resolution) != 2
            or any(type(n) is not int or n < 2 for n in resolution)
        ):
            raise ValueError("resolution must be (columns, rows), both integers >= 2")
        self.resolution = tuple(resolution)
        appearance = _build("appearance", appearance, _APPEARANCE)
        warp = _build("warp", warp, _WARPS)
        self.solver = _build("solver", solver, _SOLVERS, appearance, warp)

        # Runtime target data moves with .to(), independently of learned weights.
        self.register_buffer("state", torch.empty(0), persistent=False)
        self.register_buffer("vertices", None, persistent=False)
        self.register_buffer("points", None, persistent=False)
        self.register_buffer("template", None, persistent=False)
        self.frame_shape = None

    @property
    def appearance(self):
        return self.solver.appearance

    @property
    def warp(self):
        return self.solver.warp

    @property
    def region(self) -> Tensor:
        if self.vertices is None:
            raise RuntimeError("call initialize(frame, region) first")
        return self.warp(self.vertices, self.state)

    def _frame(self, frame) -> Tensor:
        image = torch.as_tensor(frame, device=self.state.device, dtype=self.state.dtype)
        if image.ndim != 3 or image.shape[0] not in (1, 3):
            raise ValueError("expected a grayscale (1, H, W) or RGB (3, H, W) frame")
        if min(image.shape[1:]) < 2:
            raise ValueError("frame height and width must both be at least 2")
        if not torch.isfinite(image).all():
            raise ValueError("frame contains nonfinite intensities")
        return image

    def initialize(self, frame, region) -> Tensor:
        """Set the reference from two opposite corners or V ordered convex vertices.

        An RGB reference requires RGB frames. A grayscale reference accepts
        either format and converts incoming RGB frames to grayscale.
        Sampling respects the caller's gradient mode. Use torch.inference_mode()
        around initialization and the update loop for inference-only sequences.
        """
        image = self._frame(frame)
        vertices, points = reference_grid(image, region, self.resolution)
        if len(points) < self.warp.size:
            raise ValueError("too few samples for this motion model; increase resolution")
        if isinstance(self.appearance, PerChannelNCC):
            self.appearance.channels = image.shape[0]
        template = self.solver.prepare(image, points)
        self.state = self.warp.identity(points)
        self.vertices, self.points, self.template = vertices, points, template
        self.frame_shape = image.shape
        return self.region

    def forward(self, frame, state: Tensor) -> tuple[Tensor, Tensor]:
        """Return (new state, warped vertices) without changing the stored pose."""
        if self.template is None:
            raise RuntimeError("call initialize(frame, region) first")
        image = self._frame(frame)
        if image.shape[1:] != self.frame_shape[1:]:
            raise ValueError(f"frame shape changed; expected spatial size {tuple(self.frame_shape[1:])}")
        if image.shape[0] != self.frame_shape[0]:
            if image.shape[0] == 1:
                raise ValueError("an RGB template requires an RGB frame")
            red, green, blue = image.split(1)
            image = 0.299 * red + 0.587 * green + 0.114 * blue
        if state.shape != self.state.shape:
            raise ValueError(f"expected state of shape {tuple(self.state.shape)}")
        new_state = self.solver(image, self.points, self.template, state.to(self.state))
        vertices = self.warp(self.vertices, new_state)
        if not in_frame(vertices, image):
            raise TrackingError("tracked region left the image")
        return new_state, vertices

    @torch.inference_mode()
    def update(self, frame) -> Tensor:
        """Track from the last accepted pose. A failed frame leaves it intact."""
        self.state, vertices = self.forward(frame, self.state)
        return vertices
