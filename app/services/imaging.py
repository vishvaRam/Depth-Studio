"""Pillow / NumPy helpers for depth maps, subject masks and background blur."""

from __future__ import annotations

from io import BytesIO
from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter

from ..config import MAX_BLUR_FRACTION

# Share of the normalized depth range the sharp → blurred ramp covers at mid focus.
_RAMP_PEAK = 0.55
# Sharpness above which a pixel counts as part of the still-sharp subject: the plate
# replaces it with surrounding colour so it cannot smear into the bokeh.
_PLATE_CORE = 0.85


def fit_long_side(img: Image.Image, max_side: int) -> Tuple[Image.Image, float]:
    """Downscale so the longest side is at most ``max_side``; returns the scale used."""
    width, height = img.size
    if max(width, height) <= max_side:
        return img, 1.0
    scale = max_side / max(width, height)
    resized = img.resize(
        (max(1, round(width * scale)), max(1, round(height * scale))),
        Image.LANCZOS,
    )
    return resized, scale


def _disparity(depth: np.ndarray) -> np.ndarray:
    """Inverse depth with non-finite (sky) pixels mapped to zero."""
    finite = np.isfinite(depth)
    inv = np.zeros_like(depth, dtype=np.float32)
    inv[finite] = 1.0 / np.clip(depth[finite], 1e-3, None)
    return inv


def normalize_disparity(disparity: np.ndarray) -> np.ndarray:
    """Robustly normalize disparity to 0..1 using 1st/99th percentiles."""
    valid = disparity[disparity > 0]
    if valid.size == 0:
        return np.zeros_like(disparity)
    low, high = np.percentile(valid, [1.0, 99.0])
    return np.clip((disparity - low) / (high - low + 1e-8), 0.0, 1.0)


def _sharpness(norm: np.ndarray, focus: float, feather: float) -> np.ndarray:
    """1 at the nearest depth, falling to 0 at the focus plane.

    The ramp is anchored at the near end of the depth range instead of being a narrow
    band around a threshold, so the blur strength follows the depth map itself: a
    surface receding into the distance — the ground, a road, a wall — goes gradually
    soft over its whole extent instead of staying sharp and then snapping out of focus
    on a line. It is still measured in *depth*, so a silhouette (a depth jump) keeps
    its crisp edge.
    """
    focus = float(np.clip(focus, 0.0, 1.0))
    feather = float(np.clip(feather, 0.0, 1.0))
    # Depth where the scene is fully out of focus. Feather pulls it towards the camera,
    # which stretches the ramp and makes the falloff even softer.
    plane = (1.0 - focus) * (1.0 - 0.4 * feather)
    # Transition width. It has to shrink at both ends of the slider — 100% keeps the
    # frame sharp, 0% blurs all of it — and in between it is wide enough to span the
    # scene, which is what makes the falloff read as gradual.
    span = max(1e-3, 4.0 * _RAMP_PEAK * focus * (1.0 - focus))
    t = np.clip((norm - plane) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)  # smoothstep


def compute_alpha(
    depth: np.ndarray,
    focus: float = 0.55,
    feather: float = 0.0,
) -> np.ndarray:
    """Sharpness map, 255 where the scene is in focus, 0 where it is fully blurred.

    ``focus`` is how much of the depth range stays sharp: 0 keeps almost nothing
    sharp, 1 keeps everything. ``feather`` stretches the sharp → out-of-focus ramp
    towards the camera so the transition is gradual rather than a hard cut.
    """
    norm = normalize_disparity(_disparity(depth))
    return (_sharpness(norm, focus, feather) * 255.0).astype(np.uint8)


def alpha_to_mask_png(alpha: np.ndarray) -> bytes:
    """RGBA mask (white, alpha = subject) for CSS ``mask-image``."""
    rgba = np.empty((*alpha.shape, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = alpha
    buffer = BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def alpha_to_preview_png(alpha: np.ndarray) -> bytes:
    """Greyscale mask preview: white subject on black."""
    buffer = BytesIO()
    Image.fromarray(alpha, "L").save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def _fast_gaussian(img: Image.Image, sigma: float) -> Image.Image:
    """Gaussian blur that downsamples first so large radii stay cheap."""
    if sigma <= 0:
        return img
    if sigma <= 12:
        return img.filter(ImageFilter.GaussianBlur(sigma))
    factor = 12.0 / sigma
    small = img.resize(
        (max(1, round(img.width * factor)), max(1, round(img.height * factor))),
        Image.BILINEAR,
    )
    small = small.filter(ImageFilter.GaussianBlur(12))
    return small.resize(img.size, Image.BILINEAR)


def _background_plate(img: Image.Image, mask: Image.Image) -> Image.Image:
    """The photo with the subject replaced by a diffusion of the surrounding background.

    Blurring the photo as-is smears the subject's own colours (a white shirt, a bright
    face) outward, so a ring of "blurred subject" stays just outside the mask and reads
    as a glowing edge. Blurring this plate instead keeps the bokeh free of that bleed.
    """
    scale = max(1, round(max(img.size) / 480))
    small = img.resize(
        (max(1, img.width // scale), max(1, img.height // scale)), Image.BILINEAR
    )
    weight = mask.resize(small.size, Image.BILINEAR)
    filled = small
    # Each pass pulls background colour a little further under the subject; known
    # background pixels are restored every time, so only the hole changes.
    for radius in (1, 2, 4, 8, 16):
        filled = Image.composite(
            filled.filter(ImageFilter.GaussianBlur(radius)), filled, weight
        )
    if filled.size != img.size:
        filled = filled.resize(img.size, Image.BILINEAR)
    return Image.composite(filled, img, mask)


def composite_bokeh(
    img: Image.Image,
    depth: np.ndarray,
    blur: float,
    focus: float,
    feather: float,
) -> Image.Image:
    """Depth-of-field render: sharp in the near field, softer the further away.

    The blur *amount* ramps with depth instead of switching between "sharp" and
    "blurred" at a threshold, so the ground and the background melt progressively.
    Levels are blended rather than alpha-mixed, which avoids the ghosted double edge
    you get from fading a sharp image into a heavily blurred one.
    """
    if blur <= 0:
        return img
    sigma = max(0.5, (blur / 100.0) * MAX_BLUR_FRACTION * img.width)
    norm = normalize_disparity(_disparity(depth))
    sharp = _sharpness(norm, focus, feather)

    # Only the still-sharp part is replaced in the blur source, so its colours cannot
    # smear outward; everything already out of focus keeps its real pixels, otherwise
    # the plate would tint it.
    core = Image.fromarray(
        np.where(sharp >= _PLATE_CORE, 255, 0).astype(np.uint8), "L"
    )
    if core.size != img.size:
        core = core.resize(img.size, Image.BILINEAR)
    plate = _background_plate(img, core)

    levels = (
        img,
        # The lightest level blurs the real pixels: its kernel is only a few pixels wide,
        # so it needs no bleed protection, and the plate's low-resolution diffusion would
        # otherwise show as a smear over the still-sharp near field.
        _fast_gaussian(img, sigma * 0.15),
        _fast_gaussian(plate, sigma * 0.4),
        _fast_gaussian(plate, sigma * 0.7),
        _fast_gaussian(plate, sigma),
    )
    defocus = np.clip(1.0 - sharp, 0.0, 1.0)
    steps = len(levels) - 1
    output = levels[0]
    for index in range(1, len(levels)):
        weight = np.clip(steps * defocus - (index - 1), 0.0, 1.0)
        mask = Image.fromarray((weight * 255.0).astype(np.uint8), "L")
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.BILINEAR)
        output = Image.composite(levels[index], output, mask)
    return output


def depth_heatmap_png(depth: np.ndarray) -> bytes:
    """Turbo-coloured depth preview (red = near, blue = far)."""
    from matplotlib import colormaps  # imported lazily: heavy and only used for previews

    norm = normalize_disparity(_disparity(depth))
    rgba = colormaps["turbo"](norm)
    rgb = (rgba[..., :3] * 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(rgb, "RGB").save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def encode_jpeg(img: Image.Image, quality: int) -> bytes:
    buffer = BytesIO()
    img.save(buffer, "JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def encode_png(img: Image.Image) -> bytes:
    buffer = BytesIO()
    img.save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def make_thumbnail(img: Image.Image, width: int) -> Image.Image:
    if img.width <= width:
        return img.copy()
    height = max(1, round(img.height * width / img.width))
    return img.resize((width, height), Image.LANCZOS)
