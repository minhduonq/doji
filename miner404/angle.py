"""Per-object tilt for low objects: the angle whose level front view outline matches the photo's outline best.
No model call. Only the 15 degree tilt line of the chain wrapper is changed, and only when another angle leads clearly."""

from __future__ import annotations

import io
from collections.abc import Callable

import numpy as np
from PIL import Image

from . import measure_own

LINE = "root.rotation.x = 15 * Math.PI / 180;"
DEFAULT = 15
ANGLES = (15, 22, 30)  # never below the default (lowering lost in earlier duels); no 40: near a stand-up, which lost 0W 5L 1D in R8
MARGIN = 0.02  # outline overlap an angle must gain over the default to replace it


def with_angle(source: str, angle: int) -> str:
    return source.replace(LINE, f"root.rotation.x = {angle} * Math.PI / 180;", 1)


def _mask(png: bytes) -> np.ndarray:
    rgb = Image.open(io.BytesIO(png)).convert("RGB").resize((measure_own.S, measure_own.S), Image.BILINEAR)
    return measure_own.render_mask(np.asarray(rgb).astype(np.float32))


def best_angle(image: bytes, source: str, render: Callable[[str], bytes]) -> tuple[int, dict[int, float]]:
    """(angle, scores). DEFAULT when the source has no single tilt line, the object is not low (the line does not fire),
    the photo outline is unusable, or no angle leads the default by MARGIN."""
    if source.count(LINE) != 1:
        return DEFAULT, {}
    photo = measure_own.photo_mask(image)
    if photo is None:
        return DEFAULT, {}
    target = photo[0]
    scores: dict[int, float] = {}
    first: np.ndarray | None = None
    for angle in ANGLES:
        mask = _mask(render(with_angle(source, angle)))
        if mask.sum() <= 20:
            return DEFAULT, {}
        if angle == DEFAULT:
            first = mask
        elif first is not None and np.array_equal(mask, first):
            return DEFAULT, {}  # the tilt line did not fire: not a low object
        scores[angle] = measure_own.iou(target, mask)
    best = max(ANGLES, key=lambda a: (scores[a], -a))
    return (best if scores[best] - scores[DEFAULT] >= MARGIN else DEFAULT), scores
