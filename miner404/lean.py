from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import re

import numpy as np
from PIL import Image

LOW, MID, TOP, THIN = 0.2, 0.5, 0.65, 0.25
LOW_ANGLES, MID_ANGLES, TALL_ANGLES = (15, 22, 30), (0, 15, 22, 30), (0, 8)
MID_ABOVE, ABOVE_SIDE = 15, 1328
BAKE = "__bake404(THREE, root);"
_LINE = re.compile(r"\n[^\n]*__low\.[^\n]*root\.rotation\.x[^\n]*")
VIEWS = ("side_1", "side_2", "below", "above")
SYSTEM = "You compare renders of one 3D model with a product photo and answer in the JSON format asked for."
USER = (
    "The first image is the product photo. Each following image shows the SAME 3D model, leaned toward the viewer by a different amount. "
    "Each is a 2x2 sheet of four fixed cameras: top left = 30 degrees to one side, top right = 30 degrees to the other side, bottom left = from the front and slightly below, bottom right = from the front and above.\n"
    "Look at these four views one by one and mark each view down when it shows the object differently from the photo: "
    "a face, opening, inside, top or underside the photo shows but the view hides, or one the view shows but the photo hides; an outline of other proportions; an object that looks tipped over where the photo shows it standing on the ground.\n"
    "For each sheet give every view a penalty from 0 (like the photo) to 10 (another object). Judge only what the leaning changes: ignore materials, colours and modelling faults, they are the same on every sheet. "
    "Then name the sheet with the lowest total. When two sheets are about equally good, set sure to false.")


def at_angle(source: str, angle: int) -> str | None:
    text = _LINE.sub("", source)
    at = text.rfind(BAKE)
    if text == source or at < 0 or "root.rotation.x" in text[text.find("const __low"):]:
        return None
    return text[:at] + (f"root.rotation.x = {angle} * Math.PI / 180;\n  " if angle else "") + text[at:]


def kind(sheet: bytes) -> str:
    pair = np.asarray(Image.open(io.BytesIO(sheet)).convert("RGB"))
    box = []
    for i in range(2):
        ys, xs = np.nonzero((pair[:, i * 256:(i + 1) * 256] < 245).any(-1))
        if ys.size == 0:
            return "flat"
        box.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
    wide, narrow = max(box[0][1], box[1][1]), min(box[0][1], box[1][1])
    ratio = max(box[0][0], box[1][0]) / wide
    if narrow < THIN * wide or ratio < LOW:
        return "flat"
    if ratio >= TOP:
        return "tall"
    return "low" if ratio < MID else "mid"


def angles(sheet: bytes) -> tuple[int, ...]:
    return {"tall": TALL_ANGLES, "low": LOW_ANGLES}.get(kind(sheet), ())


def from_above(photo: bytes) -> bool:
    return Image.open(io.BytesIO(photo)).size == (ABOVE_SIDE, ABOVE_SIDE)


def upward(options: tuple[int, ...], base: int | None) -> tuple[int, ...]:
    if tuple(options) != LOW_ANGLES:
        return tuple(options)
    return tuple(a for a in options if base is not None and a >= base)


def order(source: str, options: tuple[int, ...]) -> list[int]:
    out = list(options)
    random.Random(hashlib.sha256(source.encode()).hexdigest()).shuffle(out)
    return out


def _url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def content(photo: bytes, sheets: list[bytes]) -> list[dict]:
    target = Image.open(io.BytesIO(photo))
    target.thumbnail((768, 768))
    out = [{"type": "input_text", "text": USER + "\nPhoto:"}, {"type": "input_image", "image_url": _url(target), "detail": "high"}]
    for letter, sheet in zip("ABCD", sheets):
        out += [{"type": "input_text", "text": f"Sheet {letter}:"},
                {"type": "input_image", "image_url": _url(Image.open(io.BytesIO(sheet))), "detail": "high"}]
    return out


def schema(count: int) -> dict:
    letters = list("ABCD"[:count])
    views = {"type": "object", "additionalProperties": False, "required": list(VIEWS), "properties": {v: {"type": "number"} for v in VIEWS}}
    return {"format": {"type": "json_schema", "name": "lean_choice", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["photo_camera", "penalties", "best", "sure"],
        "properties": {"photo_camera": {"type": "string"},
                       "penalties": {"type": "object", "additionalProperties": False, "required": letters, "properties": {k: views for k in letters}},
                       "best": {"type": "string", "enum": letters}, "sure": {"type": "boolean"}}}}}


def same(one: bytes, two: bytes) -> bool:
    a, b = (np.asarray(Image.open(io.BytesIO(x)).convert("RGB")) for x in (one, two))
    return a.shape == b.shape and bool((a == b).all())


def choose(reply: str, options: list[int], top: int = 30) -> int:
    marks = json.loads(reply)["penalties"]
    total = {a: sum(float(marks[k][v]) for v in VIEWS) for k, a in zip("ABCD", options) if a <= top}
    return min(total, key=lambda a: (total[a], a))
