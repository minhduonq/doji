from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import zlib
import re

import numpy as np
from PIL import Image

LOW, TOP, THIN = 0.2, 0.5, 0.25
ANGLES = (15, 22, 30)
BAKE = "__bake404(THREE, root);"
_SIZE = "const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());"
_WIDTH = r"Math\.max\(__low\.x, __low\.z\)"
_HEIGHT = rf"__low\.y (?:<|<=|>=) [0-9]+(?:\.[0-9]+)? \* {_WIDTH}"
_DEPTH = rf"Math\.min\(__low\.x, __low\.z\) >= 0\.25 \* {_WIDTH}"
_TURN = re.compile(
    rf"(?:else )?if \({_HEIGHT}(?: && {_HEIGHT})?(?: && {_DEPTH})?\) "
    r"root\.rotation\.x = [0-9]+(?:\.[0-9]+)? \* Math\.PI / 180;"
)
_FLAT = ("if (root.rotation.x > 0 && __low.y < 0.2 * Math.max(__low.x, __low.z)) "
         "root.rotation.x = Math.max(root.rotation.x, 30 * Math.PI / 180);")
VIEWS = ("side_1", "side_2", "below", "above")
SYSTEM = "You compare renders of one 3D model with a product photo and answer in the JSON format asked for."
USER = (
    "The first image is the product photo. Each following image shows the SAME 3D model, leaned toward the viewer by a different amount. "
    "Each is a 2x2 sheet of four fixed cameras: top left = 30 degrees to one side, top right = 30 degrees to the other side, bottom left = from the front and slightly below, bottom right = from the front and above.\n"
    "A judge who has only the photo will look at these four views one by one and mark each view down when it shows the object differently from the photo: "
    "a face, opening, inside, top or underside the photo shows but the view hides, or one the view shows but the photo hides; an outline of other proportions; an object that looks tipped over where the photo shows it standing on the ground.\n"
    "For each sheet give every view a penalty from 0 (like the photo) to 10 (another object). Judge only what the leaning changes: ignore materials, colours and modelling faults, they are the same on every sheet. "
    "Then name the sheet with the lowest total. When two sheets are about equally good, set sure to false.")


def at_angle(source: str, angle: int) -> str | None:

    if type(angle) is not int or angle not in (0, *ANGLES):
        return None
    start = source.rfind(_SIZE)
    end = source.rfind(BAKE)
    if start < 0 or end <= start:
        return None
    # Replace only complete tilt statements in the final wrapper.
    start += len(_SIZE)
    lines = source[start:end].split("\n")
    if len(lines) < 3 or lines[0].strip() or lines[-1].strip():
        return None
    turns = [line.strip() for line in lines[1:-1]]
    if turns[-1] == _FLAT:
        turns.pop()
    if not turns or not turns[0].startswith("if ") or not all(map(_TURN.fullmatch, turns)):
        return None
    indent = lines[-1]
    turn = f"root.rotation.x = {angle} * Math.PI / 180;\n{indent}" if angle else ""
    return source[:start] + "\n" + indent + turn + source[end:]


def _visible(image: Image.Image) -> Image.Image:
    """Match the white background of the angle cameras, including transparent pixels."""
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        if rgba.getextrema()[3][0] < 255:
            white = Image.new("RGB", image.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            return white
    return image.convert("RGB")


def _check_png(data: bytes) -> None:
    """Verify complete rendered PNG chunks before accepting a decoded sheet."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("invalid render bytes")
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return
    view = memoryview(data)
    offset = 8
    while offset + 12 <= len(view):
        size = int.from_bytes(view[offset:offset + 4], "big")
        start = offset + 4
        end = start + 4 + size
        if end + 4 > len(view):
            break
        if zlib.crc32(view[start:end]) != int.from_bytes(view[end:end + 4], "big"):
            raise ValueError("damaged render chunk")
        offset = end + 4
        if view[start:start + 4] == b"IEND":
            if size or offset != len(view):
                raise ValueError("invalid render end")
            return
    raise ValueError("incomplete render")


def angles(sheet: bytes) -> tuple[int, ...]:
    _check_png(sheet)
    with Image.open(io.BytesIO(sheet)) as image:
        if image.size != (512, 256):
            return ()
        pair = np.asarray(_visible(image))
    box = []
    for i in range(2):
        tile = pair[:, i * 256:(i + 1) * 256]
        if not np.any(np.ptp(tile, axis=(0, 1))):
            return ()
        ys, xs = np.nonzero((tile < 245).any(-1))
        if ys.size == 0:
            return ()
        box.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
    wide, narrow = max(box[0][1], box[1][1]), min(box[0][1], box[1][1])
    ratio = max(box[0][0], box[1][0]) / wide
    if narrow >= THIN * wide and TOP <= ratio < 0.65:
        return (0, 15)
    if narrow < THIN * wide or not LOW <= ratio < TOP:
        return ()
    return ANGLES


def order(source: str, options: tuple[int, ...]) -> list[int]:

    out = list(options)
    random.Random(hashlib.sha256(source.encode()).hexdigest()).shuffle(out)
    return out


def check_sheet(data: bytes, size: int) -> None:
    _check_png(data)
    with Image.open(io.BytesIO(data)) as im:
        if im.size != (2 * size, 2 * size):
            raise ValueError("wrong angle sheet dimensions")
        im = _visible(im)
        seen = set()
        for x, y in ((0, 0), (size, 0), (0, size), (size, size)):
            tile = im.crop((x, y, x + size, y + size))
            if all(hi == lo for lo, hi in tile.getextrema()):
                raise ValueError("empty angle view")
            seen.add(hashlib.sha256(tile.tobytes()).digest())
        if len(seen) == 1:
            raise ValueError("all four angle views identical")


def _url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def content(photo: bytes, sheets: list[bytes]) -> list[dict]:
    target = Image.open(io.BytesIO(photo))
    target.thumbnail((768, 768))
    out = [{"type": "input_text", "text": USER + "\nPhoto:"}, {"type": "input_image", "image_url": _url(target), "detail": "high"}]
    for letter, sheet in zip("ABCD", sheets):
        with Image.open(io.BytesIO(sheet)) as image:
            out += [{"type": "input_text", "text": f"Sheet {letter}:"},
                    {"type": "input_image", "image_url": _url(_visible(image)), "detail": "high"}]
    return out


def schema(count: int) -> dict:
    letters = list("ABCD"[:count])
    views = {"type": "object", "additionalProperties": False, "required": list(VIEWS), "properties": {v: {"type": "number"} for v in VIEWS}}
    return {"format": {"type": "json_schema", "name": "lean_choice", "strict": True, "schema": {
        "type": "object", "additionalProperties": False, "required": ["photo_camera", "penalties", "best", "sure"],
        "properties": {"photo_camera": {"type": "string"},
                       "penalties": {"type": "object", "additionalProperties": False, "required": letters, "properties": {k: views for k in letters}},
                       "best": {"type": "string", "enum": letters}, "sure": {"type": "boolean"}}}}}


def choose(reply: str, options: list[int], top: int = 30) -> int:

    from decimal import Decimal
    marks = json.loads(reply, parse_float=Decimal)["penalties"]
    total = {a: sum(marks[k][v] for v in VIEWS) for k, a in zip("ABCD", options) if a <= top}
    return min(total, key=lambda a: (total[a], a))
