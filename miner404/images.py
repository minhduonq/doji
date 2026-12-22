import base64
import io

import numpy as np
from PIL import Image

CLOSEUP_SIDE = 1024
VIEW_MIN, VIEW_MAX = 512, 768
SHEET_TILE = 384


def png_data_url(image: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image).decode("ascii")


def data_url(image: bytes) -> str:
    kind = "jpeg" if image.startswith(b"\xff\xd8") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(image).decode("ascii")


def to_jpeg(image: Image.Image | bytes) -> bytes:
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=90, subsampling=0)
    return buffer.getvalue()


def zoomed_views(grid: bytes, columns: int = 2, rows: int = 2, paint: bytes | None = None) -> list[bytes]:
    """Close-ups framed on the white render `grid`; cut from `paint` (the same views on another background) when given."""
    image = Image.open(io.BytesIO(grid)).convert("RGB")
    pixels = np.asarray(image)
    width, height = image.width // columns, image.height // rows
    boxes: list[tuple[int, int, int, int] | None] = []
    for row in range(rows):
        for column in range(columns):
            top, left = row * height, column * width
            mask = (pixels[top:top + height, left:left + width] < 250).any(axis=2)
            ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
            boxes.append((left + int(xs[0]), top + int(ys[0]), left + int(xs[-1]) + 1, top + int(ys[-1]) + 1)
                         if ys.size else None)
    sides = [max(box[2] - box[0], box[3] - box[1]) for box in boxes if box is not None]
    side = min(min(width, height), int(max(sides, default=min(width, height)) * 1.16) + 2)
    output = min(VIEW_MAX, max(VIEW_MIN, side))
    painted = Image.open(io.BytesIO(paint)).convert("RGB") if paint is not None else None
    views = []
    for index, box in enumerate(boxes):
        row, column = divmod(index, columns)
        tile_left, tile_top = column * width, row * height
        center_x = (box[0] + box[2]) // 2 if box else tile_left + width // 2
        center_y = (box[1] + box[3]) // 2 if box else tile_top + height // 2
        left = min(max(center_x - side // 2, tile_left), tile_left + width - side)
        top = min(max(center_y - side // 2, tile_top), tile_top + height - side)
        crop = (painted if paint is not None else image).crop((left, top, left + side, top + side))
        if side != output:
            crop = crop.resize((output, output), Image.Resampling.LANCZOS)
        views.append(to_jpeg(crop))
    return views


def view_sheet(views: list[bytes]) -> bytes:
    gap = 6
    sheet = Image.new("RGB", (2 * SHEET_TILE + gap, 2 * SHEET_TILE + gap), (200, 200, 200))
    for index, view in enumerate(views):
        row, column = divmod(index, 2)
        tile = Image.open(io.BytesIO(view)).convert("RGB").resize((SHEET_TILE, SHEET_TILE), Image.Resampling.LANCZOS)
        sheet.paste(tile, (column * (SHEET_TILE + gap), row * (SHEET_TILE + gap)))
    return to_jpeg(sheet)


def object_closeup(image: bytes) -> bytes | None:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.9:
        return None
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    pad = 0.08 * max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0]))
    left, right = max(0.0, xs[0] - pad) / 256, min(256.0, xs[-1] + 1 + pad) / 256
    top, bottom = max(0.0, ys[0] - pad) / 256, min(256.0, ys[-1] + 1 + pad) / 256
    if (right - left) * (bottom - top) > 0.6:
        return None
    crop = photo.crop((int(left * photo.width), int(top * photo.height),
                       int(right * photo.width), int(bottom * photo.height)))
    scale = CLOSEUP_SIDE / max(crop.size)
    return to_jpeg(crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                               Image.Resampling.LANCZOS))


def photo_background(image: bytes) -> str | None:
    """bg (12-08): the photo's background colour as a hex string (median of a 16-pixel border), or None when it is near white."""
    rgb = np.asarray(Image.open(io.BytesIO(image)).convert("RGB"), dtype=np.uint8)
    border = np.concatenate([rgb[:16].reshape(-1, 3), rgb[-16:].reshape(-1, 3), rgb[:, :16].reshape(-1, 3), rgb[:, -16:].reshape(-1, 3)])
    colour = np.median(border, axis=0).astype(int)
    if colour.min() >= 245:
        return None
    return "%02x%02x%02x" % tuple(int(v) for v in colour)


def object_square(image: bytes) -> Image.Image:
    """sbs (12-08): a square crop of the photo around the object (8% padding), or the whole photo when no object is found."""
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.95:
        return photo
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    side = max(int(xs[-1] - xs[0]), int(ys[-1] - ys[0])) * 1.16 + 2
    cx, cy = (xs[0] + xs[-1] + 1) / 2, (ys[0] + ys[-1] + 1) / 2
    side = min(256.0, side)
    left = min(max(0.0, cx - side / 2), 256.0 - side); top = min(max(0.0, cy - side / 2), 256.0 - side)
    k = photo.width / 256
    return photo.crop((int(left * k), int(top * k), int((left + side) * k), int((top + side) * k)))


def side_by_side(photo: Image.Image, view: bytes) -> bytes:
    """sbs: [photo crop | module view] at the same size, 6 px white gap."""
    right = Image.open(io.BytesIO(view)).convert("RGB")
    size = right.height
    left = photo.resize((size, size), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (2 * size + 6, size), (255, 255, 255))
    sheet.paste(left, (0, 0)); sheet.paste(right.resize((size, size)), (size + 6, 0))
    return to_jpeg(sheet)
