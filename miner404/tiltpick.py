"""Mid-height tilt (rule R').

After the pipeline has its final module: render the module without its low-object tilt from the front at camera
elevations 0/10/20/30/40 degrees, compare each silhouette (plus its darker half) with the object's silhouette in the
prompt photo, and when the photo is clearly seen from above (strong match at 20-40 degrees) add one line that tilts a
mid-height object (height <= 0.7 x its width or depth) 15 or 22 degrees toward the cameras. Low objects keep the
existing 15-degree tilt. Any failure leaves the module unchanged. Our own code (numpy + Pillow only)."""
from __future__ import annotations

import io
import re

import numpy as np
from PIL import Image, ImageFilter

ELEV = (0, 10, 20, 30, 40)
G = 128  # normalised comparison grid
SHADE_W, FIT_MIN, GAIN_MIN = 0.5, 0.5, 0.05
MP_GAIN_MIN = 0.03  # mp: the lower bar of the fork's photo pitch
MP_PITCH = {10: 15, 20: 15, 30: 22, 40: 22}  # mp: best elevation -> pitch
MP_TOP = 0.65  # mp: mid-height band upper limit (height / max(width, depth))
TILE = 256
LOW_LINE = re.compile(r"  if \(__low\.y < 0\.5 \* Math\.max\(__low\.x, __low\.z\)[^\n]*\) root\.rotation\.x = \d+ \* Math\.PI / 180;\n")


def _clean(m):
    im = Image.fromarray(m.astype(np.uint8) * 255)
    im = im.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    im = im.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    return np.asarray(im) > 127


def _outside(bgmask):
    seed = np.zeros_like(bgmask)
    seed[0], seed[-1], seed[:, 0], seed[:, -1] = bgmask[0], bgmask[-1], bgmask[:, 0], bgmask[:, -1]
    out = seed
    for _ in range(4096):
        im = Image.fromarray(out.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))
        nxt = (np.asarray(im) > 127) & bgmask
        if (nxt == out).all():
            break
        out = nxt
    return out


def _plane(rgb, band=10):
    h, w = rgb.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    u, v = (2 * xs - w) / w, (2 * ys - h) / h
    T = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], -1)
    ring = np.zeros((h, w), bool); ring[:band] = ring[-band:] = True; ring[:, :band] = ring[:, -band:] = True
    A, Y = T[ring], rgb[ring]
    keep = np.ones(len(A), bool)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], Y[keep], rcond=None)
        err = np.abs(A @ coef - Y).max(axis=1)
        keep = err <= max(4.0, 3.0 * float(np.median(err[keep])))
    return T @ coef, float(np.median(err[keep]))


def _grad(rgb):
    g = np.asarray(Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))).astype(float)
    gx = np.zeros(g.shape[:2]); gy = np.zeros(g.shape[:2])
    gx[:, 1:-1] = np.abs(g[:, 2:] - g[:, :-2]).max(-1); gy[1:-1] = np.abs(g[2:] - g[:-2]).max(-1)
    return np.maximum(gx, gy) / 2


def _labels(mask):
    h, w = mask.shape
    lab = np.where(mask, np.arange(1, h * w + 1).reshape(h, w), 0)
    big = h * w + 10
    for _ in range(100000):
        m = np.where(mask, lab, big)
        n = m.copy()
        n[1:] = np.minimum(n[1:], m[:-1]); n[:-1] = np.minimum(n[:-1], m[1:])
        n[:, 1:] = np.minimum(n[:, 1:], m[:, :-1]); n[:, :-1] = np.minimum(n[:, :-1], m[:, 1:])
        n = np.where(mask, n, 0)
        if (n == lab).all():
            break
        lab = n
    return lab


def photo_mask(image: bytes):
    im = Image.open(io.BytesIO(image))
    im.thumbnail((256, 256), Image.Resampling.BOX)
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        a = np.asarray(im.convert("RGBA"))[..., 3]
        if (a < 128).mean() > 0.05:
            rgba = np.asarray(im.convert("RGBA")).astype(float)
            return rgba[..., :3], _clean(a >= 128)
    rgb = np.asarray(im.convert("RGB")).astype(float)
    plane, noise = _plane(rgb)
    diff = np.abs(rgb - plane).max(-1)
    lum, base = rgb.mean(-1), plane.mean(-1)
    tint = np.abs((rgb - lum[..., None]) - (plane - base[..., None])).max(-1)
    g = _grad(rgb)
    edge = max(3.0, 4.0 * max(noise, 1.0))
    near = diff <= max(5.0, 5.0 * noise)
    shadow = (lum < base) & (lum > 0.35 * base) & (tint <= 8.0)
    wall = np.asarray(Image.fromarray(((g >= 2.5 * edge) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 127
    out = _outside((g < edge) & (near | shadow) & ~wall)
    out = out | (np.asarray(Image.fromarray((out * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 127) & (near | shadow) & (g < 2.5 * edge)
    obj = _clean(~out)
    lab = _labels(obj)
    ids, cnt = np.unique(lab[lab > 0], return_counts=True)
    if len(ids) == 0:
        return None
    obj = np.isin(lab, ids[25 * cnt >= cnt.max()])
    ring = np.zeros_like(obj); ring[:5] = ring[-5:] = True; ring[:, :5] = ring[:, -5:] = True
    if obj.sum() < 300 or obj[ring].mean() > 0.15:
        return None
    return rgb, obj


def normalise(rgb, mask):
    n = int(mask.sum())
    if n < 30:
        return None
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    step = np.sqrt(n / (0.2 * G * G))
    off = (np.arange(G) + 0.5 - G / 2) * step
    yy = np.clip(np.round(cy + off).astype(int), 0, mask.shape[0] - 1)
    xx = np.clip(np.round(cx + off).astype(int), 0, mask.shape[1] - 1)
    valid = ((cy + off >= 0) & (cy + off < mask.shape[0]))[:, None] & ((cx + off >= 0) & (cx + off < mask.shape[1]))[None, :]
    sil = mask[yy[:, None], xx[None, :]] & valid
    lum = rgb[yy[:, None], xx[None, :]].mean(axis=-1)
    shade = sil & (lum < np.median(lum[sil])) if sil.any() else sil
    return sil, shade


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def mid_angle(image: bytes, tiles: list[bytes]) -> tuple[int, dict]:
    """Angle for a mid-height object (0 = none) from the prompt photo and the five elevation renders."""
    p = photo_mask(image)
    goal = normalise(*p) if p else None
    if goal is None:
        return 0, {"why": "no photo mask"}
    sc, fits = [], []
    for tile in tiles:
        rgb = np.asarray(Image.open(io.BytesIO(tile)).convert("RGB")).astype(float)
        got = normalise(rgb, (rgb < 245).any(axis=-1))
        f = iou(got[0], goal[0]) if got else 0.0
        s = iou(got[1], goal[1]) if got else 0.0
        fits.append(round(f, 3)); sc.append(round(f + SHADE_W * s, 4))
    best = max(range(len(ELEV)), key=lambda i: (sc[i], -i))
    gain = sc[best] - sc[0]
    info = {"fits": fits, "elev": ELEV[best], "gain": round(gain, 4)}
    strong = gain >= GAIN_MIN and max(fits) >= FIT_MIN
    if strong and ELEV[best] >= 30:
        return 22, info
    if strong and ELEV[best] >= 20:
        return 15, info
    return 0, info


def mild_pitch(info: dict) -> int:
    """mp: pitch for a mid-height object that R' leaves level, from mid_angle's own reading of the five tiles (0 = none)."""
    if "elev" not in info:
        return 0
    if info["elev"] >= 10 and info["gain"] >= MP_GAIN_MIN and max(info["fits"]) >= FIT_MIN:
        return MP_PITCH.get(info["elev"], 0)
    return 0


def split_grid(grid: bytes, count: int = 5, size: int = TILE) -> list[bytes]:
    """Tiles of a multi-view render: ceil(sqrt(n)) columns, row by row, no gap."""
    sheet = Image.open(io.BytesIO(grid)).convert("RGB")
    cols = int(np.ceil(np.sqrt(count)))
    out = []
    for i in range(count):
        x, y = (i % cols) * size, (i // cols) * size
        buf = io.BytesIO()
        sheet.crop((x, y, x + size, y + size)).save(buf, "PNG")
        out.append(buf.getvalue())
    return out


def add_mid_tilt(source: str | None, image: bytes, render_grid, passthrough: tuple = ()) -> str | None:
    """source with the mid-height tilt line added when the photo calls for it; unchanged on any doubt or failure.
    render_grid(untilted_source) -> PNG grid of the five elevation views. Exceptions in passthrough (infrastructure
    errors the pipeline already hands to the runtime) are re-raised; every other failure keeps the module as it is."""
    try:
        if not source:
            return source
        m = LOW_LINE.search(source)
        if m is None or LOW_LINE.search(source, m.end()) is not None or "__low.y <= 0.7" in source or "__low.y < 0.63" in source or "__low.y < 0.65" in source:
            return source
        angle, info = mid_angle(image, split_grid(render_grid(source[:m.start()] + source[m.end():])))
        if not angle:
            mild = mild_pitch(info)  # mp
            if not mild:
                return source
            line = (f"  else if (__low.y >= 0.5 * Math.max(__low.x, __low.z) && __low.y < {MP_TOP} * Math.max(__low.x, __low.z) && Math.min(__low.x, __low.z) >= 0.25 * Math.max(__low.x, __low.z)) "
                    f"root.rotation.x = {mild} * Math.PI / 180;\n")
            return source[:m.end()] + line + source[m.end():]
        line = (f"  else if (__low.y >= 0.5 * Math.max(__low.x, __low.z) && __low.y < 0.55 * Math.max(__low.x, __low.z)) root.rotation.x = 30 * Math.PI / 180;\n"
                f"  else if (__low.y >= 0.55 * Math.max(__low.x, __low.z) && __low.y < 0.63 * Math.max(__low.x, __low.z)) root.rotation.x = {angle} * Math.PI / 180;\n")
        return source[:m.end()] + line + source[m.end():]
    except passthrough:
        raise
    except Exception:
        return source
