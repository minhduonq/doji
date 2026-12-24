"""Check a mild tilt using the existing four preview cameras only."""
import io
import math
import numpy as np
from PIL import Image
from . import measure_own as measure

def planes(mask, rgb):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return None
    y0, y1, x0, x1 = yy.min(), yy.max()+1, xx.min(), xx.max()+1
    h, w = y1-y0, x1-x0
    if min(h,w)<8:
        return None
    # Normalize location and scale while retaining aspect ratio.
    scale = measure.N / max(h,w)
    width, height = max(1,round(scale*w)), max(1,round(scale*h))
    lab = measure.lab(rgb)
    diff = lab - np.median(lab[mask],axis=0)
    norm = np.maximum(10, np.percentile(np.abs(diff[mask]), 90, axis=0))
    centered = np.clip(diff/norm, -1, 1)
    centered[~mask] = 0
    patch = np.uint8(np.rint(127.5*(1+centered[y0:y1,x0:x1])))
    resized = np.asarray(Image.fromarray(patch).resize((width,height),Image.Resampling.BILINEAR))
    space = np.zeros((measure.N,measure.N,3),np.float32)
    y=(measure.N-height)//2
    x=(measure.N-width)//2
    space[y:y+height,x:x+width] = (resized.astype(np.float32)-127.5)/127.5
    return measure.norm(mask), space

def compare(photo, sheet):
    mf, pf = photo
    scores=[]
    with Image.open(io.BytesIO(sheet)) as im:
        im=im.convert('RGB')
        if im.size!=(1024,1024):
            return None
        for x,y in ((0,0),(512,0),(0,512),(512,512)):
            rgb=np.asarray(im.crop((x,y,x+512,y+512)).resize((measure.S,measure.S),Image.Resampling.BILINEAR),dtype=np.float32)
            candidate=planes(measure.render_mask(rgb),rgb)
            if candidate is None:
                return None
            m,patch=candidate
            area=(m|mf).sum()
            overlap=m&mf
            if not area or not overlap.any():
                return None
            shape=overlap.sum()/area
            color=1-np.mean(np.abs(patch[overlap]-pf[overlap]))/2
            scores.append([shape, color, shape*color])
    return np.array(scores)

def evidence(photo, zero, mild):
    pm=measure.photo_mask(photo)
    if pm is None:
        return None
    ref=planes(*pm)
    if ref is None:
        return None
    a=compare(ref,zero)
    b=compare(ref,mild)
    if a is None or b is None:
        return None
    return a,b

def confirmed(pair):
    if pair is None:
        return False
    change = pair[1] - pair[0]
    left, right, below, above = change
    vertical = below + above
    return bool(
        below[2] > 0
        and min(vertical) > 0
        and left[2] + right[2] + 2 * vertical[2] > 0
    )


def matches(a, b):
    if a == b:
        return True
    with Image.open(io.BytesIO(a)) as first, Image.open(io.BytesIO(b)) as second:
        return first.convert("RGBA").tobytes() == second.convert("RGBA").tobytes()


def prefer_mild(photo, zero, proposed):
    with Image.open(io.BytesIO(photo)) as im:
        if max(im.size) > 4096 or min(im.size) < 64:
            return False
    pair = evidence(photo, zero, proposed)
    return confirmed(pair)


def span(mass):
    cumulative = np.cumsum(mass)
    if cumulative[-1] <= 0:
        return 0
    lower, upper = np.searchsorted(cumulative, cumulative[-1] * np.array([0.025, 0.975]))
    return int(upper - lower + 1)

def ratio(im, size):
    a = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    # Clip contrast so a few sharp boundaries do not dominate many faint ones.
    dx = np.abs(a[:, 2:] - a[:, :-2]).max(axis=2)[1:-1]
    dy = np.abs(a[2:] - a[:-2]).max(axis=2)[:, 1:-1]
    strength = np.hypot(dx, dy)
    margin = max(2, size // 32)
    border = np.concatenate((strength[:margin].ravel(), strength[-margin:].ravel(),
                             strength[:, :margin].ravel(), strength[:, -margin:].ravel()))
    floor = max(8.0, float(np.percentile(border, 95)))
    if floor >= 24:
        return None
    mass = np.clip(strength - floor, 0, 24)
    if mass.sum() < size * 12 or np.clip(border - floor, 0, 24).sum() > mass.sum() / 32:
        return None
    width, height = span(mass.sum(axis=0)), span(mass.sum(axis=1))
    if min(width, height) < 8:
        return None
    return math.log(height / width)

def sheet_ratios(sheet, size):
    with Image.open(io.BytesIO(sheet)) as im:
        if im.size != (1024, 1024):
            return None
        im = im.convert('RGB')
        values = [ratio(im.crop((x, y, x+512, y+512)), size)
                  for y in (0, 512) for x in (0, 512)]
    if None in values:
        return None
    return np.array(values)

def test_scale(pic, first, second, size):
    with Image.open(io.BytesIO(pic)) as im:
        if im.width != im.height or min(im.size) < 64 or max(im.size) > 4096:
            return None
        target=ratio(im.convert('RGB'),size)
    if target is None:
        return None
    base=sheet_ratios(first,size)
    candidate=sheet_ratios(second,size)
    if base is None or candidate is None:
        return None
    center=float(np.median(base))
    after=float(np.median(candidate))
    return target, center, after

def exceeds_view(x):
    if x is None:
        return False
    target, present, proposed = x
    return bool(target < present < proposed)

def check_increase(photo, options, sheets, selected):
    if selected != 22 or 15 not in options or 22 not in options:
        return False
    first = sheets[options.index(15)]
    second = sheets[options.index(22)]
    return all(exceeds_view(test_scale(photo, first, second, n)) for n in (192, 256))


def prefer_plain(photo, ordinary, weighted):
    """Check whether both side views and the weighted comparison oppose a switch."""
    with Image.open(io.BytesIO(photo)) as im:
        if max(im.size) > 4096 or min(im.size) < 64:
            return False
    pair = evidence(photo, ordinary, weighted)
    if pair is None:
        return False
    diff = pair[1] - pair[0]
    combined = diff[0] + diff[1] + 2 * (diff[2] + diff[3])
    return bool((diff[:2] < 0).all() and (combined < 0).all()
                and (diff[2:, 2] < 0).any())
