"""Select one of the rendered tilts. Retain the ordinary LP choice on a weighted tie."""
import json
from decimal import Decimal


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate score field")
    return result


def choose(lean, reply, options, top):
    if (not options or len(options) != len(set(options))
            or any(type(a) is not int or a not in lean.ANGLES for a in options)):
        raise ValueError("invalid angle list")
    data = json.loads(reply, parse_float=Decimal, object_pairs_hook=_unique)
    labels = "ABCD"[:len(options)]
    if (not isinstance(data, dict) or set(data) != {"photo_camera", "penalties", "best", "sure"}
            or not isinstance(data["photo_camera"], str) or type(data["sure"]) is not bool
            or data["best"] not in tuple(labels)):
        raise ValueError("invalid selector answer")
    marks = data["penalties"]
    if not isinstance(marks, dict) or set(marks) != set(labels):
        raise ValueError("missing angle")
    scores = {}
    for k, a in zip(labels, options, strict=True):
        row = marks[k]
        if not isinstance(row, dict) or set(row) != set(lean.VIEWS):
            raise ValueError("missing view")
        values = tuple(row[v] for v in lean.VIEWS)
        if any(type(x) not in (int, Decimal) or not 0 <= x <= 10 for x in values):
            raise ValueError("invalid penalty")
        if a <= top:
            scores[a] = values
    if not scores:
        raise ValueError("no permitted tilt")
    baseline = lean.choose(reply, options, top)

    def loss(a):
        left, right, below, above = scores[a]
        return left + right + 2 * (below + above)

    best = min(scores, key=lambda a: (loss(a), sum(scores[a]), a))
    return best if loss(best) < loss(baseline) else baseline
