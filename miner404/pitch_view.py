import json
from decimal import Decimal

def choose(lean, reply, options, top):
    baseline = lean.choose(reply, options, top)
    marks = json.loads(reply, parse_float=Decimal)['penalties']
    scores = {a: tuple(marks[k][v] for v in lean.VIEWS)
              for k, a in zip('ABCD', options) if a <= top}
    if any(type(x) not in (int, Decimal) or not 0 <= x <= 10
           for values in scores.values() for x in values):
        return baseline
    def loss(a):
        left, right, below, above = scores[a]
        return left + right + 2 * (below + above)
    best = min(scores, key=lambda a: (loss(a), sum(scores[a]), a))
    return best if loss(best) < loss(baseline) else baseline
