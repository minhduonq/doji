
















from __future__ import annotations

import threading
from dataclasses import dataclass

from . import texcost

LIMIT_MS = texcost.LIMIT_MS
SEARCH_PASSES = 10
SEARCH_PASS_MS = 420.0
CALL_DEPTH = 12
CALLBACKS = ("forEach", "map", "filter", "reduce", "flatMap", "some", "every", "find", "findIndex")
PUSHES = ("push", "unshift")


@dataclass(frozen=True)
class Cost:

    ms: float
    loops: tuple[tuple[str | None, int], ...]


class _Shape(texcost.Walker):


    def __init__(self, src: str) -> None:
        super().__init__(src)
        self.src = src
        self.memo: dict[int, bool] = {}

    def loop_stmts(self, a: int, b: int):

        toks = self.toks
        for k in range(a, b):
            t, v, _ = toks[k]
            if t != "id" or v not in ("for", "while", "do"):
                continue
            if v == "do":
                if not (self.is_p(k + 1, "{") and (k + 1) in self.pairs):
                    continue
                be = self.pairs[k + 1]
                open_ended = False
                if self.is_id(be + 1, "while") and self.is_p(be + 2, "(") and (be + 2) in self.pairs:
                    open_ended = [x[1] for x in toks[be + 3:self.pairs[be + 2]]] in (["true"], ["1"])
                yield k, k + 2, be, open_ended
                continue
            if not (self.is_p(k + 1, "(") and (k + 1) in self.pairs) or self.is_p(k - 1, "."):
                continue
            he = self.pairs[k + 1]
            if v == "while" and self.is_p(k - 1, "}") and self.is_id(self.pairs.get(k - 1, 0) - 1, "do"):
                continue
            ra, rb, _ = self.body_range(he + 1)
            if v == "for":

                parts = self.split_semis(k + 2, he)
                open_ended = len(parts) == 3 and parts[1][0] == parts[1][1] and parts[2][0] == parts[2][1]
            else:
                open_ended = [x[1] for x in toks[k + 2:he]] in (["true"], ["1"])
            yield k, ra, rb, open_ended

    def _pushes_in(self, a: int, b: int) -> bool:
        toks = self.toks
        for k in range(a, b):
            if toks[k][0] == "id" and toks[k][1] in PUSHES and self.is_p(k - 1, ".") and self.is_p(k + 1, "("):
                return True
        return False

    def _enclosing(self, k: int):
        best = None
        for f in self.funcs:
            if f.body[0] <= k < f.body[1] and (best is None or f.body[0] >= best.body[0]):
                best = f
        return best

    def builds(self, a: int, b: int, depth: int) -> bool:


        if depth > CALL_DEPTH:
            return False
        toks = self.toks
        for _, ra, rb, _ in self.loop_stmts(a, b):
            if self._pushes_in(ra, rb):
                return True
        for k in range(a, b):
            t, v, _ = toks[k]
            if t != "id" or not self.is_p(k + 1, "(") or (k + 1) not in self.pairs:
                continue
            e = self.pairs[k + 1]
            if self.is_p(k - 1, "."):
                if v in CALLBACKS and self._pushes_in(k + 2, e):
                    return True
                continue
            if v in texcost.KEYWORDS or self.is_id(k - 1, "new"):
                continue
            callee = self.resolve(v, self._enclosing(k))
            if callee is None or callee.expr:
                continue
            if callee.fid not in self.memo:
                self.memo[callee.fid] = False
                self.memo[callee.fid] = self.builds(callee.body[0], callee.body[1], depth + 1)
            if self.memo[callee.fid]:
                return True
        return False

    def rebuild_loops(self) -> list[tuple[str | None, int]]:
        found = []
        for k, ra, rb, open_ended in self.loop_stmts(0, len(self.toks)):
            if open_ended and self.builds(ra, rb, 0):
                f = self._enclosing(k)
                found.append((f.name if f is not None else None, self.src.count("\n", 0, self.toks[k][2]) + 1))
        return found


def analyse(source: str) -> Cost:
    loops = tuple(_Shape(source).rebuild_loops())
    return Cost(SEARCH_PASSES * SEARCH_PASS_MS if loops else 0.0, loops)


def geometry_work(source: str) -> Cost | None:


    out: list[Cost | None] = []

    def job() -> None:
        try:
            out.append(analyse(source))
        except Exception:
            out.append(None)

    thread = threading.Thread(target=job, name="geocost")
    thread.start()
    thread.join()
    return out[0] if out else None
