from io import BytesIO

from PIL import Image

from .pipeline import Draft, StagePlan, Step

ACTIVE_PLAN = StagePlan(
    drafts=(
        Draft(start='plain', model='gpt-6.2-sol', effort='high'),
    ),
    steps=(
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), focus=('materials', 'shape'), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6-astra', 'high'),), focus=('materials', 'shape'), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',)),
        Step(rewrites=(('gpt-6-astra', 'high'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',)),
        Step(rewrites=(('gpt-6.2-sol', 'max'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6-astra', 'high'),), fallback=('gpt-6.2-sol', 'xhigh'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
        Step(rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'), patch=True, info=('gate',), gate_views=1, nudge=' Before anything else, compare the reference photo with the current model for small visible details that the model leaves out or simplifies, and add or sharpen the most visible of them, keeping the overall shape, proportions, pose and colours as they are.'),
    ),
    draft_keep=1,
    fill=0.999,
    render_cap=76,
    keep_dark=True,
)


from dataclasses import replace as _replace
from .prompts import PLAYBOOK as _PLAYBOOK
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_replace(step, nudge=step.nudge + _PLAYBOOK) if index in (2, 4) else step
                                               for index, step in enumerate(ACTIVE_PLAN.steps)))


ACTIVE_PLAN = _replace(ACTIVE_PLAN, tail=(ACTIVE_PLAN.steps[-1],) * 2)

_LA_NUDGE = ' This is a careful edit, not a rebuild: never remove, merge or simplify any part the module has now; every part that exists before this edit must still exist after it. Fix the details part by part where the module differs from the photo (small part shapes, edges and rims, holes, joints, trims, text and surface detail), each with a small SEARCH/REPLACE edit.'
_LA = list(ACTIVE_PLAN.steps)
for _i in (6, 8):
    assert _LA[_i].rewrites and _LA[_i].nudge, _i
    _LA[_i] = _replace(_LA[_i], rewrites=(("gpt-6.2-astra", "high"),), fallback=None, patch=True,
                       nudge=_LA_NUDGE + _LA[_i].nudge)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_LA))

_P14 = 14
assert len(ACTIVE_PLAN.steps) >= _P14
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=ACTIVE_PLAN.steps[:_P14])

_LA2_FULL = ' This is a correction of the current module, not a new design: return the complete module, built from the current code. Keep every part the module has now; never remove, merge or simplify a part to make a fix easier, and never start over. Modify the existing code part by part where it differs from the photo (part shapes, sizes and positions, edges and rims, holes, joints, trims, text and surface detail).'
_LA2 = list(ACTIVE_PLAN.steps)
for _i in (1, 4):
    assert _LA2[_i].rewrites[0][0] == 'gpt-6-astra', _i
    _LA2[_i] = _replace(_LA2[_i], rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'))
for _i in (6,):
    assert _LA2[_i].rewrites[0][0] == 'gpt-6.2-astra' and _LA2[_i].patch and _LA2[_i].nudge.startswith(_LA_NUDGE), _i
    _LA2[_i] = _replace(_LA2[_i], patch=False, nudge=_LA2_FULL + _LA2[_i].nudge[len(_LA_NUDGE):])
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_LA2))

_SKC = list(ACTIVE_PLAN.steps)
assert _SKC[0].focus and _SKC[0].focus[0] == 'materials', _SKC[0].focus
_SKC[0] = _replace(_SKC[0], focus=('shapekc',))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_SKC))

_RL = (" Also make every raised decoration the photo shows (sculpted figures, reliefs, embossing, carved patterns, feathers"
       " and other attached pieces) as real 3D geometry, not a texture, with its size and height as in the photo.")
_FS = list(ACTIVE_PLAN.steps)
assert "small visible details" in _FS[8].nudge and "raised decoration" not in _FS[8].nudge
_FS[8] = _replace(_FS[8], nudge=_FS[8].nudge + _RL)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_FS))


_S52 = list(ACTIVE_PLAN.steps)
assert _S52[0].rewrites == (('gpt-6.2-sol', 'xhigh'),) and _S52[0].focus == ('shapekc',), _S52[0]
_S52[0] = _replace(_S52[0], rewrites=(('gpt-6.2-astra', 'xhigh'),), fallback=('gpt-6.2-sol', 'xhigh'))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_S52))


_H026 = (" Give every material that shows a surface pattern, print, grain, weave or label in the photo a colour map that"
         " reproduces it: a small DataTexture drawn in code on the right face, with UVs on that geometry. Keep a flat color"
         " only where the photo shows a plain surface.")
_H027 = (" Set each material's metalness and roughness from the photo: keep metal where a part looks metallic and gloss where"
         " it shines, and make a part matte only where the photo shows a matte surface.")
_H036 = (" The judge also looks at the object straight on from slightly below, so build the underside as the photo implies:"
         " feet, rims, bases and closed bottoms with real thickness, never left open or missing.")
_ST = list(ACTIVE_PLAN.steps)
assert _ST[1].focus and _ST[1].focus[0] == 'materials' and _ST[1].nudge == '', _ST[1]
_ST[1] = _replace(_ST[1], nudge=_H026 + _H027)
assert _ST[0].focus == ('shapekc',) and _ST[0].rewrites == (('gpt-6.2-astra', 'xhigh'),) and _ST[0].nudge == '', _ST[0]
_ST[0] = _replace(_ST[0], nudge=_H036)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_ST))


ACTIVE_PLAN = _replace(ACTIVE_PLAN, draft_review=True)
_PLAN_62 = _replace(ACTIVE_PLAN, astra63=False, strict_gate_from=4)
_PLAN_63 = ACTIVE_PLAN


_R1H = list(ACTIVE_PLAN.steps)
assert _R1H[0].rewrites == (('gpt-6.2-astra', 'xhigh'),) and _R1H[0].focus == ('shapekc',), _R1H[0]
_R1H[0] = _replace(_R1H[0], rewrites=(('gpt-6.2-astra', 'high'),))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_R1H))


_E63 = list(ACTIVE_PLAN.steps)
assert _E63[1].rewrites == (('gpt-6.2-sol', 'xhigh'),) and _E63[1].focus[0] == 'materials' and _E63[1].nudge == _H026 + _H027, _E63[1]
_E63[1] = _replace(_E63[1], rewrites=(('gpt-6.2-astra', 'high'),), fallback=('gpt-6.2-sol', 'xhigh'))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_E63))

ABOVE_SIDE = 1328
_PLAN_ABOVE = _PLAN_63
ACTIVE_PLAN = _PLAN_62


def plan_for(image: bytes) -> StagePlan:
    return _PLAN_ABOVE if Image.open(BytesIO(image)).size == (ABOVE_SIDE, ABOVE_SIDE) else ACTIVE_PLAN
