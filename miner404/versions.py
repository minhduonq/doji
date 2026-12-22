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

_R25 = list(ACTIVE_PLAN.steps)
for _i in (1, 4):
    assert _R25[_i].rewrites[0][0] == 'gpt-6-astra', _i
    _R25[_i] = _replace(_R25[_i], rewrites=(('gpt-6.2-sol', 'xhigh'),), fallback=('gpt-6.2-sol', 'high'))
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_R25))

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


_VP = "\n\n" + "The current module is checked work, not a draft. Change a part only when you can name what is wrong with it against the photo. Copy every other part as it is, with its code, numbers, colours and textures unchanged: do not re-estimate, re-tune or re-write it on the way. A part the judge's notes say both versions capture, or name as better in the current module, counts as right unless the same notes or the photo show a fault in it. This limits nothing you fix: any part the photo or the notes show wrong, simplified or missing you may change, rebuild or add as boldly as the fix needs."
_VPS = list(ACTIVE_PLAN.steps)
assert _VPS[5].rewrites and not _VPS[5].patch and _VPS[5].rewrites[0][1] == 'max' and _VP not in _VPS[5].nudge
_VPS[5] = _replace(_VPS[5], nudge=_VPS[5].nudge + _VP)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_VPS))


_OF = ' First compare the reference photo and current render for the outer silhouette, overall width-to-height ratio, and the relative size and connection of the main masses. If one of these is visibly wrong, correct the largest such error before changing tassels, text, relief, color, or other small decorations. Preserve parts whose shape already matches the photo.'
_OFS = list(ACTIVE_PLAN.steps)
assert _OFS[0].focus == ('shapekc',) and not _OFS[0].patch and _OF not in _OFS[0].nudge
_OFS[0] = _replace(_OFS[0], nudge=_OF + _OFS[0].nudge)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_OFS))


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
assert _ST[0].focus == ('shapekc',) and _ST[0].rewrites == (('gpt-6.2-sol', 'xhigh'),) and _ST[0].nudge == _OF, _ST[0]
_ST[0] = _replace(_ST[0], nudge=_ST[0].nudge + _H036)
ACTIVE_PLAN = _replace(ACTIVE_PLAN, steps=tuple(_ST))


ACTIVE_PLAN = _replace(ACTIVE_PLAN, draft_review=True)
