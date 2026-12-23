"""One prompt image: text read, draft, gated rewrite rounds, tail rounds and the shipped-module checks.

Below the full per-prompt limit (budget.LOW_BUDGET, the switch described in budget.py) the planner, call admission,
gates and tail rounds follow the reduced-budget rules. Every such place checks LOW_BUDGET (or a field set only below
that limit: Call.reserve_output, Call.hard, Pipeline.cut). At the full limit each of them takes the standard path.
"""
from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import random
import re
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Unpack, cast

import numpy as np
from PIL import Image
from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError
try:  # td: a stream that drops mid-reply (not an APIError) is retried, then fails the prompt instead of shipping early
    import httpx as _td_httpx
    _TD_TRANSPORT: tuple[type[BaseException], ...] = (_td_httpx.TransportError, ConnectionError, TimeoutError)
except ImportError:  # pragma: no cover
    _TD_TRANSPORT = (ConnectionError, TimeoutError)
TD_WAITS = (5, 10, 20)  # td: waits before re-sending a call whose transport dropped

from . import angle, geocost, measure_own, patch, photo, prompts, texcost
from .tiltpick import add_mid_tilt
from .codefix import fix_module
from .powfix import fix_unary_pow
from .budget import (CALL_LIMIT, CREDIT_LIMIT, HARD_ROOM, LOW_BUDGET, PRICING, RESERVE_OUTPUT, SAFETY, Budget, call_credits,
                     exact_case, worst_case)
from .fallback import fallback_module
from .images import data_url, object_closeup, object_square, photo_background, side_by_side, png_data_url, to_jpeg, view_sheet, zoomed_views
from .stretch import stretches_by_edits, stretches_whole_object

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6-astra"
SELECT_EFFORT = "medium"
GATE_EFFORT = "high"  # the step gate's effort
GATE_MAX_OUTPUT = 16384
GENERATE_MAX_OUTPUT = 32768
SELECT_MAX_OUTPUT = 8192
GARBAGE_PENALTY = 2.0
ASTRA_MAX_OUTPUT = 22000
EFFORT_MAX_OUTPUT = {"xhigh": 44000, "max": 64000}
WALL_CAP = 46000  # the most output tokens any request asks for (_dispatch; the budget still plans with the caps above): the
# provider ends a reply stream at about 900 s and writes 48-50 output tokens a second, so a reply that reaches 42,000 tokens
# ends by about 871 s, "incomplete" (reason max_output_tokens) with its usage
WALL_RESEND_OFFSET = 7000  # a max whole rewrite capped at WALL_CAP is sent once more at its step's fallback, at this request id offset
GRID_WEIGHT = 0.25
PARENT_MARGIN = 0.25
JOIN_ATTEMPTS = 6
RENDER_WAITS = (5, 10, 20, 40, 60, 60)
RENDER_TIMEOUT_RETRIES = 2
RENDER_GATEWAY_WAITS = (5, 10, 15, 20)  # render HTTP 500/502/504: the same render again after these waits
RENDER_THROTTLE_RETRIES = 60  # HTTP 429 from a busy renderer: wait 2-10 s and send the same render again, up to ~10 min
RRA_GIVE_UPS = 4  # per run: renders given up as RENDER_TIMEOUT (HTTP 500/502/504, or no status after the waits); the 5th raises
CHAIN_ROOM = 18  # user 12-10: rounds may run 6 renders longer (was 24); OPTIONAL_ROOM moved by the same 6
OPTIONAL_ROOM = 6  # was 12: every end-stage margin shifts by the same 6 as CHAIN_ROOM
DRAFT_ID = 1
REDRAFT_ID = 50
REWRITE_BASE = 100
REPAIR_OFFSET = 5000
SELECT_ID = 9000
FINAL_SELECT_ID = 9800
TEXT_READ_ID = 9985  # the text read-out before the drafts
TEXT_CHECK_ID = 9984  # a second, independent text read; only items both reads agree on are passed on
FACE_ON_ID = 9960  # fo2: the face-on question (only when geometry and photo agree)
FO_FLAT = 0.21  # fo2: draft height under this fraction of max(width, depth), wrapper tilt removed
FO_STAND = 0.5  # once face_on fired: a child at least this tall for its width (level) stands and is kept without the gate
FO_PHOTO = 0.6  # fo2: photo outline box at least this tall for its width
CHECK_ID = 9950
CRITIQUE_ID = 9400
JUDGE_DRAW = 0.7
CHECK_SEVERITY = 5
GATE_ANGLES = ("slightly left of the front", "slightly right of the front")  # the step gate's asks, in order
TAIL_MAX_OUTPUT = 20000  # output cap of a tail round's patch rewrite
TAIL_ASK_MAX_OUTPUT = 2000  # output cap of a tail round's gate ask
TAIL_KEEP_CALLS = 2  # calls a tail round leaves unused
VERTEX_LIMIT = 250000  # the validator's vertex cap
VERTEX_GOAL = 240000  # a vertex repair asks for at most about this many vertices
VERTEX_EFFORT = "high"  # a vertex repair edits the rejected module at this effort
SPEED_REPAIR_ID = 9770  # the speed repair of a module whose texture work is over texcost.LIMIT_MS (speed_guard)
SPEED_HINTS = 4  # heaviest pixel loops named in the speed repair's request
SPEED_FALLBACKS = 24  # earlier modules whose texture work is estimated when the shipped one stays over the limit
WALK_RENDERS = 4  # wb: earlier modules whose shipped form fitted_last renders after an end render hits the time limit
# Below the full limit (budget.LOW_BUDGET):
GATE_LOW_MAX_OUTPUT = 2048  # oc: gate ask replies max 1,729 tokens (3,007 asks, 12-11); was 4096
# output tokens held for a module-writing call beyond the module it rewrites (a whole rewrite), and for a patch edit;
# both are capped at RESERVE_OUTPUT's standard reserve. The requests keep their output caps.
SIZED_EXTRA = {"high": 8000, "xhigh": 20000, "max": 30000}
PATCH_HELD = {"high": 9000, "xhigh": 26000, "max": 26000}
LATE_STEPS = (16, 15, 14, 13, 12, 11, 10, 9, 8)  # rounds 17-9 (step indexes): to high, then dropped, latest first
MID_STEPS = (7, 6, 5, 4)  # rounds 8-5: to xhigh, then to high, then dropped, each pass latest first
EARLY_STEPS = (3, 2, 1)  # rounds 4-2: to xhigh, then to high, after every move above
ASTRA_STEPS = (6, 4, 1)  # rounds 7, 5, 2: from gpt-6-astra to xhigh once rounds 17-9 are at high, before any drop
LOW_ROUND_COST = {("gpt-6.2-sol", "max"): (14600, 9125), ("gpt-6.2-astra", "high"): (0, 9125), ("gpt-6.3-astra", "high"): (4000, 9125)}  # F2: la patch input only  # reasoning and other input tokens of a max round

# Round-12 astra patch: below the full limit, at round 12 (step index 11, the plan's first patch round), once the
# plan's own call for that round is admitted, ONE gpt-6.2-astra high SEARCH/REPLACE patch of the same parent goes
# out in its place: the same request (instructions, images, module, focus, gate notes, nudge) with the model
# swapped and effort P12_EFFORT, when the exact-cost admission holds at its output cap P12_MAX_OUTPUT (p12_swap); its
# output cap is then lowered, if needed, until the patch and its gate asks also fit at p12_cost (p12_cap); else the
# round runs as planned. Its module gets the mechanical fixes (codefix.fix_module, as every module) before
# its first render; it is gated as usual, the gate asks capped at P12_ASK_MAX_OUTPUT; then no round runs after
# it (no round 13+, no tail); the end steps run as before. A capped or invalid astra reply (no module to gate)
# stops nothing: the plan goes on from round 13 (advance). Only the astra patch and its gate asks are priced by
# p12_estimate and p12_cost; every other call as before. The planner never sees it, so every request before it is
# the plan's own, byte for byte. p12_done is set by the call's p12 flag (advance): the la rounds 7 and 9 also send
# gpt-6.2-astra patches and must not stop the plan.
ASTRA62 = "gpt-6.2-astra"
ASTRA63 = "gpt-6.3-astra"  # the keep-every-part edits of rounds 7 and 9 on scene photos
LA_CAP63 = 16000  # 6.3 reasoning counts toward the cap
SCENE_MIN_SIDE = 1200  # scene photos: prompt images at least this wide
PE_FROM = 7  # scene photos, from round 8 on ...
PE_CHARS = 40000  # ... a Sol whole rewrite of a module longer than this goes out as a SEARCH/REPLACE patch edit
LA_CAP = 8000  # la (port_la.py): output cap of a late gpt-6.2-astra SEARCH/REPLACE detail edit
P12_EFFORT = "high"
P12_STEP = -1  # no round-12 astra patch: the rounds run on while the budget allows
P12_MAX_OUTPUT = 6000  # output cap of the astra patch (its SEARCH/REPLACE reply), lowered by p12_cap when the budget needs it
P12_MIN_OUTPUT = 2000  # the lowest output cap the astra patch goes out with; below it the round runs as planned
P12_ASK_MAX_OUTPUT = GATE_LOW_MAX_OUTPUT  # output cap of each gate ask that judges the astra module: our gate ask cap
# below the full limit, as round 12's own gate asks get (was 1500; gate replies run up to 1,729 tokens)
TC_FLOOR = 20000  # tc: lowest output cap a late rewrite may be sent at
TC_FLOOR_PATCH = 10000  # tc2: lowest output cap for a patch-edit round
P12_ROOM = 5000  # credits the exact-cost admission keeps below the limit (instead of SAFETY and HARD_ROOM)
P12_CHARS_PER_TOKEN = 2.5  # p12_estimate's input: int(chars / 2.5) + 1,500 per image; p12_cost: the larger of it and worst()'s
P12_TOKENS_PER_IMAGE = 1500  # below the full limit; meant to stay above the real input of these requests

LEVEL_VIEW = RenderOptions(thetas=(0,), phis=(0,), img_size=384, gap=0, bg_color="ffffff", lighting="neutral")
# Mid-height tilt check (rule R'): the final module without its low-object tilt, from the front at elevations 0-40.
MID_TILT_VIEW = RenderOptions(thetas=(0, 0, 0, 0, 0), phis=(0, -10, -20, -30, -40), img_size=256, gap=0, bg_color="ffffff",
                              lighting="neutral")
FRONT_JUDGE = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff",
                            lighting="neutral")
GRID_VIEW = RenderOptions(lighting="neutral")

WRAPPER = """
function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) mesh.parent.remove(mesh);
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
}

function __vertices404(root) {
  let count = 0;
  root.traverse(function (node) {
    if ((node.isMesh || node.isLine || node.isPoints) && node.geometry && node.geometry.attributes && node.geometry.attributes.position) {
      count += node.geometry.attributes.position.count;
    }
  });
  return count;
}

function __like404(array, size) {
  return array instanceof Float32Array ? new Float32Array(size)
    : array instanceof Uint16Array ? new Uint16Array(size)
    : array instanceof Uint32Array ? new Uint32Array(size)
    : array instanceof Uint8Array ? new Uint8Array(size)
    : array instanceof Int8Array ? new Int8Array(size)
    : array instanceof Int16Array ? new Int16Array(size)
    : array instanceof Int32Array ? new Int32Array(size)
    : array instanceof Uint8ClampedArray ? new Uint8ClampedArray(size)
    : array instanceof Float64Array ? new Float64Array(size) : null;
}

function __weld404(THREE, root) {
  const bits = new Float32Array(1);
  const word = new Uint32Array(bits.buffer);
  const done = new Set();
  root.traverse(function (node) {
    if (!(node.isMesh || node.isLine || node.isPoints)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes || !geometry.attributes.position || done.has(geometry)) return;
    done.add(geometry);
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const count = geometry.attributes.position.count;
    const parts = [];
    for (const name of Object.keys(geometry.attributes)) {
      const attribute = geometry.attributes[name];
      const shared = attribute.isInterleavedBufferAttribute ? attribute.data : null;
      const array = shared ? shared.array : attribute.array;
      const size = attribute.itemSize;
      if (attribute.count !== count || !__like404(array, 0) || !(size >= 1)) return;
      parts.push({ name: name, attribute: attribute, array: array, size: size,
        stride: shared ? shared.stride : size, offset: shared ? attribute.offset : 0 });
    }
    const old = geometry.index ? geometry.index.array : null;
    const length = old ? geometry.index.count : count;
    if (old) for (let j = 0; j < length; j++) if (!(old[j] < count)) return;
    let capacity = 16;
    while (capacity < count * 2) capacity *= 2;
    const mask = capacity - 1;
    const table = new Int32Array(capacity).fill(-1);
    const keep = new Uint32Array(count);
    const remap = new Uint32Array(count);
    let unique = 0;
    for (let i = 0; i < count; i++) {
      let h = 0x2545f491;
      for (const part of parts) {
        const base = i * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) {
          bits[0] = part.array[base + k] + 0;
          h = Math.imul(h ^ word[0], 0x9e3779b1);
          h ^= h >>> 15;
        }
      }
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h ^= h >>> 13;
      let slot = h & mask;
      for (;;) {
        const found = table[slot];
        if (found < 0) {
          table[slot] = unique;
          keep[unique] = i;
          remap[i] = unique;
          unique += 1;
          break;
        }
        const first = keep[found];
        let same = true;
        for (const part of parts) {
          const a = first * part.stride + part.offset;
          const b = i * part.stride + part.offset;
          for (let k = 0; k < part.size && same; k++) same = part.array[a + k] === part.array[b + k];
          if (!same) break;
        }
        if (same) { remap[i] = found; break; }
        slot = (slot + 1) & mask;
      }
    }
    if (unique === count) return;
    for (const part of parts) {
      const out = __like404(part.array, unique * part.size);
      for (let j = 0; j < unique; j++) {
        const from = keep[j] * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) out[j * part.size + k] = part.array[from + k];
      }
      geometry.setAttribute(part.name, new THREE.BufferAttribute(out, part.size, part.attribute.normalized));
    }
    const index = unique > 65535 ? new Uint32Array(length) : new Uint16Array(length);
    for (let j = 0; j < length; j++) index[j] = remap[old ? old[j] : j];
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
  });
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  for (let pass = 0; pass < 8; pass++) {
    const found = __textures404(root);
    let total = 0;
    let largest = null;
    for (const texture of found.keys()) {
      total += texture.image.data.byteLength;
      if (!largest || texture.image.data.byteLength > largest.image.data.byteLength) largest = texture;
    }
    if (total <= limit || !largest || largest.image.width < 16 || largest.image.height < 16) return;
    const width = largest.image.width;
    const height = largest.image.height;
    const data = largest.image.data;
    const channels = Math.round(data.length / (width * height));
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const size = halfWidth * halfHeight * channels;
    const out = data instanceof Float32Array ? new Float32Array(size)
      : data instanceof Uint16Array ? new Uint16Array(size) : new Uint8Array(size);
    for (let y = 0; y < halfHeight; y++) {
      for (let x = 0; x < halfWidth; x++) {
        for (let c = 0; c < channels; c++) {
          const a = ((2 * y) * width + 2 * x) * channels + c;
          const b = a + channels;
          const d = a + width * channels;
          out[(y * halfWidth + x) * channels + c] = (data[a] + data[b] + data[d] + data[d + channels]) / 4;
        }
      }
    }
    const smaller = new THREE.DataTexture(out, halfWidth, halfHeight, largest.format, largest.type);
    smaller.wrapS = largest.wrapS;
    smaller.wrapT = largest.wrapT;
    smaller.magFilter = largest.magFilter;
    smaller.minFilter = largest.minFilter;
    smaller.generateMipmaps = largest.generateMipmaps;
    smaller.colorSpace = largest.colorSpace;
    smaller.flipY = largest.flipY;
    smaller.repeat.copy(largest.repeat);
    smaller.offset.copy(largest.offset);
    smaller.needsUpdate = true;
    for (const [material, key] of found.get(largest)) material[key] = smaller;
  }
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__asset404(THREE));
  if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);
  if (__vertices404(root) > 250000) __weld404(THREE, root);
  __shrinkTextures404(THREE, root, 4100000);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = 0.95 / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
"""
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"
# A low object (height under half its width or depth) is tilted 15 degrees toward the cameras, before the fit, so the fit
# includes the tilt. A long thin object (its narrow side under a quarter of its long side: pen, knife, pin) stays flat.
_TILT = """  const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());
  if (__low.y < 0.5 * Math.max(__low.x, __low.z) && Math.min(__low.x, __low.z) >= 0.25 * Math.max(__low.x, __low.z)) root.rotation.x = 15 * Math.PI / 180;
  if (root.rotation.x > 0 && __low.y < 0.2 * Math.max(__low.x, __low.z)) root.rotation.x = Math.max(root.rotation.x, 30 * Math.PI / 180);
"""


_EXPORT_LINE = "export default function generate(THREE) {\n"
_OUTLINE_FUNCTION = """
function __bake404(THREE, root) {
  root.updateMatrixWorld(true);
  let vertices = 0;
  root.traverse(function (node) {
    if (node.geometry && node.geometry.attributes.position && !node.isInstancedMesh) vertices += node.geometry.attributes.position.count;
  });
  if (vertices > 250000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    places.set(node, place);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (node.matrixWorld.determinant() < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && node.matrixWorld.determinant() < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
  });
  root.updateMatrixWorld(true);
}
"""
_BAKE_RESET = "    node.scale.set(1, 1, 1);\n  });\n  root.updateMatrixWorld(true);\n}\n"
_BAKE_RESET_FIXED = "    node.scale.set(1, 1, 1);\n    node.updateMatrix();\n  });\n  root.updateMatrixWorld(true);\n}\n"


def chain_wrapper(fill: float, outline_fit: bool = False) -> str:
    wrapper = WRAPPER.replace(_FIT, _TILT + _FIT, 1).replace("0.95 / extent", f"{fill} / extent", 1)
    if outline_fit:
        bake = _OUTLINE_FUNCTION.replace(_BAKE_RESET, _BAKE_RESET_FIXED, 1)
        wrapper = wrapper.replace(_FIT, "  __bake404(THREE, root);\n" + _FIT, 1).replace(_EXPORT_LINE, bake + "\n" + _EXPORT_LINE, 1)
    return wrapper


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")


# A whole-object non-uniform scale in the model's module: stretches_whole_object (stretch.py).
_WS_ARG = r"([^,()]+(?:\([^()]*\))?[^,()]*)"


def _nonuniform_scales(raw: str) -> int:
    """Calls that scale an object or a geometry by different values along different axes (scale.set, .scale(...), scale.x/y/z)."""
    n = 0
    for m in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw or ""):
        n += len({x.strip() for x in m.group(1, 2, 3)}) > 1
    n += len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw or ""))
    return n


# Factory (port_fstk2.py, user order 12-13): the factory404 helper library is prepended to every module the model writes;
# its API is in the module-writing instructions (prompts.FAC_DOC).
FACTORY_JS = (__import__("pathlib").Path(__file__).with_name("factory.js").read_text(encoding="utf-8").strip() + "\n\n")
FACTORY_LINES = FACTORY_JS.count("\n")
_LINE_REF = __import__("re").compile(r"\bline (\d+)(?![\d.])|\((\d+)(?=:\d+\))")


def library_lines_removed(errors: str) -> str:
    """Validator errors with line numbers moved back from the library-prepended module to the model's own text."""
    def back(m):
        n = int(m.group(1) or m.group(2))
        if n <= FACTORY_LINES:
            return m.group(0)
        return f"line {n - FACTORY_LINES}" if m.group(1) else f"({n - FACTORY_LINES}"
    return _LINE_REF.sub(back, errors)


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    """Single-view renders laid out as the renderer lays out a multi-view request (render-service-js render-pool.js):
    ceil(sqrt(n)) columns, row by row, views at (col * (size + gap), row * (size + gap)) on a black canvas."""
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


class PatientRenderer:
    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self.gateway_codes: tuple[int, ...] = (500, 502, 504)
        self.cap = 0
        self.room = 0
        self.rendered: set[str] = set()
        self.refused = 0
        self.exceeded = 0  # wb: renderer verdicts TIMEOUT_EXCEEDED seen, every attempt (retried or not)
        self.give_ups = 0  # renders given up in this run (one prompt attempt), of either kind

    def render(self, source: str, options: RenderOptions, room: int = 0) -> bytes:
        return self._counted(source, options, room)

    def over(self, room: int) -> bool:
        return self.cap > 0 and len(self.rendered) >= self.cap - room

    @contextmanager
    def reserving(self, room: int) -> Iterator[None]:
        saved = self.room
        self.room = max(saved, room)
        try:
            yield
        finally:
            self.room = saved

    def _counted(self, source: str, options: RenderOptions, room: int) -> bytes:
        key = hashlib.sha256(json.dumps([options.query(), source], sort_keys=True).encode()).hexdigest()
        if key not in self.rendered and self.over(max(room, self.room)):
            self.refused += 1
            raise _render_capped()
        image = self._tiled(source, options)
        self.rendered.add(key)
        return image

    def _tiled(self, source: str, options: RenderOptions) -> bytes:
        try:
            return self._patient(source, options)
        except RenderRejected as rejection:
            if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                raise
        # A heavy module can miss the deadline of a multi-view preview and still render each view in time: the same views,
        # one request each (a single view that also misses its deadline is the rejection), laid out as the renderer does.
        tiles = [self._patient(source, replace(options, thetas=(theta,), phis=(phi,)))
                 for theta, phi in zip(options.thetas, options.phis, strict=True)]
        return grid_of(tiles, options)

    def _give_up(self, error: Exception) -> RenderRejected:
        """The RENDER_TIMEOUT rejection for a render the Pods do not save (HTTP 500/502/504, or no status after the waits),
        at most RRA_GIVE_UPS times per run; past that, RenderUnavailable is raised and the runner retries the prompt."""
        if self.give_ups >= RRA_GIVE_UPS:
            if isinstance(error, RenderUnavailable):
                raise error
            raise RenderUnavailable(f"Renderer request failed: {error}") from error
        self.give_ups += 1
        return _render_timeout()

    def _patient(self, source: str, options: RenderOptions) -> bytes:
        waits = iter(RENDER_WAITS)
        timeouts = 0
        throttled = 0
        gateway = 0
        busy = 2
        while True:
            try:
                return self._renderer.render(source, options)
            except RenderRejected as rejection:
                timeouts += 1
                if "TIMEOUT_EXCEEDED" in rejection.detail_json:
                    self.exceeded += 1  # wb: fitted_last reads this count around the end renders
                if "TIMEOUT_EXCEEDED" not in rejection.detail_json or timeouts > RENDER_TIMEOUT_RETRIES:
                    raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                if getattr(response, "status_code", None) in self.gateway_codes:
                    gateway += 1
                    if gateway > len(RENDER_GATEWAY_WAITS):
                        raise self._give_up(error) from error
                    time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])
                    continue
                if getattr(response, "status_code", None) == 503:
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if getattr(response, "status_code", None) == 429:  # rate limited: the same render later, never a rejection
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    if getattr(response, "status_code", None) is None:  # RRA: no HTTP status and the waits are spent
                        raise self._give_up(error) from error
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except Exception as error:  # a gateway that gave up on a slow preview render (HTTP 500, 502 or 504 from the Pod)
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status == 429:  # rate limited: the same render later, never a rejection
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in self.gateway_codes:
                    raise
                gateway += 1
                if gateway > len(RENDER_GATEWAY_WAITS):
                    raise self._give_up(error) from error
                time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


OVERLOAD_WAITS = (5, 10, 15, 20)
# wr: errors after which _create sends the same request (the same body and request id) again after the next of
# OVERLOAD_WAITS: a busy provider, an HTTP 5xx, or a capture the witness recorded as failed; the waits are shared by all
# of them, then the error is raised
OVERLOADED = ("Unusable provider response", "Recorded witness capture failed", "currently overloaded", "server_is_overloaded",
              "HTTP 429",
              "Error code: 500", "Error code: 502", "Error code: 503", "Error code: 504", "Bad Gateway", "Gateway Timeout",
              "HTTP 500", "HTTP 502", "HTTP 503", "HTTP 504")
CREDENTIAL_SIGNS = ("credential", "subscription")


class CallFailed(Exception):
    pass


@dataclass
class Candidate:
    name: str
    source: str
    front: bytes
    sides: bytes
    raw: str = ""
    views: list[bytes] = field(default_factory=list)
    parent: Candidate | None = None
    fixes: list[str] = field(default_factory=list)
    notes: str = ""
    shots: list[bytes] = field(default_factory=list)
    paints: list[bytes] = field(default_factory=list)  # bg: the close-ups on the photo's background colour


@dataclass
class Judgement:
    score: float
    fixes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Draft:
    start: str
    model: str
    effort: str


@dataclass(frozen=True)
class Step:
    rewrites: tuple[tuple[str, str], ...] = ()
    focus: tuple[str, ...] = ()
    fallback: tuple[str, str] | None = None
    patch: bool = False
    info: tuple[str, ...] = ()
    nudge: str = ""  # appended to the rewrite request (metal / colour steps)
    gate_views: int = 2  # front views the step gate asks: 2 = left and right, 1 = left only (current module first)


@dataclass(frozen=True)
class StagePlan:
    drafts: tuple[Draft, ...]
    steps: tuple[Step, ...]
    draft_keep: int = 0
    fill: float = 0.99
    keep_dark: bool = False
    merge_call: tuple[str, str] = (SOL, "high")
    merge_others: int = 2
    merge_rounds: int = 1
    render_cap: int = 0
    tail: tuple[Step, ...] = ()  # patch rounds after the last step, outside the planner (run_tail)


@dataclass
class Call:
    request_id: int
    model: str
    instructions: str
    content: list[dict[str, Any]]
    effort: str
    max_output_tokens: int
    text: dict[str, Any] | None = None
    estimate: float = 0.0
    reserve_output: int = 0  # > 0: the budget holds this many output tokens instead of max_output_tokens (the request is unchanged)
    hard: bool = False  # below the full limit: held at its full output cap and admitted against the limit itself (no SAFETY)
    asks: tuple[float, ...] = ()  # below the full limit: what the budget holds for the gate asks that judge its module


OC_SLOPE, OC_MARGIN, OC_FLOOR = 1.2, 6000, 12000  # oc: next cap = 1.2 x last same-kind output + 6k (2,477 round pairs: 3 over at +6k, user 12-11)


def sized_output(model: str, effort: str, patch_edit: bool, parent_tokens: float, cap: int) -> int:
    """Below the full limit: the output tokens the budget holds for a module-writing call that rewrites a module of
    `parent_tokens` tokens (a patch edit: a fixed amount), never more than the standard reserve for its output cap."""
    standard = RESERVE_OUTPUT.get((model, cap), cap)
    if model != SOL or effort not in SIZED_EXTRA:
        return standard
    return min(standard, PATCH_HELD[effort] if patch_edit else int(parent_tokens) + SIZED_EXTRA[effort])


def extract_source(text: str) -> str | None:
    text = text.strip()
    blocks = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", text) if _EXPORT.search(b)]
    if blocks:
        text = blocks[-1].strip()
    return text if _EXPORT.search(text) else None


_EXP_OPERAND = r"(?:\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]\n]*\])*(?:\([^()\n]*\))?|\([^()\n]*\))"
_UNARY_POW = re.compile(r"-\s*(" + _EXP_OPERAND + r")\s*\*\*\s*(-?\s*" + _EXP_OPERAND + r")")
_PREFIX_WORDS = ("return", "typeof", "case", "yield", "void", "in", "of", "else", "do")


def exponent_safe(source: str) -> str:
    """-x ** 2 is a syntax error in JavaScript (the models write it as in Python): wrap it as -(x ** 2). Only a minus that is unary
    (after an operator, an opening bracket, a comma, a keyword or the line start) is touched, so valid code never changes."""
    out, last = [], 0
    for m in _UNARY_POW.finditer(source):
        before = source[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        word = re.search(r"[A-Za-z_$][\w$]*$", before)
        if prev and (prev.isalnum() or prev in "_$)]}\"'`") and not (word and word.group(0) in _PREFIX_WORDS):
            continue
        out += [source[last:m.start()], f"-({m.group(1)} ** {m.group(2)})"]
        last = m.end()
    return "".join(out) + source[last:] if out else source

def pow_safe(source: str) -> str:
    """exponent_safe, then the token-level fix for the `-x ** y` forms the regex misses; the source as before on any error."""
    source = exponent_safe(source)
    try:
        return fix_unary_pow(source)
    except Exception:  # noqa: BLE001  the fix only inserts parentheses; never let it cost a module
        return source


def normalize(source: str, wrapper: str = WRAPPER) -> str:
    source = pow_safe(source)
    match = _EXPORT.search(source)
    if match is None:
        return source
    inner = source[: match.start()] + "function __asset404(" + source[match.end():]
    return inner + "\n" + wrapper


class Pipeline:
    def __init__(self, image: bytes, seed: int, calls: ModelCalls, renderer: Renderer) -> None:
        self.image = image
        self.seed = seed
        self.history: list[tuple[int, str, bool]] = []
        self.changes: list[tuple[int, str, bool]] = []
        self.calls = calls
        self.renderer = PatientRenderer(renderer)
        self.budget = Budget()
        self.target = {"type": "input_image", "image_url": png_data_url(image), "detail": "high"}
        self.digest = hashlib.sha256(image).hexdigest()
        self.best_so_far: str | None = None
        self.wrapper = WRAPPER
        self.closeup: list[dict[str, Any]] = []
        self.instructions = prompts.GENERATE_CHAIN
        self.fo_pending = False  # True once face_on fired, until the first standing child is kept
        self.slant_routed = False  # True below when the photo shows a long thin object slanting across it
        try:
            if photo.slanted_long_object(image):  # a long thin object slanting across the photo keeps that slant (no calls)
                self.instructions = prompts.GENERATE_CHAIN_SLANT
                self.slant_routed = True
        except Exception:  # noqa: BLE001  the photo check only picks the system text; never let it cost a module
            pass
        self.instructions = self.instructions + prompts.FAC_DOC  # fstk: the library's API for every module call
        self.astra_cap = ASTRA_MAX_OUTPUT
        self.patch_ratios: list[float] = []
        self.end_reserve = 0.0
        self.oc_prev: dict[str, int] = {}  # oc: last completed output tokens per kind (whole/patch)
        self.gate_notes = ""
        self.cut = False  # below the full limit: True once a round is not sent at its planned model and effort (no tail)
        self.p12_done = False  # PATCH12: True once the astra patch of round 12 goes out (no round runs after it), False
        # again when its reply writes no module to gate (capped or invalid: the plan goes on)
        self.plan = StagePlan(drafts=(), steps=())
        self.salt = 0
        self.end_others: list[Candidate] = []  # wb: set by run_stages before the end steps
        self.background = photo_background(image)  # bg: None when the photo background is near white
        self.square = object_square(image)  # sbs
        self.capped: set[int] = set()  # request ids whose reply stopped at its output cap (incomplete, reason max_output_tokens)

    def wrap(self, raw: str, wrapper: str | None = None) -> str:
        return FACTORY_JS + normalize(raw, self.wrapper if wrapper is None else wrapper)  # fstk: library first

    def merge_call(self, request_id: int, parent: Candidate, child: Candidate) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return self.module_call(request_id, SOL, "high", [
            {"type": "input_text", "text": "CURRENT version: close-ups from the judge's four front cameras (30 degrees left, 30 degrees right, from slightly below, from above), then its grid:"},
            *[image(v) for v in parent.views], image(parent.sides),
            {"type": "input_text", "text": "NEW version (its latest rewrite): the same views:"},
            *[image(v) for v in child.views], image(child.sides),
            {"type": "input_text", "text": prompts.MERGE_ROUND.format(current=parent.raw, new=child.raw)}])

    def checked(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not winner.raw or not winner.views:
            return winner
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in winner.views]
        call = Call(CHECK_ID, SOL, prompts.CHECK_SYSTEM, [self.target, *views, {"type": "input_text", "text": prompts.CHECK_USER}],
                    SELECT_EFFORT, SELECT_MAX_OUTPUT, text=prompts.check_schema())
        reply = self.run_stage(pool, [call])[0]
        try:
            found = json.loads(reply.output_text) if reply is not None else {}
            faults, severity = [str(f) for f in found.get("faults", [])][:6], int(found.get("severity", 0))
        except (ValueError, TypeError, AttributeError):
            return winner
        if not faults or severity < CHECK_SEVERITY:
            return winner
        note = prompts.CHECK_NOTE.format(faults="\n".join(f"- {fault}" for fault in faults))
        child = self.modules(pool, [self.rewrite_call(CHECK_ID + 10, SOL, "high", winner, "", note)], ["checked"])[0]
        if child is None:
            return winner
        return self.select(pool, [child, winner], {winner.name}, 1, CHECK_ID + 20)[0]

    def merged_pick(self, pool: ThreadPoolExecutor, drafts: list[Candidate], picked: Candidate, offset: int = 0) -> Candidate:
        if len(drafts) < 2:
            return picked
        labels = [chr(65 + i) for i in range(len(drafts))]
        by = dict(zip(labels, drafts, strict=True))
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for label, draft in by.items():
            content += [{"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"}, image(draft.front),
                        {"type": "input_text", "text": f"CANDIDATE {label} GRID:"}, image(draft.sides)]
        content.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        reply = self.run_stage(pool, [Call(CRITIQUE_ID + offset, SOL, prompts.CRITIQUE_SYSTEM, content, "high", 16384,
                                           text=prompts.critique_schema(labels))])[0]
        try:
            critique = json.loads(reply.output_text) if reply is not None else None
            notes = {entry["label"]: entry for entry in critique["candidates"] if entry.get("label") in by}
            base = critique["base"] if critique.get("base") in by else labels[drafts.index(picked)]
        except (ValueError, TypeError, KeyError, AttributeError):
            return picked
        others = sorted((label for label in labels if label != base),
                        key=lambda label: -len(notes.get(label, {}).get("strengths", [])))[:self.plan.merge_others]
        notes.update(self.draft_notes_each(pool, by, [base, *others], offset))

        def block(label: str, role: str) -> str:
            note = notes.get(label, {})
            return (f"{role} MODULE (candidate {label})\nStrengths: " + "; ".join(note.get("strengths", [])) + "\nWeaknesses: "
                    + "; ".join(note.get("weaknesses", [])) + f"\n```javascript\n{by[label].raw}\n```")

        text = prompts.MERGE_PICK + "\n\n" + block(base, "BASE") + "".join("\n\n" + block(label, "OTHER") for label in others)
        model, effort = self.plan.merge_call
        cap = (LA_CAP63 if model == ASTRA63 else LA_CAP) if model in (ASTRA62, ASTRA63) else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)  # la
        views: list[dict[str, Any]] = []
        for label, role in ((base, "BASE"), *((label, "OTHER") for label in others)):
            views += [{"type": "input_text", "text": f"{role} MODULE (candidate {label}) FRONT VIEWS:"}, image(by[label].front),
                      {"type": "input_text", "text": f"{role} MODULE (candidate {label}) GRID:"}, image(by[label].sides)]
        call = Call(CRITIQUE_ID + 10 + offset, model, self.instructions,
                    [{"type": "input_text", "text": text}, self.target, *self.closeup, *views], effort, cap)
        merged = self.modules(pool, [call], ["dm" if not offset else f"dm{offset // 20 + 1}"])[0]
        return merged if merged is not None else picked

    def fit_rest(self, base: list[Step], index: int, module: Candidate) -> list[Step]:
        if LOW_BUDGET:
            return self.fit_rest_low(base, index, module)
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        judge = worst_case(SOL, 4000, 9, SELECT_MAX_OUTPUT)

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = ROUND_COST.get((model, effort), ROUND_COST[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))


        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = (LA_CAP63 if model == ASTRA63 else LA_CAP) if model in (ASTRA62, ASTRA63) else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)  # la
                if spent + worst_case(model, text, 7, cap) > usable:
                    return False
                spent += rewrite_cost(step)
                if spent + 2 * judge > usable:
                    return False
                spent += 2 * SELECT_CALL_CREDITS
            return True

        xhigh = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0] == (SOL, "xhigh")]
        astra = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0][0] == ASTRA]
        lowered = len(xhigh) // 2
        moves = ([("high", i) for i in xhigh[:lowered]]
                 + [("xhigh", i) for i in astra] + [("high", i) for i in xhigh[lowered:]])
        for kind, i in moves:
            if fits():
                break
            rest[i] = replace(rest[i], rewrites=((SOL, kind),))
        return rest

    def fit_rest_low(self, base: Sequence[Step], index: int, module: Candidate) -> Sequence[Step]:
        """fit_rest below the full limit. Moves, each made only while the rest of the plan does not fit: rounds 17-9 go
        from xhigh to high (latest first); the gpt-6-astra steps of rounds 7, 5 and 2 go to xhigh (latest first); rounds
        17-9 are dropped (latest first); rounds 8-5 go from gpt-6-astra or max to xhigh (latest first), then from xhigh
        to high (latest first), then are dropped (latest first); rounds 4-2 go to xhigh, then to high. A step lowered to xhigh
        falls back to high, one lowered to high has no fallback. A dropped step keeps no rewrite, so advance() sends
        nothing for it; the current step is never dropped here (advance() sends it, at its fallback if need be, or
        leaves it out when even that does not fit). The rest fits when, step by step at the expected round costs,
        each rewrite fits under SAFETY at its sized reserve with its gate asks, and under the limit itself (less
        HARD_ROOM) at its full output cap.
        run_steps calls this before every round with the original plan, so a step dropped before one round can still
        run at a later round if the spend allows."""
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        ceiling = CREDIT_LIMIT * (1 - HARD_ROOM)
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        costs = {**ROUND_COST, **LOW_ROUND_COST}
        asks_by_views = {views: self.gate_reserve(views) for views in {step.gate_views for step in rest}}

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = costs.get((model, effort), costs[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            return (weights["input_credits_per_token"] * (other + size)
                    + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))

        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = (LA_CAP63 if model == ASTRA63 else LA_CAP) if model in (ASTRA62, ASTRA63) else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)  # la
                if model == SOL and effort != "max":
                    cap = self.oc_cap("patch" if step.patch else "whole", cap)  # oc: same rule as rewrite_call
                asks = sum(asks_by_views[step.gate_views])
                held = exact_case(model, text, 7, sized_output(model, effort, step.patch, size, cap))
                if spent + held + asks > usable or spent + exact_case(model, text, 7, cap) > ceiling:
                    return False
                spent += rewrite_cost(step)
                if spent + asks > usable:
                    return False
                spent += step.gate_views * SELECT_CALL_CREDITS
            return True

        at = lambda steps: [k - index for k in steps if index <= k < index + len(rest)]  # step indexes -> rest positions
        moves = ([("high", i) for i in at(LATE_STEPS)] + [("xhigh", i) for i in at(ASTRA_STEPS) if rest[i].rewrites[:1]
                  and rest[i].rewrites[0][0] == ASTRA] + [("drop", i) for i in at(LATE_STEPS) if i]
                 + [("xhigh", i) for i in at(MID_STEPS)] + [("high", i) for i in at(MID_STEPS)]
                 + [("drop", i) for i in at(MID_STEPS) if i]
                 + [("xhigh", i) for i in at(EARLY_STEPS)] + [("high", i) for i in at(EARLY_STEPS)])
        moves = [(kind, i) for kind, i in moves if kind != "high" or base[index + i].rewrites[:1] != ((SOL, "max"),)]  # F1
        for kind, i in moves:
            if fits():
                break
            if not rest[i].rewrites:
                continue
            now = rest[i].rewrites[0]
            if kind == "drop":
                rest[i] = replace(rest[i], rewrites=())
            elif kind == "xhigh" and (now[0] == ASTRA or now == (SOL, "max")):
                rest[i] = replace(rest[i], rewrites=((SOL, "xhigh"),), fallback=(SOL, "high"))
            elif kind == "high" and now in ((SOL, "xhigh"), (SOL, "max")) or kind == "high" and now[0] == ASTRA:
                rest[i] = replace(rest[i], rewrites=((SOL, "high"),), fallback=None)
        return rest

    def draft_notes_each(self, pool: ThreadPoolExecutor, by: dict[str, Candidate], chosen: list[str], offset: int) -> dict[str, dict]:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        calls = [Call(CRITIQUE_ID + offset + 1 + k, SOL, prompts.DRAFT_NOTES_SYSTEM,
                      [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup,
                       {"type": "input_text", "text": "CANDIDATE FRONT VIEWS:"}, image(by[label].front),
                       {"type": "input_text", "text": "CANDIDATE GRID:"}, image(by[label].sides),
                       {"type": "input_text", "text": prompts.DRAFT_NOTES_USER}],
                      "medium", SELECT_MAX_OUTPUT, text=prompts.DRAFT_NOTES_SCHEMA)
                 for k, label in enumerate(chosen)]
        found = {}
        for label, reply in zip(chosen, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                found[label] = {"label": label, "strengths": [str(x) for x in answer["strengths"]][:6],
                                "weaknesses": [str(x) for x in answer["weaknesses"]][:6]}
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        return found

    def ask_call(self, request_id: int, first: bytes, second: bytes, angle: str, max_output: int = GATE_MAX_OUTPUT) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return Call(request_id, SOL, prompts.JUDGE_SYSTEM, [
            {"type": "input_text", "text": "Reference image (target object):"}, self.target,
            {"type": "input_text", "text": "3D model 1:"}, image(first),
            {"type": "input_text", "text": "3D model 2:"}, image(second),
            {"type": "input_text", "text": prompts.JUDGE_USER.format(angle_desc=angle)}], GATE_EFFORT, max_output,
            text=prompts.judge_schema())

    def gate_reserve(self, views: int = 2) -> tuple[float, ...]:
        """Below the full limit: what the budget holds for the asks of one gate (their size does not depend on the
        renders): each at its full output cap GATE_LOW_MAX_OUTPUT."""
        return tuple(self.worst(self.ask_call(0, b"", b"", angle, GATE_LOW_MAX_OUTPUT)) for angle in GATE_ANGLES[:views])

    def judge_pick(self, pool: ThreadPoolExecutor, parent: Candidate, child: Candidate, request_id: int, index: int = 0,
                   views: int = 2, max_output: int = GATE_MAX_OUTPUT) -> bool:
        if len(parent.shots) < 2 or len(child.shots) < 2:
            return False
        if self.fo_pending and self.stands(child.source):  # face-on: the first standing child is the wanted pose change
            self.fo_pending = False
            self.gate_notes = ""
            return True
        if LOW_BUDGET:  # below the full limit a gate ask is capped lower
            max_output = min(max_output, GATE_LOW_MAX_OUTPUT)
        p12 = LOW_BUDGET and self.p12_done  # PATCH12: the gate of the astra module (no other gate runs after it)
        if p12:
            max_output = min(max_output, P12_ASK_MAX_OUTPUT)
        asks = ((parent.shots[0], child.shots[0], GATE_ANGLES[0], True),
                (child.shots[1], parent.shots[1], GATE_ANGLES[1], False))[:views]
        calls = [self.ask_call(request_id + offset, first, second, angle, max_output)
                 for offset, (first, second, angle, _) in enumerate(asks)]
        if p12:  # PATCH12: all asks or none, each held at its full output cap (p12_cost) and admitted on the exact-cost line
            for call in calls:
                call.reserve_output, call.p12 = call.max_output_tokens, True
            if not self.p12_fits([self.p12_cost(call) for call in calls]):
                self.gate_notes = ""
                self.cut = True
                return False
        # below the full limit, all asks or none: they must fit at their full output cap, under SAFETY and under the
        # limit itself (at the full limit each ask is admitted on its own)
        if LOW_BUDGET and not p12 and not (self.budget.allows([self.worst(call) for call in calls])
                                           and self.budget.allows_hard([self.worst(call, call.max_output_tokens) for call in calls])):
            self.gate_notes = ""
            self.cut = True
            return False
        gaps = []
        notes = []
        for (_, _, angle, parent_first), reply in zip(asks, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                one, two = float(answer["penalty_1"]), float(answer["penalty_2"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            gaps.append(one - two if parent_first else two - one)
            notes.append((f"from {angle}", parent_first, str(answer.get("issues", ""))))
        kept = bool(gaps) and sum(gaps) / len(gaps) >= -JUDGE_DRAW
        self.gate_notes = gate_notes(notes, kept)
        return kept

    def worst(self, call: Call, output: int = 0) -> float:
        """The call's worst-case credits as the budget holds them, or at `output` output tokens when given. A held reserve
        (never above the output cap) or an explicit output count is costed exactly as given; otherwise the standard
        reserve for the output cap."""
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        if output or call.reserve_output:
            return exact_case(call.model, text_chars, images, output or min(call.reserve_output, call.max_output_tokens))
        return worst_case(call.model, text_chars, images, call.max_output_tokens)

    def fits(self, call: Call, held: tuple[float, ...] = (), asks: tuple[float, ...] = ()) -> bool:
        """Whether the call fits under SAFETY next to `held` (calls already admitted for the same round), with room kept
        for `asks` (the gate asks that will judge its module)."""
        return self.budget.allows([*held, self.worst(call)], keep_calls=len(asks), keep_credits=sum(asks))

    def fits_hard(self, call: Call, full: tuple[float, ...] = ()) -> bool:
        """Below the full limit: whether run_stage's full-cap check sends the call after the calls before it in its batch,
        whose worst cases at their full output cap are `full`. At the full limit there is no such check."""
        return not LOW_BUDGET or self.budget.allows_hard([*full, self.worst(call, call.max_output_tokens)])

    def under_limit(self, calls: Sequence[Call]) -> tuple[bool, ...]:
        """Below the full limit: whether each call's worst case at its full output cap, with those of the calls before it
        in the batch that pass, fits under the limit itself (less HARD_ROOM). At the full limit there is no such check."""
        if not LOW_BUDGET:
            return (True,) * len(calls)
        full = []
        sendable = []
        for call in calls:
            cost = self.worst(call, call.max_output_tokens)
            sendable.append(self.budget.allows_hard([*full, cost]))
            if sendable[-1]:
                full.append(cost)
        return tuple(sendable)

    def run_stage(self, pool: ThreadPoolExecutor, calls: list[Call]) -> list[Response | None]:
        """Admits each call at what the budget holds for it (under SAFETY; a `hard` call at its full output cap, under the
        limit itself) and, below the full limit, only if the full-cap check passes, so that a call that writes more than
        was held for it still stays under the limit; a call that is not admitted gets no reply."""
        admitted: list[Call | None] = []
        for call, sendable in zip(calls, self.under_limit(calls), strict=True):
            call.estimate = self.worst(call)
            if getattr(call, "p12", False):  # PATCH12: the astra patch and its gate asks, on the exact-cost line (p12_reserve)
                call.estimate = self.p12_cost(call)  # held at p12_cost (its full output cap), released by _dispatch's settle
                admitted.append(call if self.p12_reserve(call.estimate) else None)
                continue
            reserve = self.budget.reserve_hard if call.hard else self.budget.reserve
            admitted.append(call if sendable and reserve(call.estimate) else None)
        futures = [pool.submit(self._dispatch, call) if call is not None else None for call in admitted]
        return [future.result() if future is not None else None for future in futures]

    def oc_cap(self, kind: str, cap: int) -> int:
        """oc: output cap for a Sol xhigh/high module call from the last completed output of the same kind."""
        prev = self.oc_prev.get(kind)
        return cap if not prev else min(cap, max(OC_FLOOR, int(OC_SLOPE * prev + OC_MARGIN)))

    def _dispatch(self, call: Call) -> Response | None:
        usage = None
        params: dict[str, Any] = {
            "model": call.model,
            "store": False,
            "service_tier": "default",
            "reasoning": {"effort": call.effort},
            "max_output_tokens": min(call.max_output_tokens, WALL_CAP),
            "instructions": call.instructions,
            "input": cast(ResponseInputParam, [{"role": "user", "content": call.content}]),
        }
        if call.text is not None:
            params["text"] = call.text
        try:
            result = self._create(call.request_id, params)
            usage = result.usage
            if usage is None:
                raise CallFailed(f"call {call.request_id}: reply without usage")
            if result.status == "incomplete" and getattr(result.incomplete_details, "reason", None) == "max_output_tokens":
                self.capped.add(call.request_id)  # a valid reply with its usage that writes no module (advance may re-send)
                if hasattr(call, "oc_kind"):
                    self.oc_prev.pop(call.oc_kind, None)  # oc: capped -> back to the effort cap
            elif hasattr(call, "oc_kind") and call.model == SOL and call.effort != "max":  # oc: rewrites only
                self.oc_prev[call.oc_kind] = int(getattr(usage, "output_tokens", 0) or 0)
            return result if result.status == "completed" else None
        except APIConnectionError as error:
            raise
        except APIError as error:
            raise CallFailed(f"call {call.request_id}: {error}") from error
        except ValueError as error:
            if not any(sign in str(error).lower() for sign in CREDENTIAL_SIGNS):
                raise
            raise CallFailed(f"call {call.request_id}: {error}") from error
        finally:  # a call held below its output cap is charged at that cap when its reply carries no usage
            self.budget.settle(call.estimate, call.model, usage, self.worst(call, call.max_output_tokens) if call.reserve_output else None)

    def _create(self, request_id: int, params: dict[str, Any]) -> Response:
        waits = iter(OVERLOAD_WAITS)
        drops = iter(TD_WAITS)  # td
        attempts = JOIN_ATTEMPTS + len(OVERLOAD_WAITS) + len(TD_WAITS)
        for attempt in range(attempts):
            last = attempt == attempts - 1  # wr: no attempt follows this one: whatever it meets is raised
            try:
                return self.calls.create(request_id=request_id + self.salt, **params)
            except APITimeoutError:
                if attempt == JOIN_ATTEMPTS - 1 or last:
                    raise
            except _TD_TRANSPORT:  # td
                drop = next(drops, None)
                if drop is None or last:
                    raise
                time.sleep(drop)
            except APIError as error:
                wait = next(waits, None)
                if wait is None or last or not any(sign in str(error) for sign in OVERLOADED):
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def module_call(self, request_id: int, model: str, effort: str, extra: list[dict[str, Any]],
                    start: str = "plain") -> Call:
        target = prompts.TARGET_INVENTORY if start == "inventory" else prompts.TARGET_PROPORTIONS if start == "proportions" else prompts.TARGET
        content = [{"type": "input_text", "text": target}, self.target, *self.closeup, *extra]
        cap = (LA_CAP63 if model == ASTRA63 else LA_CAP) if model in (ASTRA62, ASTRA63) else self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)  # la
        return Call(request_id, model, self.instructions, content, effort, cap)

    def mtg_focus(self, focus: str) -> str:
        """mtg: on photos whose outline mask fails (silver/chrome, glass, white) the materials focus adds the metal/glass/white
        sentence; every other photo keeps the base focus text byte for byte."""
        if focus != "materials":
            return focus
        if not hasattr(self, "_mtg_fail"):
            try:
                self._mtg_fail = measure_own.photo_mask(self.image) is None
            except Exception:
                self._mtg_fail = False
        return "materials_m" if self._mtg_fail else focus

    def rewrite_call(self, request_id: int, model: str, effort: str, parent: Candidate, focus: str = "", extra: str = "",
                     patch_edit: bool = False) -> Call:
        painted = len(parent.paints) == len(parent.views) and bool(parent.paints)
        shown = parent.paints if painted else parent.views
        try:  # sbs: each close-up next to the photo's object crop at the same size
            shown = [side_by_side(self.square, view) for view in shown]
            paired = True
        except Exception:  # noqa: BLE001
            paired = False
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in shown]
        note = (" These four close-ups are drawn on the photo's own background colour so that tones and pale parts compare "
                "directly with the photo; the judge's first stage shows the same views on white.") if painted else ""
        call = self.module_call(request_id, model, effort, [
            {"type": "input_text", "text": "Current module, in order: 30 degrees left, 30 degrees right, from slightly below, from above; then the second-stage grid." + note
             + (" In each of the four close-ups the target photo, cropped to the object, is on the left and the module from that camera is on "
                "the right at the same size, so compare them part by part." if paired else "")},
            *views,
            {"type": "input_image", "image_url": data_url(parent.sides), "detail": "high"},
            {"type": "input_text", "text": prompts.rewrite_template("patch" if patch_edit else "full", self.plan.keep_dark).format(
                source=parent.raw, focus=prompts.REWRITE_FOCUS[self.mtg_focus(focus)] + extra)},
        ])
        if patch_edit:
            call.instructions = prompts.patch_instructions(self.instructions)
        call.oc_kind = "patch" if patch_edit else "whole"
        if LOW_BUDGET and model == SOL and effort != "max":  # oc: cap from the last output of the same kind
            call.max_output_tokens = self.oc_cap(call.oc_kind, call.max_output_tokens)
        if LOW_BUDGET:  # held at the parent module's size plus an allowance; the request keeps its output cap
            call.reserve_output = sized_output(model, effort, patch_edit, len(parent.raw) / MODULE_CHARS_PER_TOKEN,
                                               call.max_output_tokens)
        return call

    def vertex_call(self, request_id: int, raw: str, count: int) -> Call:
        """The repair of a module rejected only for its vertex count: SEARCH/REPLACE edits of that module (the patch
        rounds' reply format and system text) at VERTEX_EFFORT, quoting the validator's count and the cap."""
        call = self.module_call(request_id, SOL, VERTEX_EFFORT, [
            {"type": "input_text", "text": prompts.vertex_repair(count, VERTEX_LIMIT, VERTEX_GOAL, raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        return call

    def render_module(self, name: str, source: str, raw: str = "") -> Candidate | tuple[str, str]:
        try:
            front = self.renderer.render(source, FRONT_JUDGE)
            views = zoomed_views(front)
            grid = to_jpeg(self.renderer.render(source, GRID_VIEW))
        except RenderRejected as rejection:
            return source, rejection.detail_json
        candidate = Candidate(name, source, view_sheet(views), grid, raw, views)
        if self.background and not self.renderer.over(CHAIN_ROOM + 6):
            try:
                painted = self.renderer.render(source, replace(FRONT_JUDGE, bg_color=self.background))
                candidate.paints = zoomed_views(front, paint=painted)
            except Exception:  # noqa: BLE001  the painted views are only a help for the rewrite
                candidate.paints = []
        candidate.shots = judge_shots(front)[:2]
        return candidate

    def modules(self, pool: ThreadPoolExecutor, calls: list[Call], names: list[str],
                bases: dict[int, str] | None = None, hold: list[float] | None = None) -> list[Candidate | None]:
        results: list[Candidate | None] = [None] * len(calls)
        rejected: list[tuple[int, str, str]] = []
        waiting = []  # below the full limit: the gate asks held for the modules of this batch that rendered
        for index, reply in enumerate(self.run_stage(pool, calls)):
            if reply is not None and bases is not None and index in bases:
                applied = patch.apply(bases[index], reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
                if raw is not None:
                    self.patch_ratios.append(1.0 if applied.full else _visible_tokens(reply) / max(1.0, len(bases[index]) / MODULE_CHARS_PER_TOKEN))
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is None:
                continue
            raw = fix_module(raw)  # mechanical rule fixes before the module's first render (codefix.py)
            outcome = self.render_module(names[index], self.wrap(raw), raw)
            if isinstance(outcome, Candidate):
                outcome.notes = reply.output_text.split("```")[0].strip()[:2000]
                results[index] = outcome
                waiting += calls[index].asks
            else:
                rejected.append((index, raw, outcome[1]))
        if self.renderer.over(CHAIN_ROOM):
            rejected = []
        repairs = [  # a module over the vertex cap and nothing else gets edits that lower its vertex count (vertex_call)
            self.vertex_call(calls[index].request_id + REPAIR_OFFSET, raw, vertex_count(errors)) if vertex_count(errors) else
            self.module_call(calls[index].request_id + REPAIR_OFFSET, SOL, calls[index].effort, [
                {"type": "input_text", "text": prompts.REPAIR.format(errors=library_lines_removed(errors), source=raw)}])
            for index, raw, errors in rejected
        ]
        if LOW_BUDGET:  # each repair is held as what it writes: a full repair writes the whole module again (held at the
            # rejected module's size plus an allowance); a vertex repair (vertex_call) is a patch edit (held as patch edits
            # are). A repair is sent only with room left for the gate asks of every module of this batch still to be
            # judged, its own included
            held = [*waiting]
            sent = []
            for item, repair in zip(rejected, repairs, strict=True):
                repair.reserve_output = sized_output(repair.model, repair.effort, bool(vertex_count(item[2])),
                                                     len(item[1]) / MODULE_CHARS_PER_TOKEN, repair.max_output_tokens)
                need = calls[item[0]].asks
                if self.fits(repair, tuple(held), need) and self.fits_hard(repair):
                    held += [self.worst(repair), *need]
                    sent.append((item, repair))
            rejected, repairs = [item for item, _ in sent], [repair for _, repair in sent]
        if hold is not None:  # a tail round: a repair only while it and the round's gate asks fit, end reserve and kept calls left
            admitted: list[tuple[tuple[int, str, str], Call]] = []
            for item, call in zip(rejected, repairs, strict=True):
                if self.budget.allows([*(estimate(c) for _, c in admitted), estimate(call), *hold], keep_calls=TAIL_KEEP_CALLS,
                                      keep_credits=self.end_reserve):
                    admitted.append((item, call))
            rejected, repairs = [item for item, _ in admitted], [call for _, call in admitted]
        for (index, rejected_raw, errors), reply in zip(rejected, self.run_stage(pool, repairs), strict=True):
            if reply is not None and vertex_count(errors):  # SEARCH/REPLACE edits of the rejected module, as in a patch round
                applied = patch.apply(rejected_raw, reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is not None:
                raw = fix_module(raw)  # the repaired module, before its first render
                outcome = self.render_module(names[index], self.wrap(raw), raw)
                if isinstance(outcome, Candidate):
                    results[index] = outcome
        return results

    @staticmethod
    def parse_judgement(labels: dict[str, Candidate], replies: list[Response | None]) -> dict[str, Judgement]:
        scores: dict[str, list[float]] = {}
        fixes: dict[str, list[str]] = {}
        for reply in replies:
            if reply is None:
                continue
            try:
                entries = json.loads(reply.output_text)["candidates"]
            except (ValueError, KeyError, TypeError):
                continue
            seen = set()
            for entry in entries:
                label = entry.get("label")
                if label not in labels or label in seen:
                    continue
                seen.add(label)
                penalties = [entry[k] for k in ("front_left", "front_right", "front_below", "front_above")]
                score = sum(min(10, max(0, int(p))) for p in penalties) / 4
                if int(entry["garbage_sides"]) >= 3:
                    score += GARBAGE_PENALTY
                if "grid" in entry:
                    score += GRID_WEIGHT * min(10, max(0, int(entry["grid"])))
                scores.setdefault(label, []).append(score)
                fixes.setdefault(label, []).extend(str(f) for f in entry.get("fixes", [])[:6])
        return {
            labels[label].name: Judgement(sum(values) / len(values), list(dict.fromkeys(fixes[label]))[:8])
            for label, values in scores.items()
        }

    def scores(self, pool: ThreadPoolExecutor, candidates: list[Candidate], request_id: int,
               instructions: str = prompts.SELECT_CLOSE) -> dict[str, Judgement]:
        ordered = candidates.copy()
        random.Random(f"{self.seed}:{self.digest}:{request_id}").shuffle(ordered)
        labels = {chr(65 + i): candidate for i, candidate in enumerate(ordered)}
        maps = [labels, labels]
        sequences = [list(labels), list(reversed(labels))]
        calls = []
        for offset, (labels, order) in enumerate(zip(maps, sequences, strict=True)):
            content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
            for label in order:
                content += [
                    {"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"},
                    {"type": "input_image", "image_url": data_url(labels[label].front), "detail": "high"},
                    {"type": "input_text", "text": f"CANDIDATE {label} GRID:"},
                    {"type": "input_image", "image_url": data_url(labels[label].sides), "detail": "high"},
                ]
            calls.append(Call(request_id + offset, SOL, instructions, content, SELECT_EFFORT, SELECT_MAX_OUTPUT,
                              text=prompts.select_close_schema(list(labels))))
        replies = self.run_stage(pool, calls)
        judgements = self.parse_judgement(maps[0], replies)
        for candidate in candidates:
            if candidate.name in judgements:
                candidate.fixes = judgements[candidate.name].fixes
        return judgements

    def select(self, pool: ThreadPoolExecutor, candidates: list[Candidate], parents: set[str], keep: int,
               request_id: int) -> list[Candidate]:
        if len(candidates) <= keep:
            return candidates
        judgements = self.scores(pool, candidates, request_id)
        if not judgements and parents:
            return ([c for c in candidates if c.name in parents] + [c for c in candidates if c.name not in parents])[:keep]

        def rank(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            score = judgement.score if judgement else 99.0
            return (score + (PARENT_MARGIN if candidate.name in parents else 0.0), index)

        return [candidate for _, candidate in sorted(enumerate(candidates), key=rank)[:keep]]


    def read_text(self, pool: ThreadPoolExecutor) -> str:
        """Text read-out: one Sol call that transcribes the photo's visible text; the block appended to the module-writing
        system text, or "" when there is none or the reply cannot be read."""
        content = [{"type": "input_text", "text": prompts.TR_USER}, self.target, *self.closeup]
        call = Call(TEXT_READ_ID, SOL, prompts.TR_SYSTEM, content, "high", 16384, text=prompts.tr_schema())
        try:
            reply = self.run_stage(pool, [call])[0]
            items = json.loads(reply.output_text)["texts"] if reply is not None else []
        except (ValueError, TypeError, KeyError, AttributeError):
            return ""
        agreed = None  # no second read (nothing legible, or the read failed): the first read is kept as is
        if any(readable(item.get("text", "")) for item in items[:12]):
            check = Call(TEXT_CHECK_ID, SOL, prompts.TR_SYSTEM, content, "max", 16384, text=prompts.tr_schema())
            try:
                second = self.run_stage(pool, [check])[0]
                agreed = {text_key(c.get("text", "")) for c in json.loads(second.output_text)["texts"]} if second is not None else None
            except (ValueError, TypeError, KeyError, AttributeError):
                agreed = None
        lines = []
        for item in items[:12]:
            text = str(item.get("text", "")).strip()
            if agreed is not None and text_key(text) not in agreed:
                continue  # the two reads differ: leave this text to the module writer's own reading of the photo
            if readable(text):
                lines.append(f'- "{text}" on {item.get("where", "")}; colour: {item.get("colour", "")}; style: '
                             f'{item.get("style", "")}; size: {item.get("size", "")}')
        if not lines:
            return ""
        return ("\n\nVISIBLE TEXT IN THE PHOTO (read once from the photo, letter by letter): reproduce every item below exactly as "
                "written here, letter by letter (keep unusual spellings), in the same place, colour, style and size, and keep all "
                "of it in every version of the module; never drop text that another version had.\n" + "\n".join(lines))

    def run_stages(self, plan: StagePlan) -> str:
        if not self.slant_routed:  # rounds 3 and 5 keep their short guide only when a long thin object slants across the photo
            plan = replace(plan, steps=tuple(replace(step, nudge=step.nudge.replace(prompts.PLAYBOOK, "")) for step in plan.steps))
        self.plan = plan
        self.renderer.cap = plan.render_cap
        self.wrapper = chain_wrapper(plan.fill)
        self.end_reserve = 2 * worst_case(SOL, 4000, 11, SELECT_MAX_OUTPUT)
        if LOW_BUDGET and plan.draft_keep <= 1:
            self.end_reserve = 0.0  # one survivor: the final select never runs, so below the full limit nothing is held for it
        closeup = object_closeup(self.image)
        if closeup is not None:
            self.closeup = [{"type": "input_image", "image_url": data_url(closeup), "detail": "high"}]
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            block = self.read_text(pool)  # every module-writing call gets the photo's text, letter by letter
            if block:
                self.instructions = self.instructions + block
            routed = list(plan.steps)
            calls = [self.module_call(DRAFT_ID + i, draft.model, draft.effort, [], draft.start)
                     for i, draft in enumerate(plan.drafts)]
            names = [f"d{i}" for i in range(len(calls))]
            survivors = [c for c in self.modules(pool, calls, names) if c is not None]
            if not survivors:  # port_dg: the re-send after every draft failed carries the draft guard line
                guard = [{"type": "input_text", "text": prompts.DRAFT_GUARD}]
                calls = [self.module_call(REDRAFT_ID + i, SOL, "high", guard, draft.start)
                         for i, draft in enumerate(plan.drafts[:3])]
                survivors = [c for c in self.modules(pool, calls, [f"e{i}" for i in range(len(calls))]) if c is not None]
            if not survivors:  # port_dg: one more guarded draft at Sol xhigh before the fallback sphere
                calls = [self.module_call(REDRAFT_ID + 5, SOL, "xhigh", guard, plan.drafts[0].start)]
                survivors = [c for c in self.modules(pool, calls, ["e5"]) if c is not None]
            if not survivors:
                return fallback_module(self.image)
            self.best_so_far = survivors[0].source
            drafts = survivors
            survivors = self.drafts_kept(pool, survivors, plan)
            kept = list(survivors)  # the draft select's picks, best first (the shipped-module check below falls back to them)
            survivors = [self.merged_pick(pool, drafts, survivors[0]), *survivors[1:]]
            for round_index in range(1, plan.merge_rounds):
                merged = survivors[0]
                survivors[0] = self.merged_pick(pool, [merged, *drafts], merged, 20 * round_index)
            self.best_so_far = survivors[0].source
            self.face_on(pool, survivors[0])  # fo2: may swap the tilt line for the face-on line before round 1
            steps = list(routed)
            survivors = self.run_steps(pool, survivors, routed, steps, 0, len(steps))
            survivors = self.run_tail(pool, survivors)  # the plan's tail rounds, before the final select
            winner = self.select(pool, survivors, set(), 1, FINAL_SELECT_ID)[0]
            winner = self.unstretched(pool, winner)  # no non-uniform scale on the whole object in what is shipped
            shipped = self.unflagged(winner, [*survivors, *kept, *drafts])  # reject-only: never ship a flagged module
            if shipped is None:
                return fallback_module(self.image)
            winner = shipped
            self.best_so_far = winner.source
            self.end_others = [*survivors, *kept, *drafts]  # wb: the modules fitted_last may walk back to
            with self.renderer.reserving(OPTIONAL_ROOM):
                winner = self.speed_guard(pool, winner, self.end_others)  # texture and rebuilt-geometry work under the limits
                self.best_so_far = winner.source
                source = self.fitted_last(winner, plan)
            return source

    def run_steps(self, pool: ThreadPoolExecutor, survivors: list[Candidate], routed: list[Step], steps: list[Step],
                  start: int, stop: int) -> list[Candidate]:
        plan = self.plan
        for index in range(start, stop):
            if self.renderer.over(CHAIN_ROOM):
                break
            if index:
                steps[index:] = self.fit_rest(list(routed), index, survivors[0])
            step = steps[index]
            survivors = self.advance(pool, survivors, step, index)
            self.best_so_far = survivors[0].source
        return survivors

    def run_tail(self, pool: ThreadPoolExecutor, survivors: list[Candidate]) -> list[Candidate]:
        """The plan's tail rounds, after its last step and before the final select: each a patch edit of every survivor
        with the step's nudge and the gate notes, by the step's model and effort (its fallback when that call does not fit,
        as in advance), capped at TAIL_MAX_OUTPUT, kept unless the step's gate (gate_views asks, each capped at
        TAIL_ASK_MAX_OUTPUT) judges it worse. The tail is not in the planner's steps, so the rounds before it are planned
        and run exactly as without it. A round runs only while the chain renders are under CHAIN_ROOM, no survivor is
        flagged by the stretch checks, and its rewrites and all its gate asks fit the budget at their worst case with the
        end reserve and TAIL_KEEP_CALLS calls kept; else the tail ends. A flagged rewrite is never kept."""
        if LOW_BUDGET and self.cut:
            return survivors  # below the full limit the tail runs only when every round went out as planned
        for number, step in enumerate(self.plan.tail):
            index = len(self.plan.steps) + number
            if self.renderer.over(CHAIN_ROOM) or any(_flagged(candidate.raw) for candidate in survivors):
                break
            calls: list[Call] = []
            bases: dict[int, str] = {}
            for position, parent in enumerate(survivors):
                request_id = REWRITE_BASE * (index + 1) + 10 * position
                extra = (self.gate_notes if "gate" in step.info else "") + step.nudge  # notes, then the step's own line
                call = self.rewrite_call(request_id, *step.rewrites[0], parent, "", extra, step.patch)
                call.max_output_tokens = TAIL_MAX_OUTPUT
                if step.fallback and not (self.fits(call) and self.fits_hard(call)):
                    call = self.rewrite_call(request_id, *step.fallback, parent, "", extra, step.patch)
                    call.max_output_tokens = TAIL_MAX_OUTPUT
                if step.patch:
                    bases[position] = parent.raw
                calls.append(call)
            asks = [estimate(self.ask_call(0, b"", b"", angle, TAIL_ASK_MAX_OUTPUT))
                    for _ in survivors for angle in GATE_ANGLES[:step.gate_views]]  # run_stage's reserve per gate ask
            if not self.budget.allows([*(estimate(call) for call in calls), *asks], keep_calls=TAIL_KEEP_CALLS,
                                      keep_credits=self.end_reserve):
                break
            if LOW_BUDGET and not self.budget.allows_hard([*(self.worst(call, call.max_output_tokens) for call in calls), *asks]):
                break  # below the full limit the round's rewrites and asks must also fit at their full output caps
            children = self.modules(pool, calls, [f"r{index}.{position}.0" for position in range(len(survivors))],
                                    bases if step.patch else None, hold=asks)
            kept = list(survivors)
            for position, child in enumerate(children):
                if child is None:
                    continue
                child.parent = survivors[position]
                if not _flagged(child.raw) and self.judge_pick(pool, survivors[position], child,
                                                               SELECT_ID + 10 * (index + 1) + 2 * position, index,
                                                               step.gate_views, TAIL_ASK_MAX_OUTPUT):
                    kept[position] = child
                self.history.append((index, child.notes, kept[position] is child))
                self.changes.append((index, code_changes(survivors[position].raw, child.raw), kept[position] is child))
            survivors = kept
            self.best_so_far = survivors[0].source
        return survivors

    def unstretched(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        """The chosen module without a non-uniform scale on the whole object, its look unchanged: up to two rewrites that move
        the proportions into the numbers defining the parts, else the latest module of its lineage without one."""
        if not stretches_whole_object(winner.raw):
            return winner
        for request_id, text in ((9790, 'In this step change only how the proportions are made. The module scales the whole object, or the group that holds it, by different amounts along different axes. Remove that scale and build the same proportions into the parts by changing the numbers that define them: the size arguments of each geometry (widths, heights, depths, radii, lengths), the points of profiles, shapes and paths, and the positions of the parts. Do not move the stretch into another scale: no scale.set, scale.x, scale.y, scale.z or geometry.scale with different values along different axes for this. Keep every other part, color and material as it is.'), (9791, "This step has one job. The module stretches the whole object, or the group that holds all of it, with a scale that differs between the axes (a scale.set with unequal values, or a scale.x, scale.y or scale.z set on that object). Remove that scale and give the object the same final proportions through the parts themselves:\n1. Work out the factor the stretch applies along X, along Y and along Z.\n2. Change every part's own size parameters by those factors: widths, heights and depths, radii and lengths, profile and path points, extrusion depths.\n3. Move every part by the same factors: multiply each position along X, Y and Z, nested groups and instances included.\n4. For a rotated part, apply the factors along the object's axes, not along the part's own axes.\n5. Use no scale call with different values along different axes for this, on any object or geometry.\nThen check the renders against the target: the overall width, height and depth must match it as before. Keep every color, material, texture, count and detail, and the structure of the code, exactly as they are; change only the numbers this needs.")):
            call = self.rewrite_call(request_id, SOL, "xhigh", winner, "", " " + text)
            if LOW_BUDGET:
                # below the full limit no room is kept for this call: it is held at its full output cap and sent only if that
                # fits under the limit itself; when it does not, unflagged() in run_stages picks the module that ships
                call.reserve_output, call.hard = call.max_output_tokens, True
                if not self.budget.allows_hard([self.worst(call)], keep_calls=2):
                    break  # 2 calls kept, as at the full limit
            else:
                text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
                images = sum(1 for c in call.content if c["type"] == "input_image")
                if not self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)], keep_calls=2):
                    break  # the end reserve is released for these calls, 2 calls kept
            fixed = self.modules(pool, [call], [f"fx{request_id}"])[0]
            if fixed is not None and not stretches_whole_object(fixed.raw) and not stretches_by_edits(fixed.raw) and \
                    _nonuniform_scales(fixed.raw) <= _nonuniform_scales(winner.raw):
                fixed.parent = winner.parent
                return fixed  # a rewrite that moves the stretch into the parts' geometry is no fix: the next one is asked
        clean = winner.parent
        while clean is not None and (stretches_whole_object(clean.raw) or stretches_by_edits(clean.raw)):
            clean = clean.parent
        return clean if clean is not None else winner

    @staticmethod
    def unflagged(winner: Candidate, others: list[Candidate]) -> Candidate | None:
        """Reject-only check of the module to ship: the winner unless it still scales its whole object non-uniformly (a
        scale on the object, or a per-axis scale of 5% or more given to the geometry of every part), else the newest module
        of its lineage without that, then the other survivors' lineages and the drafts (the draft select's picks first);
        None when every one of them has it. It edits no module and makes no call."""
        seen: set[int] = set()
        for start in (winner, *others):
            node = start
            while node is not None and id(node) not in seen:
                seen.add(id(node))
                if not stretches_whole_object(node.raw) and not stretches_by_edits(node.raw):
                    return node
                node = node.parent
        return None

    def speed_guard(self, pool: ThreadPoolExecutor, winner: Candidate, others: list[Candidate]) -> Candidate:
        """The module to ship, chosen by its estimated texture work (texcost.texture_work) and rebuilt-geometry work
        (geocost.geometry_work), both pure functions of the module text, so a replay makes the same choice. Under both
        limits: the winner, with no call and no render, so the requests are exactly those of the pipeline without this
        guard. Texture work over texcost.LIMIT_MS: one patch-style speed repair of the winner (speed_repair), kept when the
        edited module is under both limits and renders; else the nearest earlier module under both limits (lighter); else
        the winner unchanged. Only the geometry estimate over geocost.LIMIT_MS (an open-ended rebuild loop): no call, the
        nearest earlier module under both limits (lighter), else the winner unchanged."""
        if not winner.raw:
            return winner
        work = texcost.texture_work(winner.raw)
        if work is None or work.ms < texcost.LIMIT_MS:
            cost = geocost.geometry_work(winner.raw)
            if cost is None or cost.ms < geocost.LIMIT_MS:
                return winner
            return self.lighter(winner, others) or winner
        fast = self.speed_repair(pool, winner, work)
        if fast is not None:
            return fast
        return self.lighter(winner, others) or winner

    @staticmethod
    def lighter(winner: Candidate, others: list[Candidate]) -> Candidate | None:
        """The nearest earlier module under both limits (_light), never one the stretch checks flag: the winner's lineage
        first, then the lineages of the other survivors, the draft select's picks and the drafts, at most SPEED_FALLBACKS
        estimated; None when there is none."""
        seen = {id(winner)}
        checked = 0
        for start in (winner.parent, *others):
            node = start
            while node is not None and id(node) not in seen and checked < SPEED_FALLBACKS:
                seen.add(id(node))
                if node.raw and not _flagged(node.raw):
                    checked += 1
                    if _light(node.raw):
                        return node
                node = node.parent
        return None

    def speed_repair(self, pool: ThreadPoolExecutor, winner: Candidate, work: texcost.Work) -> Candidate | None:
        """One Sol high call that edits the winner's texture code (SEARCH/REPLACE blocks, the patch rounds' system text,
        capped at TAIL_MAX_OUTPUT) to downscale its heavy textures or precompute tables, keeping the look. Admitted as the
        stretch repair is: at the full limit at its worst case under SAFETY; below it held at its full output cap under
        the limit itself. The edited
        module is kept only when it is under the limit, adds no stretch or non-uniform scale, and renders (a recorded
        render: a module the renderer rejects, a timeout included, is not kept)."""
        call = self.module_call(SPEED_REPAIR_ID, SOL, "high", [
            {"type": "input_text", "text": prompts.speed_repair(work.heaviest(SPEED_HINTS), winner.raw)}])
        call.instructions = prompts.patch_instructions(self.instructions)
        call.max_output_tokens = TAIL_MAX_OUTPUT  # edit blocks only, as the tail rounds' patch edits
        if LOW_BUDGET:
            call.reserve_output, call.hard = call.max_output_tokens, True
            if not self.budget.allows_hard([self.worst(call)]):
                return None
        elif not self.budget.allows([self.worst(call)]):
            return None
        reply = self.run_stage(pool, [call])[0]
        if reply is None:
            return None
        applied = patch.apply(winner.raw, reply.output_text, extract_source)
        raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
        raw = fix_module(raw) if raw is not None else None  # before its first render
        if raw is None or _flagged(raw) or _nonuniform_scales(raw) > _nonuniform_scales(winner.raw):
            return None
        if not _light(raw):  # gc: under both limits (texture and rebuilt geometry)
            return None
        source = self.wrap(raw)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return None
        return Candidate(f"{winner.name}.fast", source, b"", b"", raw, parent=winner)

    def fitted_last(self, winner: Candidate, plan: StagePlan) -> str:
        if not winner.raw:
            return winner.source
        wrapper = chain_wrapper(plan.fill, True)
        exceeded = self.renderer.exceeded
        source = self.wrap(winner.raw, wrapper)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            if self.renderer.exceeded == exceeded:
                return winner.source  # a rejection other than the validator's time limit: the winner as before
            return self.walk_back(winner, wrapper)
        shipped = self.angled(source)
        if self.renderer.exceeded == exceeded:
            return shipped  # wb: no end render hit the time limit: exactly as before
        return self.walk_back(winner, wrapper)

    def walk_back(self, winner: Candidate, wrapper: str) -> str:
        """wb: an end render of the module to ship hit the validator's time limit (TIMEOUT_EXCEEDED, on any attempt):
        that module is not shipped in any form. Walked back, in the order of lighter (the winner's lineage, latest first,
        then the other survivors' lineages, the draft select's picks and the drafts), skipping a module the stretch checks
        flag, one over either estimate (_light) and one already tried: the first module whose shipped form (the fit
        wrapper, then the tilt-angle pick, angled) renders with no TIMEOUT_EXCEEDED is shipped as fitted_last ships the
        winner. A module whose fit render is refused for another reason (the render cap, a validator rule) ships in its own
        chain form, which rendered in its round. At most WALK_RENDERS modules are rendered; when none of them ships, the
        winner as before. Renders only, no model call; every decision follows the recorded render verdicts."""
        tried = {winner.raw}
        rendered = 0
        seen = {id(winner)}
        for start in (winner.parent, *self.end_others):
            node = start
            while node is not None and id(node) not in seen and rendered < WALK_RENDERS:
                seen.add(id(node))
                if node.raw and node.raw not in tried and not _flagged(node.raw) and _light(node.raw):
                    tried.add(node.raw)
                    rendered += 1
                    exceeded = self.renderer.exceeded
                    source = self.wrap(node.raw, wrapper)
                    try:
                        self.renderer.render(source, FRONT_JUDGE)
                    except RenderRejected:
                        if self.renderer.exceeded == exceeded:
                            return node.source
                        node = node.parent
                        continue
                    shipped = self.angled(source)
                    if self.renderer.exceeded == exceeded:
                        return shipped
                node = node.parent
        return winner.source

    def angled(self, source: str) -> str:
        """A low object at the tilt whose level front outline matches the photo best (15, 22 or 30 degrees); the
        source as it is when 15 stays best, the photo outline is unusable, or the turned module fails a render."""
        try:
            best, _ = angle.best_angle(self.image, source, lambda s: self.renderer.render(s, LEVEL_VIEW))
            if best == angle.DEFAULT:
                return source
            turned = angle.with_angle(source, best)
            self.renderer.render(turned, FRONT_JUDGE)
            return turned
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:  # noqa: BLE001  the angle choice must never cost the module
            return source

    def face_on(self, pool: ThreadPoolExecutor, draft: Candidate) -> bool:
        """fo2: True (and the system text swapped) when the chosen draft is a very flat piece the photo shows face-on.
        Any failure keeps the base behaviour (False, nothing changed)."""
        try:
            if self.slant_routed or prompts.FO_OLD not in self.instructions or _TILT not in draft.source:
                return False
            level = draft.source.replace(_TILT, "", 1)
            boxes = []
            # the two measuring renders leave no trace: not counted toward the render cap (so painted views and round
            # stops come exactly as in the base build) and not counted as give-ups; any render failure here = no fo
            saved = (set(self.renderer.rendered), self.renderer.give_ups, self.renderer.refused)
            try:
                for theta in (0, 90):
                    png = self.renderer.render(level, replace(LEVEL_VIEW, thetas=(theta,)))
                    rgb = Image.open(io.BytesIO(png)).convert("RGB").resize((measure_own.S, measure_own.S), Image.BILINEAR)
                    mask = measure_own.render_mask(np.asarray(rgb).astype(np.float32))
                    if mask.sum() <= 20:
                        return False
                    ys, xs = np.nonzero(mask)
                    boxes.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
            except Exception:  # noqa: BLE001
                return False
            finally:
                self.renderer.rendered, self.renderer.give_ups, self.renderer.refused = saved
            (h0, w0), (h90, w90) = boxes
            if max(h0, h90) >= FO_FLAT * max(w0, w90):
                return False
            rgb = measure_own.rgb256(self.image)
            bg, noise, band = measure_own._plane(rgb)
            outline = None
            for k in (1.0, 0.75, 0.5):
                outline = measure_own._seg(rgb, bg, noise, band, k)
                if outline is not None:
                    break
            if outline is None or 1.0 / measure_own.aspect(outline) < FO_PHOTO:
                return False
            ask = Call(FACE_ON_ID, SOL, prompts.FO_SYSTEM, [{"type": "input_text", "text": prompts.FO_USER}, self.target],
                       "high", GATE_LOW_MAX_OUTPUT, text=prompts.fo_schema())
            reply = self.run_stage(pool, [ask])[0]
            if reply is None or json.loads(reply.output_text).get("answer") != "yes":
                return False
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:  # noqa: BLE001  the face-on check must never cost the module
            return False
        self.instructions = self.instructions.replace(prompts.FO_OLD, prompts.FO_NEW, 1)
        self.fo_pending = True
        return True

    def stands(self, source: str) -> bool:
        """Level height >= FO_STAND x max width over the two level renders (wrapper tilt removed); renders not counted.
        False on any failure (the gate then runs as before)."""
        try:
            level = source.replace(_TILT, "", 1)
            boxes = []
            saved = (set(self.renderer.rendered), self.renderer.give_ups, self.renderer.refused)
            try:
                for theta in (0, 90):
                    png = self.renderer.render(level, replace(LEVEL_VIEW, thetas=(theta,)))
                    rgb = Image.open(io.BytesIO(png)).convert("RGB").resize((measure_own.S, measure_own.S), Image.BILINEAR)
                    mask = measure_own.render_mask(np.asarray(rgb).astype(np.float32))
                    if mask.sum() <= 20:
                        return False
                    ys, xs = np.nonzero(mask)
                    boxes.append((int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)))
            finally:
                self.renderer.rendered, self.renderer.give_ups, self.renderer.refused = saved
            (h0, w0), (h90, w90) = boxes
            return max(h0, h90) >= FO_STAND * max(w0, w90)
        except (ExchangePending, WitnessError, RenderUnavailable):
            raise
        except Exception:  # noqa: BLE001
            return False

    def drafts_kept(self, pool: ThreadPoolExecutor, drafts: list[Candidate], plan: StagePlan) -> list[Candidate]:
        ordered = self.select(pool, drafts, set(), len(drafts) - 1 if len(drafts) > plan.draft_keep else plan.draft_keep, SELECT_ID)
        if len(drafts) <= plan.draft_keep:
            return ordered
        kept, starts = [], set()
        for draft in ordered:
            start = plan.drafts[int(draft.name[1:])].start
            if start not in starts:
                starts.add(start)
                kept.append(draft)
        kept += [draft for draft in ordered if draft not in kept]
        return kept[:plan.draft_keep]

    def scene_photo(self) -> bool:
        """A scene photo: a prompt image at least SCENE_MIN_SIDE pixels wide; any failure reading it -> False."""
        if not hasattr(self, "_scene_photo"):
            try:
                with Image.open(io.BytesIO(self.image)) as picture:
                    self._scene_photo = picture.size[0] >= SCENE_MIN_SIDE
            except Exception:  # noqa: BLE001
                self._scene_photo = False
        return self._scene_photo

    def advance(self, pool: ThreadPoolExecutor, survivors: list[Candidate], step: Step, index: int) -> list[Candidate]:
        if self.p12_done:
            self.cut = True  # PATCH12: no round runs after the astra patch of round 12
            return survivors
        if (not step.patch and index >= PE_FROM and step.rewrites and step.rewrites[0][0] == SOL
                and survivors and len(survivors[0].raw or "") > PE_CHARS and self.scene_photo()):
            step = replace(step, patch=True)  # a large module gets one SEARCH/REPLACE edit instead of a whole rewrite
        select_id = SELECT_ID + 10 * (index + 1)
        calls, names, owners = [], [], []
        made: list[tuple[Candidate, str, str]] = []  # each call's parent, focus and extra (for a re-send of a capped max rewrite)
        bases: dict[int, str] = {}
        asks = tuple(self.gate_reserve(step.gate_views)) if LOW_BUDGET else ()  # at the full limit no room is kept for them
        held = []  # below the full limit: the rewrites this round has admitted, each with its gate asks
        full = []  # below the full limit: their full-cap worst cases
        for position, parent in enumerate(survivors):
            focus = step.focus[position % len(step.focus)] if step.focus else ""
            for number, (model, effort) in enumerate(step.rewrites):
                request_id = REWRITE_BASE * (index + 1) + 10 * position + number
                extra = (self.gate_notes if "gate" in step.info else "") + step.nudge  # notes, then the step's own line
                call = self.rewrite_call(request_id, model, effort, parent, focus, extra, step.patch)
                if step.fallback and not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full))):
                    call = self.rewrite_call(request_id, *step.fallback, parent, focus, extra, step.patch)
                if LOW_BUDGET:
                    floor = TC_FLOOR_PATCH if step.patch else TC_FLOOR  # tc2: patch replies are short (median 8k)
                    while (floor < call.max_output_tokens
                           and not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full)))):
                        call.max_output_tokens = max(floor, call.max_output_tokens - 1000)  # tc: smaller cap, use leftover
                    if not (self.fits(call, tuple(held), asks) and self.fits_hard(call, tuple(full))):
                        continue  # a rewrite is sent only with room left for the asks of the gate that judges it
                    if step.patch and index == P12_STEP and not self.p12_done:  # PATCH12: the line sends round 12 here;
                        call = self.p12_swap(call, request_id, parent, focus, extra, len(asks), tuple(full))
                    held += [self.worst(call), *asks]
                    full.append(self.worst(call, call.max_output_tokens))
                    call.asks = asks
                if step.patch:
                    bases[len(calls)] = parent.raw
                calls.append(call)
                names.append(f"r{index}.{position}.{number}")
                made.append((parent, focus, extra))
                owners.append(position)
        if any(getattr(one, "p12", False) for one in calls):  # la: PATCH12 by its flag, not by model name
            self.p12_done = True  # PATCH12: the astra patch goes out now; gated below, then the rounds end
        sent = self.budget.calls
        children = self.modules(pool, calls, names, bases if step.patch else None)
        if self.p12_done and all(child is None for child, one in zip(children, calls, strict=True) if getattr(one, "p12", False)):
            self.p12_done = False  # PATCH12: a capped or invalid astra reply (no module to gate): the plan goes on (round 13+)
        if LOW_BUDGET and (self.budget.calls == sent or any((one.model, one.effort) not in self.plan.steps[index].rewrites
                                                             for one in calls)):
            self.cut = True  # dropped, not admitted, lowered by the planner or sent at its fallback
        for k, call in enumerate(calls):  # a max whole rewrite whose reply stopped at WALL_CAP wrote no module: the round is sent
            # once more at the step's fallback (request id + WALL_RESEND_OFFSET), admitted as any rewrite of this round, else
            # left out. With no capped reply nothing is sent here
            if (children[k] is not None or call.request_id not in self.capped or call.effort != "max" or step.patch
                    or not step.fallback or step.fallback[1] == "max"):
                continue
            parent, focus, extra = made[k]
            again = self.rewrite_call(call.request_id + WALL_RESEND_OFFSET, *step.fallback, parent, focus, extra, step.patch)
            if LOW_BUDGET:
                waiting = tuple(ask for child, one in zip(children, calls, strict=True) if child is not None for ask in one.asks)
                if not (self.fits(again, waiting, asks) and self.fits_hard(again)):
                    continue  # sent only with room left for the asks of the gate that judges it
                again.asks = asks
                self.cut = True  # sent at its fallback
            children[k] = self.modules(pool, [again], [names[k]])[0]
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                child.parent = survivors[owner]
        kept = list(survivors)
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                if self.judge_pick(pool, survivors[owner], child, select_id + 2 * owner, index, step.gate_views):
                    kept[owner] = child
                self.history.append((index, child.notes, kept[owner] is child))
                self.changes.append((index, code_changes(survivors[owner].raw, child.raw), kept[owner] is child))
        return kept

    def p12_swap(self, call: Call, request_id: int, parent: Candidate, focus: str, extra: str, views: int,
                 full: tuple[float, ...]) -> Call:
        """Below the full limit, at round 12 once the round's own planned `call` is admitted: the astra patch of
        `parent` - this round's own request with model gpt-6.2-astra (P12_EFFORT) - in its place when the exact-cost
        admission holds (p12_fits): the credits spent and held, the full-cap costs `full` of the calls this round admitted
        before it, the astra patch at P12_MAX_OUTPUT and the `views` asks of its gate at P12_ASK_MAX_OUTPUT (each priced by
        p12_estimate on the request's own text and images) fit within the limit less P12_ROOM, with the calls within the
        call limit. Its output cap is then p12_cap's: the largest, at most P12_MAX_OUTPUT, at which the same calls priced by
        p12_cost fit that line too, so the patch and its asks are held at p12_cost on that line (run_stage, judge_pick:
        p12_reserve). Otherwise, or with a cap below P12_MIN_OUTPUT, `call`, unchanged."""
        astra = self.rewrite_call(request_id, ASTRA62, P12_EFFORT, parent, focus, extra, True)
        astra.max_output_tokens = P12_MAX_OUTPUT
        astra.reserve_output, astra.p12 = P12_MAX_OUTPUT, True
        asks = [self.ask_call(0, b"", b"", angle, P12_ASK_MAX_OUTPUT)
                for angle in GATE_ANGLES[:views]]  # the gate asks judge_pick sends for the astra module
        if not self.p12_fits([*full, self.p12_estimate(astra), *map(self.p12_estimate, asks)]):
            return call
        held = [*full, *map(self.p12_cost, asks)]
        cap = self.p12_cap(astra, held)
        if cap < P12_MIN_OUTPUT:
            return call
        astra.max_output_tokens = astra.reserve_output = cap
        return astra if self.p12_fits([*held, self.p12_cost(astra)]) else call

    def p12_cap(self, call: Call, others: Sequence[float]) -> int:
        """The largest output cap, at most P12_MAX_OUTPUT, at which p12_cost(call) fits within the limit less P12_ROOM next
        to the credits spent and held and `others`. Each output token taken off the cap takes at least the model's lower
        output price off p12_cost."""
        call.max_output_tokens = P12_MAX_OUTPUT
        cost = self.p12_cost(call) + sum(others)
        with self.budget._lock:
            over = self.budget.credits + self.budget._reserved_credits + cost - (CREDIT_LIMIT - P12_ROOM)
        if over <= 0:
            return P12_MAX_OUTPUT
        weights = PRICING["models"][call.model]
        return P12_MAX_OUTPUT - math.ceil(over / min(weights["output_credits_per_token"],
                                                     weights["long_output_credits_per_token"]))

    def p12_estimate(self, call: Call) -> float:
        """The astra patch's and its gate asks' admission price (p12_swap): pricing.json credits (budget.call_credits,
        long-context rates included) at the call's output cap for an input of int(text chars / P12_CHARS_PER_TOKEN) +
        P12_TOKENS_PER_IMAGE per image, the patch-round estimate."""
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        return call_credits(call.model, int(text_chars / P12_CHARS_PER_TOKEN) + images * P12_TOKENS_PER_IMAGE,
                            call.max_output_tokens)

    def p12_cost(self, call: Call) -> float:
        """The one price the astra patch and its gate asks are held at (p12_swap, run_stage, judge_pick): the larger of
        p12_estimate and worst()'s at the call's output cap (chars / 3 + 3,000 per image, the input held for every other
        call). So these calls are never held below what the full-cap check would hold for them."""
        return max(self.p12_estimate(call), self.worst(call, call.max_output_tokens))

    def p12_fits(self, estimates: Sequence[float]) -> bool:
        """PATCH12's exact-cost line: whether calls costing `estimates` (each at its full output cap) fit next to the
        credits spent and held within the limit less P12_ROOM, and next to the calls made and held within the call limit."""
        with self.budget._lock:
            return (self.budget.calls + self.budget._reserved_calls + len(estimates) <= CALL_LIMIT
                    and self.budget.credits + self.budget._reserved_credits + sum(estimates) <= CREDIT_LIMIT - P12_ROOM)

    def p12_reserve(self, estimate: float) -> bool:
        """Budget.reserve on PATCH12's exact-cost line (p12_fits) instead of SAFETY or HARD_ROOM."""
        with self.budget._lock:
            if (self.budget.calls + self.budget._reserved_calls + 1 > CALL_LIMIT
                    or self.budget.credits + self.budget._reserved_credits + estimate > CREDIT_LIMIT - P12_ROOM):
                return False
            self.budget._reserved_calls += 1
            self.budget._reserved_credits += estimate
            return True

    @staticmethod
    def best(candidates: list[Candidate], judgements: dict[str, Judgement]) -> Candidate:
        def key(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            return (judgement.score if judgement else 99.0, index)

        return min(enumerate(candidates), key=key)[1]


def run(image: bytes, seed: int, calls: ModelCalls, renderer: Renderer, plan: StagePlan) -> str | None:
    pipeline = Pipeline(image, seed, calls, renderer)
    if not pipeline.scene_photo():  # other photos: the plan with the rounds 7 and 9 edits on gpt-6.2-astra
        from . import versions
        plan = getattr(versions, "ACTIVE_PLAN_BASE", plan)
    try:
        source = pipeline.run_stages(plan)
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable, *_TD_TRANSPORT):  # td
        raise
    except Exception:
        shipped = pipeline.best_so_far  # the same reject-only check: a module that stretches its whole object is not shipped
        if shipped and not stretches_whole_object(shipped) and not stretches_by_edits(shipped):
            return shipped
        return fallback_module(image)
    return add_mid_tilt(source, image, lambda untilted: pipeline.renderer.render(untilted, MID_TILT_VIEW),
                        (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable, *_TD_TRANSPORT))


ROUND_COST = {("gpt-6-astra", "high"): (494, 10313), ("gpt-6.2-sol", "xhigh"): (10712, 9125), ("gpt-6.2-sol", "high"): (748, 9575)}
SELECT_CALL_CREDITS = 15731
MODULE_GROWTH = 1.15


MODULE_CHARS_PER_TOKEN = 2.85
PATCH_FLOOR = 0.4
PATCH_PRIOR = 0.6


def readable(text: object) -> bool:
    """A read text the block would pass on (the shipped filter: not empty, not marked illegible, not a [bracketed] note)."""
    text = str(text).strip()
    return bool(text) and "illegible" not in text.lower() and not (text.startswith("[") and text.endswith("]"))


def text_key(text: object) -> str:
    """Case- and spacing-insensitive form of a read text, for comparing two reads."""
    return "".join(str(text).split()).casefold()


def judge_shots(front: bytes) -> list[bytes]:
    image = Image.open(io.BytesIO(front)).convert("RGB")
    width, height = image.size
    shots = []
    for x, y in ((0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2)):
        buffer = io.BytesIO()
        image.crop((x, y, x + width // 2, y + height // 2)).save(buffer, "PNG")
        shots.append(buffer.getvalue())
    return shots


def gate_notes(asks: list[tuple[str, bool, str]], kept_child: bool) -> str:
    other = "the version before it" if kept_child else "a rewrite the judge rejected"
    lines = []
    for where, parent_first, issues in asks:
        issues = issues.strip()
        if not issues:
            continue
        current = 1 if parent_first != kept_child else 2
        lines.append(f"- {where}: Model {current} is the current module, Model {3 - current} is {other}. {issues[:900]}")
    return prompts.GATE_NOTES.format(notes="\n".join(lines)) if lines else ""


def _visible_tokens(reply: object) -> int:
    usage = getattr(reply, "usage", None)
    if usage is None:
        return 0
    get = (lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))
    out = get(usage, "output_tokens") or 0
    details = get(usage, "output_tokens_details")
    reasoning = (get(details, "reasoning_tokens") or 0) if details is not None else 0
    return max(0, int(out) - int(reasoning))


def code_changes(old: str, new: str, limit: int = 10) -> str:
    lines = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
             if line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip()]
    shown = [f"  {line[0]} {line[1:].strip()[:110]}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"  ... and {len(lines) - limit} more changed lines")
    return "\n".join(shown) if shown else "  (no code change)"


def vertex_count(errors: str) -> int:
    """The validator's vertex count when it rejected a module for that alone (VERTEX_LIMIT_EXCEEDED is its only failure),
    else 0. The validator counts after the wrapper has merged identical vertices."""
    try:
        found = json.loads(errors)
        rules = {str(failure["rule"]) for failure in found["failures"]}
        count = (found.get("metrics") or {}).get("vertices")
        if not isinstance(count, int):
            count = int(str(found["failures"][0]["detail"]).split(">")[0].strip())
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return 0
    return count if rules == {"VERTEX_LIMIT_EXCEEDED"} and count > VERTEX_LIMIT else 0


def estimate(call: Call) -> float:
    """The worst-case credits run_stage reserves for a call."""
    text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
    images = sum(1 for c in call.content if c["type"] == "input_image")
    return worst_case(call.model, text_chars, images, call.max_output_tokens)


def _flagged(raw: str) -> bool:
    """The shipped-module check's flags (unflagged): a whole-object non-uniform scale, or one made by edits."""
    return stretches_whole_object(raw) or stretches_by_edits(raw)


def _light(raw: str) -> bool:
    """gc: under both speed limits - the texture estimate is known and under texcost.LIMIT_MS, and the rebuilt-geometry
    estimate is under geocost.LIMIT_MS (a text it cannot read takes no decision)."""
    work = texcost.texture_work(raw)
    if work is None or work.ms >= texcost.LIMIT_MS:
        return False
    cost = geocost.geometry_work(raw)
    return cost is None or cost.ms < geocost.LIMIT_MS
