"""Three ideas for a faster shuttle: who carries what where, how well it mixes, and does it jam.

All keep what works in shuttle.py (deck flat, a slot three cards deep, a weight on top)
and change only how the work is shared out:

TWO_SLOT   one deck, a slider with two slots.  While one slot empties, the other loads,
           so there is no empty return stroke.
TWIN       the deck in two halves over one slider with four slots.  The middle tray
           takes cards from both halves.
WHEEL      the deck in thirds round a six-slot wheel.  A sixth of a turn, either way,
           deals from all three at once.

A Concept is only a plan view.  mix() plays it with lists of cards; Rig plays it in the
physics engine.  Sizes that are not given here come from shuttle.Shuttle.

Usage:  python concepts.py [out.png]      draws the three candidates (concepts.png)
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass

import numpy as np

from shuffle_sim import neighbours_kept
from shuttle import Shuttle

MM = 1e-3
S = Shuttle()
TRAY_X = S.tray_out - S.floor_x        # a tray is this wide along the stroke
PITCH = S.stroke                       # from a tower to the next tray


# ---------------------------------------------------------------- the plans
@dataclass(frozen=True)
class Concept:
    """Towers, trays and slots stand on one line (mm) or one circle (degrees)."""
    name: str
    round: bool
    towers: tuple[float, ...]
    trays: tuple[float, ...]
    slots: tuple[float, ...]           # with the slider at 0
    ends: tuple[float, float]          # the slider's two stops; a wheel has none, only the size of its step
    out_and_back: bool = False         # today's shuttle: goes out and returns to 0 each time

    @property
    def step(self) -> float:
        return self.ends[1] - self.ends[0]

    def loaded_and_dropped(self, at: float) -> tuple[list[int], dict[int, int]]:
        """With the slider at rest there: towers with a slot under them, and {slot: tray} over trays."""
        near = (lambda a, b: abs((a - b + 180) % 360 - 180) < 1e-6) if self.round else (lambda a, b: abs(a - b) < 1e-6)
        load = [i for i, t in enumerate(self.towers) if any(near(t, w + at) for w in self.slots)]
        drop = {k: j for k, w in enumerate(self.slots) for j, t in enumerate(self.trays) if near(t, w + at)}
        return load, drop


H = PITCH / 2
NOW = Concept("today", False, (0,), (-PITCH, PITCH), (0,), (-PITCH, PITCH), out_and_back=True)
TWO_SLOT = Concept("two-slot", False, (0,), (-PITCH, PITCH), (-H, H), (-H, H))
TWIN = Concept("twin", False, (-PITCH, PITCH), (-2 * PITCH, 0, 2 * PITCH), (-3 * H, -H, H, 3 * H), (-H, H))
WHEEL = Concept("wheel", True, (90, 210, 330), (30, 150, 270), (30, 90, 150, 210, 270, 330), (-30, 30))
CANDIDATES = (TWO_SLOT, TWIN, WHEEL)


# ---------------------------------------------------------------- mixing, with lists
def share(n: int, k: int, rng: random.Random | None = None, by_eye: float = 2.0) -> list[int]:
    """n cards in k stacks: evenly (no rng), or as a person splits a deck, a few cards out.

    The error is a help.  With threes in every packet and stacks that are whole numbers of
    threes, the same three cards travel together for ever (tests: TestFasterCandidates).
    """
    cuts = [round(n * i / k + (rng.gauss(0, by_eye) if rng else 0)) for i in range(1, k)]
    edges = [0, *sorted(min(max(c, 0), n) for c in cuts), n]
    return [b - a for a, b in zip(edges, edges[1:])]


def moves(c: Concept, rng: random.Random, choose: float = 0.5):
    """Where the slider goes, push by push.  choose = chance of going the same way again, where there is a choice."""
    if c.out_and_back:
        way = rng.choice((-1, 1))
        while True:
            yield way * PITCH
            yield 0.0
            way = way if rng.random() < choose else -way
    elif c.round:
        at, way = 0.0, rng.choice((-1, 1))
        while True:
            at += way * c.step
            yield at
            way = way if rng.random() < choose else -way
    else:
        at = rng.choice(c.ends)
        while True:
            yield at
            at = c.ends[0] if at == c.ends[1] else c.ends[1]


def deal(c: Concept, deck: list[int], rng: random.Random, choose: float = 0.5, take: int = 3, by_eye: float = 2.0) -> tuple[list[list[int]], int]:
    """One pass.  deck[0] is the bottom card.  Returns the piles, bottom first, and the pushes it took."""
    stacks, k = [], 0
    for m in share(len(deck), len(c.towers), rng, by_eye):
        stacks.append(deck[k:k + m])
        k += m
    piles: list[list[int]] = [[] for _ in c.trays]
    held: dict[int, list[int]] = {}
    near = (lambda a, b: abs((a - b + 180) % 360 - 180) < 1e-6) if c.round else (lambda a, b: abs(a - b) < 1e-6)

    def load(at):
        for i, t in enumerate(c.towers):
            for w, pos in enumerate(c.slots):
                if near(t, pos + at) and not held.get(w):
                    held[w], stacks[i] = stacks[i][:take], stacks[i][take:]
    go = moves(c, rng, choose)
    at = 0.0 if (c.out_and_back or c.round) else next(go)
    load(at)
    pushes = 0
    while any(stacks) or any(held.values()):
        at = next(go)
        pushes += 1
        for w, j in c.loaded_and_dropped(at)[1].items():
            piles[j].extend(held.pop(w, []))
        load(at)
    return piles, pushes


def gather(piles: list[list[int]], rng: random.Random, cut: bool) -> list[int]:
    """Put the piles on one another in any order; perhaps cut."""
    order = [p for p in piles if p]
    rng.shuffle(order)
    deck = [k for p in order for k in p]
    if cut:
        n = int(min(max(rng.gauss(len(deck) / 2, len(deck) / 8), 1), len(deck) - 1))
        deck = deck[n:] + deck[:n]
    return deck


def mix(c: Concept, passes: int, n: int = 100, trials: int = 200, choose: float = 0.5, cut: bool = True, seed: int = 0):
    """After each pass: the share of neighbours still together, and the mean pushes of a pass."""
    rng = random.Random(seed)
    kept, pushes = np.zeros(passes), 0
    for _ in range(trials):
        deck = list(range(n))
        for k in range(passes):
            piles, p = deal(c, deck, rng, choose)
            deck = gather(piles, rng, cut)
            kept[k] += neighbours_kept(deck)
            pushes += p
    return kept / trials, pushes / trials / passes


def passes_to(c: Concept, target: float = 0.10, limit: int = 30, **kw) -> int | None:
    kept, _ = mix(c, limit, **kw)
    return next((k + 1 for k, v in enumerate(kept) if v <= target), None)


# ---------------------------------------------------------------- the same plans, in the physics engine
def _place(c: Concept, at: float) -> tuple[float, float, float]:
    """A station's middle, mm, and the way its stroke runs, radians."""
    if not c.round:
        return at, 0.0, 0.0
    a = math.radians(at)
    return WHEEL_R * math.cos(a), WHEEL_R * math.sin(a), a - math.pi / 2


SLOT_Y = S.window_y + 6.0                                                # a turning slot needs room for the cards' corners
SPOKE = 5.0                                                              # least width of the wheel between two slots
WHEEL_IN = (S.window_x / 2 + SPOKE / 2 / math.cos(math.pi / 6)) / math.tan(math.pi / 6)    # inner edge of the slots ...
WHEEL_R = WHEEL_IN + SLOT_Y / 2                                      # ... and their middle, from the axle
WHEEL_OUT = math.hypot(WHEEL_IN + SLOT_Y, S.window_x / 2) + 6.0      # rim


def _turned(pts, place):
    x, y, a = place
    return [(x + p * math.cos(a) - q * math.sin(a), y + p * math.sin(a) + q * math.cos(a)) for p, q in pts]


def _between(c: Concept, at: list[float], half: float, inner: float, outer: float) -> list[list[tuple[float, float]]]:
    """Plan outlines of what is left of a plate between openings 2 * half wide: the bridges, or the spokes."""
    at = sorted(at)
    out = []
    if c.round:
        for a, b in zip(at, at[1:] + [at[0] + 360]):
            r, l = _turned([(-half, inner - WHEEL_R), (-half, outer - WHEEL_R)], _place(c, a)), _turned([(half, inner - WHEEL_R), (half, outer - WHEEL_R)], _place(c, b))
            out.append([r[0], r[1], l[1], l[0]])
    else:
        for a, b in zip(at, at[1:]):
            out.append([(a + half, inner), (b - half, inner), (b - half, outer), (a + half, outer)])
    return out


def build_xml(c: Concept, stacks: list[list[float]], card_mu: float, timestep: float) -> str:
    from shuttle_sim import CARD_MASS
    s, meshes, w = S, [], S.wall

    def prism(low, high, z0, z1, z2) -> str:
        """low from z0 to z1, then narrowing to high at z2."""
        v = " ".join(f"{x * MM} {y * MM} {z * MM}" for p, z in ((low, z0), (low, z1), (high, z2)) for x, y in p)
        meshes.append(f'<mesh name="m{len(meshes)}" vertex="{v}"/>')
        return f'<geom type="mesh" mesh="m{len(meshes) - 1}"/>'

    def box(x0, x1, y0, y1, z0, z1, extra="") -> str:
        p, h = [(a + b) / 2 * MM for a, b in ((x0, x1), (y0, y1), (z0, z1))], [(b - a) / 2 * MM for a, b in ((x0, x1), (y0, y1), (z0, z1))]
        return f'<geom type="box" pos="{p[0]} {p[1]} {p[2]}" size="{h[0]} {h[1]} {h[2]}" {extra}/>'

    def at_station(at, geoms) -> str:
        x, y, a = _place(c, at)
        return f'<body pos="{x * MM} {y * MM} 0" euler="0 0 {a}">{"".join(geoms)}</body>'

    ty, tx, tr = s.tower_y / 2, s.tower_x / 2, TRAY_X / 2
    world = []
    lo, hi = s.tower_bottom, s.tower_bottom + s.tower_h
    for t in c.towers:
        world.append(at_station(t, [box(-tx - w, -tx, -ty - w, ty + w, lo, hi), box(tx, tx + w, -ty - w, ty + w, lo, hi),
                                    box(-tx, tx, -ty - w, -ty, lo, hi), box(-tx, tx, ty, ty + w, lo, hi)]))
    for t in c.trays:
        d = s.tray_d
        world.append(at_station(t, [box(-tr - w, -tr, -ty - w, ty + w, -d, -0.0), box(tr, tr + w, -ty - w, ty + w, -d, 0),
                                    box(-tr, tr, -ty - w, -ty, -d, 0), box(-tr, tr, ty, ty + w, -d, 0), box(-tr - w, tr + w, -ty - w, ty + w, -d - 3, -d)]))
    inner, outer = (0.0, WHEEL_OUT) if c.round else (-60.0, 60.0)
    if c.round:                                                          # the table: all but the trays
        for p in _between(c, list(c.trays), tr, WHEEL_IN - 0.5, WHEEL_R + ty + 8):
            mid = tuple(np.mean(p[1:3], axis=0) * 1.15)                  # follows the rim
            q = [p[0], p[1], mid, p[2], p[3]]
            world.append(prism(q, q, -6, -3, 0))
        world.append(f'<geom type="cylinder" size="{(WHEEL_IN - 0.6) * MM} {3 * MM}" pos="0 0 {-3 * MM}"/>')
    else:
        for p in _between(c, list(c.trays), tr, -60, 60):
            world.append(prism(p, p, -6, -3, 0))

    plate, hx, bev = [], s.window_x / 2, s.chamfer * s.chamfer_run
    slots = list(c.slots)
    if c.round:
        for low, high in zip(_between(c, slots, hx, WHEEL_IN, WHEEL_OUT), _between(c, slots, hx + bev, WHEEL_IN, WHEEL_OUT)):
            plate.append(prism(low, high, 0.05, s.depth - s.chamfer, s.depth))
        y = SLOT_Y / 2
        for k in range(6):                                               # hub and rim: inside and outside the slots
            at = _place(c, slots[k])
            tri = lambda y: [(0, 0), *_turned([(-hx - 3, y), (hx + 3, y)], at)]
            bar = lambda y0: _turned([(-hx - 3, y0), (hx + 3, y0), (hx + 3, y + 8), (-hx - 3, y + 8)], at)
            plate.append(prism(tri(-y), tri(-y - bev), 0.05, s.depth - s.chamfer, s.depth))
            plate.append(prism(bar(y), bar(y + bev), 0.05, s.depth - s.chamfer, s.depth))
    else:
        more = PITCH * (2 if c.out_and_back else 1)                      # going out and back, the plate has to hold up the deck
        ends = [slots[0] - more, *slots, slots[-1] + more]
        for low, high in zip(_between(c, ends, hx, -54, 54), _between(c, ends, hx + bev, -54, 54)):
            plate.append(prism(low, high, 0.05, s.depth - s.chamfer, s.depth))
        far = slots[-1] + hx
        plate += [box(-far, far, *sorted((sy * s.window_y / 2, sy * (s.window_y / 2 + 6))), 0.05, s.depth) for sy in (-1, 1)]

    cards, k = [], 0
    for i, stack in enumerate(stacks):
        for t in stack:
            cards.append(f'<body name="c{k}"><freejoint/><geom class="card" type="box" size="{s.card_x / 2 * MM} {s.card_y / 2 * MM} {t / 2 * MM}" mass="{CARD_MASS}"/></body>')
            k += 1
        x, y, a = _place(c, c.towers[i])
        top, low = 0.1 + sum(t + 0.02 for t in stack) + 0.1, s.tower_bottom + 0.05
        cards.append(f'<body name="w{i}" pos="{x * MM} {y * MM} {top * MM}" euler="0 0 {a}"><joint type="slide" axis="0 0 1" limited="true" range="{(low - top) * MM} 1"/>'
                     + box(-s.card_x / 2 + .5, s.card_x / 2 - .5, -s.card_y / 2 + .5, s.card_y / 2 - .5, 0, s.weight_t, f'mass="{s.weight_g / 1000}"') + "</body>")
    joint = ('<joint name="slide" type="hinge" axis="0 0 1" damping="0.02"/>' if c.round else '<joint name="slide" type="slide" axis="1 0 0" damping="1"/>')
    mass = 0.1
    inertia = f'<inertial pos="0 0 0" mass="{mass}" diaginertia="1e-3 1e-3 {mass * (WHEEL_R * MM) ** 2 if c.round else 1e-3}"/>'
    return f"""<mujoco><compiler angle="radian"/>
  <option timestep="{timestep}" cone="elliptic"/><size memory="600M"/>
  <default><geom solref="{4 * timestep} 1" solimp="0.95 0.99 0.0001" friction="{0.35} 0.001 0.0001" condim="3"/>
    <default class="card"><geom friction="{card_mu} 0.001 0.0001" priority="0"/></default></default>
  <asset>{"".join(meshes)}</asset>
  <worldbody>{"".join(world)}<body name="slider">{joint}{inertia}{"".join(plate)}</body>{"".join(cards)}</worldbody>
  <actuator><motor joint="slide"/></actuator></mujoco>"""


@dataclass
class Result:
    piles: list[list[int]]             # card numbers, bottom first
    stuck: list[int]                   # still in a tower or slot
    lost: list[int]                    # anywhere else
    turned: list[int]                  # face down in a tray
    pushes: int
    seconds: float
    peak: float                        # N, at the slots
    jammed: bool

    @property
    def clean(self) -> bool:
        return not (self.jammed or self.stuck or self.lost or self.turned)


class Rig:
    """A hand works the slider: at most force newtons (at the slots), peak speed in mm/s, a short pause at each stop."""

    def __init__(self, c: Concept, n: int = 100, seed: int = 0, card_t: float = 0.58, spread: float = 0.03, mu: float = 0.22,
                 speed: float = 400.0, force: float = 15.0, pause: float = 0.09, choose: float = 0.2, timestep: float = 2e-4):
        import mujoco
        self.mj, self.c, self.n, self.force, self.speed, self.pause = mujoco, c, n, force, speed, pause
        self.rng = rng = random.Random(seed)
        thick = [card_t + rng.uniform(-1, 1) * spread for _ in range(n)]
        self.stacks, k = [], 0
        for m in share(n, len(c.towers), rng):
            self.stacks.append(list(range(k, k + m)))
            k += m
        self.m = mujoco.MjModel.from_xml_string(build_xml(c, [[thick[i] for i in st] for st in self.stacks], mu, timestep))
        self.d = d = mujoco.MjData(self.m)
        body = lambda name: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        self.adr = np.array([self.m.jnt_qposadr[self.m.body_jntadr[body(f"c{i}")]] for i in range(n)])
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "slide")
        self.q, self.v = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        self.arm = WHEEL_R * MM if c.round else 1.0                      # metres of slot travel per unit of the joint
        self.unit = math.radians(1) if c.round else MM                   # a Concept's unit, in the joint's
        self.go = moves(c, rng, choose)
        self.at = next(self.go) if not (c.round or c.out_and_back) else 0.0
        d.qpos[self.q] = self.at * self.unit
        px, py = (S.tower_x - S.card_x) / 2 * 0.9, (S.tower_y - S.card_y) / 2 * 0.9
        for i, st in enumerate(self.stacks):
            z, (x, y, a) = 0.1, _place(c, c.towers[i])
            for k in st:
                (u, w), = _turned([(rng.uniform(-px, px), rng.uniform(-py, py))], (x, y, a))
                d.qpos[self.adr[k]: self.adr[k] + 7] = [u * MM, w * MM, (z + thick[k] / 2) * MM, math.cos(a / 2), 0, 0, math.sin(a / 2)]
                z += thick[k] + 0.02
        self.peak, self.watch = 0.0, None

    def _follow(self, a: float, b: float, seconds: float) -> bool:
        m, d, dt = self.m, self.d, 0.002
        steps, t0, late = round(dt / m.opt.timestep), d.time, 0.0
        want = lambda t: (a + (b - a) * (1 - math.cos(math.pi * min(t / seconds, 1))) / 2) * self.unit
        while d.time - t0 < seconds or abs(d.qpos[self.q] - want(seconds)) * self.arm > 0.7 * MM:
            f = 4000.0 * (want(d.time - t0) - d.qpos[self.q]) * self.arm - 40.0 * d.qvel[self.v] * self.arm
            f = max(-self.force, min(self.force, f))
            self.peak = max(self.peak, abs(f))
            d.ctrl[0] = f * self.arm
            self.mj.mj_step(m, d, steps)
            if self.watch:
                self.watch(self)
            late += dt * (d.time - t0 > seconds)
            if late > 0.6:
                return False
        return True

    def waiting(self) -> list[int]:
        return [k for k in range(self.n) if self.d.qpos[self.adr[k] + 2] > -1.0 * MM]

    def run(self, limit: int = 150) -> Result:
        self._follow(self.at, self.at, 0.15)
        pushes, idle, left, jam = 0, 0, self.n, False
        while left and idle < 6 and pushes < limit:
            to = next(self.go)
            far = abs(to - self.at) * self.unit * self.arm / MM
            took = far * math.pi / 2 / self.speed
            ok = self._follow(self.at, to, took)
            if not ok:                                                   # back a little, and try again
                back = to + (self.at - to) * 0.6
                ok = self._follow(back, back, 0.1) and self._follow(back, to, took)
            self.at, pushes = to, pushes + 1
            if not ok:
                jam = True
                break
            self._follow(to, to, self.pause)
            now = len(self.waiting())
            idle, left = (idle + 1 if now == left else 0), now
        seconds = self.d.time - 0.15
        self._follow(self.at, self.at, 0.3)
        piles, stuck, lost, turned = [[] for _ in self.c.trays], [], [], []
        for k in sorted(range(self.n), key=lambda k: self.d.qpos[self.adr[k] + 2]):
            q = self.d.qpos[self.adr[k]: self.adr[k] + 7]
            x, y, z = q[:3] / MM
            home = [j for j, t in enumerate(self.c.trays) if math.hypot(x - _place(self.c, t)[0], y - _place(self.c, t)[1]) < 30]
            if z > -1.0:
                stuck.append(k)
            elif home and z > -S.tray_d - 2:
                piles[home[0]].append(k)
                if q[4] ** 2 + q[5] ** 2 > 0.5:
                    turned.append(k)
            else:
                lost.append(k)
        return Result(piles, stuck, lost, turned, pushes, seconds, self.peak, jam)


# ---------------------------------------------------------------- the drawing
BODY, SLIDE, WALL, WEIGHT, GREEN, DARK = "#2f7d78", "#f0a030", "#a49c88", "#c65a45", "#12b04a", "#1d2a26"
STACKS = ("#8fb4e8", "#c9a2e0", "#f2c879")          # one colour for each share of the deck


def _side_view(ax, c: Concept, at: float, before: float | None, cards: int, dealt: list[list[tuple[int, int]]]) -> None:
    """The slider at rest there.  dealt = for each tray, (stack, cards) from the bottom up.  Heights of cards x 1.2."""
    from matplotlib.patches import Rectangle
    s, t = S, 0.7
    slab = lambda x0, x1, z0, z1, col, **k: ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, facecolor=col, lw=0, **k))
    d = 4.0                                                               # the slider is drawn thicker than it is
    tr = TRAY_X / 2
    trays = sorted(c.trays)
    for a, b in zip(trays, trays[1:]):
        slab(a + tr, b - tr, -7, 0, BODY)
    for x in trays:
        for sg in (-1, 1):
            slab(*sorted((x + sg * tr, x + sg * (tr + 3.2))), -s.tray_d, 0 if abs(x + sg * tr) < abs(trays[-1]) else -1, BODY)
    slots = [w + at for w in c.slots]
    edge = [slots[0] - s.window_x / 2 - 30, *[v for w in slots for v in (w - s.window_x / 2, w + s.window_x / 2)], slots[-1] + s.window_x / 2 + 30]
    for a, b in zip(edge[::2], edge[1::2]):
        slab(a, b, 0.4, d, SLIDE)
    load, drop = c.loaded_and_dropped(at)
    for i, x in enumerate(c.towers):
        for sg in (-1, 1):
            slab(*sorted((x + sg * s.tower_x / 2, x + sg * (s.tower_x / 2 + 3))), d + 1.5, 78, WALL)
        n = cards
        for k in range(n):
            z = 0.6 + k * 1.2
            slab(x - s.card_x / 2, x + s.card_x / 2, z, z + 0.85, GREEN if k < 3 else STACKS[i])
        slab(x - s.card_x / 2, x + s.card_x / 2, 0.8 + n * 1.2, 0.8 + n * 1.2 + 12, WEIGHT)
    for j, pile in enumerate(dealt):
        k = 0
        for who, m in pile:
            for _ in range(m):
                shift = 3 * math.sin(k * 2.1 + j)
                slab(c.trays[j] - s.card_x / 2 + shift, c.trays[j] + s.card_x / 2 + shift, -s.tray_d + k * 1.2, -s.tray_d + k * 1.2 + 0.85, STACKS[who])
                k += 1
    if before is not None:                                                # what has just been let go
        way = 1 if at > before else -1
        for j in drop.values():
            x = c.trays[j]
            for k in range(3):
                a = -way * 0.32
                p = [(x + u * math.cos(a) - v * math.sin(a), -27 + k * 2.6 + u * math.sin(a) + v * math.cos(a)) for u, v in ((-30, 0), (30, 0), (30, 1.3), (-30, 1.3))]
                ax.fill(*zip(*p), color=GREEN, lw=0)
            ax.annotate("", (x, -62), (x, -38), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.5))
        y = 92
        ax.annotate("", (way * 34, y), (-way * 34, y), arrowprops=dict(arrowstyle="-|>,head_width=.5,head_length=.9", color="#c87a10", lw=5))


def _top_view(ax, c: Concept, turn: float, pushed: bool) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch, Polygon
    s = S
    ax.add_patch(Circle((0, 0), WHEEL_OUT + 3, facecolor=SLIDE, lw=0))
    rect = lambda at, hx, hy: _turned([(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)], _place(c, at))
    for w in c.slots:
        ax.add_patch(Polygon(rect(w + turn, s.window_x / 2, SLOT_Y / 2), facecolor=BODY, lw=0))
    for t in c.trays:
        ax.add_patch(Polygon(rect(t, s.window_x / 2, SLOT_Y / 2), facecolor="#143c39", lw=0))
        if pushed:
            for k in range(3):
                x, y, a = _place(c, t)
                ax.add_patch(Polygon(_turned([(-33 + k * 2, -46), (33 + k * 2, -46), (33 + k * 2, 46), (-33 + k * 2, 46)], (x, y, a + 0.05 * (k - 1))), facecolor=GREEN, edgecolor="white", lw=1))
    for i, t in enumerate(c.towers):
        ax.add_patch(Polygon(rect(t, s.tower_x / 2 + 3, s.tower_y / 2 + 3), facecolor=WALL, lw=0))
        ax.add_patch(Polygon(rect(t, s.card_x / 2, s.card_y / 2), facecolor=STACKS[i], lw=0))
        x, y, _ = _place(c, t)
        ax.text(x, y, "a third of\nthe deck", ha="center", va="center", fontsize=15, color=DARK)
    for t in c.trays:
        x, y, _ = _place(c, t)
        ax.text(x, y, "tray", ha="center", va="center", fontsize=16, color="white", weight="bold")
    ax.add_patch(Circle((0, 0), 9, facecolor=DARK, lw=0))
    if pushed:
        for a0 in c.towers:
            r, a, b = 58, math.radians(a0 - 8), math.radians(a0 - 52)
            ax.add_patch(FancyArrowPatch((r * math.cos(a), r * math.sin(a)), (r * math.cos(b), r * math.sin(b)), connectionstyle="arc3,rad=-.25",
                                         arrowstyle="-|>,head_width=7,head_length=12", color=DARK, lw=4))


def draw(path: str, facts: dict[str, list[str]]) -> None:
    """The three candidates, each at rest and after one push."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(18, 27), facecolor="white")
    heads = {"two-slot": "1  Two-slot slider: no empty return", "twin": "2  Twin stacks: half the deck each, one push",
             "wheel": "3  Wheel: a third of the deck each, turn it either way"}
    tops = {"two-slot": 0.985, "twin": 0.675, "wheel": 0.365}
    for c in CANDIDATES:
        top = tops[c.name]
        fig.text(0.04, top, heads[c.name], fontsize=31, weight="bold", color=DARK, va="top")
        for col in (0, 1):
            h = 0.172 if not c.round else 0.205
            ax = fig.add_axes((0.03 + 0.48 * col, top - 0.052 - h, 0.46, h))
            if c.round:
                _top_view(ax, c, 0.0, bool(col))
                ax.set_xlim(-195, 195), ax.set_ylim(-195, 195)
            else:
                pile = [[(0, 9)], [(0, 9)]] if c is TWO_SLOT else [[(0, 6)], [(0, 3), (1, 3), (0, 3), (1, 3)], [(1, 6)]]
                _side_view(ax, c, c.ends[col], c.ends[0] if col else None, 34 if c is TWO_SLOT else 20, pile)
                half = 252 if c is TWIN else 175
                ax.set_xlim(-half, half), ax.set_ylim(-84, 102)
            ax.set_aspect("equal")
            ax.set_axis_off()
            what = ("Seen from above. Slots under all three stacks fill" if c.round else "Green cards have dropped into the slot") if not col else (
                "A sixth of a turn: nine cards out, slots full again" if c.round else ("One push: three out, and the other slot is full" if c is TWO_SLOT else "One push: six out, and two slots are full again"))
            fig.text(0.26 + 0.48 * col, top - 0.041, what, fontsize=19, ha="center", va="center", color="#4a5753")
        y = top - 0.052 - (0.172 if not c.round else 0.205) - 0.008
        fig.text(0.04, y, "\n".join(facts[c.name]), fontsize=22, va="top", color=DARK, linespacing=1.5)
        if c is not WHEEL:
            fig.add_artist(plt.Line2D((0.04, 0.96), (top - 0.297,) * 2, color="#c9cec9", lw=1.5))
    fig.savefig(path, dpi=100)
    plt.close(fig)


FACTS = {      # speeds: Rig, 100 cards, a hand peaking at 400 mm/s; passes: mix(), until 10% of neighbours are still together
    "two-slot": ["34 pushes a pass, about 16 seconds (today: 67 pushes, 29 seconds). About 6 passes to mix well.",
                 "Should need only a new slider. The body, tower and weight stay as they are.",
                 "Catch: it always deals left, right, left, right. Cut the deck between passes."],
    "twin": ["18 pushes a pass, about 8 seconds. About 6 passes to mix well.",
             "The middle tray takes cards from both halves, so the halves mix as they land.",
             "Catch: about 465 mm long. The body and slider each print in two pieces. Same left, right order."],
    "wheel": ["12 turns a pass, about 7 seconds. About 8 passes to mix well.",
              "Every turn deals, whichever way you go, so you choose the order as you do now.",
              "Catch: about 380 mm across, the wheel prints in pieces, and it jammed when rushed."],
}


if __name__ == "__main__":
    draw(sys.argv[1] if len(sys.argv) > 1 else "concepts.png", FACTS)
