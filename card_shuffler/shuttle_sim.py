"""The shuttle shuffler in the MuJoCo physics engine.

The deck lies flat in a tower.  Under it runs a slider with a card-shaped
window a few cards deep.  At the centre the bottom cards drop into the window;
a stroke carries them out past the edge of the floor and they fall in a tray,
left or right.  See shuttle.py for the parts.

The slider is pushed by a hand of limited strength (Hand.force), so a jam shows
up as what it is: a slider that will not move.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

import numpy as np

from shuttle import Shuttle

MM = 1e-3
CARD_MASS = 0.0023


@dataclass(frozen=True)
class Deck:
    n: int = 100
    card_t: float = 0.6            # mm, one sleeved card pressed flat
    card_t_spread: float = 0.0     # each card's own thickness varies by up to +/- this
    edge: str = "round"            # "round", "flat" (square cut), or "seam" (thin welded flange)
    mu: float = 0.22               # card on card
    mu_machine: float = 0.35       # card on printed plastic
    untidy: float = 1.0            # how far out of square the deck is dropped in, as a share of the tower's play
    dumped_deg: float = 0.0        # > 0: dropped into the tower in handfuls of eight, each tipped by up to this


@dataclass(frozen=True)
class Hand:
    speed: float = 400.0           # mm/s, peak
    force: float = 15.0            # N, the most it will push
    dwell: float = 0.06            # s, pause at the centre
    pattern: str = "random"        # which way each time: "random" or "alternate"
    short: float = 0.0             # stops this far short of the end of the stroke, mm
    centre_err: float = 0.0        # comes back to within this of the centre, mm, not to it
    tilt_deg: float = 0.0          # table out of level, along the stroke


@dataclass
class Pass:
    left: list[int] = field(default_factory=list)      # card ids, bottom to top
    right: list[int] = field(default_factory=list)
    stuck: list[int] = field(default_factory=list)     # in the tower or the slider when no more came out
    escaped: list[int] = field(default_factory=list)
    flipped: list[int] = field(default_factory=list)   # lying face down in a tray
    crooked: list[int] = field(default_factory=list)   # in a tray but not lying flat
    packets: list[tuple[str, int]] = field(default_factory=list)   # side and cards, each stroke
    peak_force: float = 0.0
    jammed: bool = False                               # the slider would not move
    time: float = 0.0

    @property
    def clean(self) -> bool:
        return not (self.jammed or self.stuck or self.escaped or self.flipped)


def _box(x0, x1, y0, y1, z0, z1, extra="") -> str:
    c = [(a + b) / 2 * MM for a, b in ((x0, x1), (y0, y1), (z0, z1))]
    h = [abs(b - a) / 2 * MM for a, b in ((x0, x1), (y0, y1), (z0, z1))]
    return f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}" {extra}/>'


def build_xml(s: Shuttle, d: Deck, thick: list[float], timestep: float, tilt_deg: float) -> str:
    meshes: list[str] = []

    def prism(pts_xz, y0, y1) -> str:
        v = " ".join(f"{x * MM} {y * MM} {z * MM}" for x, z in pts_xz for y in (y0, y1))
        meshes.append(f'<mesh name="m{len(meshes)}" vertex="{v}"/>')
        return f'<geom type="mesh" mesh="m{len(meshes) - 1}"/>'

    ty, w = s.tower_y / 2, s.wall
    static = [_box(-s.floor_x, s.floor_x, -ty - w, ty + w, -6, 0)]
    for sg in (-1, 1):
        tb, th = s.tower_bottom, s.tower_bottom + s.tower_h
        a, b = sg * s.tower_x / 2, sg * (s.tower_x / 2 + w)
        static.append(_box(*sorted((a, b)), -ty, ty, tb, th))
        static.append(_box(-s.tower_x / 2, s.tower_x / 2, *sorted((sg * ty, sg * (ty + w))), tb, th))  # stops above the slider
        i, o = sg * s.floor_x, sg * s.tray_out                              # tray: ends, sides and floor
        static.append(_box(*sorted((i - sg * 3, i)), -ty, ty, -s.tray_d, 0))
        static.append(_box(*sorted((o, o + sg * w)), -ty - w, ty + w, -s.tray_d, 0))
        static.append(_box(*sorted((i, o)), -ty - w, ty + w, -s.tray_d - 3, -s.tray_d))
        for sy in (-1, 1):
            static.append(_box(*sorted((i, o)), *sorted((sy * ty, sy * (ty + w))), -s.tray_d, 0))
    plates = []
    for sg in (-1, 1):
        x0, x1 = sg * s.window_x / 2, sg * (s.window_x / 2 + s.plate_len)
        c = s.chamfer
        plates.append(prism([(x0, 0.05), (x0, s.depth - c), (x0 + sg * c * s.chamfer_run, s.depth), (x1, s.depth), (x1, 0.05)],
                            -s.window_y / 2 - 6, s.window_y / 2 + 6))
    for sy in (-1, 1):
        plates.append(_box(-s.window_x / 2, s.window_x / 2, *sorted((sy * s.window_y / 2, sy * (s.window_y / 2 + 6))), 0.05, s.depth))

    cards = []
    hx, hy = s.card_x / 2 * MM, s.card_y / 2 * MM
    for k, t in enumerate(thick):
        r = t / 2 * MM
        if d.edge == "round":
            g = (f'<geom class="card" type="box" size="{hx - r} {hy} {r}" mass="{CARD_MASS}"/>'
                 + "".join(f'<geom class="card" type="capsule" size="{r}" mass="1e-6" '
                           f'fromto="{sx * (hx - r)} {-hy} 0 {sx * (hx - r)} {hy} 0"/>' for sx in (-1, 1)))
        elif d.edge == "seam":
            f = 1.5 * MM
            g = (f'<geom class="card" type="box" size="{hx - f} {hy} {r}" mass="{CARD_MASS}"/>'
                 f'<geom class="card" type="box" size="{hx} {hy} {0.1 * MM}" mass="1e-5"/>')
        else:
            g = f'<geom class="card" type="box" size="{hx} {hy} {r}" mass="{CARD_MASS}"/>'
        cards.append(f'<body name="c{k}"><freejoint/>{g}</body>')
    if s.weight_g:           # its tabs stop it at the foot of the tower, so it cannot follow the cards into the window
        top = 0.1 + sum(t + 0.02 for t in thick) + 1.0
        lo = s.tower_bottom + 0.05
        cards.append(f'<body name="weight" pos="0 0 {top * MM}"><joint name="weight" type="slide" axis="0 0 1" limited="true" '
                     f'range="{(lo - top) * MM} 1"/>' + _box(-s.card_x / 2 + 0.5, s.card_x / 2 - 0.5, -s.card_y / 2 + 0.5,
                     s.card_y / 2 - 0.5, 0, s.weight_t, f'mass="{s.weight_g / 1000}"') + "</body>")
    a = math.radians(tilt_deg)
    return f"""<mujoco>
  <option timestep="{timestep}" gravity="{9.81 * math.sin(a)} 0 {-9.81 * math.cos(a)}" cone="elliptic"/>
  <size memory="400M"/>
  <default>
    <geom solref="{4 * timestep} 1" solimp="0.95 0.99 0.0001" friction="{d.mu_machine} 0.001 0.0001" condim="3"/>
    <default class="card"><geom friction="{d.mu} 0.001 0.0001" priority="0"/></default>
  </default>
  <asset>{''.join(meshes)}</asset>
  <worldbody>{''.join(static)}
    <body name="slider"><joint name="slide" type="slide" axis="1 0 0" damping="1"/>
      <inertial pos="0 0 0" mass="0.06" diaginertia="1e-4 1e-4 1e-4"/>{''.join(plates)}</body>
    {''.join(cards)}
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>"""


class Rig:
    def __init__(self, s: Shuttle = Shuttle(), deck: Deck = Deck(), hand: Hand = Hand(), seed: int = 0,
                 timestep: float = 2e-4):
        import mujoco
        self.mj, self.s, self.deck, self.hand = mujoco, s, deck, hand
        self.rng = rng = random.Random(seed)
        self.thick = [deck.card_t + rng.uniform(-1, 1) * deck.card_t_spread for _ in range(deck.n)]
        self.model = mujoco.MjModel.from_xml_string(build_xml(s, deck, self.thick, timestep, hand.tilt_deg))
        self.data = d = mujoco.MjData(self.model)
        name = lambda n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
        adr = np.array([self.model.jnt_qposadr[self.model.body_jntadr[name(f"c{k}")]] for k in range(deck.n)])
        self.adr = adr
        j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "slide")
        self.sq, self.sv = self.model.jnt_qposadr[j], self.model.jnt_dofadr[j]
        z = 0.1
        self.top = 0.1 + sum(t + 0.02 for t in self.thick) + 1.0
        px, py = (s.tower_x - s.card_x) / 2 * deck.untidy, (s.tower_y - s.card_y) / 2 * deck.untidy
        for k, t in enumerate(self.thick):              # card 0 at the bottom
            x, y = rng.uniform(-px, px) * 0.95, rng.uniform(-py, py) * 0.95
            q = [1, 0, 0, 0]
            if deck.dumped_deg:
                if k % 8 == 0:                           # a new handful, tipped along or across the stroke
                    lean = math.radians(rng.uniform(-1, 1) * deck.dumped_deg)
                    along = rng.random() < 0.5
                    z += (s.card_x if along else s.card_y) * abs(math.sin(lean)) + 1.0
                    foot = z
                h = (z - foot) + t / 2                   # height in the handful, square to its cards
                q = [math.cos(lean / 2), 0, math.sin(lean / 2), 0] if along else [math.cos(lean / 2), math.sin(lean / 2), 0, 0]
                d.qpos[adr[k]: adr[k] + 7] = [x * MM, y * MM, (foot + h) * MM, *q]
            else:
                d.qpos[adr[k]: adr[k] + 7] = [x * MM, y * MM, (z + t / 2) * MM, *q]
            z += t + 0.02
        if s.weight_g:                                   # the weight goes on last
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "weight")
            d.qpos[self.model.jnt_qposadr[j]] = max(0.0, z + 40.0 * (deck.dumped_deg > 0) - self.top) * MM
        self.res = Pass()
        self.watch = None                                # optional: called every 10 ms

    def pos(self) -> np.ndarray:
        return self.data.qpos[self.adr[:, None] + np.arange(3)] / MM

    def _run(self, target, seconds: float) -> bool:
        """Drive the slider along target(t) with a hand that gives up at Hand.force.  False if it fell behind."""
        m, d, dt = self.model, self.data, 0.002
        n, t0, behind = int(round(dt / m.opt.timestep)), d.time, 0.0
        while d.time - t0 < seconds or abs(d.qpos[self.sq] / MM - target(seconds)) > 1.0:
            want = target(min(d.time - t0, seconds)) * MM
            force = 4000.0 * (want - d.qpos[self.sq]) - 40.0 * d.qvel[self.sv]
            d.ctrl[0] = max(-self.hand.force, min(self.hand.force, force))
            self.res.peak_force = max(self.res.peak_force, abs(d.ctrl[0]))
            self.mj.mj_step(m, d, n)
            if self.watch and int(d.time / dt) % 5 == 0:
                self.watch(self)
            if d.time - t0 > seconds:
                behind += dt
                if behind > 0.6:
                    return False
        return True

    def _move(self, x1: float) -> bool:
        x0 = self.data.qpos[self.sq] / MM
        dist = abs(x1 - x0)
        T = max(0.02, dist * math.pi / 2 / self.hand.speed)          # half a sine: hand speed peaks midway
        return self._run(lambda t: x0 + (x1 - x0) * (1 - math.cos(math.pi * min(t, T) / T)) / 2, T)

    def _waiting(self) -> list[int]:
        """Cards not yet in a tray."""
        p = self.pos()
        return [k for k in range(self.deck.n) if p[k, 2] > -1.0 and abs(p[k, 0]) < self.s.tray_out]

    def run(self, max_strokes: int = 200) -> Pass:
        r, s, h = self.res, self.s, self.hand
        self._run(lambda t: 0.0, 1.0 if self.deck.dumped_deg else 0.15)
        side, idle = 1, 0
        waiting = self._waiting()
        for stroke in range(max_strokes):
            if not waiting or idle >= 4:
                break
            side = self.rng.choice((-1, 1)) if h.pattern == "random" else -side
            ok = self._move(side * (s.stroke - h.short))
            if not ok:                                   # what anyone does: jiggle back and try again
                ok = self._move(0.0) and self._move(side * (s.stroke - h.short))
            if not ok:
                r.jammed = True
                break
            self._run(lambda t: side * (s.stroke - h.short), 0.03)
            rest = self.rng.uniform(-1, 1) * h.centre_err
            if not self._move(rest):
                r.jammed = True
                break
            self._run(lambda t: rest, h.dwell)
            now = self._waiting()
            r.packets.append(("L" if side < 0 else "R", len(waiting) - len(now)))
            idle = idle + 1 if len(now) == len(waiting) else 0
            waiting = now
        self._run(lambda t: self.data.qpos[self.sq] / MM, 0.3)
        self._finish()
        return r

    def _finish(self) -> None:
        r, s, p = self.res, self.s, self.pos()
        r.time = self.data.time
        for k in sorted(range(self.deck.n), key=lambda k: p[k, 2]):
            x, y, z = p[k]
            qx, qy = self.data.qpos[self.adr[k] + 4: self.adr[k] + 6]
            up = 1 - 2 * (qx * qx + qy * qy)             # card normal, upwards
            if s.floor_x - 5 < abs(x) < s.tray_out and -s.tray_d - 5 < z < 0 and abs(y) < s.tower_y / 2:
                (r.left if x < 0 else r.right).append(k)
                if up < 0:
                    r.flipped.append(k)
                if abs(up) < math.cos(math.radians(12)):
                    r.crooked.append(k)
            elif abs(x) <= s.tray_out and -5 < z < s.tower_h + 20:
                r.stuck.append(k)
            else:
                r.escaped.append(k)


def _varied(args) -> Pass:
    s, deck, hand, seed = args
    t = deck.card_t + random.Random(1000 + seed).uniform(-1, 1) * 0.05
    return Rig(s, replace(deck, card_t=t), hand, seed).run()


def varied_passes(seeds, s: Shuttle = Shuttle(), hand: Hand = Hand(), workers: int = 4, **deck) -> list[Pass]:
    """Whole passes, each with its own sleeve thickness (+/- 0.05 mm), card positions and choice of sides."""
    from multiprocessing import Pool
    d = Deck(**{"n": 20, "edge": "flat", "card_t_spread": 0.03, **deck})
    with Pool(workers) as pool:
        return pool.map(_varied, [(s, d, hand, k) for k in seeds], chunksize=1)
