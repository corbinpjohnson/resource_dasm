"""The car: drop the deck in, roll the car to and fro, lift the top off, and there is one shuffled deck.

Made to be understood at a glance:

* The car.  A box on wheels that holds the whole deck.  Its wheels turn the rollers of the feeder
  (dealer.py), so it puts one card into every slot it passes.  Two one-way clutches between wheels and
  rollers see to it that the rollers always turn the same way, whichever way the car rolls.
  Nothing else drives it: no crank, no cam.
* The slots.  They stand still.  Each time the car passes, another card goes into each slot, so cards that
  were neighbours end up far apart.  Where you start and turn round is up to you, and that is the dice.
  (Whoever always rolls from end to end deals the same order every time!)
* The tray.  It is the floor under the slots.  Lift the top off, slots and car and all: the cards stay in the
  tray, and because it leans they slide together into one deck.

Wheels and rollers are geared together, so a card always comes out over the mouth of a slot, however fast or
slowly you roll.  And the rollers hold it until its foot is well inside.  That matters: cards that merely
fell from a moving box caught on the slots now and then, turned a somersault and lay face up in the deck.

Turning round has to happen between two slots, not over one, or wheels and slots fall out of step.  That takes a ratchet
like that of a crimping tool, which lets go only at the end of a stroke.  It is not designed yet, nor are the clutches.

Frame: as in dealer.py, x uphill along the slots, y along a card's long side, z along its short one.
x = 0 is the downhill end of the slots, z = 0 the floor under the deck in the car.

Usage:  python car.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field

import numpy as np

from dealer import MM, Dealer, Rig, runs, together     # noqa: F401  (runs, together: for users of this file)


@dataclass(frozen=True)
class Car:
    lean: float = 30.0             # degrees
    slots: int = 10
    pitch: float = 24.0            # the car rolls this far for each card.  At 20 a card got stuck beside the 14 that a middle slot can hold by the end
    mouth: float = 14.0            # opening of a slot, at its uphill side
    roof: float = 18.0             # the slots' roofs fall this far to their mouths
    fin: float = 1.2
    top: float = -27.0             # of the slots, just under the car
    exit_fast: float = 2.5         # surface speed of the exit roller over the pick roller's: the quicker a card is in, the less the car has moved
    gate: float = 0.60             # one sleeved card goes through: it may stand 0.3 further back too.  At 0.8 the next one stood on so narrow an edge that it was shaken into the gate
    proud: float = 0.6             # the pick roller stands this far out of its wall
    slick: float = 0.15            # friction of the wall in front of the deck: smooth tape
    home: float = 0.4              # the car is loaded this part of a slot before a fin.  Any place will do
    ahead: float = 4.0             # mm the car is uphill of a fin when it starts on a card, whichever way it rolls

    @property
    def d(self) -> Dealer:
        return Dealer(lean=self.lean, exit_fast=self.exit_fast, proud=self.proud, gate=self.gate, throat=10.0, lip=10.0)

    @property
    def width(self) -> float:
        return self.slots * self.pitch

    @property
    def roof_foot(self) -> float:
        return self.top - self.roof

    @property
    def floor(self) -> float:
        return self.roof_foot - self.d.card_z - 3.0


# ---------------------------------------------------------------- how a hand rolls it
@dataclass(frozen=True)
class Hand:
    """To and fro, turning round somewhere near the ends, never at quite the same place."""
    speed: float = 0.20            # m/s
    near: int = 3                  # it turns round at most this many slots before an end
    pull: float = 3.0              # m/s2

    def turns(self, cards: int, slots: int, rng: random.Random) -> list:
        """The fin it starts at, and those at which it turns round until every card is dealt."""
        at = [rng.randint(0, self.near)]
        while sum(abs(b - a) for a, b in zip(at, at[1:])) < cards:
            at.append(slots - rng.randint(0, self.near) if len(at) % 2 else rng.randint(0, self.near))
        return at


def slots_of(n: int, turns: list) -> list:
    """On paper: the slot of the k-th card dealt.  Slot i lies between fins i and i + 1."""
    return [s for a, b in zip(turns, turns[1:]) for s in (range(a, b) if b > a else range(a - 1, b - 1, -1))][:n]


def shuffle(deck: list, g: Car, rng: random.Random, passes: int = 1, hand: Hand = Hand()) -> list:
    for _ in range(passes):
        piles = [[] for _ in range(g.slots)]
        for card, s in zip(deck, slots_of(len(deck), hand.turns(len(deck), g.slots, rng))):
            piles[s].append(card)
        deck = [c for pile in piles for c in pile]
    return deck


def roll(g: Car, hand: Hand, turns: list, dt: float) -> tuple:
    """(place of the car in mm, slots rolled past so far) at every time step.  It starts from home, a little before a fin."""
    home = (turns[0] - g.home) * g.pitch
    x, xs = home, []
    for fin in turns[1:]:
        to, v, a = fin * g.pitch, 0.0, hand.pull * 1000
        while abs(to - x) > 1e-6:
            left = abs(to - x)
            v = min(hand.speed * 1000, v + a * dt, math.sqrt(2 * a * left) + 0.05)
            x += math.copysign(min(v * dt, left), to - x)
            xs.append(x)
    xs = np.array(xs)
    return xs, np.cumsum(np.abs(np.diff(xs, prepend=home))) / g.pitch - g.home


# ---------------------------------------------------------------- physics
@dataclass
class CarRig:
    g: Car = Car()
    hand: Hand = Hand()
    n: int = 100
    seed: int = 0
    timestep: float = 1.25e-4
    watch_every: float = 0.0
    above: float = 25.0            # mm: the deck is dropped into the car from this far above its floor
    band: float = 1.6              # N, a rubber band that pulls a light plate against the back of the deck.  A weight was kicked away by the fast roller
    lift: float = 0.7              # s to lift the top off
    upto: str = "deck"             # or "slots"
    filled: int = 0                # every slot already holds a block this many cards thick: the end of a long deck, without the wait
    ready: bool = False            # the cards stand in their slots already: only the gathering, without the wait
    feeder: dict = field(default_factory=dict)      # more for dealer.Rig: card_t, mu, strips, curl ...

    HOLD = 0.35                    # s after the drop, the plate behind the deck is let go
    WAIT = 0.55                    # s after the drop, the car starts to roll
    DEEP = 3.0                     # mm, the floor of the tray
    SIDES = None                   # mm, how high the walls of the tray are, all but the one at the low end (None: up to the slots)
    GAP = 0.5                      # mm between that floor and the walls of the slots

    def rig(self) -> Rig:
        return Rig(self.g.d, n=self.n, seed=self.seed, timestep=self.timestep, **{"weight": 0.05, **self.feeder})

    def slab(self, p: tuple, q: tuple) -> str:
        """A sloping wall as thick as a fin, across the whole width.  Its upper side goes through p and q (x, z)."""
        l, f = math.dist(p, q), self.g.fin / 2
        ux, uz = (q[0] - p[0]) / l, (q[1] - p[1]) / l
        x, z = (p[0] + q[0]) / 2 + f * uz, (p[1] + q[1]) / 2 - f * ux
        return f'<geom type="box" pos="{x*MM} 0 {z*MM}" size="{l/2*MM} {(self.g.d.card_y/2+1)*MM} {f*MM}" euler="0 {-math.atan2(uz, ux)} 0"/>'

    # what another version of the car does differently (car2.py)
    def feeds(self, a: Rig) -> tuple:
        return a.feeder(weight_x=6, ribs=True, slick=self.g.slick)

    def more(self) -> list:
        """What else stands on the slots."""
        return []

    def pad(self) -> str:
        """What the floor of the tray is made of, if it is not bare print."""
        return ""

    def drive(self, rng: random.Random, dt: float) -> tuple:
        """(the slot each card is meant for, place of the car in mm and turns of the pick roller at every time step)."""
        g = self.g
        fins = self.hand.turns(self.n, g.slots, rng)
        spare = [g.slots if len(fins) % 2 == 0 else 0]                  # a card that slipped comes a turn late: roll on to the end, and once more if that was near
        if abs(spare[0] - fins[-1]) < 3:
            spare.append(g.slots - spare[0])
        path, turns = roll(g, self.hand, fins + spare, dt)
        return slots_of(self.n, fins), path + g.ahead, turns

    def held(self, t: float, car: float, back: float) -> float | None:
        """The plate behind the deck cannot come closer than this (mm, in the car).  Here a finger holds it back during the drop."""
        return back if t < self.HOLD else None

    def opens(self) -> tuple:
        """(the joint on which the top opens, how far: mm.  For a hinge: thousandths of a radian)."""
        return 'type="slide" axis="0 0 1"', self.g.d.card_z + 12

    def rollers(self) -> dict:
        """Name of a roller -> how far it turns when the pick roller turns so far."""
        d = self.g.d
        return {"pick": lambda a: a, "exit": lambda a: a * d.exit_fast * d.pick_r / d.exit_r}

    def xml(self, thick: list) -> str:
        g, a, d = self.g, self.rig(), self.g.d
        box, hy = a._box, d.card_y / 2 + 1
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        f, zt, zr, W, z, hw = g.fin / 2, g.top, g.roof_foot, g.width, g.floor, hy + 1.0      # the tray is wider than what is above it: a card stood on its walls
        # the top: fins with roofs, and walls round them
        wide, deep = getattr(g, "flare", (0, 0))                          # the walls lean outward at the top, for cards that come down askew
        top = [box(-f - 3, W + f + 3, s * hy, s * (hy + 3), zr, zt - deep) for s in (-1, 1)]
        if deep:
            half, tilt = math.hypot(wide, deep) / 2, math.atan2(wide, deep)
            top += [f'<geom type="box" size="{(W + 2 * f + 6) / 2 * MM} {0.5 * MM} {half * MM}" euler="{-s * tilt} 0 0" '
                    f'pos="{W / 2 * MM} {s * (hy + wide / 2 + 0.5 / math.cos(tilt)) * MM} {(zt - deep / 2) * MM}"/>' for s in (-1, 1)]
        for i in range(g.slots + 1):
            x = i * g.pitch
            top.append(box(x - f, x + f, -hy, hy, z + self.GAP, zt - (1 if i < g.slots else 0)))
            if i < g.slots:
                top.append(self.slab((x - f, zt), (x + g.pitch - f - g.mouth, zr)))
        top += self.more()
        # the car: the feeder of the comb dealer, with walls
        fixed, moving = self.feeds(a)
        long = sum(thick) + 40
        fixed += [box(-3, long, s * hy, s * (hy + 3), -25, d.card_z + 6) for s in (-1, 1)]
        moves = (f'<body name="top"><joint name="top" {self.opens()[0]}/>{"".join(top)}{heavy}'
                 f'<body name="car"><joint name="car" type="slide" axis="1 0 0"/>{"".join(fixed)}{heavy}{moving}</body></body>')
        # the tray: a floor and four walls
        rim = zr - 1 if self.SIDES is None else z + self.SIDES
        tray = [box(-6, W + 6, -hw - 3, hw + 3, z - self.DEEP, z, self.pad()), box(-6, -3, -hw, hw, z, zr - 1), box(W + 3, W + 6, -hw, hw, z, rim)]
        tray += [box(-6, W + 6, s * hw, s * (hw + 3), z, rim) for s in (-1, 1)]
        if self.filled:
            tray += [box(i * g.pitch + f, i * g.pitch + f + self.filled * 0.6, -d.card_y / 2, d.card_y / 2, z, z + d.card_z) for i in range(g.slots)]
        lean = math.radians(g.lean)
        cards = "".join(a._card(k, t) for k, t in enumerate(thick))
        return a.world(f"{-9.81*math.sin(lean)} 0 {-9.81*math.cos(lean)}", "".join(tray) + moves + cards)

    def run(self) -> "CarResult":
        import mujoco
        g, d, rng, dt = self.g, self.g.d, random.Random(self.seed), self.timestep
        a = self.rig()
        thick = [a.card_t + rng.uniform(-1, 1) * a.spread for _ in range(self.n)]
        m = mujoco.MjModel.from_xml_string(self.xml(thick))
        sim = mujoco.MjData(m)

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)       # noqa: E731
        adr = np.array([m.jnt_qposadr[m.body_jntadr[body(f"c{k}")]] for k in range(self.n)])
        off = d.card_z * (a.strips // 2) / a.strips if a.strips > 1 else 0.0
        middle = [body(f"c{k}_{a.strips//2}") for k in range(self.n)] if a.strips > 1 else None
        strips = np.array([[body(f"c{k}" + (f"_{i}" if i else "")) for i in range(a.strips)] for k in range(self.n)])
        wait = self.WAIT if a.strips == 1 else self.WAIT + 0.15
        plan, path, turns = self.drive(rng, dt)
        x = path[0] + 0.5
        for k, t in enumerate(thick):
            sim.qpos[adr[k]:adr[k] + 7] = [(x + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM, (self.above + d.card_z / 2 + 0.03 + off + rng.uniform(0, 1)) * MM, 1, 0, 0, 0]
            x += t + 0.01
        if self.ready:
            foot = [i * g.pitch + g.fin / 2 + 0.1 for i in range(g.slots)]
            for k, t in enumerate(thick):
                sim.qpos[adr[k]:adr[k] + 3] = (foot[plan[k]] + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM, (g.floor + d.card_z / 2 + off + 0.05) * MM
                foot[plan[k]] += t + 0.01
        (cq, cv), (tq, tv), (wq, wv) = map(joint, ("car", "top", "weight"))
        spin = [(joint(name), turn) for name, turn in self.rollers().items()]
        back = x - path[0] + 2.0                                         # just behind the deck
        carried, speed, lean = {cv: body("car"), tv: body("top")}, {}, math.radians(g.lean)
        pulls = {cv: 9.81 * math.sin(lean), tv: 9.81 * math.cos(lean)}
        stop, (joint_, UP) = wait + len(path) * dt, self.opens()
        hinged = "hinge" in joint_

        def at(series, t):
            return float(series[min(max(int(round((t - wait) / dt)), 0), len(series) - 1)])

        def lifted(t):
            u = min(max((t - stop - 0.35) / self.lift, 0), 1)
            return UP * u * u * (3 - 2 * u)

        def places():
            q = sim.qpos[adr[:, None] + np.arange(7)].copy() if middle is None else np.hstack([sim.xpos[middle], sim.xquat[middle]])
            q[:, :3] /= MM
            return q
        chunk, last, record, out, landed, unstable = max(1, round(0.001 / dt)), 0.0, [], {}, None, False
        end = stop + 0.35 + (self.lift + 1.0 if self.upto == "deck" else 0)
        while sim.time < end:
            for _ in range(chunk):
                t = sim.time
                b, c = at(turns, t), at(turns, t + dt)
                for (q, v), one, two in (((cq, cv), at(path, t) * MM, at(path, t + dt) * MM), ((tq, tv), lifted(t) * MM, lifted(t + dt) * MM),
                                         *((at_, turn(2 * math.pi * b), turn(2 * math.pi * c)) for at_, turn in spin)):
                    sim.qpos[q], sim.qvel[v] = one, (two - one) / dt
                    if hinged and v == tv:                              # hold it up, wherever it is
                        sim.qfrc_applied[v] = sim.qfrc_bias[v]
                    elif v in carried:                                  # hold it up and push it, or what rides in it is weightless
                        speed[v], push = sim.qvel[v], (sim.qvel[v] - speed.get(v, 0.0)) / dt
                        sim.qfrc_applied[v] = m.body_subtreemass[carried[v]] * (push + pulls[v])
                sim.qfrc_applied[wv] = -self.band
                held = self.held(t, at(path, t), back)
                if held is not None and (t < self.HOLD or sim.qpos[wq] < held * MM):
                    then = self.held(t + dt, at(path, t + dt), back)
                    sim.qpos[wq], sim.qvel[wv] = held * MM, 0 if then is None else (then - held) * MM / dt
                mujoco.mj_step(m, sim)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            q = places()
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                record.append((sim.time, sim.qpos[cq] / MM, at(turns, sim.time), sim.qpos[wq] / MM, sim.qpos[tq] / MM, q.astype(np.float32),
                               *([sim.xpos[strips][:, :, ::2] / MM] if middle else [])))
            for k in np.flatnonzero(q[:, 2] < d.exit_z - d.card_z / 2):
                out.setdefault(int(k), (at(turns, sim.time), at(path, sim.time)))
            if landed is None and sim.time >= stop + 0.33:
                landed = self.sort(q)
            last = sim.time
        q = places()
        slot, order = landed or self.sort(q)
        return CarResult(self.n, plan, out, slot, order, unstable,
                         stacked(q) if self.upto == "deck" and not unstable else None, len(path) * dt, record, thick, q)

    def also(self, t) -> dict:
        """What else moves, for a film: name -> its values at these times."""
        return {}

    def sort(self, q) -> tuple:
        """(card -> slot or None, the order along the tray)."""
        g, up = self.g, q[:, 2] - self.g.floor - self.g.d.card_z / 2
        head = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)                    # 1: upright, -1: on its head
        slot = [int(a // g.pitch) if -14 < b < 6 and 0 <= a < g.width and c > 0 else None for a, b, c in zip(q[:, 0], up, head)]
        return slot, sorted((k for k in range(len(q)) if slot[k] is not None), key=lambda k: (slot[k], q[k, 0]))


def stacked(q) -> tuple:
    """How the cards lie in the tray: their order from the bottom of the stack up, how far the middle of any card
    is from the middle of the stack (sideways, and along the cards; mm), and the most a card is turned from the rest (degrees)."""
    w, x, y, z = q[:, 3:].T
    normal = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)
    up = np.median(normal, 0)
    up /= np.linalg.norm(up)
    along = np.array([-up[2], 0, up[0]])
    off = q[:, :3] - np.median(q[:, :3], 0)
    turned = float(np.degrees(np.arccos(np.clip(normal @ up, -1, 1))).max())
    return [int(k) for k in np.argsort(off @ up)], float(np.abs(off[:, 1]).max()), float(np.abs(off @ along).max()), turned


@dataclass
class CarResult:
    n: int
    plan: list                     # card -> the slot it was meant for
    out: dict                      # card -> (turns of the pick roller, place of the car) when the rollers let go of it
    slot: list                     # card -> slot, or None if it does not stand in one, head up
    order: list                    # in the slots
    unstable: bool
    final: tuple | None            # with the top off: see stacked()
    rolling: float                 # s
    record: list = field(repr=False)
    thick: list = field(repr=False)
    last: np.ndarray = field(default=None, repr=False)

    @property
    def singly(self) -> bool:
        """One at a time, and in the order of the deck."""
        t = [self.out[k][0] for k in sorted(self.out)]
        return all(b - a > 0.3 for a, b in zip(t, t[1:]))

    @property
    def missed(self) -> list:
        return [k for k, s in enumerate(self.slot) if s is None]

    @property
    def clean(self) -> bool:
        return not self.unstable and len(self.out) == self.n and self.singly and not self.missed

    @property
    def one_deck(self) -> bool:
        """With the top off all the cards lie in one stack, face to face, in the order of the slots."""
        if self.final is None or not self.clean:
            return False
        order, aside, along, turned = self.final
        return order == self.order and aside < 6 and along < 40 and turned < 45


def play(kind) -> None:
    """One whole cycle from the command line: [cards] [seed] [run.npz]."""
    n, seed, keep = [*sys.argv[1:], *["100", "0", ""][len(sys.argv) - 1:]]
    rig = kind(n=int(n), seed=int(seed), watch_every=0.004 if keep else 0)
    res = rig.run()
    print(f"{len(res.out)} of {res.n} cards dealt in {res.rolling:.1f} s, singly {res.singly}, missed {res.missed}, one deck again {res.one_deck}, "
          f"neighbours still together {together(res.order):.0%}")
    if keep:
        t, car, turned, weight, top, cards = zip(*res.record)
        np.savez_compressed(keep, t=t, car=car, turned=turned, weight=weight, top=top, cards=np.array(cards), thick=res.thick, order=res.order,
                            rolling=res.rolling, clean=res.clean and res.one_deck, **rig.also(np.array(t)))


if __name__ == "__main__":
    play(CarRig)
