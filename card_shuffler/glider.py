"""The glider, version 7 of the shuffler: as small as the best known crank machine, and quicker to print.

A deck of sleeved cards stands on edge in a hopper.  One turns a crank, and the hopper glides to and fro over a tray with
two wide slots.  On the way a roller pushes four cards down, one at a time, each on to another of four piles; loose pins
in a drum, like bingo balls, now and then keep one back.  Then one draws the tray out.  The wall between the slots stays
behind, and two hands push the four piles together: one deck.

The hopper is that of version 6 (wheel.py), and here in the physics engine it stands still, while the slots glide to and
fro under it; the forces are the same.  The parts are in glider_print.py, the drum with the pins in pindrum.py, the film in
glider_film.py.

Usage:  python glider.py "n=100, seed=1"          one deck, some minutes
        python glider.py "n=60, feeder=dict(strips=5, curl=2)"     bent cards
"""
from __future__ import annotations

import json
import math
import random
import sys
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from dealer import MM, Dealer, Rig
from wheel import TAU, Wheel, WheelRig, slab

KEPT = Path(__file__).with_name("glider_pins.json")


@dataclass(frozen=True)
class Glider(Wheel):
    slots: int = 4                 # so many cards in a turn of the crank, each on another pile.  Two piles stand in each of two wide slots
    bay: float = 92.3              # the plate goes back so far: a deck of 140 cards, and a little room for the hand
    outer: float = 73.0            # mm: the outer walls stand so far from the middle one.  At 71 there was hardly room for 35 cards on a pile: the last of 140 slid down the face of a full pile while the hopper already moved on, and one of three whole decks jammed ...
    half_at: float = 33.4          # ... and the upper edges of the low ones between two piles.  At 31.9 an inner card came down only 3 mm beside it.  There the top of a bent card that had just sprung up from its floor was in the way: four of 768 went to the wrong side, and that can jam ...
    half_foot: float = 34.3        # ... and their lower edges.  The feet of an inner pile creep out as far as this lets them.  At 36.8 a full pile leaned so much that the next card came down on it
    sway: float = 44.8             # mm: the pin of the crank disc runs so far from its axle
    wave: tuple = (20.1, -11.7, -54.9, 33.4)   # mm: the slot that guides the pin is not straight but a flat S (`swerve`).  So the hopper is slower while a card drops on an inner pile, and stays at the right distance from the middle wall.  And it is still fast enough when it lets go of an outer card, so that the card tips outwards
    knob: tuple = (44.0, 38.5)     # mm from the axle of the disc; degrees ahead of the pin.  There the hand has to push least, and most evenly: see `Turn`
    heavy: float = 0.29            # kg: the hopper with all that rides on it, but no cards
    swap: tuple = (0.5, 0.6, 0.74, 0.92)       # of a round of the rubber: from the first to the second the strips go back, from the third to the fourth they come out.  So a pin and its lever do it (pindrum.py)
    gate: float = 0.86             # from the guard to the far edge.  At 0.92 two thin sleeves, a little bent, now and then went through together
    aim: float = 19.3              # degrees of the disc: the roller takes hold of a card so long before the hopper is over the middle of a slot.  Later, and the hopper is already on its way back when it lets go of an outer card, which then leans the wrong way.  Earlier, and the card comes down on top of the low wall
    faster: float = 57 / 13 * 6.6 / 18  # 1.6: the puller's surface, compared with the roller's: teeth and radii.  At 2.0, and even at 1.8, a bent card now and then bounced up from the floor like a bow, and the hopper folded it over the middle wall
    puller: float = 6.6
    under: float = -18.4           # the top of the comb, below the floor of the hopper
    floor_: float = -92.3          # the cards in the slots stand here.  A bent card hops up some mm when it lands: its top must stay below the hopper, or that folds it over the wall
    rib: tuple = (3.5, 1.2, 10.0)  # mm from the wall of the slot, thick, high: two in each slot.  They stop the foot of a card, and its top goes on and leans on the wall
    ridge: float = 57.0            # mm high: a low wall in the middle of each slot, between its two piles.  Without it a bent card, or the first one, falls over to the other side and lies across the slot.  It is lower than the cards: so the foot of the next one is past it sooner
    half: float = 1.2              # mm: its thickness ...
    edge: tuple = (12.0, 0.5)      # mm: ... but the uppermost part is only so thick.  To the left and to the right of it cards come down, and the foot of a bent one swings to the side
    lip: float = 1.8               # mm high is the strip of rubber under the gate.  Beside a card that rushes past, the foot of the next one creeps down on it: at 1.0 mm it reached the end, and two cards fell together
    yields: float = 1.4            # any further back, and the strip would touch the puller
    roof: tuple = (6.0, 67.8, 0.8)
    eaves: tuple = (3.3, 67.8)
    toe: tuple = (10.0, 4.5)       # mm: from so high the low wall gets wider towards the floor, by so much on each side, like a steep roof.  A leaning card pushes its own foot away from its wall.  Here the next one slides down and pushes the feet back
    crown: float = 69.2            # the machine ends so high: its guard ...
    chute: float = 1.4             # ... and the roof of the plate
    rocks: float = 33.0            # the rubber bands draw the plate at this height: they pass over the big gear
    pivot: tuple = (-10.0, 30.0)   # the shaft of the strips
    side: float = 1.2
    bevel_: float = 2.5            # mm: the edges of the slit slope up to the card by 45 degrees: a card that still stands a little high is pushed down, not wedged
    sole: tuple = (-17.6, 1.0, 1.2)     # mm: the hopper has a smooth sole over the slots: its lower side, its thickness, and so far beside the card on both sides it ends.  Without it the puller catches the tops of the piles and throws them over

    @property
    def walls(self) -> tuple:
        """x of the walls of the comb"""
        return -self.outer, 0.0, self.outer

    @property
    def halves(self) -> tuple:
        """x of the upper edges of the low walls, each in the middle of a slot"""
        return -self.half_at, self.half_at

    @property
    def middles(self) -> tuple:
        """x of the low walls, half-way up: what lies on one side of it belongs to one pile"""
        m = (self.half_at + self.half_foot) / 2
        return -m, m

    def leaning(self, high) -> float:
        """x of the middle of the low wall, so high above the floor"""
        return self.half_foot + (self.half_at - self.half_foot) * high / self.ridge

    def place(self, turn):
        """x of the hopper, when the crank disc stands at `turn` (radians)"""
        return -self.sway * np.cos(turn) + self.swerve(np.sin(turn))

    def swerve(self, c):
        """x of the slot in the post, against a straight one.  c: from -1 at its lower end to 1 at its upper end"""
        return sum(w * c ** (2 * i + 1) for i, w in enumerate(self.wave))

    def leans(self, c):
        """Its slope: so many mm to the side for each mm up.  The post pushes the pin at right angles to the slot, and so partly up or down: where the slot is steep, that presses the hopper on its rails"""
        return sum(w * (2 * i + 1) * c ** (2 * i) for i, w in enumerate(self.wave)) / self.sway

    def angle(self, j: float) -> float:
        """degrees of the crank disc when the j-th place is served"""
        return (j + 0.5) * 90 - self.aim


@dataclass(frozen=True)
class Turn:
    """The hand.  It is no motor: it goes round with the knob at an even speed, as well as it can.  Where the hopper is heavy to push it falls back a little, and where it is easy the crank runs ahead."""
    deal: float = 2.1              # turns a second, on average
    pull: float = 10.0             # turns/s2: so it starts and stops
    halts: tuple = ()              # ((turns, back), ...): when it has turned so far it stops, and turns back so far before it goes on
    weight: float = 0.5            # kg: the hand, and what goes along of the arm
    firm: float = 80.0             # N for each m/s that the knob is too slow or too fast
    most: float = 60.0             # N, more it cannot do


@dataclass
class GliderRig(WheelRig):
    g: Glider = Glider()
    hand: Turn = Turn()
    pinch: float = 18.0            # N, the springs of the shoe: so hard it presses a card on the puller.  The next card and the guard hold that card back with 4 N, and with rough sleeves and strong bands with 7 N.  A puller with 12 N and a worn rubber slipped then: a card stayed halfway out, and the hopper struck it against a wall
    press: float = 10.0            # N, the springs of the lip.  A single card does not touch it.  Now and then the foot of the next card slips in beside it, whatever the springs do.  Then the lip squeezes both, and that holds the first one back with 0.4 of this force; the puller has 15 N.  With 40 the card stopped, and the hopper folded it over the middle wall.  With 10 it does not even get late
    lips: float = 0.005            # kg: the lip, solid, and its strip of rubber.  A card that is snatched along knocks it aside, and it must be back at once: at 10 g a second and a third card slipped through behind it
    band: float = 10.0             # N, the rubber bands draw the plate against the last card.  With 5 a worn roller slipped on the last cards of a deck: they came late, and some jammed
    stretch: float = 0.04          # N/mm: so much more they pull behind a thicker deck: 14 N with 140 cards.  Long bands do that.  With 5 N and 0.03 a fast hand threw a full hopper to and fro so hard that the deck left the guard, and a card fell in front of it
    tyre: float = 13.0             # N/mm, the foam under the roller's rubber: medium sponge rubber.  It reaches 0.8 mm through the guard, and so it can press with 10 N, as hard as the bands.  With 10 N/mm and bands of 13 N the guard got the rest, and clamped the card: of 100 cards bent forward many stayed where they were, turn after turn
    cover: float = 0.28            # friction of the tray's floor: soft foam under smooth tape.  The feet of the cards must slide a little, or the piles lean and get too wide (0.5: 140 cards do not fit)
    chance: float = 0.82           # 9 of the 11 pins in the drum are slim: they give a card
    spare: int = 5                 # places that go by after the last card
    askew: float = 0.0             # of the cards that stand in the outer piles already, so many lean on the low wall, and not on the outer one.  Bent cards do that: about every second one
    first: int = None              # the pile that the first place belongs to (any, if None)
    shut_first: bool = True        # does a full pin hold the gate shut while the deck is dropped in, until the first place comes?
    brace: float = 0.03            # Nm: a light spring holds the strips open.  Only a full pin shuts them, by a lever, and it does not depend on any spring
    out: float = 1.0               # mm: at the height of the roller's axle a full pin pushes them so far out ...
    bends: float = 0.25            # ... less so much, because their arm bends against the deck
    drag: float = 0.27             # Nm: so much the rollers and the drum need, on average, at the crank.  A card on its way out rubs on the guard and on the next one (0.14), and on the shoe (0.09)
    rails: float = 0.3             # friction of the hopper on the frame, and of the pin in its slot 0.2
    air: float = 1.2               # kg/m3.  A card weighs 2 g: moving flat side on it is soon braked by the air, and so its top does not bounce back from the wall (0: as if there were none)
    lift: float = 0.6              # s, the top is lifted off
    push: float = 0.8              # s, two hands push the deck together

    TABLE = 1440                   # steps of one turn, for the hand

    @cached_property
    def load(self) -> tuple:
        """for each angle of the disc: (m/rad that the knob goes; kg m2 to set in motion, with a full hopper; and with an empty one; what brakes, Nm)"""
        g, a = self.g, np.arange(self.TABLE) * TAU / self.TABLE
        slope = lambda y: (np.roll(y, -1) - np.roll(y, 1)) / (2 * TAU / self.TABLE) * MM                    # noqa: E731
        x, (r, ahead) = g.place(a), g.knob
        car, hand = slope(x), np.hypot(slope(x + r * np.cos(a + math.radians(ahead))), slope(r * np.sin(a + math.radians(ahead))))
        masses = [m * car ** 2 + self.hand.weight * hand ** 2 + 1e-4 for m in (g.heavy + 0.0023 * self.n, g.heavy)]                    # 1e-4: the disc, the rollers
        c, m = np.sin(a), g.heavy + 0.0012 * self.n
        lean, slide = g.leans(c), np.hypot(slope(g.sway * c), slope(g.swerve(c)))                                      # m/rad that the pin slides in its slot
        side, rub = 0.0, 0.0                                                # N: the post pushes the hopper to the side, and the rails hold it back
        for _ in range(25):                                                 # the harder the one, the harder the other
            side = m * (np.roll(car, -1) - np.roll(car, 1)) / (2 * TAU / self.TABLE) * (TAU * self.hand.deal) ** 2 + rub * np.sign(car)
            rub = np.minimum(self.rails * 1.3 * np.abs(m * 9.81 - lean * side), 200)                                   # 1.3: the hopper is pushed at one side, and so it stands a little askew
        self.lifts = lean * side
        brake = self.drag + rub * np.abs(car) + 0.2 * np.abs(side) * np.hypot(1, lean) * slide
        return hand, *masses, brake

    @cached_property
    def eager(self) -> float:
        """m/s: the hand wants to go so fast, and then the crank makes `deal` turns a second"""
        h, (knob, full, _, brake) = self.hand, (v[::4].tolist() for v in self.load)
        low, high, da = 0.0, 8 * h.deal * max(knob), 4 * TAU / self.TABLE
        for _ in range(16):
            want, e = (low + high) / 2, full[0] * (TAU * h.deal) ** 2 / 2   # reckoned with the energy, from angle to angle, until it repeats itself
            for _ in range(4):
                t = 0.0
                for k, m, b in zip(knob, full, brake):
                    for _ in range(3):
                        w = math.sqrt(max(2 * e / m, 1e-2))
                        e = max(e + (min(max(h.firm * (want - k * w), -h.most), h.most) * k - b) * da / 3, 1e-6)
                    t += da / w
            low, high = (want, high) if 1 / t < h.deal else (low, want)
        return want

    def turned(self, end: float, start: float = 0.0) -> np.ndarray:
        """the crank's way, step by step: from rest to rest over `end` turns.  start: degrees of the disc when it begins"""
        dt, h, out, n = self.timestep, self.hand, [0.0], self.TABLE
        knob, full, empty, brake = (v.tolist() for v in self.load)
        turn, push = math.radians(start), []

        def to(goal):
            nonlocal turn
            at, x, w, t = out[-1], 0.0, 0.01, 0.0
            far, way = abs(goal - at), math.copysign(1, goal - at)
            while far - x > 1e-7:
                i, left = int(turn / TAU * n) % n, 1 - min(1.0, (at + way * x) / end)
                k, m = knob[i], full[i] * left + empty[i] * (1 - left)
                j = (i + (1 if way > 0 else -1)) % n
                rise = ((full[j] - full[i]) * left + (empty[j] - empty[i]) * (1 - left)) * n / TAU
                t += dt
                want = min(self.eager * min(1.0, t * h.pull / h.deal), k * TAU * math.sqrt(2 * h.pull * (far - x)) + 1e-3)
                f = min(max(h.firm * (want - k * w), -h.most), h.most)
                push.append(f)
                w = max(w + (f * k - brake[i] - rise * w * w / 2) / m * dt, min(1.0, 50 * t))
                step = min(w * dt / TAU, far - x)
                x += step
                turn += way * step * TAU
                out.append(at + way * x)
        for turns, back in h.halts:
            if turns < end:
                to(turns)
                to(turns - back)
        to(end)
        self.pushed = np.array(push)                                        # N, on the knob
        return np.array(out[1:])

    def lifted(self, u, gets) -> np.ndarray:
        """1: a full pin holds the strips out; 0: they are back.  u: places gone by; a place that gets no card (gets[j] is False) has a full pin."""
        a, b, c, d = self.g.swap
        full = np.array([self.shut_first, *(not x for x in gets), True, True])
        j = np.clip(np.floor(u).astype(int), -1, len(gets) - 1)
        smooth = lambda x: x * x * (3 - 2 * x)                          # noqa: E731
        this, next_ = 1 - smooth(np.clip((u - j - a) / (b - a), 0, 1)), smooth(np.clip((u - j - c) / (d - c), 0, 1))
        return np.maximum(np.where(full[j + 1], this, 0.0), np.where(full[j + 2], next_, 0.0))

    def pile(self, j: int) -> tuple:
        """(slot, 1: its right half or -1: its left) of the pile that is served when the disc is at the j-th place"""
        return ((0, 1), (1, 1), (1, -1), (0, -1))[j % 4]

    def xml(self, thick) -> str:
        g, a = self.g, self.rig()
        d, box = a.d, a._box
        hy = d.card_y / 2
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        k = 1000 * self.foam / 0.0023
        pad = f'solref="{-k} {-2*self.dull*k**0.5}" solimp="0.95 0.99 0.0001" friction="{self.cover} 0.001 0.0001" priority="1"'
        f, zt, zf, L = g.fin / 2, g.under, g.floor_, g.walls[-1]
        comb = [box(x - f, x + f, -hy - 1.2, hy + 1.2, zf - 1, zt) for x in g.walls]
        comb += [box(-L - f, L + f, s * (hy + 1.2), s * (hy + 1.2 + g.side), zf - 1, zt) for s in (-1, 1)]
        comb += [box(*sorted((x + e * g.rib[0], x + e * (g.rib[0] + g.rib[1]))), -hy - 1.2, hy + 1.2, zf - 1, zf + g.rib[2]) for i, x in enumerate(g.walls) for e in (-1, 1) if (i, e) not in ((0, -1), (2, 1))]
        if g.ridge:
            low, neck, top = ((g.leaning(h), zf + h) for h in (0.0, g.ridge - g.edge[0], g.ridge))
            comb += [slab((s * a_[0], a_[1]), (s * b_[0], b_[1]), hy + 1.2, thick_) for s in (-1, 1) for a_, b_, thick_ in ((low, neck, g.half), (neck, top, g.edge[1]))]
            (high, wide), foot = g.toe, g.half / 2 - 0.5
            comb += [slab((s * g.leaning(0) + e * (foot + wide), zf), (s * g.leaning(high) + e * foot, zf + high), hy + 1.2, 1.0) for s in (-1, 1) for e in (-1, 1) if wide]
        tray = [box(-L - 6, L + 6, -hy - 6, hy + 6, zf - 20, zf, pad)]
        ends = "".join(f'<body name="end{s}"><joint name="end{s}" type="slide" axis="1 0 0"/>{heavy}{box(*sorted((s*(L+f+0.3), s*(L+f+4))), -hy-1, hy+1, zf+0.3, zf+55)}</body>' for s in (-1, 1))
        below, y_ = [], [((y0 + y1) / 2, (y1 - y0) / 2) for y0, y1 in g.fingers]
        back, tip = a.card_t + g.tooth, g.nip + 0.5
        tape = f'friction="{g.slick} 0.001 0.0001" priority="1"'
        z0, t, e = g.sole
        right, left = a.card_t + e, -e
        b = g.bevel_
        below += [box(right + b, 60, -hy - 1, hy + 1, z0, z0 + t, tape), box(-45, left - b, -hy - 1, hy + 1, z0, z0 + t, tape)]
        if b:
            below += [slab((right + b, z0 + t / 2), (right, z0 + t / 2 + b), hy + 1, t, tape), slab((left - b, z0 + t / 2), (left, z0 + t / 2 + b), hy + 1, t, tape)]
        for y, half in y_:                                              # funnels between the bands of the puller, down to the slit
            below += [slab((back + 0.4, z0 + t + b), (back + 0.4, tip), half, 0.8, y=y), slab((-1.0, z0 + t + b), (-1.0, tip + 3.2), half, 0.8, y=y)]
        cards = "".join(a._card(i, t) for i, t in enumerate(thick))
        axle = '<joint name="tyre"'
        feeder = self.feeds(-12.0, below).replace(axle, f'<geom size="0.0001" contype="0" conaffinity="0"/>{axle}')            # so that every body of the machine has a geom: see `air`
        return a.world("0 0 -9.81", f'<body name="comb"><joint name="comb" type="slide" axis="1 0 0"/>{heavy}{"".join(comb)}</body>'
                       f'<body name="tray"><joint name="tray" type="slide" axis="1 0 0"/><joint name="down" type="slide" axis="0 0 1"/>{heavy}{"".join(tray)}{ends}</body>'
                       f'<body>{feeder}</body>' + cards)

    def run(self) -> "Dealt":
        import mujoco
        g, rng, dt, a = self.g, random.Random(self.seed), self.timestep, self.rig()
        W = a.d.card_z
        thick = [a.card_t + rng.uniform(-1, 1) * a.spread for _ in range(self.n)]
        m = mujoco.MjModel.from_xml_string(self.xml(thick))
        sim = mujoco.MjData(m)
        m.opt.density, m.opt.viscosity = self.air, 1.8e-5 if self.air else 0.0

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)       # noqa: E731
        adr = np.array([m.jnt_qposadr[m.body_jntadr[body(f"c{k}")]] for k in range(self.n)])
        off = W * (a.strips // 2) / a.strips if a.strips > 1 else 0.0
        middle = [body(f"c{k}_{a.strips//2}") for k in range(self.n)] if a.strips > 1 else None
        strips = np.array([[body(f"c{k}" + (f"_{i}" if i else "")) for i in range(a.strips)] for k in range(self.n)])
        machine = ~np.isin(m.geom_bodyid, strips)
        m.geom_fluid[machine], m.geom_fluid[machine, 0] = 0, 1              # the air acts on the cards only
        gets, first, n = [], rng.randrange(4), 0
        self.first = first = first if self.first is None else self.first
        while n < self.n:
            hit = self.pins[len(gets)] if self.pins else rng.random() < self.chance
            gets.append(hit)
            n += hit
        self.due = due = [i for i, x in enumerate(gets) if x]
        tip = random.Random(f"askew{self.seed}")
        plan = [self.pile(first + j) for j in due]
        self.gets = gets = gets + [True] * self.spare
        ahead = 1.0 + rng.random() if self.ahead is None else self.ahead
        L = g.walls[-1]
        x, full = g.eaves[0] + 0.2, {}
        begin = due[self.already] - 1.6 if self.already else -ahead     # with cards in the slots already: a little before the first one that is still to come
        u = begin + g.slots * self.turned((len(gets) - ahead - begin) / g.slots, g.angle(first + begin))
        disc = np.radians(g.angle(first + u))
        car = g.place(disc)
        car0 = float(car[0])
        for k, t in enumerate(thick):
            if k < self.already:
                s, side = plan[k]
                if g.walls[s + (side > 0)] and tip.random() < self.askew:
                    e, lean = full.get((side,), 0.0), math.radians(12)
                    full[side,] = e + t + 0.3
                    c = (side * (g.half_at + g.edge[1] / 2 + 0.2 + (e + t / 2) / math.cos(lean) + (W / 2 - off) * math.sin(lean)) - car0, g.floor_ + 0.3 + (W / 2 + off) * math.cos(lean))
                    sim.qpos[adr[k]:adr[k] + 7] = [c[0] * MM, rng.uniform(-.5, .5) * MM, c[1] * MM, math.cos(side * lean / 2), 0, -math.sin(side * lean / 2), 0]
                    continue
                e = full.get(plan[k], 0.0)
                full[plan[k]] = e + t + 0.02
                wall = g.walls[s + (side > 0)] - side * g.fin / 2       # it leans on this wall, its foot at the rib
                lean = math.asin((g.rib[0] + g.rib[1] + 0.3) / W)
                far = (e + t / 2 + 0.2) / math.cos(lean) + (W / 2 + off) * math.sin(lean) - 2 * off * math.sin(lean)
                c = (wall - side * far - car0, g.floor_ + 0.3 + W / 2 * math.cos(lean) + off * math.cos(lean))
                sim.qpos[adr[k]:adr[k] + 7] = [c[0] * MM, rng.uniform(-.5, .5) * MM, c[1] * MM, math.cos(side * lean / 2), 0, math.sin(side * lean / 2), 0]
                continue
            sim.qpos[adr[k]:adr[k] + 7] = [(x + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM, (self.above + W / 2 + off + rng.uniform(0, 1)) * MM, 1, 0, 0, 0]
            x += t + 0.01
        self.car = car
        acc = np.gradient(np.gradient(car, dt), dt) if len(car) > 2 else np.zeros_like(car)
        spin = u * TAU
        before = due[self.already] if self.already else 0                # with cards in the slots already: what comes before is over, and a full pin holds the gate shut
        lifter = (self.lifted(u, [False] * before + gets[before:]) * (self.out + 0.4) - 0.4 - self.bends) / (g.pivot[1] - g.axle)            # with no full pin it does not touch them
        _, sv = joint("shoe")
        _, gv = joint("lip")
        series = {"comb": -car * MM, "tray": -car * MM, "roller": spin, "puller": spin * g.roller * g.faster / g.puller}
        named = {name: joint(name) for name in series}
        pq, pv = joint("plate")
        fq, fv = joint("lifter")
        (dq, dv), ends = joint("down"), {s: joint(f"end{s}") for s in (-1, 1)}
        chunk, last, record, out, unstable, landed = max(1, round(0.001 / dt)), 0.0, [], {}, False, None
        effort, (rv, pv_) = [], (named["roller"][1], named["puller"][1])
        stop = self.WAIT + len(u) * dt
        end = stop + 0.3 + (self.lift + self.push + 0.5 if self.upto == "deck" else 0)
        back = min(x + 25.0, max(g.bay, x + 14.0))
        smooth = lambda x: (lambda c: c * c * (3 - 2 * c))(min(max(x, 0), 1))              # noqa: E731
        most_push = L - (sum(thick) / 2 + 3)

        def at_(s, i):
            return s[min(max(i, 0), len(s) - 1)]

        def places():
            q = sim.qpos[adr[:, None] + np.arange(7)].copy() if middle is None else np.hstack([sim.xpos[middle], sim.xquat[middle]])
            q[:, :3] /= MM
            return q
        while sim.time < end and not (self.only and len(out) >= self.only):
            work = 0.0
            for _ in range(chunk):
                t = sim.time
                i = int(round((t - self.WAIT) / dt))
                for name, (q, v) in named.items():
                    one, two = at_(series[name], i), at_(series[name], i + 1)
                    sim.qpos[q], sim.qvel[v] = one, (two - one) / dt
                m.opt.gravity[0] = -acc[i] * MM if 0 <= i < len(acc) else 0.0
                m.opt.wind[0] = -(at_(car, i + 1) - at_(car, i)) / dt * MM      # the air stands still with the table, and here the hopper does
                down = lambda t: -(W + 12) * MM * smooth((t - stop - 0.3) / self.lift)            # noqa: E731
                sim.qpos[dq], sim.qvel[dv] = down(t), (down(t + dt) - down(t)) / dt
                shove = lambda t: most_push * MM * smooth((t - stop - 0.4 - self.lift) / self.push)      # noqa: E731
                for s, (q, v) in ends.items():
                    sim.qpos[q], sim.qvel[v] = -s * shove(t), -s * (shove(t + dt) - shove(t)) / dt
                sim.qfrc_applied[sv], sim.qfrc_applied[gv] = self.pinch, -self.press
                sim.qfrc_applied[fv] = -self.brace
                least, then = at_(lifter, i), at_(lifter, i + 1)
                if sim.qpos[fq] < least:
                    sim.qpos[fq], sim.qvel[fv] = least, max(sim.qvel[fv], (then - least) / dt)
                hold = back if t < self.HOLD else back - self.close * (t - self.HOLD)
                sim.qfrc_applied[pv] = -self.band - self.stretch * sim.qpos[pq] / MM
                if sim.qpos[pq] < hold * MM and hold > 0:
                    sim.qpos[pq], sim.qvel[pv] = hold * MM, 0 if t < self.HOLD else -self.close * MM
                elif sim.qpos[pq] < 0:
                    sim.qpos[pq], sim.qvel[pv] = 0, 0
                mujoco.mj_step(m, sim)
                work -= sim.qfrc_constraint[rv] + sim.qfrc_constraint[pv_] * g.roller * g.faster / g.puller
            effort.append(work / chunk)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            i = int(round((sim.time - self.WAIT) / dt))
            q = places()
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                record.append((sim.time, float(at_(car, i)), float(at_(spin, i)), float(sim.qpos[fq]), float(sim.qpos[dq] / MM), sim.qpos[pq] / MM, float(sim.qpos[ends[1][0]] / MM), q.astype(np.float32),
                               *([sim.xpos[strips][:, :, ::2] / MM] if middle else [])))
            for k in np.flatnonzero(q[:, 2] < -W / 2 - 2):
                if k >= self.already:
                    out.setdefault(int(k), float(at_(u, i)))
            if landed is None and sim.time >= stop + 0.25:
                landed = self.sort(q, car[-1])
            last = sim.time
        q = places()
        return Dealt(self.n, plan, out, *(landed or self.sort(q, car[-1])), unstable, self.gather(q, car[-1], sim.qpos[dq] / MM), self.already, self.due, len(u) * dt, record, thick, q, np.array(effort))

    def sort(self, q, car) -> tuple:
        """([card -> (slot, side) or None], [how far the card's top stands out of the comb, mm])"""
        g = self.g
        x, up = q[:, 0] + car, 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
        tx = 2 * (q[:, 4] * q[:, 6] + q[:, 3] * q[:, 5])                 # x of the card's long way up
        a = self.rig()
        off = 0
        top = q[:, 2] + a.d.card_z / 2 * np.abs(up)
        where = []
        for k in range(len(q)):
            s = int(np.searchsorted(g.walls, x[k])) - 1
            ok = 0 <= s < 2 and up[k] > 0.8 and q[k, 2] < g.under - 25
            where.append((s, 1 if x[k] > g.middles[s] else -1) if ok else None)
        return where, [float(t - g.under) for t in top]

    def gather(self, q, car, down) -> dict:
        g = self.g
        nx = 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2)
        lean = np.degrees(np.arccos(np.clip(np.abs(nx), 0, 1)))
        order = [int(k) for k in np.argsort(q[:, 0])]
        return dict(lean=float(lean.max()), high=float((q[:, 2] - down - g.floor_).max() - self.rig().d.card_z / 2), order=order, long=float(np.ptp(q[:, 0])))


@dataclass
class Dealt:
    n: int
    plan: list
    out: dict
    where: list
    proud: list                    # mm that a card stands out of the comb
    unstable: bool
    deck: dict
    already: int
    due: list
    time: float
    record: list = field(repr=False)
    thick: list = field(repr=False)
    last: np.ndarray = field(default=None, repr=False)
    effort: np.ndarray = field(default=None, repr=False)               # Nm: what the roller and the puller need, every millisecond, at the roller's shaft

    @property
    def late(self) -> list:
        return [round(self.out[k] - self.due[k], 2) if k in self.out else None for k in range(self.already, self.n)]

    @property
    def wrong(self) -> list:
        """not in a slot at all"""
        return [k for k, w in enumerate(self.where) if w is None]

    @property
    def astray(self) -> list:
        """in another pile than planned"""
        return [k for k, (w, p) in enumerate(zip(self.where, self.plan)) if w is not None and w != p]

    @property
    def ideal(self) -> list:
        """the deck if every card went where the pins say: pile by pile from the left; in a left one the oldest card is on the left, in a right one on the right"""
        piles = {}
        for k, p in enumerate(self.plan):
            piles.setdefault(p, []).append(k)
        return [k for (_, side), pile in sorted(piles.items()) for k in pile[::-side]]

    @property
    def misplaced(self) -> int:
        """so many cards one would have to take out and put elsewhere, to make the ideal deck of the real one"""
        place, tails = {k: i for i, k in enumerate(self.ideal)}, []
        for k in self.deck["order"]:                                    # the longest run that is in order
            i = bisect_left(tails, place[k])
            tails[i:i + 1] = [place[k]]
        return self.n - len(tails)

    @property
    def tilts(self) -> list:
        """how each card leans: the x of its upper edge less that of its lower edge, as a part of its height"""
        w, a, b, c = self.last[:, 3:7].T
        return list(np.sign(1 - 2 * (a * a + b * b)) * 2 * (a * c + w * b))

    @property
    def high(self) -> list:
        return [k for k, p in enumerate(self.proud) if p > 0]


# ------------------------------------------------------------- on paper
def recorded() -> list:
    """Runs of the drum in the physics engine: the pins that came to the strips' foot, one after the other (glider_print.py --pins)"""
    return json.loads(KEPT.read_text())


def passed(deck: list, gets, first: int) -> list:
    """One pass.  gets(j): does the j-th place get a card?  first: the pile it begins with.  Then the tray is drawn out, and the four piles become one deck."""
    piles, j = {}, 0
    for card in deck:
        while not gets(j):
            j += 1
        piles.setdefault(GliderRig().pile(first + j), []).append(card)
        j += 1
    return [card for (_, side), pile in sorted(piles.items()) for card in pile[::-side]]


def shuffled(passes: int, seed: int, cards: int = 100, runs: list = None, slim: int = 9) -> list:
    rng, deck, runs = random.Random(seed), list(range(cards)), runs or recorded()
    for _ in range(passes):
        run = rng.choice(runs)
        start = rng.randrange(len(run) - 2 * cards)
        deck = passed(deck, lambda j: run[start + j] < slim, rng.randrange(4))              # noqa: B023  a full pin: no card
    return deck


def line(r) -> str:
    late = [x for x in r.late if x is not None]
    return (f"dealt {len(r.out)}/{r.n-r.already}, late max {max(late, default=0)}, not in a slot {r.wrong[:9]}, other pile {r.astray[:12]}, proud {[(k, round(r.proud[k])) for k in r.high][:9]}, misplaced {r.misplaced} | "
            f"lean {r.deck['lean']:.0f} high {r.deck['high']:.1f} long {r.deck['long']:.0f} | {r.time:.1f} s{' UNSTABLE' if r.unstable else ''}")


PLAY = {                           # so far a printed and bought part may be off.  First what the printer and the screws do, mm and degrees ...
    "gate": 0.12, "poke": 0.2, "roller": 0.2, "open": 0.15, "room": 0.15, "nip": 0.3, "lift": 0.2, "ledge": 0.05, "half_at": 0.6, "half_foot": 0.6, "outer": 0.6, "floor_": 0.5, "under": 0.3, "aim": 2.5}
ABOUT = {                          # ... then what springs, rubber, foam, tape and sleeves do, as a part of what is written on the packet
    "band": 0.25, "stretch": 0.25, "press": 0.25, "pinch": 0.25, "brace": 0.3, "cover": 0.2, "rails": 0.3, "drag": 0.4, "bends": 0.5, "plate": 0.2, "lips": 0.3, "tyre": 0.25}
ABOUT_THE_GLIDER = {"slick": 0.3, "cork": 0.2, "holds": 0.2, "heavy": 0.1}
ABOUT_THE_CARDS = {"mu": 0.25, "rubber": 0.2, "mu_print": 0.2}


def as_printed(seed: int, much: float = 1.0) -> dict:
    """One machine as it comes from a printer and a shop, and one hand: every measure and every force is a little off, each by chance.  For GliderRig(**as_printed(3))."""
    rng = random.Random(f"printed {seed}")
    off = lambda by: much * rng.uniform(-by, by)                            # noqa: E731
    g, rig, cards = Glider(), GliderRig(), Rig()
    machine = {k: getattr(g, k) + off(by) for k, by in PLAY.items()} | {k: getattr(g, k) * (1 + off(by)) for k, by in ABOUT_THE_GLIDER.items()}
    return {"g": replace(g, **machine), "seed": seed, "hand": Turn(deal=2.1 + off(0.5), weight=0.5 + off(0.2), firm=80 + off(30)),
            **{k: getattr(rig, k) * (1 + off(by)) for k, by in ABOUT.items()},
            "feeder": {k: getattr(cards, k) * (1 + off(by)) for k, by in ABOUT_THE_CARDS.items()} | {"card_t": 0.58 + off(0.05)}}


if __name__ == "__main__":
    import time
    t = time.time()
    print(line(GliderRig(**eval(f"dict({' '.join(sys.argv[1:])})")).run()), f"({time.time()-t:.0f} s)")
