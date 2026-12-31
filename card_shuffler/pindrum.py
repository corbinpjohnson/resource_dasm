"""The chance in version 6: a drum with 12 notches, and 20 loose pins in it, like a tombola.

The drum turns with the wheel, one notch for each slot.  At the bottom a pin falls into every notch and is carried up past a lever.
14 pins are full: they push the lever, the feeder opens, and that slot gets a card.  6 have a waist, the lever does not feel them, and that slot stays empty.
Which pin falls into which notch is chance, and it is another one every time.  No pin in the notch: no card, so nothing can go wrong then.

    Drum, comes_up()        the drum in the physics engine: the pins that pass the lever, one after the other
    recorded()              some of those runs, kept in pins.json
    wheeled()               decks that such pins have shuffled

Usage:  python pindrum.py             how well the wheel mixes, against a riffle machine
        python pindrum.py --record    runs the drum again and writes pins.json (some minutes)
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from randomness import shared
from rival import cranked

MM, TAU = 1e-3, 2 * math.pi
KEPT = Path(__file__).with_name("pins.json")
WAIST = 1.1                        # mm: the radius of a slim pin where the lever is


@dataclass(frozen=True)
class Drum:
    notches: int = 12
    pins: int = 20
    slim: int = 6                  # of them: these mean "no card"
    r: float = 44.0                # mm, inside
    deep: float = 5.0              # the notches ...
    wide: float = 7.6              # ... for pins of 6 mm
    pin: float = 6.0
    mass: float = 0.0006           # kg, of one
    feel: float = -10.0            # degrees: there is the lever
    speed: float = 1.3             # turns a second ...
    jitter: float = 0.08           # ... of a hand
    friction: float = 0.3
    timestep: float = 1e-4
    sway: float = 0.0              # mm: it rides on something that shakes so far to both sides (version 7: the hopper) ...
    wave: tuple = ()                      # mm: ... not quite like a pendulum (`Glider.place`) ...
    each: int = 4                  # ... once while so many notches go by
    foot: tuple = ()               # ((x, z), ...) from the drum's axle: the lever's foot from the side, as it is with no full pin on it.  Then it is part of the model (version 7) ...
    shaft: tuple = (12.0, -19.05)  # ... it turns about this shaft ...
    stem: tuple = ()               # ... and hangs on a round stem, (x, z, radius), that all pins can touch
    spring: float = 0.03           # Nm: holds the lever back
    guide: tuple = ()              # degrees, from and to: inside the drum a wall stands still there.  It keeps the pins in their notches, and sweeps off those that lie on others


def _xml(g: Drum) -> str:
    P = lambda r, a: (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))      # noqa: E731
    step, half, parts = 360 / g.notches, math.degrees(g.wide / 2 / g.r), []

    def plate(p, q, t):
        long_, tilt = math.dist(p, q), math.atan2(q[1] - p[1], q[0] - p[0])
        parts.append(f'<geom type="box" pos="{(p[0]+q[0])/2*MM} 0 {(p[1]+q[1])/2*MM}" size="{long_/2*MM} .006 {t/2*MM}" euler="0 {-tilt} 0"/>')
    for i in range(g.notches):
        a = (i + 0.5) * step
        bottom = (g.r + g.deep + 1) / (math.cos(math.radians(half * 1.3)) if g.foot else 1)
        plate(P(bottom, a - half * 1.3), P(bottom, a + half * 1.3), 2)                   # the floor of the notch, its two sides ...
        for s in (-1, 1):
            plate(P(g.r + g.deep + 1.5, a + s * (half + 0.7)), P(g.r + 0.5, a + s * (half + 0.7)), 1.4)
        b0, b1 = a + half, a + step - half
        for j in range(5):                                              # ... and the drum up to the next one
            plate(P(g.r + 2.5, b0 + (b1 - b0) * j / 5), P(g.r + 2.5, b0 + (b1 - b0) * (j + 1) / 5), 5)
        for j in range(4):
            plate(P(g.r + g.deep + 5.3, (i + j / 4) * step - 1), P(g.r + g.deep + 5.3, (i + (j + 1) / 4) * step + 1), 10)
    lever = ""
    if g.foot:
        drum = parts[:]
        parts.clear()
        cx, cz = (sum(v) / len(g.foot) for v in zip(*g.foot))
        for p, q in zip(g.foot, (*g.foot[1:], g.foot[0])):              # its outline, 1 mm thick, inwards
            out = (q[1] - p[1], p[0] - q[0])
            k = (0.5 if (out[0] * (cx - p[0]) + out[1] * (cz - p[1])) > 0 else -0.5) / math.hypot(*out)
            plate((p[0] + k * out[0], p[1] + k * out[1]), (q[0] + k * out[0], q[1] + k * out[1]), 1)
        shape, parts = "".join(parts).replace("<geom ", '<geom contype="4" conaffinity="0" '), drum
        x, z, r_ = g.stem
        shape += f'<geom type="cylinder" pos="{x*MM} 0 {z*MM}" size="{r_*MM} .006" euler="{math.pi/2} 0 0" contype="2" conaffinity="0"/>'
        at = f'{g.shaft[0]*MM} 0 {g.shaft[1]*MM}'
        lever = (f'<body name="lever"><joint name="lever" type="hinge" axis="0 -1 0" pos="{at}" range="0 .3" limited="true" armature="3e-6" solreflimit="-500000 -1000"/>'
                 f'<inertial pos="{at}" mass=".006" diaginertia="3e-6 3e-6 3e-6"/>{shape}</body>')
    waist = lambda i: f'<geom type="cylinder" size="{WAIST*MM} .004" euler="{math.pi/2} 0 0" mass="0" contype="0" conaffinity="4"/>' if g.foot and i < g.slim else ""        # noqa: E731
    pins = "".join(f'<body name="p{i}"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 0 1"/><joint type="hinge" axis="0 1 0"/>'
                   f'<geom type="cylinder" size="{g.pin/2*MM} .005" euler="{math.pi/2} 0 0" mass="{g.mass}" contype="1" conaffinity="{7 if g.foot and i >= g.slim else 3}"/>{waist(i)}</body>' for i in range(g.pins))
    wall = parts[:0]
    if g.guide:
        a0, a1, r, drum = *g.guide, g.r - 1.0, parts[:]
        parts.clear()
        n = max(1, round((a1 - a0) / 8))
        for i in range(n):
            plate(P(r, a0 + (a1 - a0) * i / n), P(r, a0 + (a1 - a0) * (i + 1) / n), 1)
        wall, parts = parts, drum
    return (f'<mujoco><compiler angle="radian"/><option timestep="{g.timestep}" cone="elliptic"/><default><geom solref="{"-6000000 -3000" if g.foot else "-1500000 -1500"}" friction="{g.friction} .001 .0001" contype="2" conaffinity="1"/></default>'
            f'<worldbody><body name="drum"><joint name="drum" type="hinge" axis="0 -1 0"/><inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>{"".join(parts)}</body>{"".join(wall)}{lever}{pins}</worldbody></mujoco>')


def _beside_the_foot(g: Drum, rng) -> list:
    """Places for the pins at the start, where the lever is not: one in each notch, and the others anywhere inside."""
    r, half = g.r + g.deep - g.pin / 2 - 0.1, g.pin / 2 + 0.1

    def free(p):
        if math.dist(p, g.stem[:2]) < half + g.stem[2]:
            return False
        inside = False
        for a, b in zip(g.foot, (*g.foot[1:], g.foot[0])):
            t = min(1, max(0, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / math.dist(a, b) ** 2))
            if math.dist(p, (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))) < half:
                return False
            inside ^= (a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1])
        return not inside
    notch = [(r * math.cos(a), r * math.sin(a)) for a in (np.arange(g.notches) + 0.5) * TAU / g.notches]
    for _ in range(2000):
        out = [p for p in notch if free(p)]
        for _ in range(4000):
            p = tuple(rng.uniform(-g.r, g.r, 2))
            if math.hypot(*p) < g.r - half and free(p) and all(math.dist(p, q) > 2 * half for q in out):
                out.append(p)
            if len(out) == g.pins:
                return out
    raise ValueError("the pins do not fit beside the lever")


def turned(turns: float, seed: int = 0, g: Drum = Drum(), back: float = 0.0) -> np.ndarray:
    """The angle of the drum at every time step, for an unsteady hand: so many turns forward, a rest, and so many back."""
    rng, dt = np.random.default_rng(seed), g.timestep
    size, often, begins = rng.uniform(0.5, 1.5, 3) * g.jitter / 1.7, rng.uniform(0.3, 3, 3), rng.uniform(0, TAU, 3)

    def way(far, speed):
        t = np.arange(round((far / speed * 1.3 + 0.5) / dt)) * dt
        v = speed * (1 + (size[:, None] * np.sin(TAU * often[:, None] * t + begins[:, None])).sum(0)) * np.minimum(t / 0.3, 1)
        x = np.cumsum(v) * dt
        return x[:np.searchsorted(x, far)]
    out = way(turns, g.speed)
    if back:
        out = np.concatenate([out, np.full(round(0.3 / dt), out[-1]), out[-1] - way(back, g.speed / 2), np.full(round(0.3 / dt), out[-1] - back)])
    return out * TAU


def run(path: np.ndarray, seed: int = 0, g: Drum = Drum(), watch_every: float = 0.0, lever_: list = None) -> tuple:
    """The drum turns like that.  ([(step, notch, the pin in it or -1) whenever a notch goes by the lever], where the pins are, every so many s)
    lever_: a list that gets the angle of the lever at every step, in degrees; the slim pins are the first ones."""
    import mujoco
    rng, m = np.random.default_rng(1000 + seed), mujoco.MjModel.from_xml_string(_xml(g))
    sim, step, k = mujoco.MjData(m), TAU / g.notches, 0
    q = np.array([m.jnt_qposadr[m.body_jntadr[m.body(f"p{i}").id]] for i in range(g.pins)])
    places = []
    for ring in range(3):                                               # a heap at the bottom
        r = g.r - g.pin / 2 - 0.6 - ring * (g.pin + 0.4)
        if r > g.pin:
            places += [(r * math.cos(a), r * math.sin(a)) for a in np.radians(np.arange(225, 315, math.degrees((g.pin + 0.5) / r)))]
    if len(places) < g.pins:                                            # a small drum: one pin in each notch, the others in the middle
        r = g.r + g.deep - g.pin / 2 - 0.1
        places = [(r * math.cos(a), r * math.sin(a)) for a in (np.arange(g.notches) + 0.5) * step]
        r = g.r - g.pin / 2 - (1.6 if g.guide else 0.2)
        while r > g.pin / 2 or r > 0 and len(places) < g.pins:
            round_ = max(1, int(math.pi / math.asin(min(1, (g.pin / 2 + 0.05) / r)))) if r > g.pin / 2 + 0.05 else 1
            places += [(r * math.cos(TAU * i / round_), r * math.sin(TAU * i / round_)) if round_ > 1 else (0.0, 0.0) for i in range(round_)]
            r -= g.pin + 0.1
    if g.foot:
        places = _beside_the_foot(g, rng)
    for k, i in enumerate(rng.permutation(g.pins)):
        sim.qpos[q[i]], sim.qpos[q[i] + 1] = places[k][0] * MM, places[k][1] * MM
    out, seen, lever, every = [], [], math.radians(g.feel), max(1, round(watch_every / g.timestep))
    shaken = np.zeros(len(path))
    if g.sway:
        turn = path * g.notches / g.each + rng.uniform(0, TAU)
        way = MM * (sum(w * np.sin(turn) ** (2 * i + 1) for i, w in enumerate(g.wave)) - g.sway * np.cos(turn))
        shaken = np.gradient(np.gradient(way, g.timestep), g.timestep)
    for t, (was, now) in enumerate(zip(path, path[1:])):
        if watch_every and t % every == 0:
            seen.append(np.column_stack([sim.qpos[q], sim.qpos[q + 1]]) / MM)
        m.opt.gravity[0] = -shaken[t]
        sim.qpos[0], sim.qvel[0] = was, (now - was) / g.timestep
        if g.foot:
            sim.qfrc_applied[1] = -g.spring
        mujoco.mj_step(m, sim)
        if lever_ is not None:
            lever_.append(math.degrees(sim.qpos[1]))
        for c in range(g.notches) if now != was else ():
            a = (c + 0.5) * step - lever
            if math.floor((now + a) / TAU) != math.floor((was + a) / TAU):
                out.append((t, c, at_lever(sim.qpos[q] / MM, sim.qpos[q + 1] / MM, g)))
    return out, seen


def at_lever(x, z, g: Drum = Drum(), reach: float = 0.0) -> int:
    """The pin that is in a notch at the lever, or up to `reach` degrees from it."""
    r, off = np.hypot(x, z), np.degrees(np.abs((np.arctan2(z, x) - math.radians(g.feel) + math.pi) % TAU - math.pi))
    there = np.flatnonzero((off < reach + math.degrees(g.wide * 0.7 / g.r)) & (r > g.r - g.pin * 0.7))
    return int(there[np.argmax(r[there])]) if len(there) else -1


def comes_up(turns: float, seed: int = 0, g: Drum = Drum()) -> list:
    """The pin that is in the notch at the lever, for every notch that goes by; -1: none."""
    return [pin for _, _, pin in run(turned(turns, seed, g), seed, g)[0]]


def recorded() -> list:
    return json.loads(KEPT.read_text())


# ------------------------------------------------------------- on paper
def says_no(run: list, rng: random.Random, g: Drum = Drum()):
    """slot -> does it stay empty?  From somewhere in a run, and any pins can be the slim ones."""
    first, slim = rng.randrange(len(run) - 250), {-1, *rng.sample(range(g.pins), g.slim)}
    return lambda s: run[(first + s) % len(run)] in slim


def dealt(deck: list, no, first: int, slots: int = 12) -> list:
    """One pass: a card into every slot that does not stay empty; then the slots fall into the tray, one after the other."""
    piles, s = [[] for _ in range(slots)], 0
    for card in deck:
        while no(s):
            s += 1
        piles[s % slots].append(card)
        s += 1
    return [card for i in range(slots) for card in piles[(first + i) % slots]]


def wheeled(passes: int, seed: int, cards: int = 100, runs: list = None, g: Drum = Drum()) -> list:
    rng, deck = random.Random(seed), list(range(cards))
    runs = runs or recorded()
    for _ in range(passes):
        deck = dealt(deck, says_no(rng.choice(runs), rng, g), rng.randrange(g.notches), g.notches)
    return deck


def measures(decks: list) -> tuple:
    """(neighbours that two shuffles of the same deck have in common, old neighbours that still are neighbours, how often the best guess of the next card is right)"""
    old = list(range(len(decks[0])))
    nxt = defaultdict(Counter)
    for d in decks:
        for a, b in zip(d, d[1:]):
            nxt[a][b] += 1
    return (float(np.mean([shared(a, b) for a, b in zip(decks[::2], decks[1::2])])), float(np.mean([shared(old, d) for d in decks])),
            float(np.mean([c.most_common(1)[0][1] / sum(c.values()) for c in nxt.values()])))


def main() -> None:
    n, runs = 400, recorded()
    row = lambda name, decks: print(f"{name:28s}" + "{:18.1f}{:18.1f}{:17.0%}".format(*measures(decks)))       # noqa: E731
    print(f"{'100 cards, ' + str(n) + ' shuffles':28s}{'two have in common':>18s}{'old neighbours':>18s}{'next card known':>17s}")
    for p in (1, 2, 3, 5, 7):
        row(f"riffle machine, {p} passes", [cranked(p, r) for r in range(n)])
    for p in (1, 2, 3):
        row(f"the wheel, {p} passes", [wheeled(p, r, runs=runs) for r in range(n)])
    row("pure chance", [random.Random(r).sample(range(100), 100) for r in range(n)])


if __name__ == "__main__":
    if "--record" in sys.argv:
        from multiprocessing import Pool
        with Pool() as pool:
            KEPT.write_text(json.dumps([r[24:] for r in pool.starmap(comes_up, [(62, s, Drum(speed=v)) for s in range(4) for v in (1.0, 1.3)])]))
    main()
