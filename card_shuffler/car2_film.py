"""A film of version 2 of the car, and its shapes.

The cards are where the physics put them (car2.py).  The shapes have the simulated sizes, and test_shuffler.py checks that
none of them runs into another while the car moves.  They are not ready to print: no snap fits, no bearings, and the
springy tongues inside the pinions' hubs are not drawn.

Usage:  python car2_film.py THREE_MIN_JS run.npz [out.mp4]        run.npz is from car2.py
"""

from __future__ import annotations

import math
import sys

import numpy as np

from car2 import Car2, CarRig2
from car_film import Shot, film, times
from dealer_film import _rod
from ring_film import _mesh, about
from shuttle import _box, _prism_x, _prism_y

TEETH = 8                          # of a pinion.  Its round is one slot: 24 mm, so the teeth of the racks are 3 mm apart (4 mm in car3.py)
LOW, HIGH = 0.95, 1.2              # mm: a tooth goes so far beyond the pitch line, and the gap between two so far below it.  For teeth 3 mm apart: see _tooth
SIDE = Car2().d.card_y / 2 + 1       # mm, half the room for the cards.  They lie on their long edges
NEAR, FAR = -1, 1                  # the pinion on top of its rack is on this side, the one under its rack on the other


def _side(s, x0, x1, y0, y1, z0, z1):
    """A box on one side of the machine, y0 to y1 from its middle."""
    return _box(x0, x1, *sorted((s * y0, s * y1)), z0, z1)


def reach(g: Car2) -> tuple:
    """The rails go from here to here, mm."""
    return g.home - g.roller - 8, getattr(g, "far", g.ends[1] + g.bay + 14)


def table(g: Car2, across: float, up: float = 0.0) -> tuple:
    """A point (x, z) of the machine's leaning frame, given level: so far to the right, so far above the table."""
    a = math.radians(g.lean)
    low = -34 * math.sin(a) + (g.floor - 12) * math.cos(a) + up
    return across * math.cos(a) + low * math.sin(a), -across * math.sin(a) + low * math.cos(a)


def _tooth(g: Car2) -> tuple:
    """(how much bigger than teeth 3 mm apart, how far it goes beyond the pitch line, how deep the gap is)"""
    k = 2 * math.pi * g.pinion / TEETH / 3
    return k, LOW * k, HIGH * k


def _pinion(s, g: Car2 = Car2()):
    """With its hub, which holds the tongue.  The middle of a gap points straight down, and that of another straight up."""
    r, step, out, (k, LOW, HIGH) = g.pinion, 2 * math.pi / TEETH, [], _tooth(g)
    for i in range(TEETH):
        for off, rad in ((-0.36, r - HIGH), (-0.27, r - 0.3 * k), (-0.09, r + LOW), (0.09, r + LOW), (0.27, r - 0.3 * k), (0.36, r - HIGH)):
            a = (i + 0.5 + off * 0.8) * step
            out.append((rad * math.cos(a), rad * math.sin(a)))
    hub = _rod(6.5, *sorted((s * (SIDE + 3.8), s * (SIDE + 6.8)))).cut(_box(4.2, 8, -80, 80, -1, 1))              # a mark, so that one sees it turn
    return _prism_y(out, *sorted((s * (SIDE + 6.8), s * (SIDE + 11.4)))).union(hub).cut(_rod(1.6, -80, 80))


def _teeth(g: Car2, s, way):
    """The rack on side s; its teeth point up (way 1) or down (way -1).  Before its first tooth there is a smooth strip:
    the pinion slides along it on the tips of two teeth, and cannot turn."""
    k, LOW, HIGH = _tooth(g)
    start, step, line = (g.rack if way > 0 else g.rack_down) - g.roller, 3 * k, g.axle - way * g.pinion
    low, high = line - way * HIGH, line + way * LOW * 0.8
    smooth = g.axle - way * ((g.pinion + LOW) * math.cos(0.856 * math.pi / TEETH) + 0.05)
    p = [(reach(g)[0], low - way * 2), (reach(g)[0], smooth), (start + 0.2, smooth), (start + 0.3, low)]
    for i in range(1, 2 + int((g.ends[1] + 12 - g.roller - start) / step)):
        x = start + i * step
        p += [(x - 1.05 * k, low), (x - 0.25 * k, high), (x + 0.25 * k, high), (x + 1.05 * k, low)]
    p.append((x + 1.05 * k, low - way * 2))
    return _prism_y(p, *sorted((s * (SIDE + 7), s * (SIDE + 11.8))))


def solids(g: Car2 = Car2()) -> dict:
    """name -> (solid, colour, may be seen through), in the machine's frame, before anything has moved."""
    W, f, F, S = g.width, g.fin / 2, g.floor, SIDE
    red, dark, blue, teal, orange, violet, green, brown = "#c65a45", "#3b4a57", "#4a78b5", "#2f7d78", "#f0a030", "#8a6fb8", "#3f9b4f", "#b8741a"
    # 1. the car: a box without a bottom in front, and two runners.  No wheels
    long, nose, HIGH = g.bay + 10, -g.roller - 5, _tooth(g)[2]
    foot, face = g.axle + g.foot, -g.proud                                       # the wall in front of the deck is thin at its foot, or the roller scrapes it
    front = _prism_y([(face, foot), (face, 73), (face - 1.7, 73), (face - 1.7, foot + 2.5), (face - 0.7, foot)], -S, S)
    car = _box(g.gate, long, -S, S, -3, 0).union(front).union(_box(long, long + 3, -S, S, -3, 73))
    for s in (NEAR, FAR):
        y = sorted((s * S, s * (S + 3)))
        wall = _prism_y([(nose, -24), (16, -24), (16, -6), (long + 3, -6), (long + 3, 73), (-2.1, 73), (nose, 26)], *y)
        wall = wall.cut(_side(s, CarRig2.STOP, long - 2, S - 1, S + 4, 43, 51)).cut(_rod(3.2, -80, 80, -g.roller, g.axle))
        car = car.union(wall).union(_side(s, nose, long + 3, S + 3, S + 6, -6, -3)).union(_side(s, -6, -3, S + 2, S + 7, 45, 49))
    # 2. the roller, and 3., 4. the pinions on its shaft
    k, R = 28, g.roller
    rim = [(b, R - (g.proud + 0.2) * max(1 - b * R / g.ease, 0)) for b in (2 * math.pi * g.part / g.arcs * i / k for i in range(k + 1))]
    pick = _prism_y([(0, 0)] + [(r * math.cos(b), -r * math.sin(b)) for b, r in rim], -g.grip / 2, g.grip / 2)
    for i in range(1, g.arcs):
        pick = pick.union(pick.rotate((0, 0, 0), (0, 1, 0), 360 * i / g.arcs))
    pick = pick.union(_rod(8, -g.grip / 2, g.grip / 2)).union(_rod(1.5, -S - 11.6, S + 11.6)).union(_rod(3, -S - 3, S + 3))
    # 5. the plate behind the deck.  Its ears reach out through the walls of the car
    plate = _box(0, 6, -S + 0.5, S - 0.5, *(2, 64))
    for s in (NEAR, FAR):
        plate = plate.union(_side(s, 0, 6, S - 1, S + 19, 44.5, 49.5))
    # the top: slots, rails, racks, shelf, posts.  One piece, it does not move until it is lifted off
    top = None
    for i in range(g.slots + 1):
        x = i * g.pitch
        p = _box(x - f, x + f, -S, S, F + 0.5, g.top)
        if i < g.slots:
            q = x + g.pitch - f - g.mouth
            p = p.union(_prism_y([(x - f, g.top), (q, g.roof_foot), (q - 0.5, g.roof_foot - 1.4), (x - f, g.top - 1.9)], -S, S))
        top = p if top is None else top.union(p)
    (x0, x1), rails = reach(g), None
    for s in (NEAR, FAR):
        shelf = _side(s, g.home - 12, g.rack + 1.5, g.grip / 2 + 1.5, S, -6, -3.4).union(_side(s, g.home - 12, g.rack + 1.5, S - 3, S, -44, -6))
        rail = _side(s, x0, x1, S, S + 15, -46, -42).union(_side(s, x0, x1, S + 3.5, S + 6.9, -46, -6)).union(shelf)
        rail = rail.union(_side(s, g.post - 5, g.post, S + 12, S + 19, -46, 52))                          # the post
        wide, deep = getattr(g, "flare", (0, 0))
        if deep:                                                              # the walls of the slots lean outward at the top
            lip = _side(s, -f, W + f, S, S + 4.5, g.top - deep - 2, g.top)
            slope = [(S - 1, g.top + 1), (S + wide, g.top + 1), (S + wide, g.top), (S, g.top - deep), (S - 1, g.top - deep)]
            lip = lip.cut(_prism_x([(s * y, z) for y, z in slope], -f - 1, W + f + 1))
            rail = rail.cut(_side(s, -f, W + f, S - 0.01, S + wide, -46.1, -41.9)).union(lip)
        if s == NEAR:
            rail = rail.union(_side(s, x0, x1, S + 7, S + 12, -46, g.axle - g.pinion - HIGH - 2))
        else:
            rail = rail.union(_side(s, x0, x1, S + 12, S + 15, -46, 16)).union(_side(s, x0, x1, S + 7, S + 12, g.axle + g.pinion + HIGH + 2, 17.5))
        for i in range(6):                                                    # an open frame on legs
            a = x0 + 6 + i * (x1 - x0 - 6) / 6
            if a > g.rack or a + 40 < g.home - 12:
                rail = rail.cut(_side(s, a, a + (x1 - x0 - 6) / 6 - 6, S - 2, S + 20, -42, -16))
        rails = rail if rails is None else rails.union(rail)
    racks = _teeth(g, NEAR, 1).union(_teeth(g, FAR, -1))
    tray = _box(-6, W + 6, -S - 4, S + 4, F - 3, F).union(_box(-6, -3, -S - 4, S + 4, F, g.roof_foot - 1)).union(_box(W + 3, W + 6, -S - 4, S + 4, F, g.roof_foot - 1))
    tray = tray.union(_box(-6, W + 6, S + 1, S + 4, F, g.roof_foot - 1)).union(_box(-6, W + 6, -S - 4, -S - 1, F, F + 14))
    # the stand reaches far to the front, or the machine would tip over when the deck is dropped in
    foot = lambda x: table(g, (x + 34) * math.cos(math.radians(g.lean)) + _across(g, -34))                      # noqa: E731
    base = _prism_y([table(g, toe(g)), foot(W + 12), (W + 12, F - 4), (-34, F - 4), table(g, toe(g), 8)], -S - 7, S + 7)
    return {"car": (car, violet, True), "pick": (pick, red, False), "up": (_pinion(NEAR, g), green, False), "down": (_pinion(FAR, g), green, False),
            "plate": (plate, dark, False), "band": (_side(NEAR, 0, 1, S + 4, S + 5, 45, 49).union(_side(FAR, 0, 1, S + 4, S + 5, 45, 49)), "#d8b23a", False),
            "top": (top, orange, False), "rails": (rails, orange, True), "racks": (racks, brown, False),
            "tray": (tray, blue, False), "base": (base, teal, False)}


def _across(g: Car2, x: float) -> float:
    """How far to the right (level, mm) the underside of the stand is at x of the leaning frame."""
    a = math.radians(g.lean)
    low = -34 * math.sin(a) + (g.floor - 12) * math.cos(a)
    return (x - low * math.sin(a)) / math.cos(a)


def toe(g: Car2) -> float:
    """The front end of the stand, level: right under the front of the parked car."""
    a = math.radians(g.lean)
    return (g.home - g.roller - 5) * math.cos(a) - 40 * math.sin(a)


def shapes(g: Car2 = Car2(), n: int = 100) -> dict:
    return {k: (_mesh(solid), colour, glass) for k, (solid, colour, glass) in solids(g).items()}


def placed(g: Car2, now: dict, away: float) -> dict:
    """Where every part is, in the machine's frame: name -> (move, turn)."""
    up, x, still = now["top"] + away, now["car"], ((0, 0, 0), None)
    shaft = x - g.roller, 0, g.axle + up
    return {"base": still, "tray": still, "top": ((0, 0, up), None), "rails": ((0, 0, up), None), "racks": ((0, 0, up), None), "car": ((x, 0, up), None),
            "pick": (shaft, about("y", 2 * math.pi * now["turned"] / g.arcs)),
            "up": (shaft, about("y", (max(x, g.rack) - g.rack) / g.pinion)),
            "down": (shaft, about("y", -(max(x, g.rack_down) - g.rack_down) / g.pinion)),
            "plate": ((x + now["weight"], 0, up), None), "band": ((x - 4.5, 0, up), np.diag([now["weight"] + 5, 1, 1]))}


def storyboard(run) -> list:
    rolls, done, end = times(run)
    t, car = run["t"], run["car"]
    back = float(t[np.flatnonzero((np.diff(car) < -1e-3) & (t[1:] > rolls))[0]])        # it turns round for the first time
    wide, low = (100, 0, -28), (70, 0, -70)
    return [
        Shot(0, rolls, 4, "1. Drop the whole deck into the car", wide, 630, -72, 14, above=120),
        Shot(rolls, rolls + 1.05, 13, "2. Push it uphill: the roller puts one card into every slot (slow motion)", (8, 0, -12), 250, -80, 8, rides=True, clear=0.12),
        Shot(back - 0.12, back + 0.6, 10, "Downhill the other pinion takes over, under its rack (slow motion)", (8, 0, -12), 250, 78, 8, rides=True, clear=0.12),
        Shot(rolls, done, done - rolls, f"The whole deck at full speed: {done - rolls:.0f} seconds, to and fro", wide, 630, -72, 14),
        Shot(done, end, 5, "3. Lift off the top. The cards slide together by themselves", low, 600, -68, 24, away=150),
        Shot(end, end, 5.5, "One deck again. The colours show the old order", (-5, 0, -110), 320, -58, 30, away=150),
    ]


if __name__ == "__main__":
    three, run, out = [*sys.argv[1:], "car2.mp4"][:3]
    run = np.load(run)
    if not run["clean"]:
        sys.exit("this run did not turn one deck into one deck: not a fair film")
    print(film(three, run, out, g=Car2(), shapes=shapes, placed=placed, shots=storyboard(run)), "pictures")
