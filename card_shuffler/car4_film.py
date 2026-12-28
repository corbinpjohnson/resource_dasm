"""A film of version 4 of the car, and its shapes: those of version 3 (car3_film.py), and the box with the marble.

Usage:  python car4_film.py THREE_MIN_JS run.npz [out.mp4]        run.npz is from car4.py
"""

from __future__ import annotations

import math
import sys

import cadquery as cq
import numpy as np

import car2_film
from car2_film import SIDE
from car3_film import settled
from car4 import Car4
from car_film import Shot, film, times
from ring_film import _mesh
from shuttle import _box


def box(g: Car4):
    """The marble's box without lid and pins, in its own frame (marble.py)."""
    b, wall = g.box, 4.0
    out = _box(-5, b.long + 5, -b.half - wall, b.half + wall, -3, 0).union(_box(-4, 0, -b.half, b.half, 0, b.pin_top))
    out = out.union(_box(b.long, b.long + 5, -b.half - wall, b.half + wall, 0, b.lid))
    for s in (-1, 1):
        out = out.union(_box(-5, b.long + 5, *sorted((s * b.half, s * (b.half + wall))), 0, b.lid))
    return out


def pins(g: Car4):
    """The cups, the nails, and the stair in front of the end wall.  One piece with the box, but drawn in another colour."""
    b, out = g.box, None
    post = lambda x, y: cq.Workplane("XY").center(x, y).circle(b.pin).extrude(b.pin_top)                    # noqa: E731
    for face, lo, hi in b.stair:
        if face < b.long:
            step = _box(face, b.long, lo, hi, 0, b.pin_top)
            out = out.union(step) if out else step
    for group in b.groups:
        for x, y in group:
            out = out.union(post(x, y))
        for (x, y), (u, v) in ((p, group[-1]) for p in group[:-1]):
            leg = cq.Workplane("XY").box(math.dist((x, y), (u, v)), 2 * b.pin, b.pin_top, centered=(True, True, False))
            out = out.union(leg.rotate((0, 0, 0), (0, 0, 1), math.degrees(math.atan2(v - y, u - x))).translate(((x + u) / 2, (y + v) / 2, 0)))
    return out.intersect(_box(0, b.long, -b.half, b.half, 0, b.pin_top))


def lid(g: Car4):
    """With the two slots for the arms of the bumper.  They are open at the lower end."""
    b, (at, _, slot) = g.box, g.box.arm
    out = _box(-5, b.long + 5, -b.half - 4, b.half + 4, b.lid, b.lid + 2)
    for s in (-1, 1):
        out = out.cut(_box(-6, b.long - 2, s * at - slot / 2, s * at + slot / 2, b.lid - 1, b.lid + 3))
    return out


def bumper(g: Car4) -> tuple:
    """(the bar and its arms, which are one piece with the car; the soft strip), in the frame of the car."""
    b, (at, wide, _), face, up = g.box, g.box.arm, g.face, g.box_floor
    low, high = up + b.pin_top + b.under, up + b.lid - 0.5
    bar = _box(face - 26, face - 20, 1 - b.half, b.half - 1, low, high)
    for s in (-1, 1):
        y = s * at - wide / 2, s * at + wide / 2
        bar = bar.union(_box(face - 26, face - 20, *y, low, 5)).union(_box(g.bay + 11, face - 20, *y, -3, 5))
    return bar, _box(face - 20, face, 1 - b.half, b.half - 1, low, high)


def solids(g: Car4 = Car4()) -> dict:
    out, place = car2_film.solids(g), (g.box_at, 0, g.box_floor)
    bar, soft = bumper(g)
    out.update({"box": (box(g).translate(place), "#2f7d78", False), "pins": (pins(g).translate(place), "#f4ead2", False), "lid": (lid(g).translate(place), "#9fb4c4", True), "bar": (bar, "#8a6fb8", False),
                "soft": (soft, "#22282e", True), "marble": (cq.Workplane("XY").sphere(g.box.r), "#d43f8d", False)})
    return out


def shapes(g: Car4 = Car4(), n: int = 100) -> dict:
    return {k: (_mesh(solid), colour, glass) for k, (solid, colour, glass) in solids(g).items()}


def placed(g: Car4, now: dict, away: float) -> dict:
    up, still = now["top"] + away, None
    out = car2_film.placed(g, now, away)
    out.update({"box": ((0, 0, up), still), "pins": ((0, 0, up), still), "lid": ((0, 0, up), still), "bar": ((now["car"], 0, up), still), "soft": ((now["car"], 0, up), still),
                "marble": ((now["marble_x"], now["marble_y"], now["marble_z"] + up), still)})
    return out


def storyboard(run) -> list:
    rolls, done, end = times(run)
    t, car = run["t"], run["car"]
    turns = t[1:][(np.diff(car) < -1e-3) & (t[1:] > rolls)]
    back = float(turns[0])                                                  # the hand turns round for the first time
    rest = min(end, settled(run) + 0.1)
    wide, low = (120, 0, -36), (70, 0, -80)
    near = (Car4().box_at + 40, 0, -12)
    return [
        Shot(0, rolls, 2.5, "1. Drop the whole deck into the car", wide, 700, -72, 14, above=120),
        Shot(back - 0.62, back + 0.55, 12, "2. Push until it stops. The marble decides where that is (slow motion)", near, 270, -58, 62, clear=0.08),
        Shot(rolls, done, (done - rolls) * 1.6, "Each time, the marble decides where the car stops (a little slower than real)", near, 330, -62, 58, clear=0.08),
        Shot(rolls, done, done - rolls, f"At full speed: 100 cards in {done - rolls:.1f} seconds", wide, 700, -72, 14),
        Shot(done, rest, rest - done, "3. Lift off the top: one deck", low, 660, -68, 24, away=150),
        Shot(rest, rest, 4, "The colours show the old order", (-5, 0, -122), 330, -58, 30, away=150),
    ]


if __name__ == "__main__":
    three, run, out = [*sys.argv[1:], "car4.mp4"][:3]
    run = np.load(run)
    if not run["clean"]:
        sys.exit("this run did not turn one deck into one deck: not a fair film")
    run = dict(run)
    print(film(three, run, out, g=Car4(), shapes=shapes, placed=placed, shots=storyboard(run)), "pictures")
