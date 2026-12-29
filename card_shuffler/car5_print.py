"""The parts of version 5, reshaped so that each lies flat on the bed of a 256 mm printer and needs next to no support.

They keep every surface that the cards, the car and the pinions touch.  Still missing: the joints between the pieces, and play in the bearings.

Usage:  python car5_print.py DIR           writes one STL for each piece, lying as it is printed
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq

import car4_film
from car2_film import FAR, NEAR, SIDE as S, _side, _teeth, _tooth, reach
from car5 import Car5
from dealer_film import _rod
from shuttle import _box, _prism_x

X, Y = (1, 0, 0), (0, 1, 0)
PAD = 3.0                          # mm of dead foam on the floor of the tray
BED = 256.0


@dataclass(frozen=True)
class Piece:
    solid: cq.Workplane            # where it sits in the machine
    down: tuple = ()               # how it is turned to lie on the bed: (axis, degrees)
    many: int = 1

    @property
    def lying(self) -> cq.Workplane:
        w = self.solid
        if self.down:
            w = w.rotate((0, 0, 0), *self.down)
        b = cq.Compound.makeCompound(w.vals()).BoundingBox()
        return w.translate((-(b.xmin + b.xmax) / 2, -(b.ymin + b.ymax) / 2, -b.zmin))

    @property
    def room(self) -> float:
        """The side of the square bed that it needs, lying straight or at 45 degrees."""
        b = cq.Compound.makeCompound(self.lying.vals()).BoundingBox()
        return min(max(b.xlen, b.ylen), (b.xlen + b.ylen) / math.sqrt(2))


def rail(g: Car5, s: int) -> cq.Workplane:
    """One side: the car's runner slides on its upper edge.  Its outer face is flat, and everything else stands on that when it is printed."""
    (x0, x1), high, out = reach(g), _tooth(g)[2], S + (12 if s == NEAR else 15)
    if s == NEAR:
        w = _side(s, x0, x1, S + 7, out, -46, g.axle - g.pinion - high - 2)
    else:
        w = _side(s, x0, x1, S + 12, out, -46, 17.5).union(_side(s, x0, x1, S + 7, S + 12, g.axle + g.pinion + high + 2, 17.5))
    w = w.union(_side(s, x0, x1, S + 3.5, S + 12, -46, -6)).union(_teeth(g, s, 1 if s == NEAR else -1))
    w = w.union(_side(s, x0, x1, S + 4.8, S + 12, -46, -42))
    step = (x1 - x0 - 6) / 6
    for i in range(6):                                                      # windows
        w = w.cut(_side(s, x0 + 6 + i * step, x0 + (i + 1) * step, S, S + 20, -42, -16))
    return w


def slots(g: Car5) -> cq.Workplane:
    """All the slots in one piece, with the walls beside them.  Printed on its head, so that the roofs need no support."""
    f, (wide, deep), foot = g.fin / 2, g.flare, 2 * 0.42
    w = car4_film.solids(g)["top"][0]
    for s in (NEAR, FAR):
        w = w.union(_side(s, -f, g.width + f, S, S + foot, g.floor - 2, g.top - deep))        # down to the pad: the tray has no high walls
        lean = [(S, g.top - deep), (S + foot, g.top - deep), (S + foot + wide, g.top), (S + wide, g.top)]
        w = w.union(_prism_x([(s * y, z) for y, z in lean], -f, g.width + f))
    return w


def tray(g: Car5) -> cq.Workplane:
    """Only as long as a bed is across, and high only at the lower end, where the deck leans on it.
    The pad lies in it, and its upper side is the floor that the machine is built on."""
    F, lo, hi, y, up = g.floor, -1.0, g.width + 1.0, S + 1.4, g.roof_foot - 1
    w = _box(lo - 1.6, hi + 1.6, -y - 1.6, y + 1.6, F - PAD - 2, F - PAD)
    w = w.union(_box(lo - 1.6, lo, -y - 1.6, y + 1.6, F - PAD, up)).union(_box(hi, hi + 1.6, -y - 1.6, y + 1.6, F - PAD, F + 14))
    return w.union(_box(lo, hi, y, y + 1.6, F - PAD, F + 14)).union(_box(lo, hi, -y - 1.6, -y, F - PAD, F + 14))


def shelf(g: Car5, s: int) -> cq.Workplane:
    x0, x1 = g.home - 12, g.shelf
    return _side(s, x0, x1, g.grip / 2 + 1.5, S, -6, -3.4).union(_side(s, x0, x1, S - 1.7, S, -46, -6))


def stand(g: Car5) -> tuple:
    """(one of its two side plates, a crossbar), level.  Its outline is that of the wedge in the films; it is not worked out any further."""
    level = car4_film.solids(g)["base"][0].rotate((0, 0, 0), Y, -g.lean)
    b = level.val().BoundingBox()
    plate = level.intersect(_box(-900, 900, b.ymin, b.ymin + 5, -900, 900))
    window = plate.faces("<Y").wires().toPending().offset2D(-14).extrude(-5, combine=False)
    return plate.cut(window), _box(b.xmax - 30, b.xmax - 16, b.ymin + 5, b.ymax - 5, b.zmin, b.zmin + 14)


def between(w, x0, x1, y0=-300, y1=300, z0=-500, z1=500):
    return w.intersect(_box(x0, x1, y0, y1, z0, z1))


def pieces(g: Car5 = Car5()) -> dict:
    """name -> Piece"""
    old, (x0, x1), out = {k: v[0] for k, v in car4_film.solids(g).items()}, reach(g), {}
    third = (x1 - x0) / 3                                                   # three of them lie side by side on one bed
    for s, name, down in ((NEAR, "rail_near", 90), (FAR, "rail_far", -90)):
        for i in range(3):
            out[f"{name}_{i + 1}"] = Piece(between(rail(g, s), x0 + i * third, x0 + (i + 1) * third), (X, down))
        edge = S + (12 if s == NEAR else 15)
        out[f"post{name[4:]}"] = Piece(_side(s, g.post - 5, g.post, edge, S + 19, -46, 52), (Y, 90))
        out[f"shelf{name[4:]}"] = Piece(shelf(g, s), (X, 180))
    out["slots"], out["tray"] = Piece(slots(g), (X, 180)), Piece(tray(g))
    car, long = old["car"], g.bay + 10
    out["car_near"], out["car_far"] = Piece(between(car, -200, 300, -300, -S), (X, -90)), Piece(between(car, -200, 300, S, 300), (X, 90))
    out["car_floor"] = Piece(between(car, g.gate, long, -S, S, -3, 0))
    out["car_front"] = Piece(between(car, -9, g.gate, -S, S), (Y, 90))
    out["car_back"] = Piece(between(car, long, long + 3, -S, S), (Y, 90))
    out["bumper"] = Piece(old["bar"])
    hole = _rod(3.1, -80, 80)
    out["roller"] = Piece(between(old["pick"], -90, 90, -g.grip / 2, g.grip / 2).cut(hole), (X, 90))
    out["shaft"] = Piece(_rod(3, -S - 11.6, S + 11.6))
    out["pinion_near"], out["pinion_far"] = Piece(old["up"].cut(hole), (X, 90)), Piece(old["down"].cut(hole), (X, -90))
    out["plate"] = Piece(old["plate"], (Y, 90))
    b, x, z = g.box, g.box_at, g.box_floor                                # thinner walls than in the films
    trim = lambda w: between(w, x - 5, x + b.long + 1.7, -b.half - 1.7, b.half + 1.7, z - 1.6, z + b.lid + 1.2)       # noqa: E731
    out["box"], out["lid"] = Piece(trim(old["box"].union(old["pins"]))), Piece(trim(old["lid"]))
    side, bar = stand(g)
    b = side.val().BoundingBox()
    for i, (a, c) in enumerate(((b.xmin, b.center.x), (b.center.x, b.xmax))):
        out[f"stand_{i + 1}"] = Piece(between(side, a, c), (X, 90), many=2)
    out["crossbar"] = Piece(bar, many=4)
    return out


def together(found: dict) -> dict:
    """The pieces joined to the parts that move as one, under the names that the films use for them."""
    parts = {"top": ("slots",), "tray": ("tray",), "rails": ("rail", "post", "shelf"), "car": ("car",), "bar": ("bumper",), "pick": ("roller", "shaft"),
             "up": ("pinion_near",), "down": ("pinion_far",), "plate": ("plate",), "box": ("box",), "lid": ("lid",)}
    return {part: cq.Workplane(obj=cq.Compound.makeCompound([v for name, p in found.items() if name.startswith(kinds) for v in p.solid.vals()]))
            for part, kinds in parts.items()}


if __name__ == "__main__":
    where = Path(sys.argv[1])
    where.mkdir(parents=True, exist_ok=True)
    for name, p in pieces().items():
        b = cq.Compound.makeCompound(p.lying.vals()).BoundingBox()
        cq.exporters.export(cq.Workplane(obj=cq.Compound.makeCompound(p.lying.vals())), str(where / f"{name}.stl"), tolerance=0.05, angularTolerance=0.2)
        print(f"{p.many} x {name:12s} {b.xlen:5.0f} x {b.ylen:4.0f} x {b.zlen:4.0f} mm, needs a bed of {p.room:.0f} mm, {len(p.solid.solids().vals())} solid(s)")
