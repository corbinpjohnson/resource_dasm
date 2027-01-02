"""The parts of version 7, the glider, as they come from a printer.

Every surface that a card touches is where the physics model in glider.py has it: both read the same numbers.
The model does not check whether two parts of the machine are in the same place.  This file does (`clashes`, for every place of the crank).

The frame of the drawing: x along the machine (the way the hopper glides), y across it (the crank is on the side y > 0), z up, millimetres.
x = 0 is the wall between the two slots.  Everything is drawn with the hopper in the middle; then x = 0 is also where the cards come down,
and z = 0 is the floor of the hopper.  `moved` puts the machine in any other position.

From the near side to the far one, at every height, the parts lie in layers beside each other:
    knob | crank arm | post | crank disc | gear and rubber band | near cheek |  cards  | far cheek | drum gears | rubber band

Usage:  python glider_print.py DIR           writes one STL for each piece, lying as it is printed
        python glider_print.py --pins        turns the drum in the physics engine, some thousand notches, and keeps the pins in glider_pins.json
"""
from __future__ import annotations

import itertools
import math
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import cadquery as cq
import numpy as np

from car5_print import Piece
from glider import KEPT, Glider
from pindrum import Drum, run, turned
from shuttle import _box, _prism_y
from wheel_print import HY, PILOT, ROD, SCREW, X, Y, _cone, _upright, at, bite, clashes, gear, hexagon, plank, ring, rod, screw

G = Glider()
CARD = 0.58
DOUBLE = 1.14                      # mm: the gate for double-sleeved cards

# ------------------------------------------------------------- the layers, y
CHEEK = HY + 0.7                   # the inner faces of the hopper's walls
FACE = CHEEK + 2.2                 # their outer faces
NEAR1 = (FACE + 0.3, FACE + 3.3)   # the big gear, the near rubber band
NEAR2 = (NEAR1[1] + 0.3, NEAR1[1] + 3.8)        # the crank disc
POST = (NEAR2[1] + 0.4, NEAR2[1] + 3.4)
ARM = (POST[1] + 0.4, POST[1] + 3.4)
KNOB = 75.9                        # so far the knob reaches
FAR1 = (FACE + 0.3, FACE + 2.7)    # on the far side: the gears of the drum
FAR2 = (FAR1[1] + 0.3, FAR1[1] + 2.3)           # and the far rubber band
SLOT = HY + 1.2                    # the slots for the cards are so wide, to both sides

# ------------------------------------------------------------- the heights, z
CROWN = G.crown                    # the top of the machine
SOLE = G.sole[0]                   # the hopper's lowest face over the slots
COMB = G.under                     # the top of the slots
FELT = G.floor_                    # the cards stand here, on foam ...
FOAM = 2.0                         # ... so thick
FLOOR = 1.0                        # the tray's floor
TABLE = FELT - FOAM - FLOOR

# ------------------------------------------------------------- the axles, (x, z)
ROLLER = (G.poke - G.roller, G.axle)
PULLER = (CARD + G.room + G.puller, G.nip)
STRIPS = G.pivot
M = 0.76                           # module of the drum's gears
QUICK, BIG, SMALL = 0.790, 57, 13     # module and teeth: roller -> puller
COG, DISC_TEETH, PINION = 0.985, 104, 26        # module and teeth: crank disc -> roller, four cards for one turn
TOMBOLA = Drum(notches=5, pins=11, slim=9, r=11.0, deep=5.0, wide=6.4, pin=5.0, mass=0.0003, feel=0.0, sway=G.sway, wave=G.wave, speed=1.7)
DRUM_TEETH, DRIVE, IDLER = 55, 11, 12           # roller -> two idlers -> drum, one round for five cards.  Two, so that the drum turns against the roller
DRUM_X = -24.0


def _above(a, dist, x) -> tuple:
    """The point over a, so far from it, at this x."""
    return x, a[1] + math.sqrt(dist ** 2 - (x - a[0]) ** 2)


DRUM = _above(ROLLER, M * (DRIVE / 2 + 2 * IDLER + DRUM_TEETH / 2), DRUM_X)
IDLES = tuple(tuple(a + (b - a) * d / math.dist(ROLLER, DRUM) for a, b in zip(ROLLER, DRUM)) for d in (M * (DRIVE + IDLER) / 2, M * (DRIVE + 3 * IDLER) / 2))
DISC_Z = 17.0
DISC = (ROLLER[0] + math.sqrt((COG * (DISC_TEETH + PINION) / 2) ** 2 - (DISC_Z - ROLLER[1]) ** 2), DISC_Z)
BEAT = ((90 + G.aim) / 90 - 0.5) % 1       # with the pin on top, as it is drawn: so far is the roller in its round (u in glider.py).  At 0 its rubber begins to push
START = 360 * (1 - BEAT)           # degrees: there its rubber begins
SHUT = 2.2                         # degrees: so far a full pin turns the strips.  At the roller they then stand 1 mm in front of the guard
DWELL = (-0.2, 0.42)               # u: for a place that gets no card they are out from here to there.  The rubber could push a card from 0 to about 0.3
CLOSED = sum(DWELL) / 2
NOTCH = TOMBOLA.feel + 360 / TOMBOLA.notches * ((BEAT - CLOSED) % 1)          # degrees: a notch of the drum, as it is drawn
REACH = float(max(G.place(math.radians(a)) for a in range(360)))              # mm: so far the hopper glides to both sides
HAND, LEAD = G.knob                # mm: the knob, from the middle of the disc; and so many degrees it is ahead of the pin

# ------------------------------------------------------------- the hopper
REAR = G.bay + 3.0                      # x, the end of the cheeks
LEFT = -44.0                       # and their front, at the bottom
STEP = 2.5                         # mm: at the back the plate drops so far, and stays there until one lifts it
GUIDES, HALF = (15.1, 58.0), (1.9, 2.9)         # z: the plate's guides run in slots of the cheeks; half their height
AHEAD = (13.0, 20.0)               # mm: they reach so far forward beside the deck.  The upper ones are long, so that the plate cannot tilt by more than 0.02
PULL = 33.0                        # z: here the rubber bands draw the plate
SPOOL = 15.0                       # they go round spools of this radius, which turn on the axle of the drum
ARMS = 62.0                        # x: with the plate here, its arms for the rubber bands pass through the cheeks when those are put on
TABS = (17.0, 29.0)                # y: the roof of the plate has a tab there on both sides, its handle stands between them


def both(f):
    """The same on the far side and on the near one."""
    return f(-1).union(f(1))


def span(s, a, b) -> tuple:
    return tuple(sorted((s * a, s * b)))


def _tie(x, z, r=3.4):
    """A bar from cheek to cheek, with a hole at both ends for a screw."""
    y = CHEEK - 0.1
    return rod(r, -y, y, x, z).cut(rod(PILOT / 2, -y - 1, -y + 11, x, z)).cut(rod(PILOT / 2, y - 11, y + 1, x, z))


TIES = {"guard": ((-6.6, CROWN - 3.4), (-6.4, 7.4)), "floor": ((56.0, -5.4), (89.0, -5.4)), "front": ((LEFT + 4.0, 9.0),), "sole_left": ((-30.0, -14.2),), "sole_right": ((27.4, -13.2), (44.0, -13.2))}


def _outline() -> list:
    """The cheeks from the side."""
    return [(LEFT, SOLE + 0.2), (REAR, SOLE + 0.2), (REAR, CROWN), (-10, CROWN), (-36, 62), (LEFT, 14)]


def cheek(s):
    """A wall of the hopper.  The cards' edges run along it, and the plate hangs in its two slots.  Printed on its inner face."""
    y = span(s, CHEEK, FACE)
    w = _prism_y(_outline(), *y)
    for z, h, far in zip(GUIDES, HALF, AHEAD):
        w = w.cut(_box(-far - 1.5, REAR + 1, -99, 99, z - h - 0.2, z + h + 0.2)).cut(_box(G.bay - far - 1.0, REAR + 1, -99, 99, z - h - 0.2 - STEP, z))
    w = w.cut(_box(ARMS - 3.8, ARMS + 3.0, -99, 99, PULL - 1.6, GUIDES[1]))
    w = w.cut(_box(24, G.bay - 26, -99, 99, 36.5, 50)).cut(_box(REAR - 0.01, REAR + 9, -99, 99, -99, 99))
    for z, h in zip(GUIDES, HALF):                                          # the slots end in a wall, and there the two halves of the cheek hold together
        w = w.union(_box(REAR - 0.3, REAR + 1.3, *y, z - h - 4 - STEP, z + h + 4))
    w = w.cut(rod(5.3, -99, 99, *ROLLER)).cut(rod(ROD / 2 + 0.15, -99, 99, *PULLER)).cut(rod(3.2, -99, 99, *STRIPS))
    for c in itertools.chain(*TIES.values()):
        w = w.cut(screw(c, s * FACE, s))
    (x, z), end = anchor(s), NEAR1[1] if s > 0 else FAR2[1]
    w = w.union(rod(2.4, *span(s, FACE - 0.1, end), x, z)).union(_cone(*((2.4, 3.6) if s > 0 else (3.6, 2.4)), *span(s, end - 1.2, end), x, z))        # a peg for the rubber band
    if s > 0:
        w = w.union(rod(BOSS, FACE - 0.1, NEAR2[1] - 1.7, *DISC))           # the disc turns on it
        w = w.union(rod(STUB, FACE - 0.1, NEAR1[1] - 1.1, *DRUM)).cut(bite(DRUM, CHEEK - 1, NEAR1[1]))        # and the near spool here
        for c in _cap_holes():
            w = w.cut(bite(c, CHEEK + 0.7, NEAR2[1]))
        for x in HOOKS:
            w = w.union(_hook(x))
        w = _pawl(w)
    else:
        w = w.cut(rod(8.2, -99, 99, *DRUM))
        for c in IDLES:
            w = w.cut(bite(c, -FACE - 1, -CHEEK + 1))
        for x in RIDERS:                                                    # it rides on the frame's far side
            z = RAIL
            w = w.union(_box(x - 6, x + 6, -FACE - 3.7, -FACE + 0.1, z, z + 3.5))
            w = w.union(_prism_x([(-FACE - 3.7, z - 3.0), (-FACE - 4.9, z - 3.0), (-FACE - 4.9, z + 3.5), (-FACE - 0.2, z + 3.5), (-FACE - 3.7, z)], x - 6, x + 6))
    return w


def _prism_x(yz, x0, x1):
    return cq.Workplane("YZ").polyline(yz).close().extrude(x1 - x0).translate((x0, 0, 0))


BOSS = 14.0                        # the radius of the disc's bearing
STUB = 4.5                         # and of the near spool's, and of the knob's
HOOKS = (19.0, 68.0)               # x: two hooks keep the hopper on the frame when the hand pulls the crank up
RIDERS = (-24.0, 68.0)             # x: on the far side it rides on these two
RAIL = -8.0                        # z: on this edge


def _cap_holes() -> list:
    return [(DISC[0] + 8.5 * math.cos(a), DISC[1] + 8.5 * math.sin(a)) for a in (math.radians(90 + 180 * i) for i in range(2))]


def cap():
    """It keeps the disc on its bearing."""
    w = rod(BOSS + 4, NEAR2[1] - 1.65, NEAR2[1] - 0.05, *DISC)
    for c in _cap_holes():
        w = w.cut(rod(SCREW / 2, 0, 99, *c)).cut(_cone(1.7, 3.2, NEAR2[1] - 1.55, NEAR2[1] - 0.04, *c))
    return w


def _hook(x):
    """It runs in a groove of the frame's near side: it carries the hopper there, and keeps it down.  One pushes the hopper on from the end of the frame."""
    y0, y1 = NEAR[1] + 0.3, NEAR1[1]
    w = _box(x - 5, x + 5, FACE - 0.1, y1, -14, -6).union(_box(x - 5, x + 5, y0, y1, GROOVE[0] + 0.05, -6)).union(_box(x - 5, x + 5, NEAR[1] - 1.4, y1, GROOVE[0] + 0.05, GROOVE[1] - 0.4))
    return w.union(_prism_y([(x - 5, -6.1), (x - 5, -4), (x + 5, -4), (x + 5, -6.1)], FACE - 0.1, y1))


CLICKS, RATCHET = 24, (20.6, 26.2)               # a ring of so many notches on the back of the disc, from this radius to that one
CLICK = 0.8                        # mm deep


def _click(more=0.0) -> list:
    """A tooth of the ratchet, seen along the radius: (along the way of the disc, y).  The disc turns to the left here; it slides up the slope, and cannot go back over the edge."""
    y = NEAR2[0]
    return [(0.0, y - 0.01), (0.0, y + CLICK - more), (-0.6, y + CLICK - more), (-4.2, y - 0.01)]


def _pawl_at() -> tuple:
    """x, z: here its tooth reaches into the disc"""
    r, z = sum(RATCHET) / 2 + 0.5, -6.3
    return DISC[0] + math.sqrt(r ** 2 - (DISC[1] - z) ** 2), z


def _pawl(w):
    """A springy tongue in the wall of the hopper, behind the crank disc: it clicks, and the crank turns only forward.  A hand that turns back would push half a card up into the deck again."""
    x, (tip, zm) = 28.0, _pawl_at()
    z0, z1 = zm - 3.3, zm + 3.3
    w = w.cut(_box(x, tip + 4.5, 0, 99, z0 - 1.0, z1 + 1.0).cut(_box(x - 1, tip + 3.5, 0, 99, z0, z1)))
    w = w.cut(_box(x + 2, tip - 3.0, FACE - 0.7, 99, z0 - 0.1, z1 + 0.1))   # thinner, so that it bends easily
    tooth = cq.Workplane("XY").polyline([(u, y) for u, y in [(0, FACE - 0.1), *_click(0.1)[1:3], (-4.2, NEAR2[0] - 0.35), (-4.2, FACE - 0.1)]]).close().extrude(2.6, both=True)
    return w.union(_turned(tooth, _mate(DISC, (tip, zm)) + 90).translate((tip, 0, zm)))              # it stands across the radius


# ------------------------------------------------------------- under the deck
def floor():
    """The deck stands on it.  The four tongues of the lip slide in its slots, with a spring behind each."""
    x0, y = G.gate + G.bevel[0], CHEEK - 0.1
    w = _box(x0 + 2.4, G.bay - 1.0, -y, y, -2, 0)
    for x, z in TIES["floor"]:
        w = w.union(_tie(x, z)).union(_box(x - 3.4, x + 3.4, -y, y, z, -1).cut(rod(2.5, -99, 99, x, z)))
        w = w.cut(rod(PILOT / 2, -y - 1, -y + 11, x, z)).cut(rod(PILOT / 2, y - 11, y + 1, x, z))
    for c in TONGUES:
        w = w.cut(_box(-5, LEG[1] + G.yields + 0.1, c - 5.2, c + 5.2, -5, 1)).union(_prism_y([(38, -1), (38, -9), (42, -9), (50, -1)], c - 5, c + 5)).union(_stud(38.5, c, -5.6, 3.5, -1))
        for s in (-1, 1):                                                   # and there the lip stops: the springs press its ears against these ribs.  Without them they would press it across the gate
            w = w.union(_box(LEG[0] - 3.0, LEG[0], *sorted((c + s * 5.3, c + s * 7.4)), -8.0, -1.0))
    return w


TONGUES = (-34, -12, 12, 34)       # y, the middle of each
LEG = (20.0, 24.0)                 # x: the lip has a leg under each tongue, with an ear on both sides


def _stud(x, y, z, long, way=1):
    """A pin along the machine that a spring sits on; it points to x > 0, or with way = -1 to x < 0."""
    return cq.Workplane("YZ").center(y, z).circle(1.9).extrude(long * way).translate((x, 0, 0))


def lip(gate=G.gate):
    """The far edge of the gate: a slick slope, and under its nose a strip of rubber, 1 mm thick, on a step.  Four weak springs press it forward."""
    (bx, bz), y, x = G.bevel, CHEEK - 0.25, gate
    low = -bz - G.nose - G.lip
    w = _prism_y([(x, -bz), (x + bx, 0), (x + bx + 0.4, 0), (x + bx + 0.4, -2), (x + 2.0, low), (x + 1, low), (x + 1, -bz - G.nose), (x, -bz - G.nose)], -y, y)
    for c in TONGUES:
        w = w.union(_box(x + bx - 0.5, 24, c - 5, c + 5, -2, 0)).union(_box(*LEG, c - 5, c + 5, -9, -1)).union(_stud(LEG[1] - 0.5, c, -5.6, 3.5))
        w = w.union(_prism_x([(c - 4.9, -2.1), (c - 7.4, -4.6), (c - 7.4, -9), (c + 7.4, -9), (c + 7.4, -4.6), (c + 4.9, -2.1)], *LEG))
    return w


def _slit(side) -> tuple:
    """x where the sole begins beside the card's path: on the right of it, or (side = -1) on the left."""
    return CARD + G.sole[2] if side > 0 else -G.sole[2]


def _sole(side, end):
    """The smooth sole over the slots, on one side of the slit, with a slope of 45 degrees up to it."""
    x, b, t, y = _slit(side), G.bevel_, G.sole[1], CHEEK - 0.1
    q = lambda u, z: (x + side * u, z)                                      # noqa: E731
    return _prism_y([q(b, SOLE), q(0, SOLE + b), q(0, SOLE + b + 1.4), q(b + 0.6, SOLE + t), (end - side * 2.2, SOLE + t), (end, SOLE + t + 1.7), (end, SOLE + 1.7), (end - side * 1.7, SOLE)], -y, y)


def sole_right():
    """Sole and funnel behind the card.  The fingers of the funnel stand between the rubber sleeves of the puller."""
    w = _sole(1, 48.0)
    back, b = CARD + G.tooth, G.bevel_
    for y0, y1 in _fingers():
        w = w.union(_prism_y([(back, SOLE + b), (back + 2.2, SOLE + b), (back + 0.8, G.nip + 0.5), (back, G.nip + 0.5)], y0, y1))
    for c in TIES["sole_right"]:
        w = w.union(_tie(*c, 3.4)).union(_box(c[0] - 3.4, c[0] + 3.4, -CHEEK + 0.1, CHEEK - 0.1, SOLE + 0.5, c[1]).cut(rod(2.5, -99, 99, *c)))
        for s in (-1, 1):
            w = w.cut(rod(PILOT / 2, *span(s, CHEEK - 11, CHEEK + 1), *c))
    for c in TONGUES:                                                       # a shelf for each leg of the lip: it slides on them, and cannot fall
        w = w.union(_box(LEG[0] - 0.4, TIES["sole_right"][0][0], c - 2, c + 2, SOLE + 0.5, -9.1))
    return w


def sole_left():
    """Sole and funnel before the card.  The shoe slides on it; two posts stop the shoe a little before the puller."""
    w = _sole(-1, LEFT + 3.5)
    b, y = G.bevel_, CHEEK - 0.1
    for y0, y1 in _fingers():
        w = w.union(_prism_y([(-0.6, SOLE + b), (-2.8, SOLE + b), (-1.4, G.nip + 6.5), (-0.6, G.nip + 6.5)], y0, y1).cut(rod(G.roller + 0.8, y0 - 1, y1 + 1, *ROLLER)))
    for x, z in TIES["sole_left"]:
        for s in (-1, 1):                                                   # the shoe passes between these two
            w = w.union(_box(x - 4, x + 4, *span(s, 40.0, y), SOLE + 0.5, z + 3.4)).cut(rod(PILOT / 2, *span(s, 38.0, y + 1), x, z))
    for c in STOPS:
        w = w.union(_box(SHOE_END - 6.0, SHOE_END - 3.0, c - 4, c + 4, SOLE + 0.5, SOLE + 3.2))
    return w


STOPS = (-15.0, 15.0)
SHOE_END = -20.0


def _fingers() -> list:
    return [(a[1] + 1, b[0] - 1) for a, b in zip(G.bands, G.bands[1:])]


def shoe():
    """Three slick noses that press the card on the puller.  A flat plate under the roller, on the sole; three springs behind it."""
    z0, z1 = SOLE + G.sole[1] + 0.15, SOLE + G.sole[1] + 1.45
    nose = (-G.shoe - (G.open - (CARD - (CARD + G.room - G.open))) * 0, G.nip)
    w = _box(LEFT + 13, -7.4, -39, 39, z0, z1)
    for y0, y1 in G.bands:
        w = w.union(_prism_y([(-7.6, z0), (-7.6, z1), (nose[0] - 1.45, nose[1] + 0.35), (nose[0] + 0.9, nose[1] - 1.2), (-6.0, z0)], y0, y1)).union(rod(G.shoe, y0, y1, *nose))
    for y0, y1 in ((-24.0, -6.0), (6.0, 24.0)):                             # room for the funnel
        w = w.cut(_box(-8.0, 9, y0, y1, -99, 99))
    w = w.union(_box(LEFT + 11.5, LEFT + 13.1, -39, 39, z0, z0 + 7.5))
    for c in PUSH:
        w = w.union(_stud(LEFT + 11.6, c, z0 + 3.7, 3.5, -1))
    for c in STOPS:
        w = w.cut(_box(SHOE_END - 6.2, SHOE_END - 1.0, c - 4.3, c + 4.3, -99, 99))
    return w


PUSH = (-28, 0, 28)                # y, the springs behind the shoe


def front():
    """Between the cheeks, at the very front: the springs of the shoe stand against it."""
    y, z = CHEEK - 0.1, SOLE + G.sole[1] + 0.15 + 3.7
    (x, zt), = TIES["front"]
    w = _box(LEFT + 0.6, LEFT + 2.6, -y, y, SOLE + 3.6, zt).union(_tie(x, zt))
    w = w.cut(rod(PILOT / 2, -y - 1, -y + 11, x, zt)).cut(rod(PILOT / 2, y - 11, y + 1, x, zt))
    for c in PUSH:
        w = w.union(_stud(LEFT + 2.5, c, z, 3.0))
    (y0, y1), top = PULLS, zt + 3.4                                         # on the bar a hook for the small rubber band of the strips.  One gets at it from outside
    return w.union(_box(x - 1.6, x + 1.2, y0, y1, zt, top + 3.6)).union(_box(x - 3.4, x + 1.2, y0, y1, top + 2.4, top + 3.6))


PULLS = (29.6, 33.2)               # y: there a small rubber band draws the strips back ...
LEVER = 14.0                       # mm: ... by a lever, so long
OPEN = 30.0 / LEVER                # N: so hard (GliderRig.brace)


def small_band():
    """From the lever of the strips to the hook on the front."""
    (y0, y1), (x, z), (xf, zf) = PULLS, (STRIPS[0] + 1.7, STRIPS[1] - LEVER), (TIES["front"][0][0] - 2.3, TIES["front"][0][1] + 4.6)
    sides = plank((x, z), (xf, zf), 0.5, y0 - 1.2, y0 - 0.2).union(plank((x, z), (xf, zf), 0.5, y1 + 0.2, y1 + 1.2))
    return sides.union(rod(0.5, y0 - 1.2, y1 + 1.2, x, z)).union(rod(0.5, y0 - 1.2, y1 + 1.2, xf, zf))


# ------------------------------------------------------------- the gate
EARS = (4.0, 4.0)                  # mm high, and wide: at the foot the strips have an ear on both sides.  The small band draws them back until the ears lie in two pockets of the guard, and there both have one face


def _ear(h) -> float:
    """x of the back of an ear, so high above the floor.  It slopes the way in which the strips come into the guard: so they slide on it to their place, and stop there."""
    return _face(EARS[0]) - 0.6 + (h - EARS[0]) * IN[0] / IN[1]


def _face(h) -> float:
    """x of that face, so high above the floor: the wall is hollow."""
    return -(G.hollow + 1.5) * max(0.0, h - G.low) / G.steep


def guard():
    """The wall in front of the deck, above the strips.  Its face is hollow, so that a bent deck keeps its bow.  At the top it comes forward on both sides:
    there the deck is dropped in, a little behind it.  And its foot, beside the strips.  Printed upside down."""
    y, back = CHEEK - 0.1, -G.hollow - 1.6
    low = G.axle + G.roller + 1.6
    w = _prism_y([(0, G.eaves[1]), (0, G.high), (-G.hollow, G.high - 8), (-G.hollow, low), (back, low), (back, CROWN), (0, CROWN)], -y, y)
    for s in (-1, 1):
        w = w.union(_prism_y([(-1, G.eaves[1]), (G.eaves[0], G.eaves[1]), (G.eaves[0], G.eaves[1] + 0.4), (1.6, CROWN), (-1, CROWN)], *span(s, TABS[1] + 1, y)))
        w = w.cut(_box(-99, 99, *span(s, TABS[0] - 1, TABS[1] + 1), G.roof[1] - 0.3, 99))
        w = w.union(_prism_y([(0, G.foot), (0, G.low), (-G.hollow, G.low + G.steep * G.hollow / (G.hollow + 1.5)), (-G.hollow, low + 1), (back, low + 1), (back, G.low + G.steep), (-1.7, G.low), (-1.7, G.foot)], *span(s, G.corner, y)))
        w = w.union(_prism_y([(_ear(G.foot) - 1.8, G.foot), (_ear(G.foot), G.foot), (_face(9.0), 9.0), (_face(9.0) - 2.0, 9.0)], *span(s, G.corner, G.corner + EARS[1] + 1.8)))
        w = w.cut(_prism_y([(9, G.foot - 1), (_ear(G.foot - 1), G.foot - 1), (_ear(EARS[0] + 0.3), EARS[0] + 0.3), (9, EARS[0] + 0.3)], *span(s, G.corner - 1, G.corner + EARS[1] + 0.3)))         # a pocket for an ear of the strips
    for (x, z), y0 in zip(TIES["guard"], (TABS[1] + 1, 34.0)):
        for s in (-1, 1):
            w = w.union(rod(3.2, *span(s, y0, y), x, z).union(_box(x, back + 0.1, *span(s, y0, y), z - 3.2, z + 3.2)))
            if z < low:                                                     # the wall is further forward down there
                w = w.union(_prism_y([(x, z - 3.2), (-1.0 - G.hollow * (z - 3.2 - G.low) / G.steep, z - 3.2), (-1.0 - G.hollow * (z + 3.2 - G.low) / G.steep, z + 3.2), (x, z + 3.2)], *span(s, y0, y)))
            w = w.cut(rod(PILOT / 2, *span(s, y - 11.5, y + 1), x, z))
    y = COVER                                                               # a wall that closes the open end of the drum.  The foot of the strips' arm reaches in through its window
    w = w.union(_box(DRUM[0], back + 0.1, *y, DRUM[1] - 12, DRUM[1] + 12).union(rod(TOMBOLA.r + TOMBOLA.deep + 1.0, *y, *DRUM)).intersect(_box(-99, back + 0.1, *y, 0, CROWN)))
    w = w.cut(_window(y))
    return w.cut(rod(5.0, -99, 99, *STRIPS))


def strips():
    """Two strips beside the roller, on one shaft.  A light rubber band holds them back, in line with the guard: the gate is open.
    A full pin in the drum pushes the foot of their arm: then they come forward, hold the deck off the rubber, and close the gate."""
    x, z = STRIPS
    w = rod(4.3, -CHEEK + 0.3, CHEEK - 0.3, x, z).union(rod(3.0, -FACE + 0.1, FACE - 0.1, x, z))
    for s in (-1, 1):
        shape = [(0, G.foot), (0, G.low), (_face(20.0), 20.0), (x + 4.4, z), (x, z + 4), (x - 3, z - 3), (-3.6, 9), (-1.8, G.low), (-1.8, G.foot)]
        w = w.union(_prism_y(shape, *span(s, G.grip / 2 + 1.5, G.corner - 0.5)))
        w = w.union(_prism_y([(0, G.foot), (0, G.low), (_face(EARS[0]), EARS[0]), (_ear(EARS[0]), EARS[0]), (_ear(G.foot), G.foot)], *span(s, G.corner - 0.6, G.corner + EARS[1])))
    low = z - LEVER                                                         # the lever for that band, with a notch
    w = w.union(_box(x - 1.6, x + 1.6, *PULLS, low - 2.0, z)).cut(_box(x + 1.0, x + 9, *PULLS, low - 0.8, low + 0.8))
    foot, (b0, b1) = _foot(), _groove(-0.2)
    stem = _on(TOMBOLA.r - 5.2, TOMBOLA.feel)
    y0, y1 = COVER[1] + 0.4, COVER[1] + 4.4
    return w.union(plank((x, z), stem, 2.4, y0, y1)).union(rod(2.4, y0, y1, *stem)).union(_prism_y(foot, b0, b1)).union(rod(2.0, b0, y1, *stem)).union(_prism_y(_foot(2.4), b1 - 0.1, y1).intersect(rod(2.0, b0, y1, *stem)))


COVER = (-CHEEK + 17.4, -CHEEK + 18.8)          # y


def _groove(more=0.0) -> tuple:
    """y0, y1: here the foot of the strips' arm lies on the pins."""
    m = -CHEEK + 9.5
    return m - 1.3 - more, m + 1.3 + more


def _foot(less=0.0) -> list:
    """The arm's foot from the side, inside the drum.  Drawn as it is with no full pin: it does not touch the slim ones.  With the strips shut its edge is round about the drum's axle: so they stand
    still while a full pin is on it, and that is as long as the rubber might push a card.  Before and behind it has a gentle ramp."""
    r, g = TOMBOLA.r + TOMBOLA.deep - TOMBOLA.pin - less, TOMBOLA
    flat, before, behind = (DWELL[1] - DWELL[0]) / 2 * 360 / g.notches, 14.0, 12.0
    top = [_on(r, g.feel - flat + 2 * flat * i / 8) for i in range(9)]
    shut = [_on(r - RAMP[0], g.feel - flat - before), *top, _on(r - RAMP[1], g.feel + flat + behind), _on(r - 6.2, g.feel + 12), _on(r - 6.2, g.feel - 12)]
    k, (x0, z0) = math.radians(SHUT), STRIPS                                # and back, to where it is with no pin
    return [(x0 + (x - x0) * math.cos(k) + (z - z0) * math.sin(k), z0 - (x - x0) * math.sin(k) + (z - z0) * math.cos(k)) for x, z in shut]


RAMP = (0.3, 1.0)                  # mm: so much the ramps fall, before and behind


def _window(y):
    """The arm's stem moves in it.  From there a slot leads out: the foot is wider than the window, and that is how the strips come into the guard.  A pin is too thick for the slot."""
    stem, y = _on(TOMBOLA.r - 5.2, TOMBOLA.feel), sorted((y[0] - 1, y[1] + 1))
    return rod(3.6, *y, *stem).union(plank(stem, tuple(a + 40 * b for a, b in zip(stem, IN)), 2.2, *y))


IN = (math.cos(math.radians(250)), math.sin(math.radians(250)))              # the strips leave the guard this way, and come in the other way


def tombola(**other) -> Drum:
    """The drum for the physics engine, with the foot of the strips in it as it is drawn here."""
    rel = lambda q: (q[0] - DRUM[0], q[1] - DRUM[1])                         # noqa: E731
    stem = rel(_on(TOMBOLA.r - 5.2, TOMBOLA.feel))
    return replace(TOMBOLA, foot=tuple(rel(q) for q in _foot()), shaft=rel(STRIPS), stem=(*stem, 2.0), timestep=5e-5, **other)


def _on(r, deg) -> tuple:
    x, z = at(r, deg)
    return DRUM[0] + x, DRUM[1] + z


# ------------------------------------------------------------- the turning parts
def _tread(more=0.0) -> list:
    """The outline of the rubber.  It begins a little nearer to the shaft, and so it touches the card gently."""
    n = 24
    return [at(G.roller + more - (G.poke + 0.2) * max(1 - i / n * G.rubber / G.ease, 0), 360 * G.part * i / n) for i in range(n + 1)]


def roller():
    """Shaft, roller, and the small gear for the drum in one.  3 mm of foam rubber go on the part that is round, over `rubber` mm.  Printed standing on the near end."""
    half, a = G.grip / 2, 360 * G.part
    w = rod(5.0, -FACE, NEAR1[0]).union(gear(M, DRIVE, -FAR1[1], -FACE + 0.5, shift=0.3, turn=_mate(ROLLER, IDLES[0]) - START))
    w = w.union(_key(8.0, NEAR1[0] - 1, NEAR2[1] - 2.1)).union(_prism_y([(0, 0)] + _tread(-3), -half, half))
    wedge = _prism_y([(0.3, 0.3)] + [at(30, a * i / 12) for i in range(13)], -half - 11, half + 11)
    w = w.union(_cone(5.0, G.roller - 3.2, -half - 10, -half).intersect(wedge)).union(_cone(G.roller - 3.2, 5.0, half, half + 10).intersect(wedge))
    w = w.cut(rod(0.7, -99, -FAR1[1] + 0.6, *at(3.0, _mate(ROLLER, DRUM) - START)))              # a dot, for the one on the drum's gear
    return _turned(w.cut(rod(PILOT / 2, NEAR2[1] - 14, NEAR2[1] + 1)), START).translate((ROLLER[0], 0, ROLLER[1]))


def _key(across, y0, y1, corner=1.3):
    """A six-sided shaft (or the hole for it) with one corner cut off: a gear goes on it in one way only."""
    return hexagon(across, y0, y1).cut(_box(across / math.sqrt(3) - corner, 99, -99, 99, -99, 99))


def _mate(a, b) -> float:
    """Degrees: the direction from the axle a to the axle b.  There a tooth of one meets a gap of the other."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def big_gear():
    """On the near end of the roller: 57 small teeth drive the puller, and 26 larger ones are driven by the crank disc.  Its hole is closed at the end, there the screw holds it."""
    w = gear(QUICK, BIG, *NEAR1, shift=-0.4, turn=_mate(ROLLER, PULLER) + 180 / BIG).union(gear(COG, PINION, NEAR1[1] - 0.1, NEAR2[1], shift=0.0, turn=_mate(ROLLER, DISC)))
    w = w.cut(_turned(_key(8.15, 0, NEAR2[1] - 1.9), START)).cut(screw((0, 0), NEAR2[1], 1)).cut(rod(1.0, NEAR2[1] - 0.6, 99, *at(8.6, _mate(ROLLER, DISC))))        # its dot belongs beside a dot of the crank disc
    for i in range(6):
        w = w.cut(rod(3.5, 0, NEAR1[1] + 0.01, *at(16.8, 60 * i + 30)))
    return w.translate((ROLLER[0], 0, ROLLER[1]))


def puller_gear():
    return gear(QUICK, SMALL, *NEAR1, shift=0.4, turn=_mate(PULLER, ROLLER)).cut(rod(ROD / 2 + 0.05, 0, 99)).translate((PULLER[0], 0, PULLER[1]))


def disc(turn=90.0):
    """The crank disc.  Its pin stands `sway` from the middle, and runs up and down in the post: so the hopper glides.  `turn`: degrees of the pin."""
    y0, y1 = NEAR2
    w = gear(COG, DISC_TEETH, y0, y1, shift=0.0, turn=_mate(DISC, ROLLER) + 180 / DISC_TEETH - 90)
    r = G.sway
    w = w.cut(rod(BOSS + 0.15, 0, 99)).cut(rod(BOSS + 4.3, y1 - 1.75, 99))
    windows = ring(27.8, 40.0, y0 - 1, y1 + 1)
    for i in range(6):
        windows = windows.cut(plank((0, 0), at(60, 60 * i), 4.0, y0 - 2, y1 + 2))
    w = w.cut(windows.cut(rod(9.5, y0 - 2, y1 + 2, *at(r, 0))))
    for i in range(4):                                                      # there the dot of the roller's gear has to be when the pin is on top, or the cards come too soon or too late
        w = w.cut(rod(1.0, y1 - 0.6, 99, *at(45.5, _mate(DISC, ROLLER) + 90 * i)))
    for i in range(CLICKS):
        one = cq.Workplane("XY").polyline(_click()).close().extrude((RATCHET[1] - RATCHET[0]) / 2, both=True).translate((0, 0, -sum(RATCHET) / 2))
        w = w.cut(one.rotate((0, 0, 0), Y, 360 / CLICKS * i - _mate(DISC, _pawl_at())))             # with the pin on top the pawl is in one of them
    w = w.union(rod(PIN, y1 - 0.1, POST[1] + 0.3, r, 0)).union(_block(r, 2.8, y1, ARM[1] - 1.3)).cut(rod(PILOT / 2, y0 + 0.8, 99, r, 0))
    return _turned(w, turn).translate((DISC[0], 0, DISC[1]))


PIN = 4.0
TOP = CROWN                        # z: nothing is higher
RIM = 10.0                         # mm of the post on both sides of its slot


def _turned(w, deg):
    """Turned about the y axis, from x to z."""
    return w.rotate((0, 0, 0), Y, -deg)


def _block(r, half, y0, y1):
    """The square end of the disc's pin, or the hole for it.  One corner is missing: the arm goes on it in one way only."""
    return _box(r - half, r + half, y0, y1, -half, half).cut(_prism_y([(r + half + 1, half - 2.0), (r + half + 1, half + 1), (r + half - 3.0, half + 1)], y0 - 1, y1 + 1))


def crank_arm(turn=90.0):
    """From the pin to the knob.  It passes in front of the post.  A square block on the disc turns it."""
    y0, y1 = ARM
    r, k = G.sway, at(HAND, LEAD)
    w = plank((r, 0), k, 7.0, y0, y1).union(rod(7.0, y0, y1, r, 0)).union(rod(7.0, y0, y1, *k))
    w = w.cut(_block(r, 2.95, y0 - 1, y1 - 1.2)).cut(rod(SCREW / 2, y0 - 1, 99, r, 0)).cut(bite(k, y0 - 1, y1 + 1))
    w = w.union(rod(STUB, y1 - 0.1, KNOB - 5.2, *k).cut(bite(k, y0, 99)))
    return _turned(w, turn).translate((DISC[0], 0, DISC[1]))


def knob(turn=90.0):
    """It turns on a stub of the crank arm; a screw alone would work itself loose there."""
    y0 = ARM[1] + 0.3
    w = rod(7.5, y0, KNOB - 4).union(_cone(7.5, 8.6, KNOB - 5, KNOB - 3.5)).union(rod(8.6, KNOB - 3.5, KNOB)).cut(rod(SCREW / 2 + 0.15, 0, 99)).cut(rod(3.4, KNOB - 4, 99)).cut(rod(STUB + 0.2, 0, KNOB - 5.0))
    c = _along(turn + LEAD, HAND)
    return w.translate((c[0], 0, c[1]))


def _along(turn, r) -> tuple:
    x, z = at(r, turn)
    return DISC[0] + x, DISC[1] + z


# ------------------------------------------------------------- the drum with the pins
def drum():
    """Five notches, and eleven loose pins that tumble in it.  Its gear is outside the far cheek; a wall of the guard closes it."""
    g, y0, y1 = TOMBOLA, -CHEEK + 0.3, COVER[0] - 0.3
    w = ring(g.r, g.r + g.deep + 1.0, y0, y1).union(rod(g.r + g.deep + 1.0, y0, y0 + 1.6)).union(rod(8.0, -FACE - 0.15, y0 + 0.1)).union(_key(9.0, -FAR1[1], -FACE))
    for i in range(g.notches):
        w = w.cut(_box(g.r - 1, g.r + g.deep, y0 + 1.6, 99, -g.wide / 2, g.wide / 2).rotate((0, 0, 0), Y, -72 * i))
    a, b = _groove(0.5)
    w = w.cut(ring(g.r - 1, g.r + 1.8, a, b)).cut(rod(PILOT / 2, -99, y0 + 1))
    return _turned(w, NOTCH).translate((DRUM[0], 0, DRUM[1]))


def drum_gear():
    w = gear(M, DRUM_TEETH, -FAR1[1], -FAR1[0], shift=0.0, turn=_mate(DRUM, IDLES[1]) + 180 / DRUM_TEETH).cut(_turned(_key(9.15, -99, 99), NOTCH))
    for i in range(6):
        w = w.cut(rod(4.5, -99, 99, *at(13.0, 60 * i + 30)))
    for i in range(5):                                                      # one of its dots belongs opposite the one on the roller
        w = w.cut(rod(0.7, -99, -FAR1[1] + 0.6, *at(18.7, _mate(DRUM, ROLLER) + 72 * i)))
    return w.translate((DRUM[0], 0, DRUM[1]))


def idler(i):
    a, b = (ROLLER, DRUM)[i], IDLES[i]                                      # both are the same piece: opposite each other an even number of teeth has a tooth and a tooth
    w = gear(M, IDLER, -FAR1[1], -FAR1[0], shift=0.0, turn=_mate(IDLES[0], ROLLER) + 180 / IDLER * (1 - i)).cut(rod(SCREW / 2 + 0.15, -99, 99))
    return w.translate((b[0], 0, b[1]))


def pins() -> tuple:
    """(one that closes the gate: no card; one that lets it open): the second has a waist, and the arm's foot does not feel it."""
    g, y0, y1 = TOMBOLA, -CHEEK + 2.2, COVER[0] - 0.5
    a, b = _groove(0.8)
    full = rod(g.pin / 2, y0, y1)
    return full, full.cut(rod(9, a, b).cut(rod(1.1, a - 1, b + 1)))


def lying_pins() -> list:
    """Where the pins may lie when it stands still: one in each notch, the others at the bottom."""
    g = TOMBOLA
    out = [_on(g.r + g.deep - g.pin / 2 - 0.05, NOTCH + 72 * i) for i in range(5)]
    low = [_on(g.r - g.pin / 2 - 0.35, a) for a in (-152, -115.5, -79)] + [_on(3.0, -125), _on(5.6, 165), _on(5.2, 90)]
    return out + low


def spool(s):
    """A rubber band goes round it.  It turns on the axle of the drum: on the far side on the drum's own screw, on the near side on a stub of the cheek.  So its screw is not tight."""
    a, b = (NEAR1 if s > 0 else FAR2)
    w = rod(SPOOL, s * a, s * b).cut(ring(SPOOL - 1.6, SPOOL + 1, *span(s, a + 0.5, b - 0.5)))
    for i in range(5):
        w = w.cut(rod(2.9, -99, 99, *at(9.2, 72 * i)))
    w = w.cut(rod(SCREW / 2 + 0.15, -99, 99)).cut(rod(STUB + 0.15, 0, b - 1.0) if s > 0 else screw((0, 0), -b, -1))
    return w.translate((DRUM[0], 0, DRUM[1]))


# ------------------------------------------------------------- the plate behind the deck
def plate(x=0.0):
    """It presses the deck forward.  Its guides reach forward beside the deck, in the slots of the cheeks.  At the end of its way it drops by a step and stays, until one lifts it by the handle."""
    y, top = CHEEK - 0.5, G.roof[1]
    w = _box(0, 2.6, -y, y, 0.6, top).cut(_box(-1, 1, -99, 99, 0, G.pad)).cut(_box(-1, 5, -30, 30, 26, 52))     # in the step: a strip of cork, 1 mm
    for s, (z, h, far) in itertools.product((-1, 1), zip(GUIDES, HALF, AHEAD)):
        w = w.union(_box(-far, 2.6, *span(s, CHEEK + 0.25, FACE - 0.1), z - h, z + h)).union(_box(0, 2.6, *span(s, y - 1, FACE - 0.1), z - h, z + h))
    for s in (-1, 1):                                                       # the arm for the rubber band, outside the cheek
        outer = NEAR1[1] - 0.3 if s > 0 else FAR2[1]
        z0 = GUIDES[1] - HALF[1]
        w = w.union(_box(-0.9, 2.6, *span(s, FACE - 0.2, outer), z0, GUIDES[1] + HALF[1] - 0.6))
        inner = NEAR1[0] + 0.1 if s > 0 else FAR2[0]
        w = w.union(_box(-3.4, 2.6, *span(s, inner, outer), PULL - 1.2, GUIDES[1])).cut(_box(-9, 9, *span(s, inner + 0.6, 99), PULL, PULL + 2.0))
    w = w.union(_box(0, 2.6, -15.5, 15.5, top - 1, CROWN))
    far, z, up_ = G.roof
    for s in (-1, 1):                                                       # the roof over the last cards, so that they do not creep up
        w = w.union(_prism_y([(2.6, z), (-far, z), (-far - 5, z + up_), (-far - 5, z + up_ + 1.0), (2.6, z + G.chute)], *span(s, *TABS)))
    return w.translate((x, 0, 0))


def anchor(s) -> tuple:
    """Where the rubber band ends: on a peg of the cheek."""
    return REAR - 6.0, CROWN - 4.4


def band(s, plate_=0.0, drop=0.0):
    """A rubber band: from a peg at the back, round the spool in front, to the arm of the plate."""
    a, b = (NEAR1 if s > 0 else FAR2)
    y, (x, z) = span(s, a + 0.8, b - 0.8), anchor(s)
    r = SPOOL - 0.9
    turn = ring(r - 0.6, r + 0.6, *y).translate((DRUM[0], 0, DRUM[1])).cut(_box(DRUM[0], 99, -99, 99, -99, 99))
    return turn.union(plank((DRUM[0], DRUM[1] + r), (x - 3.4, z), 0.6, *y)).union(plank((DRUM[0], DRUM[1] - r), (plate_ - 1.0, PULL + 1.0 - drop), 0.6, *y))


# ------------------------------------------------------------- the frame
SIDE = G.outer + 5.2
WALLS = (-SIDE, SIDE, 117.0)        # x: the cross walls (the middle of each), and the foot on the right
BAR = -31.0                        # z: below it the frame's near side has windows
GROOVE = (-26.6, -23.4)            # z: in this groove the hooks run
NEAR = (48.7, 50.6)                # y, the near side
FAR = (FACE + 0.3, FACE + 3.3)     # and the far one
ENDS = (-SIDE - 4.2, 121.0)        # x


def frame():
    """The near side, with three cross walls.  The hopper's near cheek glides on its upper edge.  Printed on its outer face."""
    (x0, x1), (y0, y1) = ENDS, NEAR
    w = _box(x0, x1, y0, y1, TABLE, -21.2)
    w = w.union(_prism_x([(SLOT, -27.2), (SLOT, COMB), (FACE + 0.05, COMB), (FACE + 0.05, -21.2), (y1, -21.2), (y1, -27.2)], x0, x1))
    for a, b in ((-SIDE + 4.2, -G.half_foot - 4), (-G.half_at + 4, -10), (10, G.half_at - 4), (SIDE + 5.8, WALLS[2] - 4)):
        w = w.cut(_box(a, b, 0, 99, TABLE + 9, BAR))
    for s in (-1, 1):                                                       # a low wall in the middle of each slot, thicker at its foot
        thin, (x, z), (xn, zn), (xt, zt) = G.edge[1], low_wall(s, 0.4), low_wall(s, G.ridge - G.edge[0]), low_wall(s, G.ridge)
        t, e = G.half / 2, thin / 2                                         # its uppermost part is one line of plastic wide: more room for the feet of bent cards
        w = w.union(_prism_y([(x - t, z), (x + t, z), (xn + t, zn - 1), (xn + e, zn), (xt + e, zt), (xt - e, zt), (xn - e, zn), (xn - t, zn - 1)], -SLOT + 1.0, y0 + 0.1))
        w = w.union(_prism_y(roof(s, 0.4), -SLOT + 1.0, y0 + 0.1).cut(_prism_y(roof(s, 0.3, 1.2), -99, 99).cut(_prism_y([(x - t, z - 1), (x + t, z - 1), (xn + t, zn), (xn - t, zn)], -99, 99))))
    w = w.cut(_box(HOOKS[0] - REACH - 7, x1 + 1, y1 - 1.6, 99, *GROOVE))
    for x in WALLS:
        side = 1 if x < 0 else -1
        lean = 0 if x < 100 else -30.0
        wall = _box(x - 1, x + 1, -FAR[0], y0 + 0.1, TABLE, -19.6 + lean).cut(_prism_x([(-34, TABLE + 9), (36, TABLE + 9), (36, -30 + lean), (-34, -30 + lean)], x - 9, x + 9))
        for z in _far_screws(x):                                            # the far side is screwed on these
            c = x - side * 2.4 if x < 100 else x
            wall = wall.union(_loft_post(x, z)).cut(rod(PILOT / 2, -FAR[0] - 1, -FAR[0] + 11, x, z))
        w = w.union(wall)
    w = w.cut(_box(-0.6, 0.6, y0 - 1, y0 + 0.9, -78, -27.2))                  # the edge of the middle wall stands in this groove
    for c in TONGUE_SCREWS:
        w = w.cut(screw(c, y1, 1))
    for c in POST_SCREWS:
        w = w.cut(screw(c, y0, -1))
    return w


def low_wall(s, high) -> tuple:
    """(x, z) of the middle of a low wall, so high above the tray's floor.  It leans like the cards beside it."""
    return s * G.leaning(high), FELT + high


def roof(s, low, less=0.0) -> list:
    """The foot of a low wall: it gets wider to the floor, like a steep roof.  The feet of the cards slide down on it, towards their wall.  `less`: the inside of it, for it is hollow."""
    high, wide = G.toe
    half = lambda h: G.half / 2 + wide * (1 - h / high) - less * math.hypot(high, wide) / high                              # noqa: E731
    top = min(high, high * (1 + (G.half / 2 - less * math.hypot(high, wide) / high) / wide)) if less else high
    (xa, za), (xb, zb) = low_wall(s, low), low_wall(s, top)
    return [(xa - half(low), za), (xa + half(low), za), (xb + max(half(top), 0.01), zb), (xb - max(half(top), 0.01), zb)]


def _far_screws(x) -> tuple:
    return (TABLE + 5.0, -25.0) if x < 100 else (TABLE + 5.0, -55.0)


def _loft_post(x, z):
    """A cross wall gets thicker for a screw at its far end, by a slope of 45 degrees."""
    return _box(x - 3.6, x + 3.6, -FAR[0], -FAR[0] + 12, z - 3.6, z + 3.6).union(
        cq.Workplane("XZ", origin=(x, -FAR[0] + 12, z)).rect(7.2, 7.2).workplane(offset=-3.0).rect(1.9, 7.2).loft())


def far_side():
    """The other side: a doorway for the tray.  The far cheek rides on the beam over it.  Printed flat."""
    (x0, x1), y, foot = ENDS, span(-1, *FAR), WALLS[2] - 3
    w = _box(x0, x1, *y, COMB + 0.2, RAIL).union(_box(x0, -DOOR, *y, TABLE, RAIL)).union(_box(DOOR, SIDE + 5.8, *y, TABLE, RAIL)).union(_box(foot, x1, *y, TABLE, RAIL))
    for x in WALLS:
        for z in _far_screws(x):
            w = w.cut(screw((x, z), -FAR[1], -1))
    return w


DOOR = G.outer + 2.0
TONGUE_SCREWS = ((-3.6, -84.0), (3.6, -84.0))
POST_SCREWS = ((DISC[0] - 3, -84.0), (DISC[0] + 9, -84.0), (DISC[0], -46.0))


def tongue():
    """The wall between the two slots, on a narrow strip with a rib on both sides.  It stands still when the tray is drawn out."""
    r, t, high = G.rib
    f, end, low = G.fin / 2, -SLOT + 1.0, FELT - FOAM + 0.3
    w = _box(-f, f, end, SLOT, low, COMB).union(_box(-f, f, SLOT - 0.1, NEAR[0] + 0.7, -77.5, -28.0)).union(_box(-r - t, r + t, end, NEAR[0], low, FELT - 0.4))
    for s in (-1, 1):
        w = w.union(_box(*span(s, r, r + t), end, NEAR[0], low, FELT + high))
    w = w.union(_box(-r - t, r + t, 34, NEAR[0], low, FELT + high))
    for c in TONGUE_SCREWS:
        w = w.cut(rod(PILOT / 2, NEAR[0] - 12, 99, *c))
    return w


def tray(out=0.0):
    """The cards land in it.  Drawn out to the far side it leaves the middle wall behind, and all four piles are in one box.  Through the notches in its ends two hands push them together."""
    x, r, t, high = G.walls[-1] - G.fin / 2, *G.rib
    z0, floor_, y = TABLE + 0.2, FELT - FOAM, SLOT
    w = _box(-x - 1.4, x + 1.4, -y - 1.4, y + 1.2, z0, floor_)
    w = w.union(_box(-x - 1.4, x + 1.4, -y - 1.4, -y, z0, -19.4)).union(_box(-x - 1.4, x + 1.4, y, y + 1.2, z0, -27.6))
    for s in (-1, 1):
        e = _box(*span(s, x, x + 1.4), -y - 1.4, y - 0.3, z0, COMB - 0.2).cut(_box(*span(s, x - 1, x + 9), -24, 24, FELT + 14, 0))
        w = w.union(e).union(_box(*span(s, x + G.fin / 2 - r - t, x + G.fin / 2 - r), -y, y, floor_ - 0.1, FELT + high))
    w = w.cut(_box(-r - t - 0.5, r + t + 0.5, y - 1, y + 9, floor_, FELT + high + 0.8)).cut(_box(-1.0, 1.0, y - 1, y + 9, floor_, 0))
    for s in (-1, 1):
        (xa, za), (xb, zb), free = low_wall(s, -FOAM), low_wall(s, G.ridge), G.half / 2 + 0.4
        w = w.cut(_prism_y([(xa - free, za), (xa + free, za), (xb + free, zb), (xb - free, zb)], y - 1, y + 9))
        (xl, zl), (xr, zr), (xc, zc), (xd, zd) = roof(s, 0.0)
        w = w.cut(_prism_y([(xl - 0.4, floor_), (xr + 0.4, floor_), (xr + 0.4, zr + 0.3), (xc + 0.4, zc + 0.5), (xd - 0.4, zd + 0.5), (xl - 0.4, zl + 0.3)], y - 1, y + 9))
    for a, b in ((7 - G.outer, -40), (-27, -14), (14, 27), (40, G.outer - 7)):               # windows: one can see the piles
        w = w.cut(_box(a, b, -99, -y + 0.01, FELT + 16, -34)).cut(_box(a, b, y - 0.01, 99, FELT + 16, -40))
    w = w.union(_prism_x([(-y - 1.3, FELT + 5), (-y - 1.3, FELT + 13), (-y - 5.6, FELT + 13), (-y - 5.6, FELT + 11.5)], -30, 30))      # a grip
    return w.translate((0, -out, 0))


def guide(z) -> float:
    """x of the pin, when it is so far above the middle of the disc: the slot in the post is a flat S."""
    return DISC[0] + G.swerve(z / G.sway)


def _outline_of(way, r, y0, y1):
    """All that is nearer than r to a curve (x, z)"""
    normal = lambda p, q: np.array([q[1] - p[1], p[0] - q[0]]) / math.dist(p, q) * r                                            # noqa: E731
    sides = [normal(way[max(i - 1, 0)], way[min(i + 1, len(way) - 1)]) for i in range(len(way))]
    w = _prism_y([tuple(p + n) for p, n in zip(way, sides)] + [tuple(p - n) for p, n in zip(way[::-1], sides[::-1])], y0, y1)
    return w.union(rod(r, y0, y1, *way[0])).union(rod(r, y0, y1, *way[-1]))


def gives(force: float) -> float:
    """mm that the top of the post goes to the side.  Its two rims are beams that hold together at the top."""
    long, stiff = 2 * G.sway + PIN, 2 * (POST[1] - POST[0]) * RIM ** 3 / 12          # mm, mm4
    return force * long ** 3 / (12 * 2500 * stiff)                          # 2500 N/mm2: PLA, a little less than on paper


def post():
    """The pin of the crank disc runs up and down in it.  Printed on its outer face."""
    x, (y0, y1), wide = DISC[0], POST, PIN + RIM
    low = DISC[1] - DISC_TEETH / 2 - 2.6                                    # below the disc it is thicker
    band = lambda z: (guide(z), DISC[1] + z)                                # noqa: E731
    w = _outline_of([band(z) for z in np.linspace(-G.sway, G.sway, 41)], wide, y0, y1)
    (bx, bz), foot = band(-G.sway), TABLE + 26
    w = w.union(_prism_y([(x - 14, TABLE), (x + 14, TABLE), (x + 14, foot), (bx + wide, bz), (bx - wide, bz), (x - 14, foot)], y0, y1))
    w = w.union(_box(x - 12, x + 12, NEAR[1], y0 + 0.1, TABLE, low)).cut(_box(x - 7, x + 7, NEAR[1] - 1, y1 - 2.0, TABLE + 14, -52))
    w = w.cut(_outline_of([band(z) for z in np.linspace(-G.sway, G.sway, 61)], PIN + 0.15, 0, 99)).cut(_box(-99, 99, 0, 99, TOP, 199))
    for c in POST_SCREWS:
        w = w.cut(rod(PILOT / 2, NEAR[1] - 1, POST[1] - 0.6, *c))
    return w


# ------------------------------------------------------------- everything
HOPPER = ("cheek_near", "cheek_far", "cap", "floor", "lip", "sole_right", "sole_left", "shoe", "front", "guard", "strips", "roller", "big_gear", "puller_gear",
          "disc", "crank_arm", "knob", "drum", "drum_gear", "idler0", "idler1", "spool_near", "spool_far", "plate", *(f"pin{i}" for i in range(TOMBOLA.pins)), "rod", "sleeves", "tread", "band_near", "band_far", "band_strips")


def pieces() -> dict:
    """name -> Piece, each where it sits in the machine with the hopper in the middle and empty."""
    full, slim = pins()
    return {
        "frame": Piece(frame(), (X, -90)), "far_side": Piece(far_side(), (X, 90)), "tongue": Piece(tongue()), "tray": Piece(tray()), "post": Piece(post(), (X, -90)),
        "cheek_near": Piece(cheek(1), (X, 90)), "cheek_far": Piece(cheek(-1), (X, -90)), "cap": Piece(cap(), (X, 90)),
        "floor": Piece(floor(), (X, 180)), "lip": Piece(lip(), (X, 180)), "sole_right": Piece(sole_right()), "sole_left": Piece(sole_left()), "shoe": Piece(shoe()), "front": Piece(front(), (Y, -90)),
        "guard": Piece(guard(), (X, 180)), "strips": Piece(strips(), (Y, 90)), "roller": Piece(roller(), (X, -90)), "big_gear": Piece(big_gear(), (X, 90)), "puller_gear": Piece(puller_gear(), (X, 90)),
        "disc": Piece(disc(), (X, 90)), "crank_arm": Piece(crank_arm(), (X, 90)), "knob": Piece(knob(), (X, -90)),
        "drum": Piece(drum(), (X, 90)), "drum_gear": Piece(drum_gear(), (X, 90)), "idler": Piece(idler(0), (X, 90), many=2),
        "spool_near": Piece(spool(1), (X, 90)), "spool_far": Piece(spool(-1), (X, 90)), "plate": Piece(plate(), (Y, 90)),
        "pin_full": Piece(full, (X, 90), many=TOMBOLA.pins - TOMBOLA.slim), "pin_slim": Piece(slim, (X, 90), many=TOMBOLA.slim),
    }


def spare() -> dict:
    """Pieces that take the place of others: the lip for double-sleeved cards."""
    return {"lip_double": Piece(lip(DOUBLE), (X, 180))}


def bought() -> dict:
    """What is not printed, as solids in their places."""
    sleeves = cq.Workplane(obj=cq.Compound.makeCompound([rod(G.puller, a, b, *PULLER).cut(rod(ROD / 2, a - 1, b + 1, *PULLER)).val() for a, b in G.bands]))
    tread = _turned(_prism_y(_tread() + _tread(-2.95)[::-1], -G.grip / 2, G.grip / 2), START).translate((ROLLER[0], 0, ROLLER[1]))
    return {"rod": rod(ROD / 2, -FACE + 0.1, NEAR1[1], *PULLER), "sleeves": sleeves, "tread": tread, "band_near": band(1), "band_far": band(-1), "band_strips": small_band()}


def built() -> dict:
    """name -> solid: the whole machine."""
    out = {n: p.solid for n, p in pieces().items()}
    for n in ("idler", "pin_full", "pin_slim"):
        del out[n]
    full, slim = pins()
    loose = {f"pin{i}": (full if i in (1, 7) else slim).translate((x, 0, z)) for i, (x, z) in enumerate(lying_pins())}
    return {**out, **{f"idler{i}": idler(i) for i in (0, 1)}, **loose, **bought()}


class Screw(NamedTuple):
    """One of 3 mm, across the machine."""
    what: str                      # it is for
    at: tuple                      # x, z
    side: int                      # its head is on this side of the machine: -1 far, 1 near
    parts: tuple                   # through which it goes, and in which it bites
    long: int                      # mm
    head: float                    # mm from the middle: there its head lies
    flat: bool = False             # a flat head, that stands out: otherwise it is sunk


def screws() -> list:
    out = []
    for s, end in ((-1, "far"), (1, "near")):
        for part, some in TIES.items():
            out += [Screw(part, c, s, (f"cheek_{end}", part), 8 if part == "sole_left" else 12, FACE) for c in some]       # behind the short one the shoe slides
    for x in WALLS:
        out += [Screw("far side", (x, z), -1, ("far_side", "frame"), 12, FAR[1]) for z in _far_screws(x)]
    out += [Screw("tongue", c, 1, ("frame", "tongue"), 12, NEAR[1]) for c in TONGUE_SCREWS]
    out += [Screw("post", c, 1, ("frame", "post"), 10, NEAR[0]) for c in POST_SCREWS]                         # their heads are inside
    out += [Screw("cap", c, 1, ("cap", "cheek_near"), 8, NEAR2[1]) for c in _cap_holes()]
    return out + [Screw("roller", ROLLER, 1, ("big_gear", "roller"), 10, NEAR2[1]), Screw("near spool", DRUM, 1, ("spool_near", "cheek_near"), 6, NEAR1[1], True),
                  Screw("drum", DRUM, -1, ("spool_far", "drum"), 8, FAR2[1]), *[Screw("idler", c, -1, (f"idler{i}", "cheek_far"), 6, FAR1[1], True) for i, c in enumerate(IDLES)],
                  Screw("crank arm", (DISC[0], DISC[1] + G.sway), 1, ("crank_arm", "disc"), 8, ARM[1], True), Screw("knob", _along(90 + LEAD, HAND), 1, ("knob", "crank_arm"), 12, KNOB - 4, True)]


def driven() -> dict:
    """name -> solid: the screws in their places."""
    out = {}
    for i, one in enumerate(screws()):
        y, s = one.side * one.head, one.side if one.what == "post" else -one.side                                # s: the way it goes in
        head = rod(2.8, *sorted((y, y - s * 2.0)), *one.at) if one.flat else cq.Workplane(obj=cq.Solid.makeCone(2.8, 1.5, 1.3, cq.Vector(one.at[0], y, one.at[1]), cq.Vector(0, s, 0)))
        out[f"screw{i}"] = rod(1.5, *sorted((y, y + s * one.long)), *one.at).union(head)
    return out


class Step(NamedTuple):
    what: str                      # that one does
    pieces: tuple                  # they come ...
    way: tuple                     # ... from there: a direction (x, y, z)
    to: tuple                      # what is there already
    shut: float = 0.0              # degrees that the strips are turned meanwhile


def assembly() -> list:
    """How to put it together: everything comes from one side, straight.  Four small groups first; then the hopper grows on its far cheek; then the frame; then both together.  glider_build.py draws it."""
    near, far, left, right, under, over = (0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0), (0, 0, -1), (0, 0, 1)
    pins_ = tuple(f"pin{i}" for i in range(TOMBOLA.pins))
    first = [
        Step("The floor upside down.  The lip into its slots, then four soft springs between the pins.", ("lip",), under, ("floor",)),
        Step("The strips into the guard.  Their foot goes in through the slanting slot.", ("strips",), (IN[0], 0, IN[1]), ("guard",)),
        Step("Lay the shoe on the left sole.", ("shoe",), over, ("sole_left",)),
        Step("Silicone tube on the steel rod.  Lay it on the right sole.", ("rod", "sleeves"), over, ("sole_right",))]
    plan = [
        ("Lay the far cheek down.  The drum into its hole, open side up.  11 pins into the drum.", ("drum", *pins_), near),
        ("Guard and strips on top.  Hold the strips forward, then their foot fits in.", ("guard", "strips"), near, 2.8),
        ("The roller with its foam.  Its bare side looks at the strips.", ("roller", "tread"), near),
        ("The right sole with the rod.", ("sole_right", "rod", "sleeves"), near),
        ("The left sole with the shoe, from below.", ("sole_left", "shoe"), under),
        ("The front, with three springs between it and the shoe.", ("front",), left),
        ("The floor with the lip.", ("floor", "lip"), near),
        ("The plate: hold it where the cheek has a gap for its arm.", ("plate",), near),
        ("The near cheek on top.  Eight screws on each side.", ("cheek_near",), near),
        ("A spool, its screw a little loose.", ("spool_near",), near),
        ("The gears of roller and puller together.  A drop of glue on the rod.", ("big_gear", "puller_gear"), near),
        ("The crank disc: turn its pin to the top.", ("disc",), near), ("The cap holds it.", ("cap",), near),
        ("The gear of the drum.", ("drum_gear",), far),
        ("A small gear, its screw a little loose.", ("idler0",), far), ("The other small gear.", ("idler1",), far), ("The other spool, its screw a little loose.", ("spool_far",), far)]
    hopper, there = [], ("cheek_far",)
    for what, some, way, *shut in plan:
        hopper.append(Step(what, some, way, there, *shut))
        there += some
    frame_ = ("frame", "tongue", "far_side")
    turning = ("post", "crank_arm", "knob")
    return [*first, *hopper,
            Step("Now the frame.  The middle wall comes from inside, its two screws from outside.", ("tongue",), far, frame_[:1]),
            Step("The far side, with six screws.", ("far_side",), far, frame_[:2]),
            Step("Push the hopper on the frame, from the longer end.", there, right, frame_),
            Step("The post, over the pin of the disc.  Three screws from inside.", turning[:1], near, there + frame_),
            Step("The crank arm.", turning[1:2], near, there + frame_ + turning[:1]),
            Step("The knob.", turning[2:], near, there + frame_ + turning[:2]),
            Step("The tray, from the far side.", ("tray",), far, there + frame_ + turning),
            Step("A small rubber band, from the lever of the strips to the hook on the front.", ("band_strips",), left, there + frame_ + turning + ("tray",)),
            Step("Two long ones: from the peg round the spool to the arm of the plate.", ("band_near", "band_far"), over, there + frame_ + turning + ("tray", "band_strips"))]


def way_in(found: dict, step: Step, away=(0.5, 1.5, 4.0, 9.0, 20.0, 45.0, 90.0)) -> list:
    """What these pieces run into on their way to their place: (how far away they still are, name, name, mm3).  Pins roll out of the way, and rubber gives way."""
    soft = lambda n: n.startswith(("pin", "band", "tread"))                  # noqa: E731
    out, x = [], STRIPS[0] + float(G.place(math.radians(90)))
    for dist in away:
        here = {n: found[n] for n in (*step.to, *step.pieces) if not soft(n)}
        if step.shut:
            here["strips"] = here["strips"].rotate((x, 0, STRIPS[1]), (x, 1, STRIPS[1]), -step.shut)
        for n in step.pieces:
            if n in here:
                here[n] = here[n].translate(tuple(dist * c for c in step.way))
        out += [(dist, *c) for c in clashes(here, of=step.pieces) if (c[0] in step.pieces) != (c[1] in step.pieces)]
    return out


def held(parts) -> tuple:
    """The names of the screws that sit in these parts, and go along with them."""
    return tuple(f"screw{i}" for i, one in enumerate(screws()) if one.parts[1] in parts)


def drivers() -> list:
    """(the screw, a rod: the way of its head, and of the screwdriver)"""
    return [(one, rod(3.0, NEAR[0] - 199, NEAR[0] - 0.3, *one.at) if one.what == "post" else rod(3.0, *span(one.side, one.head + 0.3, 199), *one.at)) for one in screws()]


def size(found: dict) -> tuple:
    """(x0, x1, y0, y1, z0, z1) of these solids."""
    b = cq.Compound.makeCompound([v for w in found.values() for v in w.vals()]).BoundingBox()
    return b.xmin, b.xmax, b.ymin, b.ymax, b.zmin, b.zmax


def moved(found: dict, crank=0.0, plate_=0.0, drop=0.0, out=0.0, shut=0.0) -> dict:
    """The machine when the crank has turned by so many degrees from where it is drawn (the pin is on top there), with the plate so far back (and down in its step), the tray drawn out,
    and the strips turned by so many degrees out of the gate (shut > 0 closes it)."""
    new = dict(found)

    def turn(names, about, deg):
        for n in names:
            if n in new:
                new[n] = new[n].rotate((about[0], 0, about[1]), (about[0], 1, about[1]), -deg)
    turn(("disc", "crank_arm", "knob", *held(("disc", "crank_arm"))), DISC, crank)
    r = -crank * DISC_TEETH / PINION
    turn(("roller", "tread", "big_gear", *held(("roller",))), ROLLER, r)
    turn(("puller_gear", "rod", "sleeves"), PULLER, -r * BIG / SMALL)
    turn(("idler0",), IDLES[0], -r * DRIVE / IDLER)
    turn(("idler1",), IDLES[1], r * DRIVE / IDLER)
    turn(("drum", "drum_gear", *(f"pin{i}" for i in range(TOMBOLA.notches)), *held(("drum",))), DRUM, -r * DRIVE / DRUM_TEETH)              # the other pins lie at the bottom, and tumble
    turn(("strips",), STRIPS, shut)
    if "plate" in new:
        new["plate"] = new["plate"].translate((plate_, 0, -drop))
    for n, s in (("band_near", 1), ("band_far", -1)):
        if n in new:
            new[n] = band(s, plate_, drop)
    if "tray" in new:
        new["tray"] = new["tray"].translate((0, -out, 0))
    car = float(G.place(math.radians(90 + crank)))                          # the pin stays in the post
    for n in (*HOPPER, *held(HOPPER)):
        if n in new:
            new[n] = new[n].translate((car, 0, 0))
    return new


def record(turns: float, seed: int, speed: float) -> list:
    """The pins that come to the foot of the strips, one after the other; -1: none.  The slim ones have the numbers up to `slim`."""
    g = tombola(speed=speed)
    return [pin for _, _, pin in run(turned(turns, seed, g), seed, g)[0]]


if __name__ == "__main__" and sys.argv[1] == "--pins":
    from multiprocessing import Pool
    with Pool() as pool:
        KEPT.write_text(json.dumps([r[10:] for r in pool.starmap(record, [(62, s, v) for s in range(4) for v in (1.3, 1.9)])]))
elif __name__ == "__main__":
    where = Path(sys.argv[1])
    where.mkdir(parents=True, exist_ok=True)
    for name, piece in {**pieces(), **spare()}.items():
        lying = cq.Compound.makeCompound(piece.lying.vals())
        b = lying.BoundingBox()
        cq.exporters.export(cq.Workplane(obj=lying), str(where / f"{name}.stl"), tolerance=0.05, angularTolerance=0.2)
        print(f"{piece.many:2d} x {name:12s} {b.xlen:5.0f} x {b.ylen:4.0f} x {b.zlen:4.0f} mm, needs a bed of {piece.room:.0f} mm, {len(piece.solid.solids().vals())} solid(s), {piece.many * lying.Volume() / 1000:.1f} cm3")
