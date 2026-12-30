"""The parts of version 6, the wheel, as they come from a printer with a 256 mm bed.

Every surface that a card touches is where the physics model in wheel.py has it: both read the same numbers.
The model does not check whether two parts of the machine are in the same place.  This file does (`clashes`).

The machine's frame: the axle of the wheel is the y axis, x to the right, z up, millimetres.  The crank is on the side y > 0.
The feeder has a frame of its own (`up`): z goes up along the card, x from the roller into the deck.

Usage:  python wheel_print.py DIR           writes one STL for each piece, lying as it is printed
"""

from __future__ import annotations

import itertools
import math
import sys
from functools import lru_cache
from pathlib import Path

import cadquery as cq

from car5_print import Piece
from dealer import Dealer
from dealer_film import _rod
from pindrum import Drum
from shuttle import _box, _prism_y
from wheel import Wheel

X, Y = (1, 0, 0), (0, 1, 0)
CARD = 0.58
HY = Dealer().card_y / 2           # half a card, along the axle
FIN = HY + 1.2                     # half the length of the fins
IN, OUT = HY + 4, HY + 8           # the faces of the side walls
CHEEK = HY + 0.7                   # the inner faces of the feeder's walls: they lead the cards
DISC = 1.6                         # both ends of the wheel
SKIN = 1.26                        # the wall between the fingers: three lines of a 0.4 nozzle
BASE = HY + 2                      # the inner faces of the stand: they lead the cards into the tray
RING = (OUT + 1.5, OUT + 9.5)      # y, the teeth round the wheel
MODULE, WHEEL_TEETH, PINION_TEETH = 1.5, 144, 12
ROLLER_TEETH, PULLER_TEETH = 41, 13         # module 1, on the other side
TOMBOLA = Drum()                   # the pins in it say which slots get a card, see pindrum.py
DRUM, PINS, FULL = TOMBOLA.r, TOMBOLA.pins, TOMBOLA.pins - TOMBOLA.slim
PIN, WAIST, NOTCH, DEEP = TOMBOLA.pin, 2.4, TOMBOLA.wide, TOMBOLA.deep
FEEL = TOMBOLA.feel                # the lever's foot feels the pins here, degrees
ROD, SCREW, PILOT = 5.0, 3.4, 2.6  # the puller's steel rod; holes for screws of 3 mm to go through, and to bite


# ------------------------------------------------------------- shapes
def at(r, deg) -> tuple:
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def up(w, g: Wheel):
    """From the feeder's frame to the machine's."""
    x, z = spot(g, 0, 0)
    return w.rotate((0, 0, 0), Y, 90 - g.at).translate((x, 0, z))


def spot(g: Wheel, x, z) -> tuple:
    """A point (x, z) of the feeder's frame in the machine's."""
    a = math.radians(g.at)
    return x * math.sin(a) + (g.floor + z) * math.cos(a), -x * math.cos(a) + (g.floor + z) * math.sin(a)


def rod(r, y0, y1, x=0.0, z=0.0):
    return _rod(r, *sorted((y0, y1)), x, z)


def _cone(r0, r1, y0, y1, x=0.0, z=0.0):
    return cq.Workplane(obj=cq.Solid.makeCone(r0, r1, y1 - y0, cq.Vector(x, y0, z), cq.Vector(0, 1, 0)))


def ring(r0, r1, y0, y1):
    return rod(r1, y0, y1).cut(rod(r0, y0 - 1, y1 + 1))


def curve(points, closed=True) -> list:
    """(r, degrees) points, with the arcs between them filled in.  Not `closed`: a part of an outline, from the first point to the last."""
    out = [] if closed else [at(*points[-1])]
    for (r0, a0), (r1, a1) in zip(points, points[1:] + points[:1] * closed):
        n = max(1, math.ceil(abs(a1 - a0) / 3))
        out += [at(r0 + (r1 - r0) * i / n, a0 + (a1 - a0) * i / n) for i in range(n)]
    return out if closed else out[1:] + out[:1]


def sector(r0, r1, a0, a1, y0, y1):
    return _prism_y(curve([(r0, a0), (r0, a1), (r1, a1), (r1, a0)]), *sorted((y0, y1)))


def plank(p, q, half, y0, y1):
    """A bar from p to q, (x, z), so thick on both sides of that line."""
    l = math.dist(p, q)
    nx, nz = -(q[1] - p[1]) / l * half, (q[0] - p[0]) / l * half
    return _prism_y([(p[0] + nx, p[1] + nz), (q[0] + nx, q[1] + nz), (q[0] - nx, q[1] - nz), (p[0] - nx, p[1] - nz)], *sorted((y0, y1)))


def gear(module, teeth, y0, y1, shift=0.0, play=0.1, turn=0.0):
    """An involute gear about the origin.  `shift`: how far its teeth stand out, in modules; what one gear gets the other must lose."""
    a = math.radians(20)
    inv = lambda t: math.tan(t) - t                                         # noqa: E731
    pitch, base = module * teeth / 2, module * teeth / 2 * math.cos(a)
    foot, top = pitch - (1.25 - shift) * module, pitch + (1 + shift) * module
    half = lambda r: (math.pi / 2 + 2 * shift * math.tan(a)) / teeth + inv(a) - inv(math.acos(min(base / r, 1))) - play / 2 / pitch       # noqa: E731
    first = max(base, foot + 0.05)
    rs = [foot] + [first + (top - first) * i / 5 for i in range(6)]
    p = []
    for i in range(teeth):
        c = 2 * math.pi * i / teeth + math.radians(turn)
        p += [(r * math.cos(c - half(r)), r * math.sin(c - half(r))) for r in rs]
        p += [(r * math.cos(c + half(r)), r * math.sin(c + half(r))) for r in rs[::-1]]
    return _prism_y(p, *sorted((y0, y1)))


def screw(c, face, s, r=SCREW / 2):
    """A hole for a countersunk screw of 3 mm.  Its head lies flush in the face at y = `face`, and it goes in towards -s."""
    x, z = c
    cone = cq.Workplane(obj=cq.Solid.makeCone(3.3, r, 3.3 - r, cq.Vector(x, face + s * 0.05, z), cq.Vector(0, -s, 0)))
    return rod(r, face + s, face - s * 9, x, z).union(cone)


def bite(c, y0, y1):
    """A hole for its thread."""
    return rod(PILOT / 2, y0, y1, *c)


def hexagon(across, y0, y1):
    return _prism_y([at(across / math.sqrt(3), 60 * i) for i in range(6)], *sorted((y0, y1)))


# ------------------------------------------------------------- where the axles are
def places(g: Wheel) -> dict:
    """The axles, (x, z) in the machine's frame."""
    return {"roller": spot(g, g.poke - g.roller, g.axle), "puller": spot(g, CARD + g.room + g.puller, g.nip), "strips": spot(g, *g.pivot)}


def slots_by(g: Wheel, wheel=0.0) -> float:
    """How far the machine is in its rhythm, in slots (u in wheel.py), when the wheel has turned by so many degrees from where it is drawn.
    At a whole number the middle of a slot is `aim` before the gate, and the roller begins to push."""
    return (wheel + g.step / 2 - g.at - g.aim) / g.step


def notch(g: Wheel) -> float:
    """Where a notch of the tombola drum is drawn, degrees.  Its pin has to be in the middle of the lever's foot when the strips are half way through their stay."""
    return FEEL - g.step * ((g.swap[1] - 0.5 - slots_by(g)) % 1)


# ------------------------------------------------------------- the wheel
def low_(g: Wheel) -> float:
    """Between its teeth a fin ends at this radius, and so do the discs."""
    return g.rim - 0.5 - g.comb - 1


def wheel(g: Wheel):
    """Hub, fins and one disc.  Stands on the disc when it is printed; the teeth of the fins have slopes of 45 degrees below."""
    core, low, tip = g.hub - 5, low_(g), g.rim - g.tip                      # 5 mm of slow foam go round the hub, in each slot
    w = rod(core, -FIN - DISC, FIN).union(ring(core - 1, low, -FIN - DISC, -FIN))
    fin = _box(core - 1, low, -FIN - 1, FIN, -g.fin / 2, g.fin / 2).union(_box(45, 75, FIN - 1, FIN + DISC, -g.fin / 2, g.fin / 2))
    for y0, y1 in g.bands:
        side = [(low - 1, y0 - (tip - low) - 1), (low, y0 - (tip - low)), (tip, y0), (tip, y1), (low - 1, y1)]
        fin = fin.union(cq.Workplane("XY").polyline(side).close().extrude(g.fin).translate((0, 0, -g.fin / 2)))
    for i in range(g.slots):
        w = w.union(fin.rotate((0, 0, 0), Y, -i * g.step))
    cone = cq.Workplane(obj=cq.Solid.makeCone(12.25, 1.75, 10.5, cq.Vector(0, FIN - 48, 0), cq.Vector(0, 1, 0)))
    return w.cut(hexagon(24.3, FIN - 18, FIN + 3)).cut(rod(1.75, FIN - 45, FIN)).cut(rod(12.25, -FIN - 3, FIN - 48)).cut(cone)


def disc(g: Wheel):
    """The other disc: the fins stick in its slots, and the hub of the crank wheel holds it."""
    w = ring(14.6, low_(g), FIN, FIN + DISC)
    for i in range(g.slots):
        w = w.cut(_box(44.7, 75.3, -300, 300, -g.fin / 2 - 0.12, g.fin / 2 + 0.12).rotate((0, 0, 0), Y, -i * g.step))
    return w


def crank_wheel(g: Wheel):
    """Crank, teeth and tombola drum in one.  Printed with its outer face down."""
    y0, y1 = RING
    r = MODULE * WHEEL_TEETH / 2
    x, z = places(g)["roller"]
    w = gear(MODULE, WHEEL_TEETH, y0, y1 + 2.4, shift=-0.3, turn=math.degrees(math.atan2(z, x)) + 180 / WHEEL_TEETH).cut(rod(r - 6, y0 - 1, y1))
    a = 360 / g.slots
    drum = ring(DRUM, DRUM + DEEP + 3, OUT + 0.6, y1 + 1)
    half = NOTCH / 2
    for i in range(g.slots):
        drum = drum.cut(_box(DRUM - 1, DRUM + DEEP, -300, 300, -half, half).rotate((0, 0, 0), Y, -(notch(g) + i * a)))
    drum = drum.cut(ring(DRUM - 1, DRUM + 2.6, *_blade_y(0.4)))
    w = w.union(drum).union(rod(16, FIN + 2, y1 + 1)).union(hexagon(24, FIN - 16, FIN + 3))
    w = w.cut(_open(DRUM + DEEP + 5, r - 7.5, y0 - 2, y1 + 5, range(0, 360, 60)))
    for i in range(g.slots):                                                # a dot for each slot: there the pinion's dot has to be, or the cards come too soon or too late
        w = w.cut(rod(1.5, y1 + 1.4, y1 + 3, *at(r - 5, math.degrees(math.atan2(z, x)) + i * a)))
    return w.cut(rod(SCREW / 2 + 0.6, FIN - 20, y1 + 5)).cut(rod(4.5, y1 - 2, y1 + 5)).union(rod(9, y0 + 2, y1 + 1, 62, 0)).cut(rod(SCREW / 2, y0 - 1, y1 + 5, 62, 0))


def _blade_y(more=0.0) -> tuple:
    m = (OUT + 0.7 + RING[1] - 0.3) / 2
    return m - 1.3 - more, m + 1.3 + more


def pins(g: Wheel) -> tuple:
    """(one that opens the gate, one that does not): the second has a waist, and the lever's foot does not feel it."""
    y0, y1 = OUT + 0.7, RING[1] - 0.3
    m = sum(_blade_y()) / 2
    x, z = at(DRUM + DEEP - PIN / 2, notch(g))
    full = rod(PIN / 2, y0, y1, x, z)
    slim = full.cut(rod(PIN, m - 2.2, m + 2.2, x, z).cut(rod(WAIST / 2, m - 3, m + 3, x, z)))
    return full, slim


# ------------------------------------------------------------- the housing
def _tilted(points, y0, y1, lift):
    """A finger, in slabs.  Its lower side, as it is printed, is a slope of 45 degrees: a printer needs nothing under that.
    `lift`: how far it stands in from the casing.  Its upper side makes room for the teeth of the fins, which have such slopes too."""
    low, slabs = _low(points), []
    if y0 > -FIN + 1:
        n = 3
        slabs += [(y0 + lift * i / 3, y0 + lift * (i + 1) / 3, low + lift * (1 - i / 3)) for i in range(1, n)]
        y0 += lift
    if y1 < FIN - 2:
        slabs += [(y1 - 3.6 + 0.9 * i, y1 - 2.7 + 0.9 * i, low + 0.9 * (i + 1)) for i in range(4)]
        y1 -= 3.6
    slabs.append((y0, y1, 0.0))
    w = None
    for a, b, least in slabs:
        least = min(least, max(math.hypot(*p) for p in points) - 0.3)
        p = [(x * k, z * k) for x, z in points for k in [max(1.0, least / math.hypot(x, z))]]
        p = [c for c, d in zip(p, p[1:] + p[:1]) if math.dist(c, d) > 0.03]
        one = _prism_y(p, a, b)
        w = one if w is None else w.union(one)
    return w


def _low(points) -> float:
    return min(math.hypot(*p) for p in points)


def combs(g: Wheel) -> list:
    """The outlines of a finger behind the gate and of one before it, with its tooth beside the path of the card."""
    r, outer = g.rim + 0.7 + 0.35, g.rim + 0.7 + 0.8                        # they end inside the skin of the casing
    deep, shy = g.rim - 0.5 - g.comb, g.rim - 0.5 - g.shy
    b0, b1, b2 = g.calm_by
    behind = curve([(deep, g.at + b0), (deep, g.at + b1), (r, g.at + b2), (outer, g.at + b2), (outer, g.at + 7)], False) + [at(r + g.lead + 0.6, g.at + g.near + 1.0), at(r + g.lead - 0.6, g.at + g.near - 0.05)]
    a, b = g.ready_by
    back = CARD + g.tooth
    before = curve([(outer, g.at - a), (r, g.at - a), (shy, g.at - b), (shy, g.at - 2.2)], False)
    foot = shy - g.floor + 0.05
    before += [spot(g, back + 2.4, foot), spot(g, back, foot + 0.4), spot(g, back, g.nip + 0.5), spot(g, back + 0.9, g.nip + 0.5), spot(g, back + 3.8, g.nip - 5.6)]
    before += curve([(outer, g.at - 8), (outer, g.at - a)], False)[:-1]
    return [behind, before]


def outline(g: Wheel, s=1):
    """A side wall: round, with a neck for the feeder and two feet.  The far one is higher where the latch turns."""
    neck = [spot(g, x, z) for x, z in ((-FRONT, -26), (-FRONT, 6), (-34, 34), *(() if s > 0 else ((-13, 34), (-11, 43.5), (0, 43.5))), (6, 34), (30, 12), (62, 8), (74, -30), (60, -60), (-10, -60))]
    w = rod(103, 0, 4).union(_prism_y(neck, 0, 4))
    for a in (225, 315):
        w = w.union(plank(at(60, a), at(124, a), 13, 0, 4))
    return w


def _feet(r=117.5) -> list:
    return [at(r, a) for a in (225, 315)]


def _open(r0, r1, y0, y1, spokes, half=5.0):
    """A ring to cut away, but for some spokes (degrees): walls are thick only where something needs them."""
    w = ring(r0, r1, y0, y1)
    for a in spokes:
        w = w.cut(plank((0, 0), at(r1 + 9, a), half, y0 - 1, y1 + 1))
    return w


def _holes(g: Wheel) -> list:
    """Where the cheeks of the feeder are screwed on: (x, z) in the feeder's frame."""
    return [(-34, 12), (20, 9), (55, 0)]


JOINTS = (18.5, 95.0)              # degrees: between them are the fingers of the feeder
POSTS = (-30, 8, 150)              # degrees: they hold the walls apart
AWAY = 103.5                       # and stand so far out: the shutter goes by inside


def rails(g: Wheel, s) -> cq.Workplane:
    """The two rails on a side wall that the cards' edges ride on.  The teeth of the fins turn beyond them, so they get narrower there."""
    out, w = g.rim + 0.3, None
    for track in g.tracks[:2]:
        for i in range(5):                                                  # in steps of 45 degrees
            y0, y1 = (g.rails[0], IN + 0.5) if i == 0 else (g.rails[0] - 0.9 * i, g.rails[0] - 0.9 * (i - 1))
            path = [(min(r + 0.9 * i, out - 0.1), a) for r, a in track]
            one = _prism_y(curve(path + [(out, path[-1][1]), (out, path[0][1])]), *sorted((s * y0, s * y1)))
            w = one if w is None else w.union(one)
    return w


def _wall(g: Wheel, s=1):
    w = outline(g, s)
    for a in POSTS:
        w = w.union(rod(5.5, 0, 4, *at(AWAY, a)))
    return w


def side_far(g: Wheel):
    """One side wall, with the bearing of the wheel, two rails and the posts.  Printed standing on the wall: nothing hangs over."""
    w = _wall(g, -1).translate((0, -OUT, 0))
    w = w.cut(_open(17, 89.5, -OUT - 1, -IN + 1, (*POSTS, 72, 225, 290)))
    w = w.union(ring(8, 12, -OUT, -FIN + 14)).union(rails(g, -1)).cut(rod(8, -OUT - 1, -IN + 1))                                                       # the wheel turns on this
    for a in POSTS:
        w = w.union(rod(5, -IN - 0.5, IN, *at(AWAY, a))).cut(bite(at(AWAY, a), IN - 14, IN + 1))
    return _main(_drilled(g, w.cut(_groove(g, -1)), -1).cut(bite(spot(g, *LATCH), -OUT - 1, -IN + 1)).cut(bite(spot(g, *PULL), -OUT - 1, -IN + 1)))


def _ears(g: Wheel, angles) -> tuple:
    """Bosses at both ends of a comb, outside it, for screws through the feeder's walls: (solids, holes)."""
    ears = holes = None
    for a, s in itertools.product(angles, (-1, 1)):
        c = at(g.rim + 6, a)
        one = rod(3.6, s * 39.6, s * (CHEEK - 0.15), *c).union(plank(at(g.rim + 1.4, a), c, 3.6, s * 39.6, s * (CHEEK - 0.15)))
        hole = rod(PILOT / 2, s * 38, s * (CHEEK + 1), *c)
        ears, holes = (one, hole) if ears is None else (ears.union(one), holes.union(hole))
    return ears, holes


EARS = ((32, 56), (80, 90.3))      # degrees, on the comb before the gate and on the one behind it


def comb(g: Wheel, behind: bool):
    """The casing beside the gate, with fingers that reach between the teeth of the fins.  Printed standing on one end."""
    r, outer, y = g.rim + 0.7, g.rim + 0.7 + SKIN, CHEEK - 0.15
    a0, a1 = (g.at + 6, JOINTS[1] - 0.2) if behind else (JOINTS[0] + 0.2, g.at - 8)
    w = sector(r, outer, a0, a1, -y, y)
    ears, holes = _ears(g, EARS[behind])
    w = w.union(ears)
    if behind:
        for y0, y1 in g.bands:                                              # there the prongs of the fork lie on it: it is thinner
            w = w.cut(sector(r + 0.5, outer + 3, g.at, g.at + 23.8, y0 - 0.8, y1 + 0.8))
    for y0, y1 in g.fingers:
        w = w.union(_tilted(combs(g)[not behind], max(y0, -y), min(y1, y), (g.comb if behind else g.shy) + 1.4))
    return _main(w.cut(up(rod(g.roller + 0.7, -24, 24, g.poke - g.roller, g.axle), g)).cut(holes))


def _main(w):
    """Without the crumbs that cutting left."""
    all_ = sorted(w.solids().vals(), key=lambda v: -v.Volume())
    assert sum(v.Volume() for v in all_[1:]) < 0.005 * all_[0].Volume(), [v.Volume() for v in all_]
    return cq.Workplane(obj=all_[0])


def _groove(g: Wheel, s):
    """The shutter's edges run in it.  It ends where the shutter has to stop."""
    r = g.rim + 1.0
    return sector(r - 0.35, r + 1.5 + 0.35, 360 + g.edge - g.door - g.opens - 0.5, 360 + g.edge + 0.5, s * (IN - 0.1), s * (IN + 1.7))


def _drilled(g: Wheel, w, s):
    y0, y1 = s * (IN - 0.5), s * (OUT + 5)
    for c in _feet():
        w = w.cut(bite(c, y0, y1))
    for c in _holes(g):
        w = w.cut(screw(spot(g, *c), s * OUT, s))
    p = places(g)
    for name, r in (("roller", 5.2), ("puller", ROD / 2 + 0.15), ("strips", 4.7)):
        w = w.cut(rod(r, y0, IN + 1.5 if (name, s) == ("puller", 1) else y1, *p[name]))      # the lever passes over the near end of the rod
    return w


def side_near(g: Wheel):
    """The other side wall, with two rails.  It closes the tombola drum, and the lever lies in a hollow of its outer face: that is the one it is printed on."""
    w = _wall(g).translate((0, IN, 0))
    w = w.cut(_open(DRUM + DEEP + 5, 89.5, IN - 1, OUT + 1, (*POSTS, 100, 200, 245, 290)).cut(_prism_y(_long(g, 5), IN - 2, OUT + 2)))
    w = w.cut(rod(16.3, IN - 1, OUT + 1)).union(rails(g, 1)).cut(_groove(g, 1))
    low, _, pivot = _lever_line(g)
    shaft = places(g)["strips"]
    w = w.cut(_prism_y(_long(g, 1.4), OUT - 2.5, OUT + 1)).cut(rod(9.0, OUT - 2.5, OUT + 1, *low)).cut(rod(11.6, OUT - 2.5, OUT + 1, *shaft))
    back, out = (_turned(_peg(g), shaft, a) for a in (_back(g) - 1.5, _out(g)))
    w = w.cut(plank(back, out, 2.1, IN - 1, OUT + 1)).cut(rod(2.1, IN - 1, OUT + 1, *back)).cut(rod(2.1, IN - 1, OUT + 1, *out))      # here the strips' arm comes to a stop when they are out
    w = w.cut(bite(spot(g, *HOOK), IN - 1, OUT + 1)).cut(bite(spot(g, *PULL), IN - 1, OUT + 1))
    w = w.union(rod(3, IN, OUT, *pivot)).cut(bite(pivot, IN - 1, OUT + 1))  # the lever turns on this; a screw with a washer keeps it there
    w = w.cut(screw(BOSS, IN, -1)).cut(rod(1.6, OUT - 1.7, OUT + 1, *at(39, -35.5)))
    for c in POSTS:
        w = w.cut(screw(at(AWAY, c), OUT, 1))
    return _drilled(g, w, 1)


BOSS = at(26, -35.5)


def scraper(g: Wheel):
    """It stands in the tombola drum, just before the lever's foot, and sweeps off pins that lie on others.  One screw from inside."""
    y0, y1 = OUT, RING[1] - 0.4
    w = sector(24, DRUM - 1.5, -37, -34, y0, y1).union(rod(4, y0, y1, *BOSS)).union(rod(1.45, OUT - 1.5, OUT + 1, *at(39, -35.5)))
    return w.cut(bite(BOSS, OUT - 1, y1 - 1.5))


ARM, BESIDE = 26.0, 6.1            # the strips' arm is so long; the lever's post lies against its round end
LEVER = ((-6, 6, 6), (20, 11, 11), (50, 14, 15), (95, 12, 15), (106, 6.5, 15), (116, 6.5, 14), (126, 6.5, 6.5), (140, 6.5, 6.5), (172, 5, 5))
#                                    so far from its foot: its width to the left of its middle, where the pinion is, and to the right.  Half as wide it would bend more than the strips move, see `gives`
THICKER = ((DRUM + DEEP + 4.2, 100.0, 2.8), (100.0, 110.5, 0.9), (110.5, 140.0, 2.8))       # from this radius to that one the lever reaches so far out of the wall
HOOK = (-36.0, 22.0)               # x, z in the feeder's frame: a screw, and a rubber band from there to the arm.  It draws the strips out


def _lever_line(g: Wheel) -> tuple:
    """(its foot in the drum, the end of the strips' arm that it pushes, the pin that it turns on).  Drawn as they are when a full pin holds the strips back."""
    low, shaft = at(DRUM - 0.6, FEEL), places(g)["strips"]
    l = math.dist(low, shaft)
    u = (shaft[0] - low[0]) / l, (shaft[1] - low[1]) / l
    return low, (shaft[0] + u[0] * ARM, shaft[1] + u[1] * ARM), (low[0] + u[0] * 60, low[1] + u[1] * 60)


def _long(g: Wheel, more=0.0) -> list:
    """The lever's outline, but for its foot and its post."""
    low, high, _ = _lever_line(g)
    l = math.dist(low, high)
    u = (high[0] - low[0]) / l, (high[1] - low[1]) / l
    side = lambda s: [(low[0] + u[0] * a + s * u[1] * (h[s > 0] + more), low[1] + u[1] * a - s * u[0] * (h[s > 0] + more)) for a, *h in LEVER]       # noqa: E731
    return side(1) + side(-1)[::-1]


def _thick(r) -> tuple:
    """(y0, y1) of the lever so far from the wheel's axle: it lies in a hollow of the wall, and is thicker where the crank wheel and the pinion leave room."""
    more = next((y for r0, r1, y in THICKER if r0 <= r < r1), -0.1)
    return OUT - 2.1, OUT + more


def gives(g: Wheel, brace: float, stiff: float = 2600.0) -> float:
    """mm: so much the lever bends at the strips, when a pin holds them back against a spring of `brace` Nm.  Printed PLA has 2600 N/mm2 or more."""
    low, high, pivot = _lever_line(g)
    l, p, push = math.dist(low, high), math.dist(low, pivot), 1000 * brace / ARM
    bent, da = 0.0, l / 600
    for i in range(600):
        a = (i + 0.5) * da
        k = next(k for k in range(len(LEVER) - 1) if a < LEVER[k + 1][0])
        (a0, *w0), (a1, *w1) = LEVER[k], LEVER[k + 1]
        wide = sum(w0) + (sum(w1) - sum(w0)) * (a - a0) / (a1 - a0)
        y0, y1 = _thick(math.hypot(*(b + (c - b) * a / l for b, c in zip(low, high))))
        turns = (l - p) / p * a if a < p else l - a                         # mm: the moment there, for each N at the end
        bent += push * turns ** 2 / (stiff * (y1 - y0) * wide ** 3 / 12) * da
    return bent * (g.pivot[1] - g.axle) / ARM


def _post(g: Wheel) -> tuple:
    """On the lever's upper end; it lies against the arm."""
    low, high, _ = _lever_line(g)
    l = math.dist(low, high)
    return high[0] - (high[1] - low[1]) / l * BESIDE, high[1] + (high[0] - low[0]) / l * BESIDE


def _peg(g: Wheel) -> tuple:
    """On the arm's other end; it runs in a short slot of the wall."""
    c, s = at(16, -40)
    x, z = places(g)["strips"]
    return x + c, z + s


def _out(g: Wheel) -> float:
    """Degrees that the strips have turned when they are out.  They are drawn in line with the guard's face."""
    return math.degrees(g.lift / (g.pivot[1] - g.axle))


def _back(g: Wheel) -> float:
    """And when a full pin holds them back."""
    return -math.degrees(g.behind / (g.pivot[1] - g.axle))


def _least(ok, hi=8.0) -> float:
    """The smallest angle, in degrees, that will do."""
    lo = 0.0
    if ok(lo):
        return lo
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def _follow(g: Wheel, lever: float) -> float:
    """Degrees that the strips have turned when the lever has, from where they are drawn."""
    _, high, pivot = _lever_line(g)
    shaft, post = places(g)["strips"], _turned(_post(g), pivot, lever)
    return min(_out(g), _least(lambda d: _off(post, shaft, _turned(high, shaft, d - 15)) <= BESIDE, 30.0) - 15)


@lru_cache
def _ends(g: Wheel) -> tuple:
    """Degrees of the lever: with a full pin on its foot, and with none, when the arm is at its stop."""
    return tuple(_least(lambda d: _follow(g, d - 4) >= a - 1e-6) - 4 for a in (_back(g), _out(g)))


@lru_cache
def _foot(g: Wheel) -> list:
    """The lever's foot from the side.  While a full pin is on its flat, which runs round the axle, the strips stand still: that is for one slot, then comes the next pin.
    Before and behind it has a ramp, as long as the strips may take to move."""
    r, (a, b, c), pivot, (back, out) = DRUM + DEEP - PIN, g.swap, _lever_line(g)[2], _ends(g)
    flat = g.step / 2
    low = r - math.radians(out - back) * math.dist(pivot, at(r, FEEL)) - 0.3
    first, last = FEEL - flat - (b - a) * g.step, FEEL + flat + (c - b) * g.step
    pushed = [at(low, first), *(at(r, FEEL - flat + 2 * flat * i / 12) for i in range(13)), *curve([(low, last), (low - 4, last), (low - 4, first)], False)]
    return [_turned(p, pivot, -back) for p in pushed]


def _turned(p, about, deg) -> tuple:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, z = p[0] - about[0], p[1] - about[1]
    return about[0] + x * c - z * s, about[1] + x * s + z * c


def _off(p, a, b) -> float:
    """From the point p to the line from a to b."""
    dx, dz = b[0] - a[0], b[1] - a[1]
    t = min(max(((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (dx * dx + dz * dz), 0), 1)
    return math.dist(p, (a[0] + t * dx, a[1] + t * dz))


def chain(g: Wheel, wheel: float, pin: bool = True) -> tuple:
    """Pin -> lever -> strips: (degrees that the lever has turned, degrees that the strips have, mm that they stand out at the roller; all from where they are drawn),
    when full pins are in all notches, or none, or in some (`pin` lists which), and the wheel has turned by so many degrees."""
    pivot, top, out = _lever_line(g)[2], _foot(g)[:15], _ends(g)[1]
    which = range(g.slots) if pin is True else (pin or ())
    full = [at(DRUM + DEEP - PIN / 2, (notch(g) + wheel + i * g.step - FEEL + 180) % 360 - 180 + FEEL) for i in which]
    lever = out - _least(lambda d: all(_off(_turned(p, pivot, d - out), q, r) >= PIN / 2 for p in full for q, r in zip(top, top[1:])))
    arm = _follow(g, lever)
    return lever, arm, math.radians(arm) * (g.pivot[1] - g.axle)


def lever(g: Wheel):
    """Its curved foot feels the pins that go by; the post on its other end pushes the strips' arm.  Flat on the bed, foot and post up."""
    (low, high, pivot), shaft, post = _lever_line(g), places(g)["strips"], _post(g)
    y0, y1 = _thick(0)
    foot, (b0, b1), deep = _foot(g), _blade_y(), DRUM - 2.0
    w = _prism_y(_long(g), y0, y1).union(rod(10, y0, y1, *shaft)).union(plank(high, post, 4, y0, y1)).union(rod(4, y0, y1, *post)).union(rod(2.5, y0, OUT + 3.0, *post))
    for r0, r1, more in THICKER:
        y = OUT + more
        w = w.union(_prism_y(_long(g), y1 - 0.1, y).intersect(ring(r0, r1, y0, y)).cut(rod(10.8, y0, y + 1, *shaft)).cut(plank(shaft, _peg(g), 5, OUT, y + 1)).cut(rod(11.8, OUT + 1, y + 1, *places(g)["roller"])))
    spine = _prism_y(foot, OUT + 0.2, b1).intersect(rod(deep, OUT, b1))      # it stays clear of the pins; only the blade runs in the groove
    stem = _prism_y(foot, y0, b1).intersect(rod(deep, y0, b1)).intersect(rod(8, y0, b1, *low))
    w = w.union(stem).union(spine).union(_prism_y(foot, b0, b1)).cut(rod(3.2, y0 - 1, y1 + 5, *pivot)).cut(rod(5, OUT, y1 + 5, *pivot))
    back, out = _ends(g)
    for d in (back - 0.4, back, 0.0, out / 2, out):                     # an eye round the strips' shaft
        w = w.cut(rod(4.8, y0 - 1, y1 + 5, *_turned(shaft, pivot, -d)))
    return _main(w)


def shutter(g: Wheel):
    """A curved door under the wheel, with two ribs that carry the cards' edges while it is closed.  Printed standing on one end."""
    r, a0, a1 = g.rim + 1.0, 360 + g.edge - g.door, 360 + g.edge
    w = sector(r, r + 1.5, a0, a1, -IN - 1.4, IN + 1.4)
    for low in (-23.2, 6.9):                                                # a slope of 45 degrees below, for the printer; and above it the rib, between the teeth of the fins
        for k in range(11):
            y0, y1 = (low + 4.8, low + 12.5) if k == 10 else (low + 0.48 * k, low + 0.48 * (k + 1))
            w = w.union(_prism_y(curve([(min(q + 0.48 * (9 - k) if k < 10 else q, r), a) for q, a in g.tracks[2]] + [(r + 0.5, g.tracks[2][-1][1]), (r + 0.5, a0)]), y0, y1))
    end = a1 - math.degrees(CLIP[1] / r)
    w = w.cut(sector(r - 2, r + 3, end - 1, a1 + 1, -5.6, 5.6))             # a window for the tooth of the clip
    return _main(w.cut(_through_skin(g, PILOT / 2)))


CLIP = (30.0, 15.0)                # mm from the shutter's end: the screw of the clip, and the beginning of its window


def _through_skin(g: Wheel, r):
    a = 360 + g.edge - math.degrees(CLIP[0] / g.rim)
    hole = cq.Workplane("YZ").circle(r).extrude(16).translate((g.rim - 5, 0, 0))
    return hole.rotate((0, 0, 0), Y, -a)


def clip(g: Wheel):
    """A springy arm outside the shutter; its tooth reaches through the window and lies between the teeth of the fins.  When the wheel turns forward it slips:
    that side of the tooth is a gentle slope.  Back, it holds (that side is steep) and the shutter goes along, until its groove ends.  From there on it clicks."""
    r, tip, a1 = g.rim + 2.6, g.rim - g.tip - 0.6, 360 + g.edge
    deg = lambda mm: math.degrees(mm / g.rim)                               # noqa: E731
    high = r + 0.5 - tip
    steep, gentle = high / math.tan(math.radians(60)), high / math.tan(math.radians(28))
    end = a1 - deg(1.6)
    w = sector(r, r + 1.5, a1 - deg(CLIP[0] + 5), end, -5, 5).union(sector(r, r + 3, a1 - deg(CLIP[0] + 5), a1 - deg(CLIP[0] - 5), -5, 5))
    w = w.union(_prism_y([at(r + 0.5, end), at(tip, end - deg(steep)), at(tip, end - deg(steep + 0.8)), at(r + 0.5, end - deg(steep + 0.8 + gentle))], -5, 5))
    return w.cut(_through_skin(g, SCREW / 2))


# ------------------------------------------------------------- the feeder, all in its own frame
def long_(g: Wheel) -> float:
    """The hopper is so long: a deck, and behind it the plate, drawn back."""
    return g.bay + 26


GUIDES, HALF, STEP = (15.1, 61.0), (1.9, 2.9), 3.0      # z, the plate's flat guides run in the walls; half their height; at the back it drops so far
LONG = 20.0                        # mm, the lower guides.  With 0.2 mm of play above and below they let the plate tilt by 0.02; at 0.03 bent cards go wrong
REAR = 4.5                         # z, the screw at the back of the floor
PULL = (-41.0, 14.0)               # the plate's rubber bands go round a spool there.  So they are long, and pull almost as much in front as at the back
GRIP = 23.0                        # z: and there they draw the plate.  Higher up, and they press the top of the deck instead of its foot: at 61 the feeder does not work at all
TIED = (OUT + 9.4, OUT + 13.0)     # y, the groove for such a band: outside the gears


LEDGE = 0.05                       # mm, between the backs of the strips and their ledge, when they are in line with the guard


def cheek(g: Wheel, s):
    """A wall of the feeder: the cards' edges run along it, the pressure plate hangs in its two slots.
    In the corner stands the foot of the guard, on both sides of the strips.  Printed on its outer face."""
    top, long = 73.0, long_(g)
    y = sorted((s * CHEEK, s * IN))
    w = _prism_y([(-FRONT, -33), (0, -20), (55, -46), (66, -46), (76, -8), (long, -4), (long, top), (-11.5, top), (-11.5, 36), (-34, 34), (-FRONT, 6)], *y)
    w = up(w, g).cut(rod(g.rim + 2.2, -99, 99)).cut(sector(50, g.rim + 5.3, 360 + g.edge - g.door - g.opens - 1.5, 125, -99, 99))      # the open shutter comes up to there
    slots = None
    for z, h in zip(GUIDES, HALF):                                          # at the far end the plate drops by STEP, and stays there
        end = g.bay + (LONG if z < 40 else 13) + 2.8
        one = _box(-0.5, end, -99, 99, z - h - 0.2, z + h + 0.2).union(_box(g.bay + 1.8, end, -99, 99, z - h - 0.2 - STEP, z))
        slots = one if slots is None else slots.union(one)
    windows = _box(24, g.bay - 4, -99, 99, 23, 53)
    w = w.cut(up(slots.union(windows), g))
    p = places(g)
    for name, r in (("roller", 5.2), ("puller", ROD / 2 + 0.15), ("strips", 4.7)):
        w = w.cut(rod(r, y[0] - 1, y[1] + 1, *p[name]))
    for x, z in _holes(g):
        w = w.cut(rod(PILOT / 2, y[0] - 1, y[1] + 1, *spot(g, x, z)))
    for i, (x, z) in enumerate(_tabs(g)):                                   # the third screw is a long one: it holds the post that the plate's rubber band ends on
        w = w.cut(rod(SCREW / 2, s * (CHEEK - 1), s * (IN + 1), *spot(g, x, z)) if i == 2 else screw(spot(g, x, z), s * IN, s))
    for c in (PULL, *(() if s > 0 else (LATCH,))):
        w = w.cut(bite(spot(g, *c), y[0] - 1, y[1] + 1))
    for a in itertools.chain(*EARS):
        w = w.cut(screw(at(g.rim + 6, a), s * IN, s))
    for k in range(9):                                                      # and behind the strips a ledge: there they stop, in line with the guard.  It grows out of the foot at 45 degrees
        t, y0 = 0.25 * (k + 1), g.corner + 2.4 - 0.25 * k if k < 8 else g.corner - 4.0
        w = w.union(up(_prism_y([(-1.0, g.foot), (-1.0, g.low), (-1.7 - LEDGE, g.low), (-3.6 - LEDGE, 9), (-3.6 - LEDGE - t, 9), (-1.7 - LEDGE - t, g.low), (-1.7 - LEDGE - t, g.foot)] if k < 8 else
                                [(-1.7 - LEDGE, g.foot), (-1.7 - LEDGE, g.low), (-3.6 - LEDGE, 9), (-3.6 - LEDGE - t, 9), (-1.7 - LEDGE - t, g.low), (-1.7 - LEDGE - t, g.foot)], *sorted((s * y0, s * (g.corner + 2.65))))
                           , g))
    return w.union(up(_prism_y([(0, g.foot), (0, g.low), (-g.hollow - 1.5, g.low + g.steep), (-g.hollow - 3.0, g.low + g.steep), (-3.6, 9), (-1.7, g.low), (-1.7, g.foot)], *sorted((s * g.corner, s * (CHEEK + 0.5)))), g))


def _tabs(g: Wheel) -> list:
    """Screws through the cheeks into the pieces between them."""
    return [(-2.5, 69), (-6.5, 50), (g.bay + 22, REAR), (62, -5), (-FRONT + 4.2, -1), (-FRONT + 4.2, -21)]


def _grip(x, z, r=3.6):
    """A boss at both ends of a piece between the cheeks, for such a screw."""
    w = rod(r, -CHEEK, CHEEK, x, z)
    return w.cut(rod(PILOT / 2, -CHEEK - 1, -CHEEK + 12, x, z)).cut(rod(PILOT / 2, CHEEK - 12, CHEEK + 1, x, z))


FRONT = 56.0                       # the feeder begins so far before the deck
PUSH = (-30, 0, 30)                # y, the springs behind the fork
TONGUES = (-34, -12, 12, 34)       # y, the middle of the lip's tongues


def floor(g: Wheel):
    """The deck stands on it.  The tongues of the lip slide in its slots."""
    x0, long, down = g.gate + g.bevel[0], long_(g), -STEP - 0.2
    y, drop = CHEEK - 0.15, g.bay - 1.5
    w = _prism_y([(x0 + 2.4, 0), (drop, 0), (drop + 3.2, down), (long - 8, down), (long - 8, 44), (long, 44), (long, down - 2), (drop + 1.2, down - 2), (drop - 2, -2), (x0 + 2.4, -2)], -y, y)
    w = w.union(_grip(g.bay + 22, REAR).intersect(_box(0, long, -y, y, -9, 90))).union(_grip(62, -5).union(_prism_y([(62, -8.6), (65, -8), (72, -1), (62, -1)], -y, y).cut(rod(2, -99, 99, 62, -5))).intersect(_box(0, 200, -y, y, -20, 0)))
    for s in (-1, 1):                                                       # the plate's lower guides go in there when it is all the way back
        w = w.cut(_box(0, g.bay + LONG + 3.2, *sorted((s * (CHEEK - 4.4), s * CHEEK)), GUIDES[0] - 6.8, GUIDES[0] + 5.6))
    for c in TONGUES:
        w = w.cut(_box(-5, 26, c - 5.2, c + 5.2, -5, 1))
        w = w.union(_prism_y([(38, -1), (38, -9), (42, -9), (50, -1)], c - 5, c + 5))                # here a spring stands against it
    return w


def lip(g: Wheel):
    """The far edge of the gate: a slick slope, and under its nose a strip of rubber, 1 mm thick, on a step.  Four springs press it forward."""
    (bx, bz), y = g.bevel, CHEEK - 0.25
    low = -bz - g.nose - g.lip
    x = g.gate
    w = _prism_y([(x, -bz), (x + bx, 0), (x + bx + 0.4, 0), (x + bx + 0.4, -2), (x + 2.6, low), (x + 1, low), (x + 1, -bz - g.nose), (x, -bz - g.nose)], -y, y)
    for c in TONGUES:
        w = w.union(_box(x + bx - 0.5, 24, c - 5, c + 5, -2, 0)).union(_box(20, 24, c - 5, c + 5, -9, -1)).union(rod(1.9, 0, 5).rotate((0, 0, 0), (0, 0, 1), -90).translate((24, c, -5.6)))
    return w


TABS = (17.0, 29.0)                # y, on both sides: the roof on the plate has two tabs there.  Its handle stands between them


def guard(g: Wheel):
    """The wall in front of the deck, above the strips.  Its face is hollow, so that a bent deck keeps its bow.  At the top it comes forward, on both sides:
    there the deck is dropped in, a little behind it.  Notches for the tabs of the plate.  Printed upside down."""
    y, back, top = CHEEK - 0.15, -g.hollow - 1.7, g.eaves[1] + 12
    w = _prism_y([(0, top), (0, g.high), (-g.hollow, g.high - 8), (-g.hollow, g.axle + g.roller + 2), (back, g.axle + g.roller + 2), (back, top)], -y, y)
    for s in (-1, 1):
        w = w.union(_prism_y([(-1, g.eaves[1]), (g.eaves[0], g.eaves[1]), (g.eaves[0], top - 4), (1.5, top), (-1, top)], *sorted((s * (TABS[1] + 1), s * y))))
        w = w.cut(_box(-99, 99, *sorted((s * (TABS[0] - 1), s * (TABS[1] + 1))), g.roof[1] - 0.3, 99))
    w = w.union(_prism_y([(back + 0.5, 60), (-9.9, 52.5), (-9.9, 46.6), (back + 0.5, 46.6)], -y, y).cut(rod(2, -99, 99, -6.5, 50)))
    return w.union(_grip(-6.5, 50, 3.4).intersect(_box(-20, -g.hollow, -y, y, 0, 99))).cut(rod(PILOT / 2, -y - 1, -y + 12, -2.5, 69)).cut(rod(PILOT / 2, y - 12, y + 1, -2.5, 69)).cut(
        rod(PILOT / 2, -y - 1, -y + 12, -6.5, 50)).cut(rod(PILOT / 2, y - 12, y + 1, -6.5, 50))


def strips(g: Wheel):
    """Two strips beside the roller, on one shaft.  A rubber band draws them forward: they hold the deck off the rubber and close the gate.  When the lever pushes their arm they go back."""
    x, z = g.pivot
    low = g.foot
    w = rod(4.5, -OUT - 1, OUT + 0.1, x, z).union(rod(4.8, -CHEEK + 0.3, CHEEK - 0.3, x, z)).union(hexagon(7.5, OUT - 1, OUT + 3).translate((x, 0, z))).cut(rod(PILOT / 2, OUT - 12, OUT + 4, x, z))
    for s in (-1, 1):
        y = sorted((s * (g.grip / 2 + 1.5), s * (g.corner - 0.5)))
        shape = [(0, low), (0, g.low), (-g.hollow - 1.5, g.low + g.steep), (-(g.hollow + 1.5) * (z - g.low) / g.steep, z), (x, z - 4), (-3.6, 9), (-1.7, g.low), (-1.7, low)]
        w = w.union(_prism_y(shape, *y))
    face = lambda z: -(g.hollow + 1.5) * (z - g.low) / g.steep              # noqa: E731
    return w.cut(_prism_y([(face(16), 16), (face(36), 36), (9, 36), (9, 16)], -99, 99))                       # it is printed on this face


def strips_arm(g: Wheel):
    """On the end of that shaft, in the machine's frame: the lever pushes its upper end, where the rubber band is; its other end runs in a slot of the wall."""
    (x, z), (_, high, _), peg = places(g)["strips"], _lever_line(g), _peg(g)
    y0, y1 = OUT + 0.2, OUT + 3.2
    w = plank((x, z), high, 3, y0, y1).union(rod(3, y0, y1, *high)).union(rod(7.5, y0, y1, x, z)).union(plank((x, z), peg, 3, y0, y1)).union(rod(3, y0, y1, *peg)).union(rod(1.9, IN + 0.5, y1, *peg))
    w = w.union(rod(3.6, y0, y1, *high)).cut(bite(high, y0 - 1, y1 + 1))        # and here a screw stands out, for the rubber band
    return w.cut(hexagon(7.65, y0 - 1, y1 + 1).rotate((0, 0, 0), Y, 90 - g.at).translate((x, 0, z)))


def _tread(g: Wheel, more=0.0) -> list:
    """The outline of the rubber.  It begins a little nearer to the shaft, and so it touches the card gently."""
    n = 24
    return [at(g.roller + more - (g.poke + 0.2) * max(1 - i / n * g.rubber / g.ease, 0), 360 * g.part * i / n) for i in range(n + 1)]


def roller(g: Wheel):
    """Shaft and roller in one.  3 mm of foam rubber go on the part that is round, over `rubber` mm."""
    r, a = g.roller - 3, 360 * g.part
    x, z = g.poke - g.roller, g.axle
    w = rod(5, -OUT - 0.6, OUT + 0.8).union(hexagon(8, -OUT - 9, OUT + 10))
    half = g.grip / 2
    part = _prism_y([(0, 0)] + _tread(g, -3), -half, half)
    cone = cq.Workplane("XZ").circle(r).workplane(offset=10).circle(5).loft().translate((0, -half, 0)).intersect(_prism_y(curve([(0.5, 0), (30, 0), (30, a), (0.5, a)]), -half - 11, half))
    return w.union(part).union(cone).cut(rod(PILOT / 2, -OUT - 10, -OUT + 6)).cut(rod(PILOT / 2, OUT - 6, OUT + 11)).translate((x, 0, z))


def fork(g: Wheel):
    """The shoe: three prongs that lie on the casing.  Springs behind them press their slick noses on the card.  In the machine's frame."""
    r0, r1 = g.rim + 0.7 + 0.65, g.rim + 0.7 + 2.65
    nose = spot(g, -g.shoe, g.nip)
    w = sector(g.rim + 0.7 + SKIN + 0.5, r1 + 4.5, g.at + 19.6, g.at + 23, -39, 39)
    for y0, y1 in g.bands:
        w = w.union(sector(r0, r1, g.at + 4.9, g.at + 22, y0, y1)).union(plank(nose, spot(g, -9.2, -15.0), 1.15, y0, y1)).union(rod(g.shoe, y0, y1, *nose))
    x = -36.4                                                               # and there the bar stands up, for the springs
    wall = _box(x - 1.5, x + 1.5, -39, 39, -18, SPRING + 3.5)
    for c in PUSH:
        wall = wall.union(_stud(x - 1, c, SPRING, 4, -1))
    return w.union(up(wall, g))


def front(g: Wheel):
    """Between the cheeks, at the very front: the springs that press the fork forward stand against it."""
    x, y = -FRONT + 4.2, CHEEK - 0.15
    w = _box(x - 3.6, x + 1, -y, y, -23, 2)
    for z in (-1, -21):
        w = w.union(_grip(x, z, 3.6).intersect(_box(-99, 99, -y, y, -99, 99)))
        for s in (-1, 1):
            w = w.cut(rod(PILOT / 2, s * (y + 1), s * (y - 12), x, z))
    for c in PUSH:
        w = w.union(_stud(x + 0.5, c, SPRING, 3.5))
    return w


SPRING = -13.5                     # z, the springs of the fork


def _stud(x, y, z, long, back=1):
    """A pin along the feeder that a spring sits on."""
    return rod(1.9, 0, long).rotate((0, 0, 0), (0, 0, 1), -90 * back).translate((x, y, z))


def plate(g: Wheel, x=0.0):
    """It presses the deck forward.  Four flat guides run in the slots of the cheeks, and the upper ones come out at the sides, for the arms;
    at the end of its way it drops by a step and stays, until one lifts it."""
    y, top = CHEEK - 0.8, g.roof[1]
    w = _box(0, 3, -y, y, 0.6, top).cut(_box(-1, 1, -y - 1, y + 1, 0, g.pad))                         # in the step: a strip of cork, 1 mm
    for s, (z, h) in itertools.product((-1, 1), zip(GUIDES, HALF)):
        far = LONG if z < 40 else 13
        w = w.union(_box(0, far, *sorted((s * (y - 3), s * y)), z - 3.5, z + 5)).union(_box(0, far, *sorted((s * (y - 1), s * (IN - 0.2 if z < 40 else OUT + 3.4))), z - h, z + h))
        if z > 40:
            w = w.cut(rod(PILOT / 2, s * (OUT + 4), s * (OUT - 7), 9, z))
    w = w.union(_box(0, 13, -y, y, top - 3, top)).union(_box(0, 3, -16, 16, top - 1, top + 24)).union(_box(0, 13, -16, 16, top + 21, top + 24))
    for s in (-1, 1):
        w = w.union(_box(0, 13, *sorted((s * 18, s * 28)), top - 10, top)).cut(_upright(PILOT / 2, 8, s * 23, top - 9, top + 1))
    return w.translate((x, 0, 0))


def plate_arm(g: Wheel, s):
    """Outside the cheek, on the end of the upper guide: down to where the rubber band has to pull.  The far one also carries a set screw that lifts the latch.
    The other side is the same piece, turned round."""
    z, h = GUIDES[1], HALF[1]
    w = _prism_y([(3, 18.5), (15, 18.5), (15, z + 6.5), (3, z + 6.5)], OUT + 0.6, OUT + 6.6)
    w = w.cut(_box(0, 99, OUT, OUT + 3.6, z - h - 0.12, z + h + 0.12)).cut(screw((9, z), OUT + 6.6, 1))                           # it sits on the guide
    w = w.cut(cq.Workplane("YZ").polyline([(OUT, 30.0), (OUT, 0), (OUT + 3.6, 0), (OUT + 3.6, 27.0), (OUT + 0.6, 30.0)]).close().extrude(99))                 # below, it passes over the peg of the strips' arm
    w = w.union(rod(2.6, OUT + 5, TIED[1], 9, GRIP)).union(_cone(2.6, 4.0, TIED[1], TIED[1] + 1.4, 9, GRIP))
    w = w.cut(cq.Workplane("YZ").center(OUT + 4, FELT).circle(PILOT / 2).extrude(99))
    return w if s > 0 else w.rotate((9, 0, 0), (9, 0, 1), 180)


def spool(g: Wheel, s, y0=OUT + 0.3):
    """The rubber band goes round it, and it turns on its screw.  A longer one, on the cheek, stands still and holds the band's end."""
    a, b = TIED
    w = rod(3.2, y0, b).union(rod(5, a - 0.8, a)).union(_cone(3.2, 5, a - 2.6, a - 0.8)).union(_cone(5, 3.2, a, a + 1.5)).union(_cone(3.2, 5, b, b + 1.8))
    if y0 < OUT:
        w = w.union(rod(5, y0, y0 + 1.5))
    x, z = PULL if y0 > OUT else _tabs(g)[2]
    w = w.cut(rod(SCREW / 2, y0 - 1, b + 3)).translate((x, 0, z))
    return w if s > 0 else w.rotate((x, 0, 0), (x, 0, 1), 180)


def strand(plate_=0.0, drop=0.0) -> tuple:
    """The part of a rubber band that follows the plate: from the spool in front to the plate's arm."""
    return (PULL[0], PULL[1] + 3.8), (9 + plate_, GRIP + 3.1 - drop)


def band(g: Wheel, s, plate_=0.0, drop=0.0, whole=True):
    """A rubber band: from the post at the back, round the spool in front, to the arm of the plate."""
    y, (x, z), end = sorted((s * (TIED[0] + 1.6), s * (TIED[1] - 0.4))), PULL, _tabs(g)[2]
    turn = ring(3.3, 4.3, *y).translate((x, 0, z)).cut(_box(x, x + 9, -99, 99, z - 9, z + 9)).union(plank((x, z - 3.8), (end[0], end[1] - 3.8), 0.5, *y))
    return turn.union(plank(*strand(plate_, drop), 0.5, *y)) if whole else turn


# ------------------------------------------------------------- the latch: as long as there are cards in the hopper, the crank turns only forward
LATCH = (-6.0, 38.0)               # x, z: it turns there, on the far wall
FELT = 47.0                        # z, there the plate touches it
FREE, SHUT = 0.5, 1.7              # mm that the plate is from its end: here the latch leaves the drive gear, there it is all the way in.  With the strips out the empty plate stands at 0.36, with one card at 0.6
BITES = 45.0                       # degrees round the drive gear
TAIL = 2.0                         # mm, its springy tail is bent so far when it holds


def held_by(g: Wheel, plate_: float) -> float:
    """Degrees that the latch has turned away from the gear when the plate is so far from its end."""
    return math.degrees(math.atan2(max(SHUT - plate_, 0), FELT - LATCH[1]))


def latch(g: Wheel, lifted=0.0):
    """A pawl for the drive gear, outside the far wall.  Turned back, the gear pushes it deeper in; forward, it clicks.  When the last card is gone the plate pushes its upper end, and it lets go.
    A thin springy tail rests on the edge of the wall.  To let go by hand, push the tab on top.  Drawn as it is when it holds; the foot of the tail is lifted so far."""
    (x, z), (cx, cz) = LATCH, (g.poke - g.roller, g.axle)
    pitch, a = ROLLER_TEETH / 2, math.radians(BITES)
    root, top = pitch - 1.45, pitch + 0.8
    tooth = [(cx + r * math.cos(a) - t * math.sin(a), cz + r * math.sin(a) + t * math.cos(a)) for r, t in ((top + 1.5, -1.5), (root + 0.35, -0.25), (root + 0.35, 0.25), (top + 1.5, 1.5))]
    tip = cx + (top + 2.6) * math.cos(a), cz + (top + 2.6) * math.sin(a)
    y0, y1 = OUT + 2.0, OUT + 6.0
    w = _prism_y(tooth, y0, y1).union(plank(tip, (x, z), 2.6, y0, y1)).union(rod(2.6, y0, y1, *tip)).cut(_box(-0.7, 9, -99, 99, 0, 32)).union(rod(5, OUT + 0.2, y1, x, z))       # the plate's arm comes near
    face = SHUT - 0.5
    w = w.union(_prism_y([(x - 3, z), (x + 3, z), (face, z + 6), (face, 72), (-4, 72), (-4, z + 6)], y0, y1))
    path = [(-3.5, 65.0), (-12, 63.5), (-19, 58), (-23, 50), (-24, 41)]
    path = [(a, b + (lifted - TAIL) * (i / 4) ** 2) for i, (a, b) in enumerate(path)]
    for p, q in zip(path, path[1:]):
        w = w.union(plank(p, q, 0.6, y0 + 1, y1)).union(rod(0.6, y0 + 1, y1, *q))
    foot = -24, 34 + 1.7 + lifted - TAIL
    w = w.union(plank(path[-1], foot, 0.9, y0 + 1, y1)).union(rod(1.7, OUT - 3, y1, *foot))
    w = w.cut(rod(SCREW / 2, OUT, y1 + 1, x, z))
    return w.mirror("XZ")


def _upright(r, x, y, z0, z1):
    return cq.Workplane("XY").circle(r).extrude(z1 - z0).translate((x, y, z0))


def roof(g: Wheel):
    """Two tabs in front of the plate's handle, over the last cards of the deck: they cannot creep up.  Their front edges have a slope below, and
    their tops are a chute: a card that is dropped on them slides into the hopper.  Printed upside down."""
    far, z, up_ = g.roof
    top = z + g.chute
    w = _prism_y([(13, z), (-far, z), (-far - 5, z + up_), (-far - 5, z + up_ + 1.2), (2.4, top), (13, top)], -TABS[1], TABS[1]).cut(_box(-99, 3.3, -TABS[0], TABS[0], 0, 99)).cut(_box(-1, 99, -TABS[0], TABS[0], z + 3, 99))
    for y in (-23, 23):
        w = w.cut(_upright(SCREW / 2, 8, y, 0, 99)).cut(_upright(3.3, 8, y, z + 3, 99))
    return w


# ------------------------------------------------------------- the tray and the stand
def slide(g: Wheel) -> tuple:
    """Where the tray's slope begins, the way down, and the way up from it."""
    b = math.radians(g.slope)
    return at(g.rim + 1.0, g.edge), (-math.cos(b), -math.sin(b)), (-math.sin(b), math.cos(b))


def tray_at(g: Wheel, u, t) -> tuple:
    e, r, n = slide(g)
    return e[0] + r[0] * u + n[0] * t, e[1] + r[1] * u + n[1] * t


def tray(g: Wheel, rolled=0.0):
    """The deck comes together in it, leaning on its far wall.  It rolls away under the growing deck, on four rollers between the two sides of the stand."""
    y = BASE - 0.4
    p = lambda u, t: tray_at(g, u + rolled, t)                              # noqa: E731
    w = plank(p(-g.roll, -g.deep - 0.9), p(g.gap + 16, -g.deep - 0.9), 0.9, -y, y).union(plank(p(g.gap + 0.9, -g.deep - 1), p(g.gap + 0.9, g.up), 0.9, -y, y))
    for c in (-34, 34):
        w = w.union(_prism_y([p(g.gap + 2, -g.deep - 1), p(g.gap + 16, -g.deep - 1), p(g.gap + 2, g.up - 10)], c - 1.2, c + 1.2))
    x, z = p(g.gap + 10, -g.deep)                                           # the elastic cord comes up through this hole
    w = w.cut(cq.Workplane("XY").circle(1).extrude(9, both=True).rotate((0, 0, 0), Y, -g.slope).translate((x, 0, z)))
    return w.cut(_prism_y([p(g.gap - 1, -4), p(g.gap + 5, -4), p(g.gap + 5, 78), p(g.gap - 1, 78)], -22, 22))                      # room for a thumb


def apron(g: Wheel):
    """It closes the tray's other side, below the rails.  It stands still, between the two sides of the stand."""
    w = plank(tray_at(g, -1, -g.deep + 0.8), tray_at(g, -1, -3.0), 1.2, -BASE + 0.1, BASE - 0.1)
    for c in _apron_screws(g):
        w = w.union(plank(tray_at(g, -6, c[2] - 3.6), tray_at(g, -6, c[2] + 3.6), 3.9, -BASE + 0.1, BASE - 0.1))
        for s in (-1, 1):
            w = w.cut(bite(c[:2], s * (BASE - 12), s * (BASE + 1)))
    return w


def _apron_screws(g: Wheel) -> list:
    return [(*tray_at(g, -6, t), t) for t in (-19, -35)]


ROLLS = (5.0, 50.0, 95.0, 140.0)


def _through(g: Wheel, u, t, r=0.9):
    """A hole for the cord, along the tray's slope."""
    x, z = tray_at(g, u, t)
    return cq.Workplane("XY").circle(r).extrude(40, both=True).rotate((0, 0, 0), Y, -90 - g.slope).translate((x, 0, z))


def tray_roller(g: Wheel, u):
    x, z = tray_at(g, u, -g.deep - 2.4 - 6)
    y, b = BASE - 0.4, BASE + 4
    side = [(0, -b), (2.5, -b), (2.5, -y), (6, -y + 3.5), (6, -4), (2.4, -0.4), (2.4, 4), (6, 7.6), (6, y), (2.5, y), (2.5, b), (0, b)]        # slopes of 45 degrees: it is printed standing
    return cq.Workplane("XY").polyline(side).close().revolve(360, (0, 0, 0), (0, 1, 0)).translate((x, 0, z))


def stand(g: Wheel, s):
    y, low = sorted((s * BASE, s * (BASE + 4))), _low_end(g)
    w = _prism_y([(-104, -66), *(at(107, a) for a in range(218, 323, 4)), (96, -66), (92, low), (-148, low), (-148, -137), (-102, -112), (-106, -82)], *y)
    for a in (225, 315):                                                    # it holds the foot of the wall on three sides, and from outside
        w = w.union(plank(at(108, a), at(128, a), 17, *sorted((s * BASE, s * OUT)))).union(plank(at(111.5, a), at(128, a), 17, *sorted((s * BASE, s * (OUT + 3)))))
    w = w.cut(_wall(g, s).translate((0, s * IN if s > 0 else -OUT, 0))).cut(rod(107, *sorted((s * (BASE - 1), s * OUT)))).cut(outline(g, s).translate((0, IN if s > 0 else -OUT, 0)))
    t = lambda u, t: tray_at(g, u, t)                                       # noqa: E731
    for hole in ([(26, low + 12), (80, low + 12), (84, -126), (60, -113), (40, -118), (30, -121)], [(-134, low + 12), (12, low + 12), (12, -158), t(12, -g.deep - 18), t(84, -g.deep - 18), t(108, -g.deep - 18), (-134, low + 22)]):
        w = w.cut(_prism_y(hole, -99, 99))                                  # no card comes here
    for u in ROLLS:
        x, z = tray_at(g, u, -g.deep - 2.4 - 6)
        w = w.union(rod(6, *y, x, z)).cut(rod(2.8, -99, 99, x, z))
    for c in _feet():
        w = w.cut(screw(c, s * (OUT + 3), s))
    for c in [*_bars(g), *(q[:2] for q in _apron_screws(g))]:
        w = w.cut(screw(c, s * (BASE + 4), s))
    return w


def _low_end(g: Wheel) -> float:
    return tray_at(g, 150, -g.deep - 16)[1] - 4


CORD = -68.0                       # along the tray's slope: the bar that its elastic cord is tied to


def _bars(g: Wheel) -> list:
    low = _low_end(g)
    return [(-141, low + 6), (84, low + 6), tray_at(g, CORD, -g.deep - 10)]


def crossbar(g: Wheel, i=0):
    x, z = _bars(g)[i]
    w = _box(x - 6, x + 6, -BASE, BASE, z - 5, z + 5)
    if i == 2:                                                              # the cord that draws the tray up is tied to this one
        w = _box(x - 6, x + 6, -BASE, BASE, z - 4, z + 4).cut(_through(g, CORD, -g.deep - 7))
    return w.cut(bite((x, z), -BASE - 1, -BASE + 14)).cut(bite((x, z), BASE - 14, BASE + 1))


# ------------------------------------------------------------- everything
def screws(g: Wheel = Wheel()) -> list:
    """(what it is for, (x, z), the side it is on, the parts it goes through and into).  All of 3 mm, along the axle."""
    here = lambda some: [spot(g, *c) for c in some]                         # noqa: E731
    p, out = places(g), []
    for s, end in ((-1, "far"), (1, "near")):
        wall, cheek_, stand_ = f"side_{end}", f"cheek_{end}", f"stand_{end}"
        out += [("foot", c, s, (stand_, wall)) for c in _feet()] + [("feeder", c, s, (wall, cheek_)) for c in here(_holes(g))]
        out += [("guard", c, s, (cheek_, "guard")) for c in here(_tabs(g)[:2])] + [("floor", c, s, (cheek_, "floor")) for c in here(_tabs(g)[2:4])] + [("front", c, s, (cheek_, "front")) for c in here(_tabs(g)[4:])]
        out += [("comb", at(g.rim + 6, a), s, (cheek_, c)) for c, some in zip(("comb_low", "comb_high"), EARS) for a in some]
        out += [("bar", c, s, (stand_, n)) for c, n in zip(_bars(g), ("crossbar", "crossbar", "cord_bar"))] + [("apron", c[:2], s, (stand_, "apron")) for c in _apron_screws(g)]
    out += [("post", at(AWAY, a), 1, ("side_near", "side_far")) for a in POSTS] + [("lever", _lever_line(g)[2], 1, ("side_near",)), ("scraper", BOSS, 1, ("side_near", "scraper"))]
    out += [("rubber band", spot(g, *HOOK), 1, ("side_near",)), ("rubber band", _lever_line(g)[1], 1, ("strips_arm",)), ("knob", (62, 0), 1, ("knob", "crank_wheel")), ("crank wheel", (0, 0), 1, ("crank_wheel", "wheel"))]
    for s, end in ((-1, "far"), (1, "near")):
        out += [("spool", spot(g, *PULL), s, (f"side_{end}", f"cheek_{end}"))]
    out += [("latch", spot(g, *LATCH), -1, ("side_far", "cheek_far"))]
    return out + [("pinion", p["roller"], 1, ("roller",)), ("drive gear", p["roller"], -1, ("roller",)), ("strips' arm", p["strips"], 1, ("strips",))]


OTHER_SCREWS = 6                   # two hold the roof on the plate, two the plate to its guides (through the arms), one the clip on the shutter, and one sets the latch


def held(found: dict, screw_: tuple) -> dict:
    """How many mm of material there are around a screw, in each of its parts."""
    _, c, s, parts = screw_
    tube = ring(1.9, 2.9, *sorted((s * -10, s * 80))).translate((c[0], 0, c[1])).val()
    return {n: sum(tube.intersect(v).Volume() for v in found[n].vals()) / (math.pi * (2.9 ** 2 - 1.9 ** 2)) for n in parts}


def knob(g: Wheel):
    y = RING[1] + 2.7
    return rod(9, y, y + 34, 62, 0).union(_cone(9, 11, y + 29, y + 31, 62, 0).union(rod(11, y + 31, y + 36, 62, 0))).cut(rod(SCREW / 2 + 0.2, y - 1, y + 40, 62, 0)).cut(rod(3.5, y + 5, y + 40, 62, 0))


def pieces(g: Wheel = Wheel()) -> dict:
    """name -> Piece, each where it sits in the machine when it stands still with an empty hopper."""
    here = lambda w: up(w, g)                                               # noqa: E731
    p, tip = places(g), 90 - g.at
    LIE = -math.degrees(math.atan2(g.hollow + 1.5, g.steep))                     # so the strips lie on their long faces, and on their shaft
    full, slim = pins(g)
    mate = math.degrees(math.atan2(p["roller"][1], p["roller"][0]))         # the line between the axles: a tooth of one, a gap of the other
    line = math.degrees(math.atan2(p["puller"][1] - p["roller"][1], p["puller"][0] - p["roller"][0]))
    y0, y1 = RING
    to = lambda w, n: w.translate((p[n][0], 0, p[n][1]))                    # noqa: E731
    small = gear(MODULE, PINION_TEETH, y0, y1, shift=0.3, turn=mate + 180).cut(hexagon(8.2, y0 - 1, y1 + 1).rotate((0, 0, 0), Y, tip + 360 * slots_by(g))).cut(rod(1.2, y1 - 1, y1 + 1, *at(6.6, mate + 180)))      # its dot belongs beside one of the crank wheel's
    drive = gear(1, ROLLER_TEETH, -OUT - 8, -OUT - 1, shift=-0.2, turn=line).cut(hexagon(8.2, -OUT - 9, 0).rotate((0, 0, 0), Y, tip + 360 * slots_by(g)))
    driven = gear(1, PULLER_TEETH, -OUT - 8, -OUT - 1, shift=0.2, turn=line + 180 + 180 / PULLER_TEETH).cut(rod(ROD / 2 + 0.05, -OUT - 9, 0))
    out = {
        "wheel": Piece(wheel(g), (X, 90)), "disc": Piece(disc(g), (X, 90)), "crank_wheel": Piece(crank_wheel(g), (X, -90)), "knob": Piece(knob(g), (X, 90)),
        "side_far": Piece(side_far(g), (X, 90)), "side_near": Piece(side_near(g), (X, -90)), "shutter": Piece(shutter(g), (X, 90)),
        "comb_low": Piece(comb(g, False), (X, 90)), "comb_high": Piece(comb(g, True), (X, 90)),
        "stand_far": Piece(stand(g, -1), (X, -90)), "stand_near": Piece(stand(g, 1), (X, 90)), "crossbar": Piece(crossbar(g), many=2), "cord_bar": Piece(crossbar(g, 2)),
        "apron": Piece(apron(g), (Y, g.slope - 90)), "scraper": Piece(scraper(g), (X, -90)), "clip": Piece(clip(g), (X, 90)), "tray": Piece(tray(g), (Y, g.slope)), "tray_roller": Piece(tray_roller(g, ROLLS[0]), (X, 90), many=4),
        "cheek_far": Piece(cheek(g, -1), (X, 90)), "cheek_near": Piece(cheek(g, 1), (X, -90)), "floor": Piece(here(floor(g)), (Y, 90 - tip)), "lip": Piece(here(lip(g)), (Y, 180 - tip)),
        "guard": Piece(here(guard(g)), (Y, 180 - tip)), "strips": Piece(here(strips(g)), (Y, 90 - tip - LIE)), "strips_arm": Piece(strips_arm(g), (X, -90)), "lever": Piece(lever(g), (X, 90)),
        "roller": Piece(here(roller(g)).rotate((p["roller"][0], 0, p["roller"][1]), (p["roller"][0], 1, p["roller"][1]), 360 * slots_by(g)), (X, 90)), "pinion": Piece(to(small, "roller"), (X, 90)), "drive_gear": Piece(to(drive, "roller"), (X, 90)), "puller_gear": Piece(to(driven, "puller"), (X, 90)),
        "fork": Piece(fork(g), (Y, 90 - g.at - 13)), "front": Piece(here(front(g)), (Y, -tip - 90)), "plate": Piece(here(plate(g)), (Y, -tip - 90)),
        "plate_arm": Piece(here(plate_arm(g, 1)), (X, 90), many=2), "spool": Piece(here(spool(g, 1)), (X, -90), many=2), "post": Piece(here(spool(g, 1, IN)), (X, -90), many=2), "latch": Piece(here(latch(g)), (X, 90)),
        "roof": Piece(here(roof(g)), (Y, 180 - tip)),
        "pin_full": Piece(full, (X, 90), many=FULL), "pin_slim": Piece(slim, (X, 90), many=PINS - FULL),
    }
    return out


def bought(g: Wheel = Wheel()) -> dict:
    """What is not printed, as solids in their places."""
    p = places(g)
    x, z = p["puller"]
    tubes = cq.Workplane(obj=cq.Compound.makeCompound([rod(g.puller, a, b, x, z).cut(rod(ROD / 2, a - 1, b + 1, x, z)).val() for a, b in g.bands]))
    x, z = p["roller"]
    tread = up(_prism_y(_tread(g) + _tread(g, -2.95)[::-1], -g.grip / 2, g.grip / 2).translate((g.poke - g.roller, 0, g.axle)), g).rotate((x, 0, z), (x, 1, z), 360 * slots_by(g))
    x, z = p["puller"]
    return {"band0": up(band(g, 1), g), "band1": up(band(g, -1), g), "tread": tread, "rod": rod(ROD / 2, -OUT - 8, IN + 1.4, x, z), "tubes": tubes}


def moved(found: dict, g: Wheel = Wheel(), wheel=0.0, shutter=0.0, plate=0.0, pin=False, rolled=0.0, back=0.0, drop=0.0) -> dict:
    """The machine a moment later: the wheel turned by so many degrees (the gears follow, and with full pins the lever and the strips), the shutter open so far,
    the plate so far back (and dropped into its step), the tray rolled away and the lip pushed back by so many mm."""
    p, out = places(g), dict(found)

    def turn(names, about, deg):
        for n in names:
            if n in out:
                out[n] = out[n].rotate((about[0], 0, about[1]), (about[0], 1, about[1]), deg)
    k = WHEEL_TEETH / PINION_TEETH
    turn(("wheel", "disc", "crank_wheel", "knob", "pin_full"), (0, 0), -wheel)
    turn(("roller", "tread", "pinion", "drive_gear"), p["roller"], wheel * k)
    turn(("puller_gear", "rod", "tubes"), p["puller"], -wheel * k * ROLLER_TEETH / PULLER_TEETH)
    turn(("shutter", "clip"), (0, 0), shutter)
    lever_, arm, _ = chain(g, wheel, pin)
    lever_, arm = max(lever_, _least(lambda d: _follow(g, d - 4) >= 0) - 4), max(arm, 0.0)        # there the ledge stops the strips, and the lever bends
    turn(("strips", "strips_arm"), p["strips"], -arm)
    turn(("lever",), _lever_line(g)[2], -lever_)
    (x0, z0), (x1, z1) = spot(g, 0, 0), spot(g, 1, 0)
    if "latch" in out:                                                      # its tail stays on the edge of the wall, and bends
        out["latch"] = up(latch(g, TAIL + (LATCH[0] + 24) * math.sin(math.radians(held_by(g, plate)))), g)
        turn(("latch",), spot(g, *LATCH), -held_by(g, plate))
    for n, s in (("band0", 1), ("band1", -1)):
        if n in out:
            out[n] = up(band(g, s, plate, drop, whole=f"strand{n[-1]}" not in out), g)
        if (n := f"strand{n[-1]}") in out:
            out[n] = up(plank(*strand(plate, drop), 0.5, *sorted((s * (TIED[0] + 1.6), s * (TIED[1] - 0.4)))), g)
    for n, far, low in (("plate", plate, drop), ("roof", plate, drop), ("plate_arm", plate, drop), ("plate_arm0", plate, drop), ("plate_arm1", plate, drop), ("lip", back, 0.0)):
        if n in out:
            out[n] = out[n].translate(((x1 - x0) * far + (z1 - z0) * low, 0, (z1 - z0) * far - (x1 - x0) * low))
    _, down, _ = slide(g)
    if "tray" in out:
        out["tray"] = out["tray"].translate((down[0] * rolled, 0, down[1] * rolled))
    return out


def clashes(found: dict, least=0.5, of=None) -> list:
    """(name, name, mm3) of the pieces that are in the same place.  `of`: look only at these pieces, against all others."""
    solids = {n: cq.Compound.makeCompound(w.vals()) for n, w in found.items()}
    boxes, out = {n: s.BoundingBox() for n, s in solids.items()}, []
    for a, b in itertools.combinations(solids, 2):
        if of and a not in of and b not in of:
            continue
        p, q = boxes[a], boxes[b]
        if p.xmin < q.xmax and q.xmin < p.xmax and p.ymin < q.ymax and q.ymin < p.ymax and p.zmin < q.zmax and q.zmin < p.zmax:
            v = solids[a].intersect(solids[b]).Volume()
            if v > least:
                out.append((a, b, round(v, 1)))
    return out


if __name__ == "__main__":
    where = Path(sys.argv[1])
    where.mkdir(parents=True, exist_ok=True)
    for name, piece in pieces().items():
        lying = cq.Compound.makeCompound(piece.lying.vals())
        b = lying.BoundingBox()
        cq.exporters.export(cq.Workplane(obj=lying), str(where / f"{name}.stl"), tolerance=0.05, angularTolerance=0.2)
        print(f"{piece.many:2d} x {name:12s} {b.xlen:5.0f} x {b.ylen:4.0f} x {b.zlen:4.0f} mm, needs a bed of {piece.room:.0f} mm, {len(piece.solid.solids().vals())} solid(s)")
