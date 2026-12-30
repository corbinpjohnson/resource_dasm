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
from shuttle import _box, _prism_y
from wheel import Wheel

X, Y = (1, 0, 0), (0, 1, 0)
CARD = 0.58
HY = Dealer().card_y / 2           # half a card, along the axle
FIN = HY + 1.2                     # half the length of the fins
IN, OUT = HY + 4, HY + 8           # the faces of the side walls
CHEEK = HY + 0.7                   # the inner faces of the feeder's walls: they lead the cards
SKIN = 1.26                        # the wall between the fingers: three lines of a 0.4 nozzle
BASE = HY + 2                      # the inner faces of the stand: they lead the cards into the tray
RING = (OUT + 1.5, OUT + 9.5)      # y, the teeth round the wheel
MODULE, WHEEL_TEETH, PINION_TEETH = 1.5, 144, 12
ROLLER_TEETH, PULLER_TEETH = 41, 13         # module 1, on the other side
DRUM, PINS, HOLD = 44.0, 20, 6     # the tombola drum: its radius, the pins in it, and how many of them hold the deck off
PIN, WAIST, NOTCH, DEEP = 6.0, 2.6, 7.6, 5.0
FEEL = -10.0                       # the lever's foot feels the pins here, degrees
ROD, SCREW, PILOT = 5.0, 3.4, 2.6  # the puller's steel rod; holes for screws of 3 mm to go through, and to bite


# ------------------------------------------------------------- shapes
def at(r, deg) -> tuple:
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def up(w, g: Wheel):
    """From the feeder's frame to the machine's."""
    x, z = at(g.floor, g.at)
    return w.rotate((0, 0, 0), Y, 90 - g.at).translate((x, 0, z))


def spot(g: Wheel, x, z) -> tuple:
    """A point (x, z) of the feeder's frame in the machine's."""
    a = math.radians(g.at)
    return x * math.sin(a) + (g.floor + z) * math.cos(a), -x * math.cos(a) + (g.floor + z) * math.sin(a)


def rod(r, y0, y1, x=0.0, z=0.0):
    return _rod(r, *sorted((y0, y1)), x, z)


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
    a, b = g.swap
    return FEEL - g.step * (((a + b - 1) / 2 - slots_by(g)) % 1)


# ------------------------------------------------------------- the wheel
def low_(g: Wheel) -> float:
    """Between its teeth a fin ends at this radius, and so do the discs."""
    return g.rim - 0.5 - g.comb - 1


def wheel(g: Wheel):
    """Hub, fins and one disc.  Stands on the disc when it is printed; the teeth of the fins have slopes of 45 degrees below."""
    core, low, tip = g.hub - 5, low_(g), g.rim - g.tip                      # 5 mm of slow foam go round the hub, in each slot
    w = rod(core, -FIN - 2, FIN).union(ring(core - 1, low, -FIN - 2, -FIN))
    fin = _box(core - 1, low, -FIN - 1, FIN, -g.fin / 2, g.fin / 2).union(_box(45, 75, FIN - 1, FIN + 2, -g.fin / 2, g.fin / 2))
    for y0, y1 in g.bands:
        side = [(low - 1, y0 - (tip - low) - 1), (low, y0 - (tip - low)), (tip, y0), (tip, y1), (low - 1, y1)]
        fin = fin.union(cq.Workplane("XY").polyline(side).close().extrude(g.fin).translate((0, 0, -g.fin / 2)))
    for i in range(g.slots):
        w = w.union(fin.rotate((0, 0, 0), Y, -i * g.step))
    cone = cq.Workplane(obj=cq.Solid.makeCone(12.25, 1.75, 10.5, cq.Vector(0, FIN - 48, 0), cq.Vector(0, 1, 0)))
    return w.cut(hexagon(24.3, FIN - 18, FIN + 3)).cut(rod(1.75, FIN - 45, FIN)).cut(rod(12.25, -FIN - 3, FIN - 48)).cut(cone)


def disc(g: Wheel):
    """The other disc: the fins stick in its slots, and the hub of the crank wheel holds it."""
    w = ring(14.6, low_(g), FIN, FIN + 2)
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
    for i in range(6):
        w = w.cut(sector(DRUM + DEEP + 9, r - 11, i * 60 + 12, i * 60 + 48, y0 - 2, y1 + 5))
    return w.cut(rod(SCREW / 2 + 0.6, FIN - 20, y1 + 5)).cut(rod(4.5, y1 - 2, y1 + 5)).union(rod(9, y0 + 2, y1 + 1, 62, 0)).cut(rod(SCREW / 2, y0 - 1, y1 + 5, 62, 0))


def _blade_y(more=0.0) -> tuple:
    m = (OUT + 0.7 + RING[1] - 0.3) / 2
    return m - 1.3 - more, m + 1.3 + more


def pins(g: Wheel) -> tuple:
    """(one that holds the deck off, one that does not): the second has a waist, and the feeler falls into it."""
    y0, y1 = OUT + 0.7, RING[1] - 0.3
    m = sum(_blade_y()) / 2
    x, z = at(DRUM + DEEP - PIN / 2, notch(g))
    full = rod(PIN / 2, y0, y1, x, z)
    slim = full.cut(rod(PIN, m - 2.2, m + 2.2, x, z).cut(rod(WAIST / 2, m - 3, m + 3, x, z)))
    return full, slim


# ------------------------------------------------------------- the housing
def _fingers(g: Wheel) -> list:
    """(y0, y1) of the fingers between the bands."""
    ends = [-IN, *itertools.chain(*g.bands), IN]
    return list(zip([ends[0]] + [e + 1 for e in ends[2::2]], [e - 1 for e in ends[1:-1:2]] + [ends[-1]]))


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


def outline(g: Wheel):
    """A side wall: round, with a neck for the feeder and two feet."""
    neck = [spot(g, x, z) for x, z in ((-FRONT, -26), (-FRONT, 6), (-34, 34), (6, 34), (30, 12), (62, 8), (74, -30), (60, -60), (-10, -60))]
    w = rod(103, 0, 4).union(_prism_y(neck, 0, 4))
    for a in (225, 315):
        w = w.union(plank(at(60, a), at(124, a), 13, 0, 4))
    return w


def _feet(r=117.5) -> list:
    return [at(r, a + d) for a in (225, 315) for d in (-4.0, 4.0)]


def _windows(g: Wheel, r0, r1, y0, y1, n=5, first=0.0, wide=48.0) -> list:
    return [sector(r0, r1, first + i * 360 / n, first + i * 360 / n + wide, y0, y1) for i in range(n)]


def _holes(g: Wheel) -> list:
    """Where the cheeks of the feeder are screwed on: (x, z) in the feeder's frame."""
    return [(-34, 12), (20, 9), (55, 0), (-30, 28)]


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


def _wall(g: Wheel):
    w = outline(g)
    for a in POSTS:
        w = w.union(rod(5.5, 0, 4, *at(AWAY, a)))
    return w


def side_far(g: Wheel):
    """One side wall, with the bearing of the wheel, two rails and the posts.  Printed standing on the wall: nothing hangs over."""
    w = _wall(g).translate((0, -OUT, 0))
    for hole in _windows(g, 26, 84, -OUT - 1, -IN + 1):
        w = w.cut(hole)
    w = w.union(ring(8, 12, -OUT, -FIN + 14)).union(rails(g, -1)).cut(rod(8, -OUT - 1, -IN + 1))                                                       # the wheel turns on this
    for a in POSTS:
        w = w.union(rod(5, -IN - 0.5, IN, *at(AWAY, a))).cut(bite(at(AWAY, a), IN - 14, IN + 1))
    return _main(_drilled(g, w.cut(_groove(g, -1)), -1))


def _ears(g: Wheel, angles) -> tuple:
    """Bosses at both ends of a comb, outside it, for screws through the feeder's walls: (solids, holes)."""
    ears = holes = None
    for a, s in itertools.product(angles, (-1, 1)):
        c = at(g.rim + 6, a)
        one = rod(3.6, s * 39.6, s * (CHEEK - 0.15), *c).union(plank(at(g.rim + 1.4, a), c, 3.6, s * 39.6, s * (CHEEK - 0.15)))
        hole = rod(PILOT / 2, s * 38, s * (CHEEK + 1), *c)
        ears, holes = (one, hole) if ears is None else (ears.union(one), holes.union(hole))
    return ears, holes


EARS = ((25, 56), (80, 90.3))      # degrees, on the comb before the gate and on the one behind it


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
    for y0, y1 in _fingers(g):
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
    for name, r in (("roller", 5.2), ("puller", ROD / 2 + 0.15), ("strips", 3.7)):
        w = w.cut(rod(r, y0, IN + 1.5 if (name, s) == ("puller", 1) else y1, *p[name]))      # the lever passes over the near end of the rod
    return w


def side_near(g: Wheel):
    """The other side wall, with two rails.  It closes the tombola drum, and the lever lies in a hollow of its outer face: that is the one it is printed on."""
    w = _wall(g).translate((0, IN, 0))
    for hole in _windows(g, 58, 84, IN - 1, OUT + 1, n=5, first=95, wide=44)[:4]:
        w = w.cut(hole)
    w = w.cut(rod(16.3, IN - 1, OUT + 1)).union(rails(g, 1)).cut(_groove(g, 1))
    p, q, pivot = _lever_line(g)
    w = w.cut(plank(p, q, 7.4, OUT - 2.2, OUT + 1)).cut(rod(6, OUT - 2.2, OUT + 1, *q)).cut(rod(9.6, OUT - 2.2, OUT + 1, *p))
    a, b = (spot(g, *c) for c in _arm(g))
    n = _behind(g)
    room = [(c[0] + n[0] * d, c[1] + n[1] * d) for c, d in ((a, 3.05), (b, 3.05), (b, -5.5), (a, -5.5))]      # the arm leans against one side of it: the strips cannot swing back further
    w = w.cut(_prism_y(room, OUT - 2.2, OUT + 1)).cut(rod(6.6, OUT - 2.2, OUT + 1, *a)).cut(rod(5.5, OUT - 2.2, OUT + 1, b[0] - n[0] * 2.5, b[1] - n[1] * 2.5))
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


def _arm(g: Wheel) -> tuple:
    """From the shaft of the strips to the place where the lever pushes, in the feeder's frame."""
    return g.pivot, (g.pivot[0] + 10, g.pivot[1] - 16)


def _behind(g: Wheel) -> tuple:
    """Across the arm, towards the lever, in the machine's frame."""
    a, b = (spot(g, *c) for c in _arm(g))
    l = math.dist(a, b)
    return (b[1] - a[1]) / l, -(b[0] - a[0]) / l


def _lever_line(g: Wheel) -> tuple:
    """(its lower end at the drum, its upper end at the strips, the pin that it turns on)."""
    tip, n = spot(g, *_arm(g)[1]), _behind(g)
    low, high = at(DRUM - 0.6, FEEL), (tip[0] + n[0] * 7.1, tip[1] + n[1] * 7.1)
    t = 0.5
    return low, high, (low[0] + (high[0] - low[0]) * t, low[1] + (high[1] - low[1]) * t)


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
    """Degrees that the strips turn when the lever turns by so many."""
    _, high, pivot = _lever_line(g)
    a, b = (spot(g, *c) for c in _arm(g))
    head = _turned(high, pivot, -lever)
    return _least(lambda d: _off(head, a, _turned(b, a, d)) >= 7, 30.0)


@lru_cache
def _foot(g: Wheel) -> list:
    """The lever's foot from the side.  When it is pushed back, its flat runs round the axle: the strips stand still, as long as they have to stay.
    Before and behind it has a ramp, as long as they may take to move."""
    r, (a, b), pivot = DRUM + DEEP - PIN, g.swap, _lever_line(g)[2]
    flat, ramp = (1 - (b - a)) * g.step / 2, (1 + (b - a)) * g.step / 2
    far = _least(lambda d: math.radians(_follow(g, d)) * (g.pivot[1] - g.axle) >= g.lift)
    top = [_turned(at(r, FEEL - flat + 2 * flat * i / 12), pivot, far) for i in range(13)]
    return [at(r - 0.1, FEEL - ramp), *top, *curve([(r - 0.1, FEEL + ramp), (r - 5, FEEL + ramp), (r - 5, FEEL - ramp)], False)]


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
    """Pin -> lever -> strips: (degrees that the lever has turned, degrees of the strips, mm that they stand out at the roller),
    when full pins are in all notches, or none, and the wheel has turned by so many degrees."""
    pivot, top = _lever_line(g)[2], _foot(g)[:15]
    full = [at(DRUM + DEEP - PIN / 2, (notch(g) + wheel + i * g.step - FEEL + 180) % 360 - 180 + FEEL) for i in range(g.slots)] if pin else []
    lever = _least(lambda d: all(_off(_turned(p, pivot, d), q, r) >= PIN / 2 for p in full for q, r in zip(top, top[1:])))
    arm = _follow(g, lever)
    return lever, arm, math.radians(arm) * (g.pivot[1] - g.axle)


def lever(g: Wheel):
    """Its curved foot feels the pins that go by, its head pushes the strips.  Flat on the bed but for the foot."""
    p, q, pivot = _lever_line(g)
    y0, y1 = OUT - 2.0, OUT - 0.2
    foot, (b0, b1), low = _foot(g), _blade_y(), DRUM - 2.0
    w = plank(p, q, 4, y0, y1).union(rod(6.5, y0, y1, *pivot)).union(rod(4, y0, y1, *p)).union(rod(4, y0, y1, *q))
    spine = _prism_y(foot, OUT + 0.2, b1).intersect(rod(low, OUT, b1))      # it stays clear of the pins; only the blade runs in the groove
    post = _prism_y(foot, y0, b1).intersect(rod(low, y0, b1)).intersect(rod(8, y0, b1, *p))
    return w.union(post).union(spine).union(_prism_y(foot, b0, b1)).cut(rod(3.2, y0 - 1, y1 + 1, *pivot))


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


GUIDES, STEP = (15.1, 61.0), 3.0   # z, the plate's flat guides run in the walls


def cheek(g: Wheel, s):
    """A wall of the feeder: the cards' edges run along it, the pressure plate hangs in its two slots."""
    top, long = 73.0, long_(g)
    y = sorted((s * CHEEK, s * IN))
    w = _prism_y([(-FRONT, -33), (0, -20), (55, -46), (66, -46), (76, -8), (long, -4), (long, top), (-6, top), (-8, 36), (-34, 34), (-FRONT, 6)], *y)
    w = up(w, g).cut(rod(g.rim + 2.2, -99, 99)).cut(sector(50, g.rim + 5.3, 360 + g.edge - g.door - g.opens - 1.5, 125, -99, 99))      # the open shutter comes up to there
    slots = None
    for z in GUIDES:                                                        # at the far end the plate drops by STEP, and stays there
        one = _box(-0.5, g.bay + 16, -99, 99, z - 2.1, z + 2.1).union(_box(g.bay + 1.8, g.bay + 16, -99, 99, z - 2.1 - STEP, z))
        slots = one if slots is None else slots.union(one)
    windows = _box(24, g.bay - 4, -99, 99, 23, 53)
    w = w.cut(up(slots.union(windows), g))
    p = places(g)
    for name, r in (("roller", 5.2), ("puller", ROD / 2 + 0.15), ("strips", 3.7)):
        w = w.cut(rod(r, y[0] - 1, y[1] + 1, *p[name]))
    for x, z in _holes(g):
        w = w.cut(rod(PILOT / 2, y[0] - 1, y[1] + 1, *spot(g, x, z)))
    for x, z in _tabs(g):
        w = w.cut(screw(spot(g, x, z), s * IN, s))
    for a in itertools.chain(*EARS):
        w = w.cut(screw(at(g.rim + 6, a), s * IN, s))
    hook = up(_box(-6, -2, *sorted((s * (IN - 0.1), s * (IN + 5))), 65, 69).union(_box(-6, -2, *sorted((s * (IN + 3.5), s * (IN + 5))), 65, 72)), g)       # for the rubber band
    return w.union(hook)


def _tabs(g: Wheel) -> list:
    """Screws through the cheeks into the pieces between them."""
    return [(-3.0, 69), (-6.5, 50), (g.bay + 22, 8), (g.bay + 22, 36), (62, -5), (-FRONT + 4.2, -1), (-FRONT + 4.2, -21)]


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
    w = w.union(_grip(g.bay + 22, 8).union(_grip(g.bay + 22, 36)).intersect(_box(0, long, -y, y, -9, 90))).union(_grip(62, -5).union(_prism_y([(62, -8.6), (65, -8), (72, -1), (62, -1)], -y, y).cut(rod(2, -99, 99, 62, -5))).intersect(_box(0, 200, -y, y, -20, 0)))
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


def guard(g: Wheel):
    """The wall in front of the deck, above the strips.  Its face is hollow, so that a bent deck keeps its bow."""
    y, back = CHEEK - 0.15, -g.hollow - 1.7
    face = [(0, 73), (0, g.high), (-g.hollow, g.high - 8), (-g.hollow, g.axle + g.roller + 2), (back, g.axle + g.roller + 2), (back, 73)]
    w = _prism_y(face, -y, y)
    w = w.union(_prism_y([(back + 0.5, 60), (-9.9, 52.5), (-9.9, 46.6), (back + 0.5, 46.6)], -y, y).cut(rod(2, -99, 99, -6.5, 50)))
    return w.union(_grip(-3.0, 69, 1.7).intersect(_box(back, 0, -y, y, 0, 99))).union(_grip(-6.5, 50, 3.4).intersect(_box(-20, -g.hollow, -y, y, 0, 99))).cut(rod(PILOT / 2, -y - 1, -y + 12, -3, 69)).cut(rod(PILOT / 2, y - 12, y + 1, -3, 69)).cut(
        rod(PILOT / 2, -y - 1, -y + 12, -6.5, 50)).cut(rod(PILOT / 2, y - 12, y + 1, -6.5, 50))


def strips(g: Wheel):
    """Two strips beside the roller, on one shaft.  When the lever pushes its arm they come forward and hold the deck off the rubber."""
    x, z = g.pivot
    low = g.foot
    w = rod(3.5, -OUT - 1, OUT - 2.2, x, z).union(rod(4.2, -CHEEK + 0.3, CHEEK - 0.3, x, z)).union(hexagon(6, OUT - 3, OUT - 0.2).translate((x, 0, z))).cut(rod(PILOT / 2, OUT - 12, OUT, x, z))
    for s in (-1, 1):
        y = sorted((s * (g.grip / 2 + 1.5), s * (CHEEK - 0.3)))
        shape = [(0, low), (0, g.low), (-g.hollow - 1.5, g.low + 18), (x + 3.6, z), (x, z - 4), (-3.0, 9), (-1.7, g.low), (-1.7, low)]
        w = w.union(_prism_y(shape, *y))
    return w


def strips_arm(g: Wheel):
    """On the end of that shaft: the lever pushes it."""
    x, z = g.pivot
    y0, y1 = OUT - 2.0, OUT - 0.2
    return plank(*_arm(g), 3, y0, y1).union(rod(3, y0, y1, *_arm(g)[1])).union(rod(6, y0, y1, x, z)).cut(hexagon(6.15, y0 - 1, y1 + 1).translate((x, 0, z)))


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
    cone = cq.Workplane("XZ").circle(5).workplane(offset=10).circle(r).loft().translate((0, -half, 0)).intersect(_prism_y(curve([(0.5, 0), (30, 0), (30, a), (0.5, a)]), -half - 11, half))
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
    """It presses the deck forward.  Four flat guides run in the slots of the cheeks; at the end of its way it drops by a step and stays, until one lifts it."""
    y = CHEEK - 0.8
    w = _box(0, 3, -y, y, 0.6, 70).cut(_box(-1, 1, -y - 1, y + 1, 0, g.low))                         # in the step: a strip of cork, 1 mm
    for s, z in itertools.product((-1, 1), GUIDES):
        w = w.union(_box(0, 13, *sorted((s * (y - 3), s * y)), z - 5, z + 5)).union(_box(0, 13, *sorted((s * (y - 1), s * (IN - 0.2 if z < 40 else IN + 4))), z - 1.9, z + 1.9))
        if z > 40:                                                          # the rubber band goes round these
            w = w.union(_box(0, 13, *sorted((s * (IN + 3), s * (IN + 4))), z - 3.5, z + 3.5))
    w = w.union(_box(0, 13, -y, y, 67, 70)).union(_box(0, 3, -16, 16, 67, 92)).union(_box(0, 13, -16, 16, 89, 92))
    return w.translate((x, 0, 0))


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
    w = plank(p(-g.roll, -g.deep - 1.2), p(g.gap + 16, -g.deep - 1.2), 1.2, -y, y).union(plank(p(g.gap + 1.2, -g.deep - 2), p(g.gap + 1.2, g.up), 1.2, -y, y))
    for c in (-34, 34):
        w = w.union(_prism_y([p(g.gap + 2, -g.deep - 1), p(g.gap + 16, -g.deep - 1), p(g.gap + 2, g.up - 10)], c - 1.2, c + 1.2))
    x, z = p(g.gap + 10, -g.deep)                                           # the elastic cord comes up through this hole
    w = w.cut(cq.Workplane("XY").circle(1).extrude(9, both=True).rotate((0, 0, 0), Y, -g.slope).translate((x, 0, z)))
    return w.cut(_prism_y([p(g.gap - 1, -4), p(g.gap + 5, -4), p(g.gap + 5, 50), p(g.gap - 1, 50)], -17, 17))                      # room for a thumb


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
    return rod(6, -BASE + 0.4, BASE - 0.4, x, z).cut(ring(2.4, 9, -4, 4).translate((x, 0, z))).union(rod(2.5, -BASE - 4, BASE + 4, x, z))


def stand(g: Wheel, s):
    y, low = sorted((s * BASE, s * (BASE + 4))), _low_end(g)
    w = _prism_y([(-108, -66), *(at(107, a) for a in range(218, 323, 4)), (96, -66), (92, low), (-148, low), (-148, tray_at(g, 146, 0)[1] + 8)], *y)
    for a in (225, 315):                                                    # it holds the foot of the wall on three sides, and from outside
        w = w.union(plank(at(108, a), at(128, a), 17, *sorted((s * BASE, s * OUT)))).union(plank(at(111.5, a), at(128, a), 17, *sorted((s * BASE, s * (OUT + 3)))))
    w = w.cut(_wall(g).translate((0, s * IN if s > 0 else -OUT, 0))).cut(rod(107, *sorted((s * (BASE - 1), s * OUT)))).cut(outline(g).translate((0, IN if s > 0 else -OUT, 0)))
    for a, b in (((-134, low + 14), (-60, low + 40)), ((-30, low + 14), (60, low + 60))):
        w = w.cut(_box(a[0], b[0], -99, 99, a[1], b[1]).intersect(_prism_y([(-150, low + 10), (80, low + 10), (80, -128), (30, -140), (-150, low + 34)], -99, 99)))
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


def _bars(g: Wheel) -> list:
    low = _low_end(g)
    return [(-141, low + 6), (84, low + 6), tray_at(g, -g.roll + 4, -g.deep - 9)]


def crossbar(g: Wheel, i=0):
    x, z = _bars(g)[i]
    w = _box(x - 6, x + 6, -BASE, BASE, z - 5, z + 5)
    if i == 2:                                                              # the cord that draws the tray up is tied to this one
        w = rod(4.8, -BASE, BASE, x, z).cut(_through(g, -g.roll + 4, -g.deep - 5.6))
    return w.cut(bite((x, z), -BASE - 1, -BASE + 14)).cut(bite((x, z), BASE - 14, BASE + 1))


# ------------------------------------------------------------- everything
def knob(g: Wheel):
    y = RING[1] + 2.7
    return rod(9, y, y + 34, 62, 0).union(rod(11, y + 30, y + 36, 62, 0)).cut(rod(SCREW / 2 + 0.2, y - 1, y + 40, 62, 0)).cut(rod(3.5, y + 5, y + 40, 62, 0))


def pieces(g: Wheel = Wheel()) -> dict:
    """name -> Piece, each where it sits in the machine when it stands still with an empty hopper."""
    here = lambda w: up(w, g)                                               # noqa: E731
    p, tip = places(g), 90 - g.at
    LIE = -math.degrees(math.atan2(g.hollow + 1.5, 18))                     # so the strips lie on their long faces, and on their shaft
    full, slim = pins(g)
    mate = math.degrees(math.atan2(p["roller"][1], p["roller"][0]))         # the line between the axles: a tooth of one, a gap of the other
    line = math.degrees(math.atan2(p["puller"][1] - p["roller"][1], p["puller"][0] - p["roller"][0]))
    y0, y1 = RING
    to = lambda w, n: w.translate((p[n][0], 0, p[n][1]))                    # noqa: E731
    small = gear(MODULE, PINION_TEETH, y0, y1, shift=0.3, turn=mate + 180).cut(hexagon(8.2, y0 - 1, y1 + 1).rotate((0, 0, 0), Y, tip))
    drive = gear(1, ROLLER_TEETH, -OUT - 8, -OUT - 1, shift=-0.2, turn=line).cut(hexagon(8.2, -OUT - 9, 0).rotate((0, 0, 0), Y, tip))
    driven = gear(1, PULLER_TEETH, -OUT - 8, -OUT - 1, shift=0.2, turn=line + 180 + 180 / PULLER_TEETH).cut(rod(ROD / 2 + 0.05, -OUT - 9, 0))
    out = {
        "wheel": Piece(wheel(g), (X, 90)), "disc": Piece(disc(g), (X, 90)), "crank_wheel": Piece(crank_wheel(g), (X, -90)), "knob": Piece(knob(g), (X, 90)),
        "side_far": Piece(side_far(g), (X, 90)), "side_near": Piece(side_near(g), (X, -90)), "shutter": Piece(shutter(g), (X, 90)),
        "comb_low": Piece(comb(g, False), (X, 90)), "comb_high": Piece(comb(g, True), (X, 90)),
        "stand_far": Piece(stand(g, -1), (X, -90)), "stand_near": Piece(stand(g, 1), (X, 90)), "crossbar": Piece(crossbar(g), many=2), "cord_bar": Piece(crossbar(g, 2), (X, 90)),
        "apron": Piece(apron(g), (Y, g.slope - 90)), "scraper": Piece(scraper(g), (X, -90)), "clip": Piece(clip(g), (X, 90)), "tray": Piece(tray(g), (Y, g.slope)), "tray_roller": Piece(tray_roller(g, ROLLS[0]), (X, 90), many=4),
        "cheek_far": Piece(cheek(g, -1), (X, -90)), "cheek_near": Piece(cheek(g, 1), (X, 90)), "floor": Piece(here(floor(g)), (Y, 90 - tip)), "lip": Piece(here(lip(g)), (Y, 180 - tip)),
        "guard": Piece(here(guard(g)), (Y, 180 - tip)), "strips": Piece(here(strips(g)), (Y, 90 - tip - LIE)), "strips_arm": Piece(here(strips_arm(g)), (X, 90)), "lever": Piece(lever(g), (X, 90)),
        "roller": Piece(here(roller(g)).rotate((p["roller"][0], 0, p["roller"][1]), (p["roller"][0], 1, p["roller"][1]), 360 * slots_by(g)), (X, 90)), "pinion": Piece(to(small, "roller"), (X, 90)), "drive_gear": Piece(to(drive, "roller"), (X, 90)), "puller_gear": Piece(to(driven, "puller"), (X, 90)),
        "fork": Piece(fork(g), (Y, 90 - g.at - 13)), "front": Piece(here(front(g)), (Y, -tip - 90)), "plate": Piece(here(plate(g)), (Y, -tip - 90)),
        "pin_full": Piece(full, (X, 90), many=HOLD), "pin_slim": Piece(slim, (X, 90), many=PINS - HOLD),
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
    return {"tread": tread, "rod": rod(ROD / 2, -OUT - 8, IN + 1.4, x, z), "tubes": tubes}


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
    turn(("strips", "strips_arm"), p["strips"], -arm)
    turn(("lever",), _lever_line(g)[2], lever_)
    (x0, z0), (x1, z1) = spot(g, 0, 0), spot(g, 1, 0)
    for n, far, low in (("plate", plate, drop), ("lip", back, 0.0)):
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
