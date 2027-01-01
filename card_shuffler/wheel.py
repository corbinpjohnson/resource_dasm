"""The wheel, version 6: the car's feeder stands still, and the slots go by under it.

A wheel with 12 slots turns on one axle.  The deck stands in a hopper on top.  The crank turns the wheel, and the feeder drops single cards
into the slots that pass: one push of its roller for each slot.  Which slots get one is chance: see pindrum.py.  Turn the crank back, and a
shutter under the wheel opens: slot by slot the cards fall into a tray, as one deck.

    the hopper      a plate on a rubber band presses the deck against the guard, a wall in front of it
    the strips      close the gate: they come forward beside the roller and hold the deck off it.  A spring does that; a full pin in the
                    drum pushes them back by a lever.  No pin, and the gate stays closed: so it is while the deck is dropped in
    the roller      pushes the front card down through the gate, which is wide enough for one; the puller below it draws the card out
    the lip         behind the gate, rubber on a spring: it holds the second card back
    the rails       carry the cards in the wheel by their two edges, and the teeth of its fins turn beyond them: no card can get under a fin
    the shutter     closes the wheel at the bottom.  It hangs on the fins by a springy click: forward it stays, back it goes along

Cards can be stiff plates (quick), or five strips on springs that keep the bow of a worn deck (`strips=5, curl=2`: 2 mm).  Bent cards taught most
of what is written beside the numbers below.

Usage:  python wheel.py "n=100, seed=1"                                 a deck of 100, watched from the drop to the tray (some minutes)
        python wheel.py "n=100, feeder=dict(strips=5, curl=2)"          the same with bent cards (a quarter of an hour)
"""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field

import numpy as np

from dealer import MM, Dealer, Rig

TAU = 2 * math.pi


def slab(p, q, half, t, more="", y=0.0) -> str:
    """A plate from p to q (x, z; mm), `half` its width across, t thick."""
    l, tilt = math.dist(p, q), math.atan2(q[1] - p[1], q[0] - p[0])
    return (f'<geom type="box" pos="{(p[0]+q[0])/2*MM} {y*MM} {(p[1]+q[1])/2*MM}" size="{l/2*MM} {half*MM} {t/2*MM}" euler="0 {-tilt} 0" {more}/>')


@dataclass(frozen=True)
class Wheel:
    # the wheel.  Angles in degrees, counter-clockwise from the right; it turns counter-clockwise to deal, back to pour
    slots: int = 12
    hub: float = 23.0
    rim: float = 95.0              # some mm more than a card needs: it bounces on the hub
    fin: float = 0.84
    tip: float = 0.5               # the fins end so far inside the rim: a bent card slips out under a fin where there is room
    # the feeder on top: card, gate, roller as in car5.py.  Its frame: z up along the card, x from the roller into the deck
    at: float = 70.0              # the cards come down along this radius
    floor: float = 112.0           # their feet stand so far from the axle
    gate: float = 0.92             # from the guard to the far edge
    bevel: tuple = (3.0, 1.2)      # that edge slopes: so far back, so far down.  It is slick
    holds: float = 0.9             # friction of the lip under it, rubber: a second card that gets in beside the first one stays
    nose: float = 0.5              # mm: above the rubber the lip is slick: the foot of a bent card stands on this edge first
    lip: float = 1.0               # mm high
    yields: float = 2.0            # mm: slope and lip sit on a spring and can give way so far, so nothing can get wedged
    low: float = 1.0               # the guard touches the deck along two lines: from the floor up to here.  Any higher, and the foot of a bent card stands on the lip ...
    steep: float = 19.0            # (from there it slopes back within so many mm, to the shaft that the strips hang on)
    pad: float = 3.3               # the cork on the plate reaches up to here
    high: float = 62.0             # ... and from here to the top, so that a bowed deck may keep its bow
    eaves: tuple = (3.3, 70.0)     # mm: at the top, above the cards' upper edges, the guard comes forward so far.  A deck that is dropped in lands behind that, on the floor, and no foot gets caught on the guard
    hollow: float = 3.0            # between them the guard stands back
    rocks: float = 23.0            # mm: the rubber bands draw the plate at this height, and it can tilt.  So it lies flat against any deck, and enough of their force comes to the foot, where the roller is: drawn at 61, the feeder does not work at all
    tilts: float = 0.02            # radians, so far.  At 0.03 bent cards go wrong: its guides must not have more play than that
    roof: tuple = (6.0, 67.8, 1.5)  # mm: the plate reaches so far forward over the last cards, so high, and its front edge is so much higher.  Whenever the strips push the deck's foot back, those cards would creep up a little
    chute: float = 22.0            # its top is a slope, so high at the back: a card that lands on it slides into the hopper
    crown: float = 93.0            # and the guard ends so high
    slick: float = 0.15            # the tape they are covered with
    cork: float = 0.35             # friction of the pad on the plate, across from the roller: more than two sleeves have, less than the rubber.  Otherwise the last card goes along with the one before
    ease: float = 10.0             # mm, the rubber begins with a ramp
    roller: float = 18.0           # it hands the front card to the puller
    axle: float = 3.7              # so that teeth of module 1.5 fit: 12 on its shaft, 144 round the wheel
    grip: float = 40.0
    rubber: float = 30.0
    poke: float = 0.8              # it can reach so far through the guard
    puller: float = 6.0            # the roller under the gate; it turns all the time
    nip: float = -9.5              # height of its axle
    faster: float = 1.05           # its surface, compared with the first roller's
    room: float = -0.1             # it stands so far behind the back of a card that touches the guard
    shoe: float = 1.5              # a slick round shoe on a spring presses the card on it
    open: float = 0.40             # mm between the two when no card is there
    bay: float = 96.0              # the plate goes back so far: a deck of 120 cards, and room for the hand
    aim: float = -12.0            # when the roller takes hold of a card, the middle of its slot is so many degrees before the gate.  Its foot then has 11 mm to the fin in front, and its tail 7 to 9 mm to the one behind: room for a pile of 12.  At -10 a pile of 10 pushed the tail of the last card while the gate still held it, and the foot swung over to the other fin
    lift: float = 1.4              # the guard's strips beside the roller stand out so far: they hold the deck off the rubber and close the gate.  A spring does that.  Only a full pin under the lever lets them go back
    behind: float = 1.0            # mm: a full pin would draw them so far behind the guard's face ...
    ledge: float = 0.0             # ... but a ledge stops them so far behind it: in line with it.  So it does not matter how much the lever bends (`WheelRig.bends`).  0.3 mm in front of it, and the gate is too narrow for a card; 0.1 mm behind it, and beside a bent card the foot of the next one may slip through
    corner: float = 27.5           # mm along the axle: from here outwards the guard's foot does not move, the strips are further in
    pivot: tuple = (-10.0, 26.0)   # x, z: the strips hang on a shaft there
    foot: float = -0.8             # and they end so low: any lower, and they would hit the lip when they come forward
    swap: tuple = (0.40, 0.60, 0.78)      # of a round of the rubber: from the first to the second they go back, for the next slot; or they come out again from the second to the third.  Between two cards they stay back
    # the shutter and the tray
    edge: float = -90.0
    door: float = 88.0             # degrees, so much of the wheel the shutter covers
    opens: float = 84.0            # and it goes back so far; any further, and it would meet the comb.  A packet needs 0.15 s to fall out.  So the hand may turn back at 1.0 turns a second; at 60 degrees only at 0.75, and faster than that the packets are caught between the wheel and the edge
    bands: tuple = ((-36, -24), (-6, 6), (24, 36))     # mm along the axle: here puller and shoe have their rubber; between them the fingers of the comb
    lead: float = 8.0              # behind the gate the fingers begin with a slope: so far out.  A card's tail that still sticks out slides in under it
    near: float = 1.1              # and so many degrees behind the card's path
    over: float = 3.3              # mm: the cards' outer edges ride on rails, and the teeth of the fins reach past them by so much.  No card can slip under a fin
    rails: tuple = (41.0, 46.7)    # mm along the axle, on both sides: two rails that stand still, on the right and on the left ...
    ribs: tuple = (11.0, 19.0)     # ... and two on the shutter, further in: it can go behind the others
    comb: float = 3.0              # they reach so far inside the tips of the fins, which have notches there: no card can lie down over a fin
    calm_by: tuple = (6.0, 15.0, 24.0)      # degrees behind the gate: from the first to the second they are deepest, at the third they are back.  From 8 on is too late: a bent card has jumped up from the hub by then, and folds over a fin
    ready_by: tuple = (50.0, 24.0)          # and before the gate: from the first to the second they come in, so that cards that lie loose are down when they pass it
    shy: float = 1.5               # but there only so far inside the tips: a card pressed on the hub jumps when it is let go
    tooth: float = 0.6             # before the gate they end in a tooth beside the card's path, so far behind its back: no card can touch the puller from below
    slope: float = 28.0
    gap: float = 64.0
    deep: float = 42.0
    roll: float = 88.0             # the tray can roll away so far
    up: float = 95.0               # mm: its far wall is so high above the edge where the cards come out: a card that is thrown does not fly over

    @property
    def step(self) -> float:
        return 360.0 / self.slots

    @property
    def fingers(self) -> list:
        """(y0, y1) of the comb's fingers: between the bands."""
        return [(a[1] + 1, b[0] - 1) for a, b in zip(self.bands, self.bands[1:])]

    @property
    def rail(self) -> float:
        """The radius that the cards' outer edges ride on."""
        return self.rim - self.tip - self.over

    @property
    def tracks(self) -> tuple:
        """(radius, degrees) along the rail on the right, the one on the left, and the ribs of the closed shutter.  They begin and end a little further out."""
        R, end, before, behind = self.rail, 360 + self.edge, self.rim - 0.5 - self.shy + 0.1, self.rim - 0.5 - self.comb
        a = self.at + self.calm_by[0]                                   # beside the gate they go on where the fingers of the comb are: any gap there, and a card that bounces gets behind them
        return (((R, self.edge), (R, 6.0), (before, 24.0), (before, self.at - 2.2)),
                ((behind + 3.8, a - 2.0), (behind, a + 0.5), (R, a + 10), (R, end - self.door + 4), (R + 1, end - self.door + 9)),
                ((R + 1, end - self.door), (R, end - self.door + 5), (R, end + 3), (R + 1, end + 8)))

    @property
    def part(self) -> float:
        return self.rubber / (TAU * self.roller)


@dataclass(frozen=True)
class Crank:
    deal: float = 1.3              # turns of the wheel a second
    pour: float = 0.6
    pull: float = 8.0              # turns/s2
    halts: tuple = ()              # ((slots, degrees), ...): when so many have gone by it stops, and turns back so far before it goes on


@dataclass
class WheelRig:
    g: Wheel = Wheel()
    hand: Crank = Crank()
    n: int = 100
    seed: int = 0
    chance: float = 0.70           # that a slot gets a card when it comes by: 14 of 20 pins are full
    timestep: float = 1e-4
    watch_every: float = 0.0
    above: float = 25.0
    band: float = 5.0              # N, rubber bands draw the plate against the deck: 4 to 8.  Less, and the deck does not follow; more, and the front card drags the second one through
    stretch: float = 0.03          # N/mm more behind a thicker deck: the deck leans back, and the spring has to carry that too
    plate: float = 0.05            # kg
    felt: float = 0.0              # N, friction of the plate's guides.  It holds the deck when the band does not
    press: float = 20.0            # N, the springs of the lip.  With 8 a bowed card that goes through pushes it open, and the foot of the next one slips in: 2 of 32 bent decks
    lips: float = 0.01             # kg: the far edge of the gate, which two cards together push aside
    lazy: float = 5.0              # N s/m, its damping
    pinch: float = 30.0            # N, the shoe
    brace: float = 0.4             # Nm, the spring on the strips.  With 0.25 the foot of a bent card in a thick deck holds them back once in 20 times: the gate stays open, and the card falls through where it likes
    bends: float = 0.75            # mm: against that spring the lever bends, and the strips do not go back all the way (wheel_print.gives)
    tyre: float = 10.0             # N/mm, the roller's rubber lies on something soft: here its axle gives instead
    rub: float = 0.03              # kg, what moves then
    soft: float = 0.0008           # s, how springy the rubber itself is
    calm: float = 15.0              # N s/m
    close: float = 200.0           # mm/s, the plate closes
    foam: float = 2.5              # N/mm, the sleeve on the hub: soft, slow foam, 5 mm of it
    dull: float = 1.0              # how dead it is: at 0.7 on hard foam the cards bounce back over the fins
    cover: float = 0.28
    tray: float = 0.08             # kg
    stick: float = 0.03            # N, friction of the tray on its rollers
    pours: float = 1.6             # turns back
    spare: int = 14                # slots that go by after the last card
    upto: str = "deck"
    only: int = None               # it stops after so many cards: how does it deal from a thick deck?
    already: int = 0               # so many cards are in the wheel when it starts: the end of a long deck, without the wait
    pins: list = None              # or so: slot by slot, is there a full pin?
    ahead: float = None            # slots, before the first one comes by that can have a pin.  There are none in the drum's notches yet, see pindrum.py; None: 1 to 2, by chance
    latched: float = 0.8           # degrees: so far the wheel can go back while there are cards in the hopper, then a latch holds it.  360: it has none.  A fin would clamp the card that is on its way in, and the roller go out of step
    feeder: dict = field(default_factory=dict)

    HOLD, WAIT = 0.40, 0.90

    def rig(self) -> Rig:
        g = self.g
        d = Dealer(pick_r=g.roller, pick_z=g.axle, proud=0.0, gate=g.gate)
        return Rig(d, n=self.n, seed=self.seed, timestep=self.timestep, **{"weight": self.plate, "seam": True, **self.feeder})

    # -------------------------------------------------------- the plan
    def plan(self, rng) -> tuple:
        """(the slot of each card, does the j-th slot that comes by get one)."""
        g = self.g
        gets, slot, j = [], [], 0
        start = rng.randrange(g.slots)
        while len(slot) < self.n:
            hit = self.pins[j] if self.pins else rng.random() < self.chance
            if len(slot) >= self.already:
                gets.append(hit)
            if hit:
                slot.append((start - j) % g.slots)
            j += 1
        gone = j - len(gets)
        start = (start - gone) % g.slots                                # `start` is the slot at the gate when the wheel starts
        self.due = [i for i, x in enumerate(gets) if x]                 # the slot that is at the gate when card already + i leaves
        self.gets = gets = gets + ([bool(p) for p in self.pins[j:j + self.spare]] if self.pins else [True] * self.spare)
        return slot, gets, start

    def turned(self, gets) -> np.ndarray:
        """Turns of the wheel at every time step: forward, a rest, and back."""
        dt, h, out = self.timestep, self.hand, [0.0]

        def to(end, speed):
            at, x, v = out[-1], 0.0, 0.0
            far, way = abs(end - at), math.copysign(1, end - at)
            while far - x > 1e-7:
                v = min(speed, v + h.pull * dt, math.sqrt(2 * h.pull * (far - x)) + 1e-3)
                x = min(x + v * dt, far)
                out.append(at + way * x)
        for slots, back in h.halts:
            to(slots / self.g.slots, h.deal)
            to(slots / self.g.slots - min(back, self.latched) / 360, h.pour)
        to(len(gets) / self.g.slots, h.deal)
        out += [out[-1]] * round(0.25 / dt)
        if self.upto != "slots":
            to(out[-1] - self.pours, h.pour)
        return np.array(out[1:])

    def shuts(self, wheel) -> np.ndarray:
        """Where the shutter is, in degrees, 0 when it is closed, while the wheel turns like that.  The tooth of its clip is between two fins.  The one behind it pushes it shut and then slips by; the one
        before it draws it open, and slips by when the groove ends.  In between it falls shut by its own weight."""
        g, dt = self.g, self.timestep
        s, v = 0.0 if self.already else -g.opens, 0.0
        between, out = (g.edge + s - wheel[0]) % g.step, []             # from the fin behind the tooth; at `step` it touches the one before it
        for turned in np.diff(wheel, prepend=wheel[0]).tolist():
            v += 5800 * math.sin(math.radians(g.door / 2 - s)) * dt     # degrees/s2: g / rim
            fall = max(min(v * dt, -s), -g.opens - s)
            v *= fall > -g.opens - s
            s, between = s + fall, between + fall - turned
            if between < 0:
                push = min(-between, -s)
                s, between, v = s + push, between + push, turned / dt
                between += g.step * (between < 0)                       # shut: the fin slips by
            elif between > g.step:
                push = min(between - g.step, s + g.opens)
                s, between, v = s - push, between - push, min(turned / dt, 0)
                between -= g.step * (between > g.step + 1e-9)
            v *= s < 0
            out.append(s)
        return np.array(out)

    def lifted(self, u, gets) -> np.ndarray:
        """How far the lever lets the strips come out: 0 not at all, they are behind the guard's face; 1 all the way.  u: slots gone by."""
        a, b, c = self.g.swap
        full = np.array([False, *gets, False, False])                   # full[j + 1] belongs to slot j
        j = np.clip(np.floor(u).astype(int), -1, len(gets) - 1)
        smooth = lambda x: x * x * (3 - 2 * x)                          # noqa: E731
        this, next_ = smooth(np.clip((u - j - b) / (c - b), 0, 1)), 1 - smooth(np.clip((u - j - a) / (b - a), 0, 1))
        return np.minimum(np.where(full[j + 1], this, 1.0), np.where(full[j + 2], next_, 1.0))

    # -------------------------------------------------------- the model
    def feeds(self, over: float, below: list) -> str:
        """The hopper, the gate and the rollers, in the frame of the gate: x from the guard into the deck, z up along the cards.
        The side walls end at the height `over`; `below`: what guides the card under the puller."""
        g, a = self.g, self.rig()
        d, box, W = a.d, a._box, a.d.card_z
        hy = d.card_y / 2
        tape = f'friction="{g.slick} 0.001 0.0001" priority="1"'
        top, long, (bx, bz) = W + 6, g.bay + 12, g.bevel
        l = math.hypot(bx, bz)
        q = (bz / l / 2, -bx / l / 2)                                   # the plates lie behind their faces
        hopper = [box(g.gate + bx, long, -hy - 1, hy + 1, -2, 0)]
        lip = (f'<body name="lip"><joint name="lip" type="slide" axis="1 0 0" limited="true" solreflimit="{4*self.timestep} 1" range="0 {g.yields*MM}" damping="{self.lazy}"/><inertial pos="0 0 0" mass="{self.lips}" diaginertia="1 1 1"/>'
               + box(g.gate, g.gate + 1, -hy - 1, hy + 1, -bz - g.nose - g.lip, -bz - g.nose, f'friction="{g.holds} 0.001 0.0001" priority="1"') + (box(g.gate, g.gate + 1, -hy - 1, hy + 1, -bz - g.nose, -bz, tape) if g.nose else '') + slab((g.gate + q[0], -bz + q[1]), (g.gate + bx + q[0], q[1]), hy + 1, 1, tape) + '</body>')
        y = g.grip / 2 + 1.5
        foot = lambda y0, y1: "".join(box(-1.7, 0, *sorted((s * y0, s * y1)), g.foot, g.low, tape) + slab((-0.85, g.low), (-g.hollow - 2.35, g.low + g.steep), (y1 - y0) / 2, 1.7, tape, y=s * (y0 + y1) / 2) for s in (-1, 1))        # noqa: E731
        strips = foot(g.grip / 2 + 1.5, g.corner - 0.5)                 # the guard's foot on both sides of the roller, and a slope down to there that begins behind the hollow: a ledge would catch a card's foot
        hopper.append(foot(g.corner, hy + 1))
        lifter = (f'<body name="lifter"><joint name="lifter" type="hinge" axis="0 -1 0" pos="{g.pivot[0]*MM} 0 {g.pivot[1]*MM}" limited="true" solreflimit="{4*self.timestep} 1" range="{-g.ledge/(g.pivot[1]-g.axle)} {g.lift/(g.pivot[1]-g.axle)}" damping="0.0002"/>'
                  f'<inertial pos="{-4*MM} 0 {12*MM}" mass="0.012" diaginertia="5e-6 5e-6 5e-6"/>{strips}</body>')
        hopper += [box(-1.7, 0, -hy - 1, hy + 1, g.high, g.eaves[1], tape), box(-1.7, g.eaves[0], -hy - 1, hy + 1, g.eaves[1], g.crown, tape), box(-g.hollow - 1.7, -g.hollow, -hy - 1, hy + 1, g.axle + g.roller + 1, g.high - 8, tape),
                   slab((-0.85, g.high + 0.3), (-g.hollow - 0.85, g.high - 8.3), hy + 1, 1.7, tape)]
        hopper += [box(-3, long, s * (hy + 0.7), s * (hy + 3.7), over, top) for s in (-1, 1)]
        hopper += below
        hopper += [box(-60, -3, s * (hy + 0.7), s * (hy + 3.7), over, 0) for s in (-1, 1)]
        rods, r0, many = "", 4.0, math.ceil(g.rubber / 1.3)
        for i in range(many + 1):
            t, s = TAU * g.part * i / many, g.rubber * i / many
            rr = g.roller - (g.poke + 0.2) * max(1 - s / g.ease, 0) - r0
            rods += (f'<geom type="cylinder" size="{r0*MM} {g.grip/2*MM}" pos="{rr*math.cos(t)*MM} 0 {rr*math.sin(t)*MM}" euler="{math.pi/2} 0 0" '
                     f'friction="{a.rubber} 0.001 0.0001" priority="1" solref="{self.soft} 1" mass="0.0001"/>')
        roller = (f'<body name="tyre" pos="{(g.poke-g.roller)*MM} 0 {g.axle*MM}"><joint name="tyre" type="slide" axis="-1 0 0" stiffness="{1000*self.tyre}" damping="{self.calm}" limited="true" '
                  f'solreflimit="{4*self.timestep} 1" range="0 0.01"/><inertial pos="0 0 0" mass="{self.rub}" diaginertia="1 1 1"/><body name="roller"><joint name="roller" type="hinge" axis="0 1 0" armature="1"/>{rods}</body></body>')
        nip = (f'<body name="puller" pos="{(a.card_t+g.room+g.puller)*MM} 0 {g.nip*MM}"><joint name="puller" type="hinge" axis="0 -1 0" armature="1"/>' + "".join(f'<geom type="cylinder" pos="0 {(y0+y1)/2*MM} 0" size="{g.puller*MM} {(y1-y0)/2*MM}" '
               f'euler="{math.pi/2} 0 0" friction="{a.rubber} 0.001 0.0001" priority="1" solref="{self.soft} 1" mass="0.001"/>' for y0, y1 in g.bands) + '</body>'
               f'<body name="shoe" pos="{-g.shoe*MM} 0 {g.nip*MM}"><joint name="shoe" type="slide" axis="1 0 0" damping="{self.calm}" limited="true" solreflimit="{4*self.timestep} 1" range="-0.003 {(a.card_t+g.room-g.open)*MM}"/>'
               + "".join(f'<geom type="cylinder" pos="0 {(y0+y1)/2*MM} 0" size="{g.shoe*MM} {(y1-y0)/2*MM}" euler="{math.pi/2} 0 0" {tape} mass="0.003"/>' for y0, y1 in g.bands) + '</body>')
        cork = f'friction="{g.cork} 0.001 0.0001" priority="1"'
        back = "".join(box(0, 6, -40, 40, z0, z1, f'mass="{a.weight/2}" {how}') for z0, z1, how in ((0, g.pad, cork), (g.high, 66, tape)))
        back += box(0, 6, -40, 40, g.pad, g.high, tape + ' mass="0.001"')
        if g.roof:                                                      # two tabs, they go through notches in the guard
            (far, z, up_), way = g.roof, f'friction="{g.slick} 0.001 0.0001" priority="1" mass="0.001"'
            back += "".join(slab((0, z + 0.5), (-far, z + 0.5), 6, 1, way, y=y) + slab((-far, z + 0.5), (-far - 5, z + 0.5 + up_), 6, 1, way, y=y) + slab((-far - 5, z + 1.5 + up_), (2.4, z + g.chute), 6, 1, way, y=y) for y in (-23, 23))
        weight = f'<body name="plate"><joint name="plate" type="slide" axis="1 0 0" frictionloss="{self.felt}"/><joint name="rock" type="hinge" axis="0 1 0" pos="{3*MM} 0 {g.rocks*MM}" limited="true" range="{-g.tilts} {g.tilts}" damping="0.0003" solreflimit="{4*self.timestep} 1"/>{back}</body>'
        return "".join(hopper) + lip + lifter + roller + nip + weight

    def xml(self, thick) -> str:
        g, a = self.g, self.rig()
        d, box, W = a.d, a._box, a.d.card_z
        hy = d.card_y / 2
        P = lambda r, deg: (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)))       # noqa: E731

        def arc(r, a0, a1, half, t, m, y=0.0):
            c = math.cos(math.radians((a1 - a0) / m / 2))
            return "".join(slab(P((r + t / 2) / c, a0 + (a1 - a0) * i / m), P((r + t / 2) / c, a0 + (a1 - a0) * (i + 1) / m), half, t, y=y) for i in range(m))
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        # the wheel
        low_ = g.rim - 0.5 - g.comb - 1                                 # below the notches
        fins = "".join(slab(P(g.hub, i * g.step), P(low_, i * g.step), hy + 1.2, g.fin) for i in range(g.slots))
        fins += "".join(slab(P(low_, i * g.step), P(g.rim - g.tip, i * g.step), (y1 - y0) / 2, g.fin, y=(y0 + y1) / 2) for i in range(g.slots) for y0, y1 in g.bands)
        k = 1000 * self.foam / 0.0023
        pad = f'solref="{-k} {-2*self.dull*k**0.5}" solimp="0.95 0.99 0.0001" friction="{self.cover} 0.001 0.0001" priority="1"'
        fins += f'<geom type="cylinder" size="{g.hub*MM} {(hy+1.2)*MM}" euler="{math.pi/2} 0 0" {pad}/>'
        fins += "".join(f'<geom type="cylinder" size="{low_*MM} {MM}" pos="0 {s*(hy+2.2)*MM} 0" euler="{math.pi/2} 0 0"/>' for s in (-1, 1))
        wheel = f'<body name="wheel"><joint name="wheel" type="hinge" axis="0 -1 0"/>{heavy}{fins}</body>'
        # the cards' outer edges ride on two rails, near their corners.  The teeth of the fins reach further out than the rails: no card can slip under a fin
        r, R = g.rim + 0.7, g.rail

        def track(points, y, half, t=2.0):
            p = []
            for (r0, a0), (r1, a1) in zip(points, points[1:]):
                m = max(1, math.ceil(abs(a1 - a0) / 5))
                p += [P(r0 + (r1 - r0) * i / m + t / 2, a0 + (a1 - a0) * i / m) for i in range(m)]
            p.append(P(points[-1][0] + t / 2, points[-1][1]))
            return "".join(slab(u, v, half, t, y=y) for u, v in zip(p, p[1:]))
        (y0, y1), (y2, y3) = g.rails, g.ribs
        casing = "".join(track(path, s * (y0 + y1) / 2, (y1 - y0) / 2) for s in (-1, 1) for path in g.tracks[:2])
        casing += arc(r, 18.5, g.at - 8, hy + 1, 2, 9) + arc(r, g.at + 6, 95, hy + 1, 1.6, 4)      # beside the gate there is a wall between the fingers
        shutter = "".join(track(g.tracks[2], s * (y2 + y3) / 2, (y3 - y2) / 2) for s in (-1, 1)) + arc(r + 0.3, 360 + g.edge - g.door, 360 + g.edge, hy + 4, 1.5, 24)
        fingers = [((y0 + y1) / 2, (y1 - y0) / 2) for y0, y1 in g.fingers]
        for y, half in fingers:
            deep, (b0, b1, b2) = g.rim - 0.5 - g.comb + 0.7, g.calm_by
            path = [P(r + g.lead, g.at + g.near), P(deep, g.at + b0), P(deep + 0.06, g.at + (b0 + b1) / 2), P(deep, g.at + b1), P(r + 0.8, g.at + b2)]
            a0, a1 = g.at - g.ready_by[1], g.at - 1.6
            shy = g.rim - 0.5 - g.shy + 0.7
            before = [P(r + 0.8, g.at - g.ready_by[0]), *(P(shy + 0.12 * (i % 4 > 0), a0 + (a1 - a0) * i / 4) for i in range(5))]
            casing += "".join(slab(p, q, half, 1.4, y=y) for some in (path, before) for p, q in zip(some, some[1:]))
        shutter = f'<body name="shutter"><joint name="shutter" type="hinge" axis="0 -1 0"/>{heavy}{shutter}</body>'
        # the feeder.  Its side walls end above the wheel: a card in it may stand 1 mm further out than they do
        back_, below = a.card_t + g.tooth, []                           # the teeth of the fingers, between the bands of the puller
        for y, half in fingers:
            foot, tip = g.rim - 0.5 - g.shy + 1.2 - g.floor, g.nip + 0.5
            below.append(slab((back_ + 0.4, foot - 1.2), (back_ + 0.4, tip), half, 0.8, y=y) + slab((back_ + 0.9, tip), (back_ + 4.0, foot), half, 0.8, y=y))
        ox, oz = P(g.floor, g.at)
        lean = math.radians(g.at - 90)
        feeder = f'<body pos="{ox*MM} 0 {oz*MM}" euler="0 {-lean} 0">{self.feeds(g.rim + 2.0 - g.floor, below)}</body>'
        # the tray: r down its slope (to the left), t up from it, from the edge where the casing ends
        b, (ex, ez) = math.radians(g.slope), P(r + 0.3, g.edge)
        self.frame = np.array([ex, ez]), np.array([-math.cos(b), -math.sin(b)]), np.array([-math.sin(b), math.cos(b)])
        at = lambda u, t: tuple(self.frame[0] + self.frame[1] * u + self.frame[2] * t)      # noqa: E731
        spring = 0.0023 * 9.81 * math.sin(b) / (a.card_t * MM)
        still = casing + slab(at(-1, -g.deep + 0.5), at(-1, -1.5), hy + 5, 2)
        still += "".join(f'<geom type="box" pos="{-70*MM} {s*(hy+3.5)*MM} {-(90+75)*MM}" size="{130*MM} {1.5*MM} {75*MM}"/>' for s in (-1, 1))
        still += "".join(f'<geom type="box" pos="{-165*MM} {s*(hy+3.5)*MM} {-45*MM}" size="{70*MM} {1.5*MM} {75*MM}"/>' for s in (-1, 1))
        rx, rz = self.frame[1]
        tray = (f'<body name="tray"><joint name="tray" type="slide" axis="{rx} 0 {rz}" stiffness="{spring}" springref="{-self.tray*9.81*math.sin(b)/spring}" damping="1.5" '
                f'frictionloss="{self.stick}" limited="true" range="0 {g.roll*MM}"/><inertial pos="0 0 0" mass="{self.tray}" diaginertia=".001 .001 .001"/>'
                f'{slab(at(-g.roll, -g.deep-4), at(g.gap+2, -g.deep-4), hy+1.8, 8, pad)}{slab(at(g.gap+4, -g.deep-2), at(g.gap+4, g.up), hy+1.8, 8)}</body>')
        cards = "".join(a._card(i, t) for i, t in enumerate(thick))
        return a.world("0 0 -9.81", still + wheel + shutter + feeder + tray + cards)

    def run(self) -> "Poured":
        import mujoco
        g, rng, dt, a = self.g, random.Random(self.seed), self.timestep, self.rig()
        W = a.d.card_z
        thick = [a.card_t + rng.uniform(-1, 1) * a.spread for _ in range(self.n)]
        m = mujoco.MjModel.from_xml_string(self.xml(thick))
        sim = mujoco.MjData(m)

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)       # noqa: E731
        adr = np.array([m.jnt_qposadr[m.body_jntadr[body(f"c{k}")]] for k in range(self.n)])
        off = W * (a.strips // 2) / a.strips if a.strips > 1 else 0.0
        middle = [body(f"c{k}_{a.strips//2}") for k in range(self.n)] if a.strips > 1 else None
        strips = np.array([[body(f"c{k}" + (f"_{i}" if i else "")) for i in range(a.strips)] for k in range(self.n)])
        lean = math.radians(g.at - 90)
        zd, xd = np.array([math.cos(math.radians(g.at)), math.sin(math.radians(g.at))]), np.array([math.sin(math.radians(g.at)), -math.cos(math.radians(g.at))])
        plan, gets, start = self.plan(rng)
        ahead = 1.0 + rng.random() if self.ahead is None else self.ahead
        base = g.at + g.aim - (start + 0.5) * g.step - ahead * g.step    # so that the middle of slot (start - j) is `aim` before the gate when u = j
        x, piles = g.eaves[0] + 0.2, [0.0] * g.slots
        for k, t in enumerate(thick):
            if k < self.already:                                        # on the lower wall of its slot
                s = plan[k]
                right = math.cos(math.radians(base + (s + 0.5) * g.step)) > 0
                fin = math.radians(base + (s if right else s + 1) * g.step)
                bow = abs(a.curl) if a.strips > 1 else 0.0
                up = (g.fin / 2 + (0.05 if a.strips == 1 else 0.3) + bow * (2.2 if a.curl_mixed else 1.2) + piles[s] + t / 2) * (1 if right else -1)
                piles[s] += t + (0.02 if a.strips == 1 else 0.08 + (2 * bow if a.curl_mixed else 0))
                c = np.array([math.cos(fin), math.sin(fin)]) * (g.hub + 0.6 + W / 2 + off) + np.array([-math.sin(fin), math.cos(fin)]) * up
                half = (math.pi / 2 - fin) / 2
                sim.qpos[adr[k]:adr[k] + 7] = [c[0] * MM, rng.uniform(-0.5, 0.5) * MM, c[1] * MM, math.cos(half), 0, math.sin(half), 0]
                continue
            at = zd * (g.floor + self.above + W / 2 + off + rng.uniform(0, 1)) + xd * (x + t / 2)
            sim.qpos[adr[k]:adr[k] + 7] = [at[0] * MM, rng.uniform(-0.5, 0.5) * MM, at[1] * MM, math.cos(lean / 2), 0, -math.sin(lean / 2), 0]
            x += t + 0.01
        path = self.turned(gets)
        u = path * g.slots - ahead
        wheel = np.radians(base) + path * TAU
        spin = u * TAU
        lifter = np.maximum(self.lifted(u, gets) * (g.lift + g.behind) - g.behind + self.bends, -g.ledge) / (g.pivot[1] - g.axle)       # radians: at the height of the roller it is `lift`
        most = path.max()
        turn = int(np.argmax(path >= most - 1e-9))
        shut = np.radians(self.shuts(np.degrees(wheel)))
        named = {name: joint(name) for name in ("wheel", "roller", "puller", "shutter")}
        _, sv = joint("shoe")
        _, gv = joint("lip")
        series = {"wheel": wheel, "roller": spin, "puller": spin * g.roller * g.faster / g.puller, "shutter": shut}
        pq, pv = joint("plate")
        fq, fv = joint("lifter")
        tq, _ = joint("tray")
        rq, _ = joint("rock")
        self.top = []                                                   # slots gone by, mm: where the plate is, 47 mm above the floor, where the strips are.  It lifts the latch
        chunk, last, record, out, unstable, landed = max(1, round(0.001 / dt)), 0.0, [], {}, False, None
        if self.only:                                                   # until 1.5 slots after the last of them was due
            path = path[:int(np.argmax(path * g.slots - ahead > self.due[self.only - 1] + 1.5))]
        stop = self.WAIT + len(path) * dt
        end = stop + (0.7 if self.upto == "deck" else 0.2)
        back = min(x + 25.0, max(g.bay, x + 14.0))                      # there the plate waits while the deck is dropped in.  A thin one would lie down on the way to the far end

        def at_(s, i):
            return s[min(max(i, 0), len(s) - 1)]

        def places():
            q = sim.qpos[adr[:, None] + np.arange(7)].copy() if middle is None else np.hstack([sim.xpos[middle], sim.xquat[middle]])
            q[:, :3] /= MM
            return q
        while sim.time < end:
            for _ in range(chunk):
                i = int(round((sim.time - self.WAIT) / dt))
                for name, (q, v) in named.items():
                    one, two = at_(series[name], i), at_(series[name], i + 1)
                    sim.qpos[q], sim.qvel[v] = one, (two - one) / dt
                sim.qfrc_applied[sv], sim.qfrc_applied[gv] = self.pinch, -self.press
                sim.qfrc_applied[fv] = self.brace                       # the spring pushes them out, as far as the lever lets them
                most_, then = at_(lifter, i), at_(lifter, i + 1)
                if sim.qpos[fq] > most_:
                    sim.qpos[fq], sim.qvel[fv] = most_, min(sim.qvel[fv], (then - most_) / dt)
                hold = back if sim.time < self.HOLD else back - self.close * (sim.time - self.HOLD)
                sim.qfrc_applied[pv] = -self.band - self.stretch * sim.qpos[pq] / MM
                if sim.qpos[pq] < hold * MM and hold > 0:
                    sim.qpos[pq], sim.qvel[pv] = hold * MM, 0 if sim.time < self.HOLD else -self.close * MM
                elif sim.qpos[pq] < 0:
                    sim.qpos[pq], sim.qvel[pv] = 0, 0
                mujoco.mj_step(m, sim)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            i = int(round((sim.time - self.WAIT) / dt))
            q = places()
            if i >= 0:
                self.top.append((float(at_(u, i)), sim.qpos[pq] / MM + (47.0 - g.rocks) * float(sim.qpos[rq]), float(sim.qpos[fq])))
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                record.append((sim.time, float(at_(wheel, i)), float(at_(spin, i)), float(sim.qpos[fq]), float(at_(shut, i)), sim.qpos[pq] / MM, sim.qpos[tq] / MM, q.astype(np.float32),
                               *([sim.xpos[strips][:, :, ::2] / MM] if middle else [])))
            far = np.hypot(q[:, 0], q[:, 2])
            for k in np.flatnonzero(far < g.floor - W / 2 - 2):
                if k >= self.already:
                    out.setdefault(int(k), float(at_(u, i)))
            if landed is None and i >= turn:
                landed = self.sort(q, at_(wheel, i))
            last = sim.time
        q = places()
        return Poured(self.n, plan, out, landed or self.sort(q, wheel[turn]), unstable, self.gather(q, sim.qpos[tq] / MM), self.already, self.due, len(path) * dt, most, record, thick, q)

    def sort(self, q, wheel) -> list:
        """card -> its slot, or None."""
        g, deg = self.g, np.degrees(np.arctan2(q[:, 2], q[:, 0]) - wheel)
        far = np.hypot(q[:, 0], q[:, 2])
        return [int((a % 360) // g.step) if r < g.rim - 25 else None for a, r in zip(deg, far)]

    def gather(self, q, rolled) -> dict:
        g, (e, er, et) = self.g, self.frame
        xz = q[:, [0, 2]] - e
        r, t = xz @ er, xz @ et
        w, x, y, z = q[:, 3:].T
        nx, nz = 1 - 2 * (y * y + z * z), 2 * (x * z - w * y)               # the way a card faces
        c = np.clip(nx * er[0] + nz * er[1], -1, 1)                          # -1 or 1: it stands against the far wall
        lean = np.degrees(np.arccos(np.abs(c)))
        in_ = (r > -5) & (r < g.gap + rolled + 5) & (t > -g.deep - 5) & (t < g.up)
        return dict(tray=int(in_.sum()), ways=(int((in_ & (c > 0)).sum()), int((in_ & (c <= 0)).sum())), lean=float(np.percentile(lean[in_], 95)) if in_.any() else None,
                    neat=int((in_ & (lean < 12)).sum()), order=[int(k) for k in np.argsort(r) if in_[k]], out=[int(k) for k in np.flatnonzero(~in_)], rolled=float(rolled))


@dataclass
class Poured:
    n: int
    plan: list
    out: dict
    slot: list
    unstable: bool
    tray: dict
    already: int
    due: list
    time: float
    turns: float
    record: list = field(repr=False)
    thick: list = field(repr=False)
    last: np.ndarray = field(default=None, repr=False)

    @property
    def late(self) -> list:
        """How long after the start of its push each card was out, in slots.  A clean push takes about half a slot."""
        return [round(self.out[k] - self.due[k - self.already], 2) if k in self.out else None for k in range(self.already, self.n)]

    @property
    def singly(self):
        t = [self.out[k] for k in sorted(self.out)]
        return all(b - a > 0.3 for a, b in zip(t, t[1:]))

    @property
    def missed(self):
        return [k for k, s in enumerate(self.slot) if s is None]

    @property
    def astray(self):
        return [k for k, (s, p) in enumerate(zip(self.slot, self.plan)) if s is not None and s != p]


def room(rig: WheelRig, run: Poured) -> list:
    """(mm to the fin in front when the card's foot enters the wheel, mm to the fin behind when its tail leaves the gate) for each card that was dealt.  Behind it there has to be
    room for the pile that is in the slot already.  Needs `watch_every=0.001`."""
    g, W, out = rig.g, rig.rig().d.card_z, []
    wheel = np.degrees([f[1] for f in run.record])
    polar = lambda p: (np.hypot(*p.T), np.degrees(np.arctan2(p[:, 1], p[:, 0])))             # noqa: E731
    for k in range(run.already, run.n):
        if len(run.record[0]) > 8:                                      # the middles of its strips
            line_ = np.array([f[8][k] for f in run.record])
        else:
            x, _, z, a, b, c, d = np.array([f[7][k] for f in run.record]).T
            up = np.stack([2 * (b * d + a * c), 1 - 2 * (b * b + c * c)], 1)
            line_ = np.stack([np.stack([x, z], 1) + up * W * h for h in (-0.4, -0.2, 0.0, 0.2, 0.4)], 1)
        line_ = line_[:, np.argsort(np.hypot(*line_[0].T))]
        (foot, foot_at), (tail, _) = polar(1.5 * line_[:, 0] - 0.5 * line_[:, 1]), polar(1.5 * line_[:, -1] - 0.5 * line_[:, -2])
        if not (foot < g.rim).any() or not (tail < g.floor + g.nip).any():
            out.append((None, None))
            continue
        i, j = int(np.argmax(foot < g.rim)), int(np.argmax(tail < g.floor + g.nip))
        far, at = polar(line_[j])
        near = np.argsort(far)
        ahead = (wheel[i] + (run.plan[k] + 1) * g.step - foot_at[i] + 180) % 360 - 180
        behind = (np.interp(90, far[near], at[near]) - wheel[j] - run.plan[k] * g.step + 180) % 360 - 180
        out.append((math.radians(ahead) * g.rim - g.fin / 2, math.radians(behind) * 90 - g.fin / 2))
    return out


def line(r) -> str:
    t = r.tray
    return (f"dealt {len(r.out)}/{r.n - r.already} singly {r.singly} missed {len(r.missed)}: {r.missed[:9]} other slot {len(r.astray)} | tray {t['tray']} ways {t['ways']} neat {t['neat']} "
            f"lean {t['lean'] if t['lean'] is None else round(t['lean'])} out {t['out'] if len(t['out']) < 12 else len(t['out'])} rolled {t['rolled']:.0f} | {r.time:.1f} s, {r.turns:.1f} turns{' UNSTABLE' if r.unstable else ''}")


if __name__ == "__main__":
    print(line(WheelRig(**eval(f"dict({' '.join(sys.argv[1:])})")).run()))
