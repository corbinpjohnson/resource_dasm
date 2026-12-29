"""The car, version 2: the same machine to look at and to use, with far fewer moving parts.

Drop the deck in, push the car to and fro over the slots, lift the top off.  What moves:

1. the car.  It has no wheels: it slides on two rails,
2. one big roller, cut away over more than half of its round, that pushes a card all the way into its slot,
3. and 4. a pinion on each end of that roller, and
5. the plate behind the deck, that a rubber band pulls towards the roller.

Version 1 (car.py) has two wheel axles, three rollers, the plate, two one-way clutches, a ratchet, and gears between them.

How it can do without them:

* The racks.  One pinion runs on top of a rack, the other along the underside of one.  So whichever way the car
  goes, one of them turns forwards.  A pinion turns loosely on the roller's shaft, and a springy tongue in it
  catches in the shaft's only notch: it can push the roller forwards, never backwards.
* One notch.  A pinion makes one turn for each slot, so where it catches the roller depends on nothing but where
  the car is.  Roller and slots cannot fall out of step, and you may turn round anywhere, even in the middle of a card:
  the roller waits, holding the card, until the other pinion comes round and goes on with it.  That needed a ratchet before.
* Room between car and slots.  If you turn round before a card is half way out, its foot is still above the slots,
  and it goes into the next one.  If you turn later, the card goes on into the slot it is in.
* A parking place.  Push the car down past the end of the racks, and a post holds the plate back: the car is open for the next
  deck.  It clicks into a catch there, or the rubber band would push it uphill again.
* A snap.  A springy finger of the car's wall rests on a cam on the roller's shaft, shaped like a snail's shell.  Its slope is
  gentle, so friction holds the roller wherever the pinions leave it.  At its step the finger throws the roller on, over the last
  few millimetres of rubber and a bit farther.  So the roller never stops while it lets go of a card.  Before it had the cam, a card
  fell across a fin if you turned round within a millimetre of that place.

Frame: as in car.py.

Usage:  python car2.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass, field

import numpy as np

from car import Car, CarRig, play
from dealer import Dealer


@dataclass(frozen=True)
class Car2:
    # the slots, as in version 1
    lean: float = 30.0             # degrees
    slots: int = 10
    pitch: float = 24.0            # the car rolls this far for each card, and a pinion makes one turn
    mouth: float = 14.0            # opening of a slot, at its uphill side
    roof: float = 18.0             # the slots' roofs fall this far to their mouths
    fin: float = 1.2
    top: float = -42.0             # of the slots, well under the car: see back
    # the car
    gate: float = 0.60             # one sleeved card goes through
    foot: float = 8.0              # that wall ends so far above the roller's axle
    slick: float = 0.15            # friction of the wall in front of the deck: smooth tape
    roller: float = 22.0           # mm, radius
    axle: float = 8.0              # its middle is this far above the floor under the deck
    grip: float = 54.0             # the roller is so wide: narrower than a card, so that the shelf (see CarRig2.more) fits beside it
    arcs: int = 1                  # so many rubbers on its round, and as many notches in its shaft.  "A turn" below means from one of them to the next (car3.py has two)
    rubber: float = 56.0           # mm of its round.  It has to push a card on until the card's tail is out from between the deck and the wall
    proud: float = 0.4             # the rubber stands this far out of the wall.  At 0.6 it levered the deck over when rolled fast
    spare: float = 3.0             # mm.  A card that waits for the next slot keeps its foot so far above the slots, see back
    clear: float = 4.0             # mm.  Cards come down so far uphill of the middle of a slot's mouth.  At 0 cards caught on the stack in a slot that held 18 already
    ease: float = 10.0             # the rubber rises from behind the wall over so many mm.  Beginning with a step, it hit the deck like a hammer
    snap: tuple = (0.03, 0.12)     # turns: the cam throws the roller on, from so long before the rubber ends until so long after.
                                   # With (0.03, 0.04) the edge of the rubber still pinched the card's tail against the deck
    quick: float = 0.03            # s that this takes from rest
    catch: float = 5.0             # N, holds the parked car against the pull of the rubber band.  Not simulated
    bay: float = 66.0              # room for the deck between the wall and the plate: 100 cards, and some air

    width, roof_foot, floor = Car.width, Car.roof_foot, Car.floor

    @property
    def d(self) -> Dealer:
        return Dealer(lean=self.lean, pick_r=self.roller, pick_z=self.axle, pick_arc=self.part, proud=self.proud, gate=self.gate, exit_z=-10.0)

    @property
    def part(self) -> float:
        """The part of a turn in which the roller pushes."""
        return self.arcs * self.rubber / (2 * math.pi * self.roller)

    @property
    def trip(self) -> tuple:
        """Between these two, in turns, the roller never stops."""
        return self.part - self.snap[0], self.part + self.snap[1]

    @property
    def pinion(self) -> float:
        """Its pitch radius, mm."""
        return self.arcs * self.pitch / (2 * math.pi)

    @property
    def fast(self) -> float:
        """The rubber, and the card with it, goes so many times as fast as the car."""
        return self.roller / self.pinion

    @property
    def back(self) -> float:
        """Rolling downhill, the car starts on a card this much farther on (mm) than uphill.

        Turn round while a card is on its way, and the other pinion goes on with it in the same slot only if the card is
        already farther out than fast * back / 2.  Otherwise the card waits until the next slot, and until then its foot has to
        stay above the slots."""
        return 2 * (-self.top - self.spare) / self.fast

    @property
    def sweep(self) -> float:
        """The car rolls this far from when it starts on a card until the card's tail is out of the gate."""
        return (self.d.card_z + 3) / self.fast

    @property
    def ahead(self) -> float:
        """Rolling uphill, the car starts on a card this far past a fin.  Then cards come down near the middle of a slot's mouth,
        whichever way it rolls, but a little uphill of it: away from the cards already in there."""
        return self.pitch - self.fin / 2 - self.mouth / 2 - self.back / 2 + self.clear

    @property
    def rack(self) -> float:
        """The teeth of the rack for the way up begin here, mm: below it that pinion slides along and does not turn."""
        return self.ahead - 14.0

    @property
    def rack_down(self) -> float:
        """Those of the other rack begin here.  On the way to the parking place its pinion must leave the roller between two cards,
        or the first card of the next deck gets only half a push."""
        return self.ahead - 5.6

    @property
    def parked(self) -> float:
        """How far the roller has turned when the car is parked: the down pinion has left it there."""
        return ((self.ahead + self.back - self.rack_down) / self.pitch) % 1.0

    @property
    def post(self) -> float:
        """It holds the plate while the wall of the car is below this place: from here on uphill the plate is closed, even if the car is empty."""
        return self.rack

    @property
    def shelf(self) -> float:
        """The shelf under the parked deck ends here."""
        return self.rack + 1.5

    @property
    def home(self) -> float:
        """The car is parked here, and the post holds the plate open: drop the deck in."""
        return self.post - self.bay

    @property
    def ends(self) -> tuple:
        """The car rolls between these places, mm."""
        return self.ahead - 2.0, (self.slots - 1) * self.pitch + self.ahead + self.back + 2.0


@dataclass(frozen=True)
class Hand2:
    """To and fro, turning round anywhere near the ends."""
    speed: float = 0.20            # m/s
    near: float = 3.0              # slots
    pull: float = 3.0              # m/s2

    def turns(self, g: Car2, rng: random.Random):
        """Where it turns round, mm, without end.  The first time at the top."""
        (lo, hi), up = g.ends, True
        while True:
            yield (hi - rng.uniform(0, self.near) * g.pitch) if up else (lo + rng.uniform(0, self.near) * g.pitch)
            up = not up


# ---------------------------------------------------------------- the two pinions
@dataclass
class Drive:
    """The roller, and the notch in its shaft, as the two pinions leave them."""
    g: Car2
    at: float                      # place of the car, mm
    turned: float                  # turns of the roller: whole numbers when it starts on a card
    # What a real roller may do when the car turns round, instead of staying where it is until the other pinion pushes:
    sticks: bool = False           # the tongue holds on to the notch, and the roller goes back with its pinion
    coast: float = 0.0             # or it runs on by so many turns

    def tongue(self, uphill: bool, at: float) -> float:
        """Where the tongue of that pinion is when the car is there, in turns, as `turned`."""
        g = self.g
        return (max(at, g.rack) - g.ahead) / g.pitch if uphill else (g.ahead + g.back - max(at, g.rack_down)) / g.pitch

    def slack(self, uphill: bool) -> float:
        """That pinion has to turn so far before its tongue catches in the notch."""
        return max(0.0, (self.turned - self.tongue(uphill, self.at) + 1e-9) % 1.0 - 1e-9)

    def roll(self, to: float) -> tuple:
        """Roll the car on to its next turning point.  Returns (turns of the roller, slack before it is pushed, does it go back first)."""
        self.turned = float(thrown(self.g, self.turned + self.coast))                    # it cannot come to rest on the step of the cam
        uphill, before = to > self.at, self.turned
        slack, held = self.slack(uphill), self.sticks and not self.coast and self.slack(not uphill) < 1e-9
        far = self.tongue(uphill, to) - self.tongue(uphill, self.at)
        self.at, self.turned = to, float(thrown(self.g, before + after(far, slack, held)))
        return before, slack, held


def thrown(g: Car2, turned):
    """Where the roller comes to rest when a pinion has pushed it so far (turns)."""
    a, b = g.trip
    into = np.mod(turned - a, 1.0)
    return np.where(into < b - a - 1e-9, turned - into + b - a, turned)


def after(far, slack: float, held: bool):
    """How far the roller has turned when the car has rolled so far (both in turns of a pinion)."""
    return np.where(far < slack / 2, -far, far - slack) if held else np.maximum(0.0, far - slack)


def dealt(g: Car2, turns, n: int, **roller) -> tuple:
    """On paper: (the slot of each of n cards, the places where the car stood first and turned round until the last one was in)."""
    turns, at = iter(turns), [g.rack]
    drive, slots = Drive(g, at[0], g.parked, **roller), []
    while len(slots) < n:
        a, b = at[-1], next(turns)
        at.append(b)
        before, slack, _ = drive.roll(b)
        while (more := len(slots) + 1 + g.trip[0] - before) <= drive.turned - before:        # the roller lets go of a card
            start = max(a, g.rack) if b > a else a                                            # below its rack the pinion does not turn
            x = start + math.copysign((slack + more) * g.pitch, b - a) if more > 0 else a
            slots.append(min(max(int(x // g.pitch), 0), g.slots - 1))
    return slots[:n], at


def shuffle(deck: list, g: Car2, rng: random.Random, passes: int = 1, hand: Hand2 = Hand2(), turn: bool = True) -> list:
    """The car always starts at the low end, so the front card always goes into the first slot, and is the front card again.
    That is why the deck is turned round between two passes: its back to the roller."""
    for k in range(passes):
        if turn and k:
            deck = deck[::-1]
        piles = [[] for _ in range(g.slots)]
        for card, s in zip(deck, dealt(g, hand.turns(g, rng), len(deck))[0]):
            piles[s].append(card)
        deck = [c for pile in piles for c in pile]
    return deck


def roll(g: Car2, hand: Hand2, at: list, dt: float, **roller) -> tuple:
    """(place of the car, turns of the roller) at every time step."""
    strokes = []
    for a, b in zip([g.home] + at[1:], at[1:]):
        x, v, way, stroke = a, 0.0, math.copysign(1, b - a), []
        while abs(b - x) > 1e-6:
            left = abs(b - x)
            v = min(hand.speed * 1000, v + hand.pull * 1000 * dt, math.sqrt(2 * hand.pull * 1000 * left) + 0.05)
            x += way * min(v * dt, left)
            stroke.append(x)
        strokes.append((a, b, np.array(stroke)))
    return follow(g, strokes, dt, **roller)


def follow(g: Car2, strokes: list, dt: float, **roller) -> tuple:
    """The same for strokes that are given: (from, to, the place of the car at every time step)."""
    drive, pushed, pushes, ends = Drive(g, g.rack, g.parked, **roller), [], [], []
    for a, b, stroke in strokes:
        way, was = math.copysign(1, b - a), drive.turned
        before, slack, held = drive.roll(b)
        run = (before - was) * np.maximum(0.0, 1 - np.arange(1, len(stroke) + 1) * dt / 0.03)          # it takes the roller 0.03 s to come to rest
        start = g.rack if way > 0 else g.rack_down
        way = after(np.abs(np.maximum(stroke, start) - max(a, start)) / g.pitch, slack, held)
        pushed.append(before - run + way)
        pushes.append(np.where(way > 0, before + way, -np.inf))
        ends.append(len(stroke) + (ends[-1] if ends else 0))
    pushed, pushes = np.concatenate(pushed), np.maximum.accumulate(np.concatenate(pushes))      # the farthest that a pinion itself has pushed it so far
    turned, (first, last), n = thrown(g, pushed), g.trip, max(1, round(g.quick / dt))
    count = np.floor(pushed - first)
    for j in np.flatnonzero(np.diff(count) > 0) + 1:                    # each time the cam throws it
        end = next(e for e in ends if e > j)
        k = np.arange(j, min(j + 3 * n, len(turned)))
        s = (k - j) / n                                                  # from rest, and then on at a steady speed if it has farther to go
        by_cam = count[j] + first + (last - first) * np.where(s < 1, s * s, 4 * s - 3)
        by_pinion = np.where(k < end, pushed[np.minimum(k, end - 1)], np.maximum(pushed[end - 1], pushes[k]))     # after the turn: by the other one
        turned[k] = np.minimum(turned[k], np.maximum(by_cam, by_pinion))                            # never back from where a pinion had it
    most = 100.0 * dt                                                   # turns.  If the car turns round during a throw the sums above can leave a jump
    if len(turned) > 1 and np.diff(turned).max() > most:
        steady = most * np.arange(len(turned))
        turned = np.minimum.accumulate(turned - steady) + steady
    return np.concatenate([s for _, _, s in strokes]), turned


# ---------------------------------------------------------------- physics
@dataclass
class CarRig2(CarRig):
    g: Car2 = Car2()
    hand: Hand2 = Hand2()
    turns: list | None = None      # turn round at these places first (mm)
    roller: dict = field(default_factory=dict)      # sticks, coast: see Drive
    band: float = 2.4              # N
    HOLD = 0.0
    STOP = 0.0                     # mm.  At 0.3 nothing pressed on the last card any more, and it slipped out by itself
    guide: float = -3.0            # the gate's far wall goes down to here
    press: tuple = (2.0, 64.0)     # the plate reaches from here to here: as tall as the deck, or the roller tips the deck over

    def drive(self, rng, dt):
        g = self.g
        if self.ready:
            return dealt(g, self.hand.turns(g, rng), self.n)[0], np.array([g.home]), np.array([g.parked])
        at = [g.rack, *(self.turns or []), *(x for x, _ in zip(self.hand.turns(g, rng), range(60)))]
        at = [at[0]] + [b for a, b, c in zip(at, at[1:], at[2:]) if (b - a) * (c - b) < 0]      # where it really turns
        plan, at = dealt(g, iter(at[1:]), self.n, **self.roller)
        lo, hi = g.ends
        at.append(lo if at[-1] > at[-2] else hi)                        # a card that slipped comes a turn late: roll once more to the other end
        return plan, *roll(g, self.hand, at, dt, **self.roller)

    def more(self) -> list:
        """The shelf under the car at the low end: the first card of a dropped deck stands on it.
        Two strips, one on each side of the roller, under the corners of the cards."""
        a, hy, y = self.rig(), self.g.d.card_y / 2 + 1, self.g.grip / 2 + 1.5
        return [a._box(self.g.home - 12, self.g.shelf, *side, self.guide - 3, self.guide - 0.4) for side in ((-hy, -y), (y, hy))]

    def held(self, t, car, back):
        """The post stands still while the car rolls away uphill, so the plate closes on the deck.  With the car empty,
        its ears come to the end of their slots when it is level with the rubber."""
        return max(self.STOP, self.g.home + self.g.bay - car)

    def rollers(self):
        return {"pick": lambda a: a / self.g.arcs}

    def feeds(self, a):
        g, hy, box, top = self.g, a.d.card_y / 2 + 1, a._box, a.d.card_z + 6
        tape = f'friction="{g.slick} 0.001 0.0001" priority="1"'
        foot = g.axle + g.foot                                          # of the wall in front of the deck, over the roller
        fixed = [box(g.gate, self.n * a.card_t + 30, -hy, hy, self.guide, 0), box(g.gate, g.gate + 2, -hy, hy, self.guide, 0),
                 box(-g.proud - 1.7, -g.proud, -hy, hy, foot, top, tape)]
        rods, r0, many = "", 2.5, math.ceil(g.rubber / 1.8)
        for i, arc in itertools.product(range(many + 1), range(g.arcs)):  # the rubber: thin rods round the arc
            t = 2 * math.pi * g.part * i / many / g.arcs + 2 * math.pi * arc / g.arcs
            s = g.rubber * i / many
            low = (g.proud + 0.2) * max(1 - s / g.ease, 0)
            rods += (f'<geom type="cylinder" size="{r0*1e-3} {g.grip/2*1e-3}" pos="{(g.roller-low-r0)*math.cos(t)*1e-3} 0 {(g.roller-low-r0)*math.sin(t)*1e-3}" '
                     f'euler="{math.pi/2} 0 0" friction="{a.rubber} 0.001 0.0001" priority="1" mass="0.1"/>')
        moving = f'''<body name="pick" pos="{-g.roller*1e-3} 0 {g.axle*1e-3}"><joint name="pick" type="hinge" axis="0 1 0"/>{rods}</body>
<body name="weight"><joint name="weight" type="slide" axis="1 0 0"/>{box(0, 6, -40, 40, *self.press, f'mass="{a.weight}"')}</body>'''
        return fixed, moving


if __name__ == "__main__":
    play(CarRig2)
