"""The car, version 3: as few moving parts as version 2, and three times as fast.

Same five moving parts (see car2.py), used the same way: drop the deck in, scrub the car to and fro, lift the top off.
A deck of 100 is through in less than five seconds, where version 2 took sixteen.  What is different:

* Two rubbers on the roller.  The roller of version 2 ran idle for more than half of its round.  This one is
  bigger and deals two cards per turn: its shaft has two notches, and a pinion makes half a turn for each slot.
  (So the pinions are bigger too, and easier to print.)
* Slots closer together: 16 mm instead of 24.  A card is dealt every 16 mm that the car moves.
* Roofs that cover the whole stack.  In version 2 a slot's mouth was wider than the room beside a full stack, and
  at this speed cards came down on top of the stack.  Now each roof is a long funnel, and its mouth is only as wide as
  the room that is always free.

Note: "a turn" of the roller below, as in car2.py, means from one rubber to the next.  Here that is half a round.

Usage:  python car3.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from car import play
from car2 import Car2, CarRig2, Hand2


@dataclass(frozen=True)
class Car3(Car2):
    slots: int = 15
    pitch: float = 16.0
    mouth: float = 6.5             # the 12 thick cards that a slot may have to hold take 7.6 of its 14.8 mm
    roof: float = 34.0             # steep, or a card lies down on it for a moment, and the next one comes down on its head
    arcs: int = 2
    roller: float = 40.0           # the bigger, the less the car moves while a card goes in.  With 30 one card in 60 had to be pushed twice
    aim: float = 9.5               # mm uphill of a fin: here a card's foot passes the slots' tops, whichever way the car goes.  8 to 11 are as good
    rubber: float = 62.0           # mm.  A card is out after 59.  With 70 the rest of the rubber began to push the next card, which then left earlier, so that
                                   # even more of it was left for the one after that ... until two came at once.  The shorter it is, the more often the last card,
                                   # which has only the light plate behind it, needs another stroke when the roller is worn
    settle: float = 16.0           # mm that the car goes on, the plate closed, before the roller starts.  A deck of bowed cards is a spring
    foot: float = 11.5             # or the roller scrapes it
    proud: float = 0.3             # while the roller rests the gate is wider by this much.  With 0.4 the second card's foot could slip in beside the first
                                   # when the deck was dropped, and the roller threw the whole deck over: 6 small decks of 96.  0.2 lost more bowed cards
    flare: tuple = (3.0, 8.0)      # mm.  The side walls of the slots lean out so far at the top, over such a depth: a thin card, pushed slowly, can come down
                                   # askew by two degrees, and its corner stood on the wall
    rest: float = 0.85             # parked, the roller stands so far between two pushes

    @property
    def ahead(self) -> float:
        """The lowest slot gets no cards of its own.  A card that is bowed away from the roller follows it round and lands a slot too low:
        the first card of the deck fell beside the slots."""
        return self.pitch + self.aim - self.back / 2

    @property
    def ends(self) -> tuple:
        return self.ahead - 2.0, (self.slots - 2) * self.pitch + self.ahead + self.back + 2.0

    @property
    def post(self) -> float:
        return self.rack - self.settle

    @property
    def rack_down(self) -> float:
        return self.ahead + self.back - self.rest * self.pitch

    def full(self, thick: float = 0.63) -> int:
        """So many cards fit under the roof of a slot."""
        return int((self.pitch - self.fin - self.mouth + 0.05) / thick)


@dataclass(frozen=True)
class Hand3(Hand2):
    """Like scrubbing a pan: two strokes a second."""
    speed: float = 0.50            # m/s
    near: float = 4.5              # slots
    pull: float = 6.0              # m/s2


@dataclass
class CarRig3(CarRig2):
    g: Car3 = Car3()
    hand: Hand3 = Hand3()
    band: float = 4.0              # N.  With 3 the cards could not keep up with the roller


if __name__ == "__main__":
    play(CarRig3)
