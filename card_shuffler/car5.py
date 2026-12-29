"""The car, version 5: version 4, but for 120 sleeved cards or 100 double-sleeved ones, and with a soft floor under the slots.

What changes: the slots are 17 mm apart instead of 16 and their walls thinner, so each holds more; the car has room for a thicker deck; the
strip in front of the deck comes in two sizes, for single and for double sleeves; and the cards land on a dead pad (the kind of foam that
hardly springs back) with a smooth cover.  On a hard floor that lets a card bounce, cards jump out of their slots into the car's way.
There is no new moving part.  Usage:  python car5.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

from dataclasses import dataclass

from car import play
from car4 import Car4, CarRig4


@dataclass(frozen=True)
class Car5(Car4):
    pitch: float = 17.0
    fin: float = 0.84                       # two lines of a 0.4 mm nozzle
    bay: float = 84.0

    @property
    def rack(self) -> float:
        """The teeth for the way up begin one slot later than in version 4.  There the last card on the way down and the first on the way up went into the
        same slot, 75 ms apart.  Now and then the second landed on the edge of the first, which was still swinging, and the roller caught it.
        Now the second goes one slot farther, no matter how far down the hand goes."""
        return super().rack + self.pitch

    @property
    def post(self) -> float:
        """The plate closes 17 mm before that, so that the deck has come to rest."""
        return super().rack

    @property
    def shelf(self) -> float:
        return super().rack + 1.5


DOUBLE = Car5(gate=0.82)                    # with the other strip, for cards of 0.8 mm


@dataclass
class CarRig5(CarRig4):
    g: Car5 = Car5()
    strokes: int = 13                       # more cards, more strokes
    foam: float = 5.0                       # N/mm under the edge of one card.  None: bare print, as in version 4
    dull: float = 0.7                       # a card keeps 21% of its speed.  With 0.5, 30%: thrown fast, cards bounced out of their slots again
    cover: float = 0.28                     # friction of what covers it.  From 0.26 to 0.36 is good.  At 0.22 the cards' feet slid away and some lay flat, from 0.4 the
                                            # deck is an open fan.  A sleeved card should begin to slide on it when it is tilted by 15 to 20 degrees
    GAP: float = -2.0                       # the walls of the slots press into the pad, so that no card can get under them
    SIDES: float = 14.0                     # low, so that one can get at the deck from both sides.  That is why the slots have side walls of their own
    DEEP = 30.0                             # a card that sinks in farther than the floor is thick would fall through it

    def more(self) -> list:
        """Side walls that hang down from the slots and are lifted off with them.  Without them cards got out sideways, over the low wall of the tray."""
        g, hy, box = self.g, self.g.d.card_y / 2 + 1, self.rig()._box
        return super().more() + [box(-g.fin / 2, g.width + g.fin / 2, s * hy, s * (hy + g.fin), g.floor + self.GAP, g.roof_foot) for s in (-1, 1)]

    def pad(self) -> str:
        if self.foam is None:
            return ""
        a = 1000 * self.foam / 0.0023                                      # MuJoCo wants the stiffness for each kg of what lands on it
        return f'solref="{-a} {-2 * self.dull * a ** 0.5}" solimp="0.95 0.99 0.0001" friction="{self.cover} 0.001 0.0001" priority="1"'


if __name__ == "__main__":
    play(CarRig5)
