"""The car, version 4: version 3, and a marble that decides where it turns round.

In versions 1 to 3 all the chance in the shuffle came from the hand: from where it happens to turn the car round.  A hand that works like
clockwork gave the same deck every time.  Here you just push the car up until it stops, pull it back down, and so on.  Where it stops
is up to a marble in a box of pins under the nose of the car (marble.py).  Everything else is version 3.

It is one more moving part: the marble.  Usage:  python car4.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from car import play
from car2 import dealt, follow
from car3 import Car3, CarRig3
from marble import MarbleBox, MarbleRig, Push


@dataclass(frozen=True)
class Car4(Car3):
    box: MarbleBox = field(default_factory=MarbleBox)
    catch: float = 12.0                     # N.  The band is twice as strong as in version 3, so the parked car needs a stiffer catch.  Not simulated

    @property
    def box_at(self) -> float:
        """The lip of the box, mm: just uphill of where the roller and the walls round it ever come."""
        return self.width + 24.0

    @property
    def box_floor(self) -> float:
        """The walls of the car, which hang down to -6, pass 1 mm over the lid."""
        return -6.0 - 1.0 - 2.0 - self.box.lid

    @property
    def far(self) -> float:
        """The rails reach to here."""
        return self.box_at + self.box.long + 5.0

    @property
    def face(self) -> float:
        """The bumper is so far ahead of the car's gate."""
        return self.box_at + self.box.long - 2 * self.box.r + self.box.travel - self.ends[1]


@dataclass
class CarRig4(CarRig3):
    """First the marble's part of the machine is played, then the cards ride along the path that the car took there."""
    g: Car4 = Car4()
    push: Push = Push()
    print_: int = None                      # another number, another print of the box (None: the seed)
    strokes: int = 9
    band: float = 8.0                       # N.  Twice that of version 3: it holds the deck when the car is stopped, and the last card, pushed fast, does not slip
    marble: dict = field(default_factory=dict)      # more for MarbleRig

    def played(self):
        lo, hi = self.g.ends
        rig = MarbleRig(box=self.g.box, hand=self.push, seed=self.seed, made=self.seed if self.print_ is None else self.print_,
                        lean=self.g.lean, low=lo - hi, start=self.g.home - hi, **self.marble)
        return rig.run(self.strokes, watch_every=0.001)

    def drive(self, rng, dt):
        self.stops = stops = self.played()
        film = np.array(stops.film)
        t = np.arange(0, film[-1, 0], dt)
        path = np.interp(t, film[:, 0], film[:, 1] + self.g.ends[1])
        path[0] = self.g.home
        strokes = split(path)
        plan, at = dealt(self.g, (b for _, b, _ in strokes), self.n, **self.roller)
        more = next((i for i in range(len(at) - 1, len(strokes)) if abs(strokes[i][1] - strokes[i][0]) > 50), len(strokes) - 1)
        strokes = strokes[:more + 1]                                    # a card that slipped comes a turn late: one more stroke
        self.rolled = sum(len(s) for _, _, s in strokes) * dt
        return (plan, *follow(self.g, strokes, dt, **self.roller))

    def also(self, t) -> dict:
        """The marble, in the frame of the machine."""
        film, g = np.array(self.stops.film), self.g
        when = np.clip(t - self.WAIT, 0, self.rolled + 0.1)
        return {f"marble_{k}": np.interp(when, film[:, 0], film[:, i]) + by
                for k, i, by in (("x", 3, g.box_at), ("y", 4, 0.0), ("z", 5, g.box_floor))}


def split(path, least: float = 0.2) -> list:
    """The strokes in a path: (from, to, places).  Wobbles of less than `least` mm are smoothed away."""
    turns, way, best = [0], 1 if path[np.argmax(np.abs(path - path[0]) > least)] > path[0] else -1, 0
    for i, x in enumerate(path):
        if way * (x - path[best]) >= 0:
            best = i
        elif way * (path[best] - x) > least:
            turns.append(best)
            way, best = -way, i
    turns.append(best)
    out = []
    for a, b in zip(turns, turns[1:]):
        some = path[a + 1:b + 1]
        out.append((path[a], path[b], np.maximum.accumulate(some) if path[b] > path[a] else np.minimum.accumulate(some)))
    return out


if __name__ == "__main__":
    play(CarRig4)
