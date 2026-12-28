"""A film of version 3 of the car, and its shapes.  Both are those of version 2 (car2_film.py), with the sizes of car3.py.

Everything from the drop to the finished deck is shown at full speed and without a cut, after a slow look at how it works.

Usage:  python car3_film.py THREE_MIN_JS run.npz [out.mp4]        run.npz is from car3.py
"""

from __future__ import annotations

import sys

import numpy as np

import car2_film
from car2_film import placed        # noqa: F401  (for users of this file)
from car3 import Car3
from car_film import Shot, film, times


def solids(g: Car3 = Car3()) -> dict:
    return car2_film.solids(g)


def shapes(g: Car3 = Car3(), n: int = 100) -> dict:
    return car2_film.shapes(g, n)


def settled(run) -> float:
    """When the last card has come to rest in the tray, s."""
    move = np.abs(np.diff(run["cards"][:, :, :3], axis=0)).max((1, 2)) / np.diff(run["t"])
    return float(run["t"][np.flatnonzero(move > 5.0)[-1] + 1])             # 5 mm/s


def storyboard(run) -> list:
    rolls, done, end = times(run)
    t, car = run["t"], run["car"]
    back = float(t[np.flatnonzero((np.diff(car) < -1e-3) & (t[1:] > rolls))[0]])        # it turns round for the first time
    rest = min(end, settled(run) + 0.1) if "cards" in run else end
    wide, low, near = (100, 0, -36), (70, 0, -80), (-4, 0, -22)
    return [
        Shot(0, rolls, 3, "1. Drop the whole deck into the car", wide, 660, -72, 14, above=120),
        Shot(rolls + 0.12, rolls + 0.5, 11, "2. Push: every half turn of the roller drops a card (slow motion)", near, 270, -80, 8, rides=True, clear=0.12),
        Shot(back - 0.05, back + 0.28, 8, "Pull back: it still turns the same way, by the other pinion (slow motion)", near, 270, 78, 8, rides=True, clear=0.12),
        Shot(rolls, done, done - rolls, f"At full speed: 100 cards in {done - rolls:.0f} seconds", wide, 660, -72, 14),
        Shot(done, rest, rest - done, f"3. Lift off the top. {rest - done:.1f} seconds later it is one deck (full speed)", low, 640, -68, 24, away=150),
        Shot(rest, rest, 4.5, "One deck again. The colours show the old order", (-5, 0, -122), 330, -58, 30, away=150),
    ]


if __name__ == "__main__":
    three, run, out = [*sys.argv[1:], "car3.mp4"][:3]
    run = np.load(run)
    if not run["clean"]:
        sys.exit("this run did not turn one deck into one deck: not a fair film")
    run = dict(run)
    print(film(three, run, out, g=Car3(), shapes=shapes, placed=placed, shots=storyboard(run)), "pictures")
