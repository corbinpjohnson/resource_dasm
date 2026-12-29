"""On paper: how well does a hand-cranked riffle shuffler mix, against ours, version 5?

The crank machine: the deck is split in two halves, two rollers throw them together, a few cards from each side at a time.  That is a
riffle shuffle.  How many cards come at once decides how good it is; users of the popular printed one speak of 1 to 5.

Usage:  python rival.py
"""

from __future__ import annotations

import random

import numpy as np

from car2 import dealt
from car5 import DOUBLE, Car5
from randomness import recorded, shared


def riffle(deck: list, rng: random.Random, most: int, off: int = 6) -> list:
    """The deck is split `off` cards from the middle or less.  Then 1 to `most` cards fall from each half in turn."""
    middle = len(deck) // 2 + rng.randint(-off, off)
    halves, out, side = [deck[:middle], deck[middle:]], [], rng.random() < 0.5
    while any(halves):
        k = rng.randint(1, most)
        out += halves[side][:k]
        del halves[side][:k]
        side = not side
    return out


def cranked(passes: int, seed: int, cards: int = 100, most: int = 5) -> list:
    """A cut between two passes, as a careful person does."""
    rng, deck = random.Random(seed), list(range(cards))
    for i in range(passes):
        if i:
            cut = rng.randint(cards // 4, 3 * cards // 4)
            deck = deck[cut:] + deck[:cut]
        deck = riffle(deck, rng, most)
    return deck


def ours(stops: list, passes: int, cards: int = 100, g: Car5 = Car5()) -> tuple:
    """(the order, the most cards in one slot), when the marble stopped the car at these places, mm before the end.  More cards, more strokes: then the list starts again."""
    (lo, hi), deck, most, i = g.ends, list(range(cards)), 0, 0
    for k in range(passes):
        if k:
            deck = deck[::-1]
        used = []

        def turns():
            while True:
                used.append(stops[(i + len(used)) % len(stops)])
                yield hi - max(used[-1], 0.0)
                yield lo
        slots = dealt(g, turns(), cards)[0]
        i += len(used)
        most = max(most, max(slots.count(s) for s in set(slots)))
        deck = [card for _, card in sorted(zip(slots, deck), key=lambda x: x[0])]
    return deck, most


def kept(decks: list) -> float:
    """So many pairs of neighbours of the first order are neighbours still.  By chance 2."""
    return float(np.mean([shared(list(range(len(d))), d) for d in decks]))


def runs() -> list:
    return [run for machine in recorded() for run in machine]


def main() -> None:
    print("Pairs of old neighbours that are still neighbours, of 99 (by chance 2.0)")
    print("passes                          " + "".join(f"{p:7d}" for p in range(1, 8)))
    for most in (1, 3, 5):
        print(f"crank, 1 to {most} cards at a time   " + "".join(f"{kept([cranked(p, 1000 * p + s, most=most) for s in range(300)]):7.1f}" for p in range(1, 8)))
    print("ours, version 5                 " + "".join(f"{kept([ours(r, p)[0] for r in runs()]):7.1f}" for p in (1, 2, 3)))
    for cards, g, thick in ((100, Car5(), 0.63), (120, Car5(), 0.63), (140, Car5(), 0.63), (100, DOUBLE, 0.8)):
        print(f"{cards} cards of {thick} mm: the fullest slot gets {max(ours(r, 1, cards, g)[1] for r in runs())}, room for {g.full(thick)}")


if __name__ == "__main__":
    main()
