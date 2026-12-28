"""If the deck always starts in the same order, does version 3 of the car always make the same shuffle of it?

The machine itself adds no chance at all: a card's slot follows from the places where the car turned round (car2.dealt), and the
physics agree card by card.  All the chance comes from the hands: where they turn the car round, and where they cut the deck.
So the question is how regular a hand may be.  Here it has a habit, and a wobble round it.  All numbers are averages over eight habits.

Two shuffles from the same start are compared by their neighbours: of the 99 pairs of cards that lie next to each other after one
shuffle, how many do so after the other?  All 99 if they are alike, 2 by chance.  A cut hardly changes that number, so it cannot hide
two decks that are the same but for a cut.

The second half is about version 4, where a marble decides how far the car goes up (marble.py, car4.py).  There the hand works like
clockwork, the marble always starts from the same place, and still the decks differ.  marble_stops.json holds what the physics engine
gave: 8 machines (prints with small errors of their own), 40 runs with each, 17 strokes a run.

Usage:  python randomness.py [out.png]           version 3: prints the table and draws the picture, in less than a minute
        python randomness.py marble [out.png]    version 4: the same, in a few seconds
        python randomness.py record              plays those 320 runs again and writes marble_stops.json, in about 6 minutes
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from car2 import dealt, shuffle
from car3 import Car3, Hand3
from car4 import Car4
from marble import MarbleRig

CARDS = 100
BY_CHANCE = 2 * (CARDS - 1) / CARDS          # neighbours that two random orders share


@dataclass(frozen=True)
class Habit(Hand3):
    """Turns round at about the same place each time."""
    wobble: float = 10.0           # mm, standard deviation
    short: float = 36.0            # mm before the end of the rails, on average

    def turns(self, g, rng):
        (lo, hi), up = g.ends, True
        while True:
            before = min(max(rng.gauss(self.short, self.wobble), 0.0), 110.0)
            yield hi - before if up else lo + before
            up = not up


def cut(deck: list, rng: random.Random, off: int = 10) -> list:
    """Cut by hand: about in the middle, up to so many cards off."""
    k = rng.randint(len(deck) // 2 - off, len(deck) // 2 + off)
    return deck[k:] + deck[:k]


def session(seed, passes: int, wobble: float, cuts: bool, short: float = 36.0, g: Car3 = Car3()) -> list:
    """The order in the end.  Always the same at the start: 0, 1, 2 ...  Before each pass the deck is cut, or else only turned round between passes."""
    rng, hand, deck = random.Random(seed), Habit(wobble=wobble, short=short), list(range(CARDS))
    if not cuts:
        return shuffle(deck, g, rng, passes, hand)
    for _ in range(passes):
        deck = shuffle(cut(deck, rng), g, rng, 1, hand)
    return deck


def chance(seed) -> list:
    return random.Random(seed).sample(range(CARDS), CARDS)


# ---------------------------------------------------------------- how alike, how easy to guess
def shared(a: list, b: list) -> int:
    """So many cards that are neighbours in one deck are neighbours in the other."""
    pairs = {frozenset(p) for p in zip(a, a[1:])}
    return sum(frozenset(p) in pairs for p in zip(b, b[1:]))


def alike(decks: list) -> float:
    return float(np.mean([shared(a, b) for a, b in zip(decks[::2], decks[1::2])]))


def front_guess(decks: list) -> float:
    """How often somebody who knows the start and the machine guesses the front card."""
    return float(np.bincount([d[0] for d in decks]).max() / len(decks))


def of_a_kind(decks: list, kind: int = 40, first: int = 10) -> tuple:
    """`kind` cards of one kind lie together at the start.  How many are among the first ten in the end: (mean, standard deviation)."""
    n = (np.array(decks)[:, :first] < kind).sum(1)
    return float(n.mean()), float(n.std())


# ---------------------------------------------------------------- the study
WOBBLES = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 20.0)
HABITS = tuple(range(4, 72, 9))              # mm before the end
WAYS = [(1, False), (2, False), (3, False), (1, True), (2, True), (3, True)]


def measure(job) -> tuple:
    """For each habit by itself, as two shuffles are of the same person, and then the average."""
    way, wobble, many = job
    each = []
    for h, short in enumerate(HABITS):
        seeds = range(h * many, (h + 1) * many)
        decks = [chance(s) if way is None else session(s, way[0], wobble, way[1], short) for s in seeds]
        each.append((alike(decks), front_guess(decks), *of_a_kind(decks)))
    same, front, mean, sd = np.mean(each, axis=0)
    return same, front, (mean, sd)


def study(many: int = 300) -> dict:
    """(way, wobble) -> what measure() says.  A way is (passes, cut before each?); None is chance.  `many` shuffles for each habit."""
    jobs = [(None, 0.0, many)] + [(way, w, many) for way in WAYS for w in WOBBLES]
    with Pool() as pool:
        return dict(zip([j[:2] for j in jobs], pool.map(measure, jobs, chunksize=1)))


def table(found: dict) -> str:
    lines = ["| Hand | Way | Same neighbours as last time, of 99 | Front card guessed | Of 40 cards of a kind, in the first ten |", "|---|---|---|---|---|"]
    for w in (0.0, 1.0, 2.0, 5.0, 10.0, 20.0):
        for passes, cuts in WAYS:
            same, front, (mean, sd) = found[(passes, cuts), w]
            lines.append(f"| {w:g} mm | {passes} x, {'cut before each' if cuts else 'no cut'} | {same:.1f} | {front:.0%} | {mean:.1f} +- {sd:.1f} |")
    same, front, (mean, sd) = found[None, 0.0]
    return "\n".join(lines + [f"| | pure chance | {same:.1f} | {front:.0%} | {mean:.1f} +- {sd:.1f} |"])


# ---------------------------------------------------------------- the picture
EXAMPLES = [
    ("Your hand turns round at exactly the same place every time, two passes", lambda s: session(s, 2, 0.0, False)),
    ("Your hand varies by about 1 cm, one pass", lambda s: session(s, 1, 10.0, False)),
    ("Your hand varies by about 1 cm, two passes with a cut before each", lambda s: session(s, 2, 10.0, True)),
    ("Exactly the same place every time, but three passes with a cut before each", lambda s: session(s, 3, 0.0, True)),
    ("Pure chance", chance),
]


def picture(found: dict, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, grid, page = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#ffffff"
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0a2b5c"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft})
    fig = plt.figure(figsize=(10, 14.2), facecolor=page)
    fig.text(0.06, 0.978, "Same starting order, six shuffles each", size=17, weight="bold")
    fig.text(0.06, 0.961, "Each row is one finished deck, front card on the left. Pale cards were at the front of the deck at the start, dark ones at the back.", color=soft)
    fig.text(0.06, 0.947, "If the rows of a block look alike, the shuffles came out alike. Simulated.", color=soft)
    top = 0.915
    for title, make in EXAMPLES:
        ax = fig.add_axes([0.06, top - 0.082, 0.88, 0.075])
        for row in range(6):
            ax.pcolormesh(np.arange(CARDS + 1), [row, row + 0.86], np.array([make(1000 + row)]), cmap=ramp, vmin=0, vmax=CARDS - 1)
        ax.set(ylim=(6, 0), xlim=(0, CARDS))
        ax.axis("off")
        fig.text(0.06, top - 0.002, title, weight="bold", size=10.5)
        top -= 0.112
    fig.text(0.06, 0.339, "How regular may your hand be?", size=17, weight="bold")
    fig.text(0.06, 0.322, "Cards that are neighbours after one shuffle: how many of these 99 pairs are neighbours after the next one, too?", color=soft)
    ax = fig.add_axes([0.095, 0.055, 0.70, 0.25])
    shown = [w for w in WOBBLES if w <= 10]
    for way, name, colour in [((1, False), "1 pass", "#9a9a9a"), ((2, False), "2 passes, no cut", "#5c5c5c"), ((2, True), "2 passes, cut before each", "#2370cd")]:
        ax.plot(shown, [found[way, w][0] for w in shown], color=colour, lw=2, marker="o", ms=6, mec=page, mew=1, clip_on=False, zorder=3, label=name)
    ax.axhline(BY_CHANCE, color=soft, lw=1, ls=(0, (4, 3)), zorder=1, label="pure chance")
    ax.annotate(f"pure chance: {BY_CHANCE:.0f}", (10, BY_CHANCE), (10, -3), textcoords="offset points", color=soft, annotation_clip=False)
    ax.legend(loc="upper right", facecolor=page, edgecolor=page, framealpha=1, labelcolor=ink)
    ax.set(xlim=(0, 10), ylim=(0, 100), xlabel="How much the place where you turn the car round varies (mm, standard deviation)", yticks=range(0, 101, 20))
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(out, dpi=170, facecolor=page)


# ---------------------------------------------------------------- version 4: the marble
STOPS = Path(__file__).with_name("marble_stops.json")
RUNS, STROKES = 40, 17
PLACES = (-30.0, -4.7, 16.3, 36.9)           # mm to the side of the middle: the four gaps between the nails where the marble comes to rest.  Always the same one with the same machine


def one_run(job) -> list:
    """How far before its last place the car was stopped, stroke by stroke, mm.
    From run to run only this differs: the marble starts 0.1 mm off, the hand is 0.2 % faster or slower and turns round 0.2 mm off at the low end."""
    machine, run = job
    return [round(-float(x), 1) for x in MarbleRig(made=machine, seed=1000 * machine + run, first=PLACES[machine % len(PLACES)]).run(STROKES).at]


def record(machines: int = 8) -> list:
    with Pool() as pool:
        runs = pool.map(one_run, [(m, s) for m in range(machines) for s in range(RUNS)], chunksize=1)
    return [runs[m * RUNS:(m + 1) * RUNS] for m in range(machines)]


def recorded() -> list:
    """machine -> run -> strokes"""
    return json.loads(STOPS.read_text())


def with_marble(stops: list, passes: int, g: Car4 = Car4()) -> tuple:
    """(the order in the end, the most cards in one slot).  The marble is left alone between the passes; the deck is only turned round."""
    (lo, hi), stops, deck, most = g.ends, iter(stops), list(range(CARDS)), 0

    def turns():
        while True:
            yield hi - max(next(stops), 0.0)
            yield lo
    for k in range(passes):
        if k:
            deck = deck[::-1]
        slots = dealt(g, turns(), CARDS)[0]
        most = max(most, max(slots.count(s) for s in set(slots)))
        deck = [card for _, card in sorted(zip(slots, deck), key=lambda x: x[0])]
    return deck, most


def marble_study(machines: list, passes: int) -> dict:
    """Two shuffles are always of the same machine, and who guesses the front card knows the machine."""
    played = [[with_marble(run, passes) for run in runs] for runs in machines]
    pairs = [(a, b) for runs in played for (a, _), (b, _) in itertools.combinations(runs, 2)]
    decks = [d for runs in played for d, _ in runs]
    return {"same": float(np.mean([shared(a, b) for a, b in pairs])), "identical": sum(a == b for a, b in pairs), "pairs": len(pairs),
            "each": [float(np.mean([shared(a, b) for (a, _), (b, _) in itertools.combinations(runs, 2)])) for runs in played],
            "front": float(np.mean([front_guess([d for d, _ in runs]) for runs in played])), "kind": of_a_kind(decks), "fullest": max(most for runs in played for _, most in runs), "decks": decks}


def marble_picture(found: dict, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, grid, page = "#1f1f1f", "#6b6b6b", "#e4e4e4", "#ffffff"
    ramp = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0a2b5c"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft})
    fig = plt.figure(figsize=(10, 10.4), facecolor=page)
    fig.text(0.06, 0.965, "A hand like clockwork, the same starting order, two passes", size=17, weight="bold")
    fig.text(0.06, 0.941, "Each row is one finished deck, front card on the left. Pale cards were at the front of the deck at the start, dark ones at the back.", color=soft)
    fig.text(0.06, 0.922, "Simulated.", color=soft)
    top = 0.885
    for title, decks in (("Version 3: the same shuffle, eight times", [session(s, 2, 0.0, False) for s in range(8)]),
                         ("Version 4, with the marble: eight different shuffles", found[2]["decks"][:8]), ("Pure chance", [chance(s) for s in range(8)])):
        ax = fig.add_axes([0.06, top - 0.135, 0.88, 0.125])
        for row, deck in enumerate(decks):
            ax.pcolormesh(np.arange(CARDS + 1), [row, row + 0.86], np.array([deck]), cmap=ramp, vmin=0, vmax=CARDS - 1)
        ax.set(ylim=(8, 0), xlim=(0, CARDS))
        ax.axis("off")
        fig.text(0.06, top - 0.002, title, weight="bold", size=10.5)
        top -= 0.175
    fig.text(0.06, 0.332, "How much of the last shuffle comes back?", size=17, weight="bold")
    fig.text(0.06, 0.308, "Of the 99 pairs of cards that lie next to each other after one shuffle, so many do again after the next one.", color=soft)
    ax = fig.add_axes([0.20, 0.045, 0.70, 0.225])
    rows = [(f"{p} pass{'es' if p > 1 else ''}", 99.0, found[p]["same"]) for p in (1, 2, 3)]
    for i, (name, before, now) in enumerate(rows):
        for off, value, colour in ((-0.19, before, "#9a9a9a"), (0.19, now, "#2370cd")):
            ax.barh(i + off, value, 0.32, color=colour, zorder=3, label=None if i else ("version 3" if off < 0 else "version 4"))
            ax.annotate(f"{value:.0f}" if value > 50 else f"{value:.1f}", (value, i + off), (5, 0), textcoords="offset points", va="center", color=ink)
    ax.axvline(BY_CHANCE, color=ink, lw=1, ls=(0, (4, 3)), zorder=4, label="pure chance: 2.0")
    ax.set(ylim=(2.6, -0.6), xlim=(0, 105), xticks=range(0, 101, 20))
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncol=3, frameon=False, labelcolor=ink, borderaxespad=0.2)
    ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(out, dpi=170, facecolor=page)


def marble_main(out: str) -> None:
    found = {p: marble_study(recorded(), p) for p in (1, 2, 3)}
    lucky = np.mean([front_guess([chance(RUNS * k + s) for s in range(RUNS)]) for k in range(50)])
    print(f"By chance: same neighbours {BY_CHANCE:.2f}; front card guessed from {RUNS} decks {lucky:.0%}")
    for p, f in found.items():
        print(f"{p} pass(es): same neighbours as last time {f['same']:.2f} of 99 (from {min(f['each']):.1f} to {max(f['each']):.1f}, by machine); identical decks {f['identical']} of {f['pairs']} pairs; "
              f"front card guessed {f['front']:.0%}; of 40 of a kind in the first ten {f['kind'][0]:.1f} +- {f['kind'][1]:.1f}; fullest slot {f['fullest']}")
    marble_picture(found, out)


if __name__ == "__main__":
    what, *more = [*sys.argv[1:], "randomness.png"]
    if what == "record":
        STOPS.write_text("[\n" + ",\n".join(json.dumps(m, separators=(",", ":")) for m in record()) + "\n]\n")
    elif what == "marble":
        marble_main("marble.png" if len(more) == 1 else more[0])
    else:
        result = study()
        print(table(result))
        picture(result, what)
