"""A film of the row: one deck in, one deck out.

The cards are where the physics put them (row.py).  The shapes are a display model of a concept:
the gears from the crank to the rollers, the comb and the slide are not designed yet, nor drawn.

Usage:  python row_film.py THREE_MIN_JS run.npz [out.mp4]        run.npz is from row.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np

from dealer_film import FPS, _ease, _rod, pose_at
from ring_film import _mesh, about, at, shoot
from row import Row
from shuttle import _box, _prism_y


@dataclass(frozen=True)
class Shot:
    start: float                   # s of the run
    stop: float
    lasts: float                   # s on the screen
    says: str
    look: tuple                    # mm in the machine's frame, where the camera looks ...
    span: float                    # ... how wide it sees ...
    turn: float                    # ... from where round the machine, degrees ...
    tip: float                     # ... and from how high
    drawer: float = 0.0            # how far the tray has been pulled out at the end, mm
    above: float = 0.0             # the deck comes down from here
    clear: float = 0.3             # how solid the hoppers and the box look


def storyboard(loaded: float, done: float, lifted: float, end: float) -> list:
    """When the hoppers are full, the last card has landed, the cards have slid together, and the deck is squeezed together."""
    T = lambda turns: loaded + turns / 4.0
    low, all_ = (150, -150, -100), (100, 0, 10)
    return [
        Shot(0, 0.45, 4, "Drop in the whole deck. No piles", (110, 0, 50), 900, -78, 14, above=110),
        Shot(0.45, loaded, 13, "The box slides along the row and lets an eighth of the deck go at each stop", (90, 0, 70), 480, -82, 10),
        Shot(loaded, T(3.4), 9, "Turn the crank: every turn, four cards drop at once", (85, 0, -40), 420, -80, 10),
        Shot(T(3.4), T(6.4), 6, "The comb moves between drops, so neighbours land in different slots", (100, 0, -90), 460, -78, 14),
        Shot(loaded, done, done - loaded, f"The whole deal at full speed: {done - loaded:.1f} seconds", all_, 780, -78, 14),
        Shot(done, done, 2.5, "Pull out the tray", (100, -70, -40), 720, -74, 24, 190),
        Shot(done, lifted, 5, "Lift out the comb, and the cards slide together by themselves", low, 600, -74, 26, 190),
        Shot(lifted, end, 4, "Push in the end wall to square the deck", low, 600, -74, 26, 190),
        Shot(end, end, 6, "One deck again. The colours show the old order", (60, -190, -145), 330, -66, 26, 190),
    ]


def frames(shots: list, fps: int = FPS) -> list:
    out, was, drawer = [], None, 0.0
    for s in shots:
        n, to = round(s.lasts * fps), np.array([*s.look, s.span, s.turn, s.tip, s.clear], float)
        was = to if was is None else was
        for i in range(n):
            u = i / max(n - 1, 1)
            c = was + (to - was) * _ease(min(1.0, u * s.lasts / 1.5))
            # the deck comes down in the first 0.6 of its shot, and only then does the clock of the run start
            v = max(0.0, (u - 0.6) / 0.4) if s.above else u
            out.append({"t": s.start + (s.stop - s.start) * v, "says": s.says, "above": s.above * (1 - min(1.0, u / 0.6) ** 2),
                        "drawer": drawer + (s.drawer - drawer) * _ease(min(1.0, u * s.lasts / 1.8)),
                        "look": c[:3], "span": round(float(c[3]), 2), "turn": round(float(c[4]), 3), "tip": round(float(c[5]), 3),
                        "clear": round(float(c[6]), 3), "fade": round(min(1.0, i / fps / 0.25), 3)})
        was, drawer = to, s.drawer
    return out


def upright(lean: float) -> np.ndarray:
    """Turns the machine's frame so that gravity points straight down."""
    return about("y", -math.radians(lean))


def shapes(r: Row = Row()) -> dict:
    """name -> (triangles, colour, may be seen through), in the machine's frame, before anything has moved."""
    d, wide, f = r.d, r.slots * r.d.pitch, r.d.fin / 2
    sand, red, dark, blue, teal, orange, violet = "#d8d2c2", "#c65a45", "#3b4a57", "#4a78b5", "#2f7d78", "#f0a030", "#8a6fb8"
    hop = _box(d.gate, 28, -50, 50, -6, 0).union(_box(-2.4, -d.proud, -50, 50, d.pick_z + 9, 73))
    hop = hop.union(_box(-2.4, -0.3, -50, 50, d.exit_z - d.throat, d.exit_z - 5)).union(_box(1.6, 4, -50, 50, d.exit_z - d.lip, d.exit_z - 5.3))
    for y in (-50, 47):
        hop = hop.union(_box(-24, 29.5, y, y + 3, -36, 73))
    n, R = 28, d.pick_r
    arc = [(0, 0)] + [(R * math.cos(b), -R * math.sin(b)) for b in (-2 * math.pi * d.pick_arc * i / n for i in range(n + 1))]
    comb = None
    for i in range(r.slots + 1):
        x = i * d.pitch
        p = _box(x - f, x + f, -46.6, 46.6, d.tray_floor + 0.5, d.comb_top)
        if i < r.slots:
            q = x + d.pitch - f - d.mouth
            p = p.union(_prism_y([(x - f, d.comb_top), (q, d.roof_foot), (q - 0.5, d.roof_foot - 1.4), (x - f, d.comb_top - 1.9)], -46.6, 46.6))
        comb = p if comb is None else comb.union(p)
    comb = comb.union(_box(-f, wide + f, 46.6, 48.6, d.tray_floor + 0.5, d.comb_top))
    top, long = r.bin_floor + d.card_z + 28, r.box
    box = _box(-2, 0, -50, 50, r.bin_floor + 0.4, top).union(_box(long, long + 2, -50, 50, r.bin_floor + 0.4, top))
    for y in (-50, 47):
        box = box.union(_box(-2, long + 2, y, y + 3, r.bin_floor + 0.4, top))
    F, a, x0, x1 = d.tray_floor, math.radians(d.lean), -150, wide + 6
    low = (x0 * math.sin(a) + (F - 14) * math.cos(a))
    foot = lambda x: (x, (low - x * math.sin(a)) / math.cos(a))
    base = _prism_y([foot(x0), foot(x1), (x1, F - 4), (x0, F - 4)], -54, 54)
    return {
        "walls": (_mesh(hop), sand, True), "pick": (_mesh(_prism_y(arc, -30, 30).union(_rod(8.2, -30, 30)).union(_rod(3, -50, 50))), red, False),
        "exit": (_mesh(_rod(d.exit_r, -30, 30).union(_rod(2.5, -50, 50))), red, False),
        "idler": (_mesh(_rod(d.idler_r, -30, 30).union(_rod(2, -50, 50))), dark, False),
        "weight": (_mesh(_box(0, 5, -40, 40, d.push_from, d.push_to)), dark, False),
        "box": (_mesh(box), violet, True), "plate": (_mesh(_box(-long, 0, -46, 46, r.bin_floor - 1, r.bin_floor)), dark, False),
        "comb": (_mesh(comb), orange, False),
        "tray": (_mesh(_box(-4, wide + 7, -50, 50, F - 3, F).union(_box(-4, -f - 0.3, -50, 50, F, d.roof_foot)).union(_box(-4, wide + 7, 49, 51, F, F + 40))), blue, False),
        "push": (_mesh(_box(wide + f + 0.3, wide + 4, -48, 48, F + 0.3, d.roof_foot)), red, False),
        "base": (_mesh(base), teal, False),
    }


def placed(r: Row, now: dict, drawer: float) -> dict:
    """Where every part is, in the machine's frame: name -> (move, turn).  A name with a number is that feeder's own."""
    d, spin = r.d, about("y", now["turned"])
    faster = about("y", (now["turned"] + 2 * math.pi * r.ahead) * d.exit_fast * d.pick_r / d.exit_r)
    out = {"base": ((0, 0, 0), None), "box": ((now["slide"], 0, 0), None), "plate": ((now["slide"] + now["plate"], 0, 0), None),
           "tray": ((now["comb"], -drawer, 0), None), "comb": ((now["comb"], -drawer, now["lift"]), None), "push": ((now["push"], -drawer, 0), None)}
    for j in range(r.feeders):
        x = j * r.apart
        out |= {f"walls{j}": ((x, 0, 0), None), f"pick{j}": ((x - d.pick_r, 0, d.pick_z), spin), f"exit{j}": ((x - d.exit_r, 0, d.exit_z), faster),
                f"idler{j}": ((x + d.idler_r + 0.3, 0, d.exit_z), None), f"weight{j}": ((x + now["weight"][j], 0, 0), None)}
    return out


def times(run) -> tuple:
    """(hoppers full, last card landed, cards slid together and end wall about to move, end)"""
    t, wall = run["t"], run["push"] - run["comb"]
    return float(run["loading"]), float(t[np.argmax(run["lift"] > 0) - 1]), float(t[np.argmax(wall < -0.01) - 1]), float(t[-1])


def film(three_js: str, run, out: str, workers: int = 4, only=None) -> int:
    r, t, todo = Row(), run["t"], []
    U = upright(r.d.lean)
    half = math.radians(-r.d.lean) / 2
    uw, uy = math.cos(half), math.sin(half)
    for i, f in enumerate(frames(storyboard(*times(run)))):
        if only is not None and i not in only:
            continue
        q = pose_at(t, run["cards"], f["t"])
        now = {k: float(np.interp(f["t"], t, run[k])) for k in ("slide", "plate", "turned", "comb", "lift", "push")}
        now["weight"] = [max(0.0, float(np.interp(f["t"], t, run["weight"][:, j]))) for j in range(r.feeders)]
        q[:, 2] += f["above"]
        q[:, 1] -= f["drawer"]
        w, x, y, z = q[:, 3:].T.copy()
        q = np.column_stack([q[:, :3] @ U.T, uw * w - uy * y, uw * x + uy * z, uw * y + uy * w, uw * z - uy * x])
        parts = {k: at(U @ np.array(move, float), U if turn is None else U @ turn) for k, (move, turn) in placed(r, now, f["drawer"]).items()}
        todo.append({**f, "look": (U @ f["look"]).round(2).tolist(), "n": len(todo), "cards": q.round(3).tolist(), "parts": parts})
    many = ("walls", "pick", "exit", "idler", "weight")
    made = [{"names": [f"{k}{j}" for j in range(r.feeders)] if k in many else [k], "color": c, "glass": g, "xyz": np.array(x).round(3).ravel().tolist()}
            for k, (x, c, g) in shapes(r).items()]
    a = math.radians(r.d.lean)
    return shoot(three_js, todo, made, run["thick"], r.d, out, workers, table=-150 * math.sin(a) + (r.d.tray_floor - 14) * math.cos(a), sheet=only is not None)


if __name__ == "__main__":
    three, run, out = [*sys.argv[1:], "row.mp4"][:3]
    run = np.load(run)
    if not run["clean"]:
        sys.exit("this run did not turn one deck into one deck: not a fair film")
    print(film(three, run, out), "pictures")
