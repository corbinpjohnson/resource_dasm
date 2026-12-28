"""A film of the car: drop the deck in, roll it to and fro, lift the top off, take one deck.

The cards are where the physics put them (car.py).  The shapes are a display model of a concept:
the gears between the wheels and the rollers are not designed yet, nor drawn.

Usage:  python car_film.py THREE_MIN_JS run.npz [out.mp4]        run.npz is from car.py
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np

from car import Car
from dealer_film import FPS, _ease, _rod, pose_at
from ring_film import _mesh, about, at, shoot
from row_film import upright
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
    above: float = 0.0             # the deck comes down from here
    away: float = 0.0              # the top has gone up this much further at the end, mm
    clear: float = 0.3             # how solid the car looks
    rides: bool = False            # the camera goes along with the car
    glide: float = 1.2             # the camera takes so long to get there, s
    sweep: float = 0.0             # the first shot of a film: the camera comes from so many degrees away
    empty: bool = False            # the deck is not there yet
    tags: tuple = ()


@dataclass(frozen=True)
class Tag:
    """Words on the picture, with a line to a part."""
    says: str
    on: str                        # the part that takes them along, a name from `placed`
    spot: tuple                    # mm from that part's own place
    to: tuple                      # from there to the words, pixels to the right and down
    after: float = 0.0             # they come so long after the start of the shot, s


def storyboard(rolls: float, done: float, end: float) -> list:
    """When the car starts to roll, when it stops, and when the cards have slid together."""
    wide, low = (105, 0, -5), (60, 0, -70)
    slow = rolls + 0.75
    return [
        Shot(0, rolls, 4, "1. Drop the whole deck into the car", wide, 520, -72, 14, above=120),
        Shot(rolls, slow, 11, "2. Roll it: the wheels put one card into every slot (slow motion)", (0, 0, -20), 250, -80, 8, rides=True, clear=0.18),
        Shot(rolls, done, done - rolls, f"The whole deck at full speed: {done - rolls:.0f} seconds, there and back again", wide, 520, -72, 14),
        Shot(done, end, 5, "3. Lift off the top. The cards slide together by themselves", low, 520, -68, 24, away=150),
        Shot(end, end, 5.5, "One deck again. The colours show the old order", (-5, 0, -95), 300, -58, 30, away=150),
    ]


def frames(shots: list, fps: int = FPS) -> list:
    out, was, away = [], None, 0.0
    for s in shots:
        n, to = round(s.lasts * fps), np.array([*s.look, s.span, s.turn, s.tip, s.clear, float(s.rides)], float)
        was = to - [0, 0, 0, 0, s.sweep, 0, 0, 0] if was is None else was
        for i in range(n):
            u = i / max(n - 1, 1)
            c = was + (to - was) * _ease(min(1.0, u * s.lasts / s.glide))
            v = max(0.0, (u - 0.6) / 0.4) if s.above else u               # the deck comes down first, and only then does the clock of the run start
            out.append({"t": s.start + (s.stop - s.start) * v, "says": s.says, "above": 5000.0 if s.empty else s.above * (1 - min(1.0, u / 0.6) ** 2),
                        "away": away + (s.away - away) * _ease(u), "look": c[:3], "span": round(float(c[3]), 2), "turn": round(float(c[4]), 3),
                        "tip": round(float(c[5]), 3), "clear": round(float(c[6]), 3), "rides": float(c[7]), "fade": round(min(1.0, i / fps / 0.25), 3),
                        "tags": [(g, round(min(1.0, (i / fps - g.after) / 0.3), 3)) for g in s.tags if i / fps > g.after]})
        was, away = to, s.away
    return out


WHEEL = 11.0                       # radius.  Its axles sit beside the rollers, its rims on the top's rails


def shapes(g: Car = Car(), n: int = 100) -> dict:
    """name -> (triangles, colour, may be seen through), in the machine's frame, before anything has moved."""
    d, W, f, F = g.d, g.width, g.fin / 2, g.floor
    red, dark, blue, teal, orange, violet = "#c65a45", "#3b4a57", "#4a78b5", "#2f7d78", "#f0a030", "#8a6fb8"
    long = n * 0.6 + 34
    car = _box(d.gate, long, -50, 50, -6, 0).union(_box(-2.4, -d.proud, -50, 50, d.pick_z + 9, 73)).union(_box(long, long + 3, -50, 50, -6, 73))
    car = car.union(_box(-2.4, -0.3, -50, 50, -25, -20)).union(_box(1.6, 4, -50, 50, -25, -20.3))
    for y in (-50, 47):
        car = car.union(_prism_y([(-27, -24), (16, -24), (16, -6), (long + 3, -6), (long + 3, 73), (-2.4, 73), (-27, 26)], y, y + 3))
    k, R = 28, d.pick_r
    arc = [(0, 0)] + [(R * math.cos(b), -R * math.sin(b)) for b in (-2 * math.pi * d.pick_arc * i / k for i in range(k + 1))]
    top = None
    for i in range(g.slots + 1):
        x = i * g.pitch
        p = _box(x - f, x + f, -47, 47, F + 0.5, g.top)
        if i < g.slots:
            q = x + g.pitch - f - g.mouth
            p = p.union(_prism_y([(x - f, g.top), (q, g.roof_foot), (q - 0.5, g.roof_foot - 1.4), (x - f, g.top - 1.9)], -47, 47))
        top = p if top is None else top.union(p)
    rail = g.top + 1                                                       # the wheels run on two rails beside the slots
    for y in (-57, 47):
        top = top.union(_box(-34, W + long + 12, y, y + 10, rail - 5, rail))
    wheel = _rod(WHEEL, -57, -51.5).union(_rod(WHEEL, 51.5, 57)).union(_rod(2, -57, 57))
    for a in range(0, 360, 60):                                            # holes, so that one sees them turn
        hole = _rod(2.2, -58, 58).translate((6.6 * math.cos(math.radians(a)), 0, 6.6 * math.sin(math.radians(a))))
        wheel = wheel.cut(hole)
    a, x0, x1 = math.radians(g.lean), -34, W + 12
    low = x0 * math.sin(a) + (F - 12) * math.cos(a)
    foot = lambda x: (x, (low - x * math.sin(a)) / math.cos(a))
    base = _prism_y([foot(x0), foot(x1), (x1, F - 4), (x0, F - 4)], -54, 54)
    tray = _box(-6, W + 6, -52, 52, F - 3, F).union(_box(-6, -3, -52, 52, F, g.roof_foot - 1)).union(_box(W + 3, W + 6, -52, 52, F, g.roof_foot - 1))
    return {
        "car": (_mesh(car), violet, True), "pick": (_mesh(_prism_y(arc, -30, 30).union(_rod(8.2, -30, 30)).union(_rod(3, -50, 50))), red, False),
        "exit": (_mesh(_rod(d.exit_r, -30, 30).union(_rod(2.5, -50, 50))), red, False), "idler": (_mesh(_rod(d.idler_r, -30, 30).union(_rod(2, -50, 50))), dark, False),
        "weight": (_mesh(_box(0, 6, -40, 40, d.push_from, d.push_to).union(_box(6, 20, -4, 4, 14, 22))), dark, False),
        "wheel": (_mesh(wheel), dark, False), "top": (_mesh(top), orange, False),
        "tray": (_mesh(tray.union(_box(-6, W + 6, 49, 52, F, g.roof_foot - 1)).union(_box(-6, W + 6, -52, -49, F, F + 14))), blue, False),
        "base": (_mesh(base), teal, False),
    }


def placed(g: Car, now: dict, away: float) -> dict:
    """Where every part is, in the machine's frame: name -> (move, turn)."""
    d, up, x = g.d, now["top"] + away, now["car"]
    spin = 2 * math.pi * now["turned"]
    axle = g.top + 1 + WHEEL
    out = {"base": ((0, 0, 0), None), "tray": ((0, 0, 0), None), "top": ((0, 0, up), None), "car": ((x, 0, up), None),
           "pick": ((x - d.pick_r, 0, d.pick_z + up), about("y", spin)), "exit": ((x - d.exit_r, 0, d.exit_z + up), about("y", spin * d.exit_fast * d.pick_r / d.exit_r)),
           "idler": ((x + d.idler_r + 0.3, 0, d.exit_z + up), None), "weight": ((x + now["weight"], 0, up), None)}
    for j, at_x in enumerate((-18, 82)):                                   # they roll without slipping, whichever way the car goes
        out[f"wheel{j}"] = ((x + at_x, 0, axle + up), about("y", x / WHEEL))
    return out


def times(run) -> tuple:
    """(the car starts to roll, it stops, the cards have slid together)"""
    t, car = run["t"], run["car"]
    moving = np.flatnonzero(np.abs(np.diff(car)) > 1e-3)
    return float(t[moving[0]]), float(t[moving[-1] + 1]), float(t[-1])


def film(three_js: str, run, out: str, workers: int = 4, only=None, g=Car(), shapes=shapes, placed=placed, shots=None, sharp: float = 1.0) -> int:
    """Also used by car2_film.py, with its own shapes and shots.  sharp: 1 draws 1280 by 720, 1.5 draws 1920 by 1080."""
    t, todo = run["t"], []
    U, half = upright(g.lean), math.radians(-g.lean) / 2
    uw, uy = math.cos(half), math.sin(half)
    for i, f in enumerate(frames(shots or storyboard(*times(run)))):
        if only is not None and i not in only:
            continue
        q = pose_at(t, run["cards"], f["t"])
        now = {k: float(np.interp(f["t"], t, run[k])) for k in ("car", "turned", "weight", "top", *(k for k in run if k.startswith("marble")))}
        q[:, 2] += f["above"]
        w, x, y, z = q[:, 3:].T.copy()
        q = np.column_stack([q[:, :3] @ U.T, uw * w - uy * y, uw * x + uy * z, uw * y + uy * w, uw * z - uy * x])
        where = placed(g, now, f["away"])
        parts = {k: at(U @ np.array(move, float), U if turn is None else U @ turn) for k, (move, turn) in where.items()}
        f["tags"] = [{"says": tag.says, "at": (U @ np.add(where[tag.on][0], tag.spot)).round(2).tolist(), "to": tag.to, "seen": seen} for tag, seen in f["tags"]]
        look = np.array(f["look"]) + [f["rides"] * now["car"], 0, 0]
        todo.append({**f, "look": (U @ look).round(2).tolist(), "n": len(todo), "cards": q.round(3).tolist(), "parts": parts})
    made = [{"names": [name for name in parts if name.rstrip("01") == k], "color": c, "glass": s, "xyz": np.array(x).round(3).ravel().tolist()}
            for k, (x, c, s) in shapes(g, len(run["thick"])).items()]
    a = math.radians(g.lean)
    return shoot(three_js, todo, made, run["thick"], g.d, out, workers, table=-34 * math.sin(a) + (g.floor - 12) * math.cos(a), sheet=only is not None, sharp=sharp)


if __name__ == "__main__":
    three, run, out = [*sys.argv[1:], "car.mp4"][:3]
    run = np.load(run)
    if not run["clean"]:
        sys.exit("this run did not turn one deck into one deck: not a fair film")
    print(film(three, run, out), "pictures")
