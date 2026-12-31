"""How version 7, the glider, is put together: a film of it, and a sheet of pictures.

The steps are those of glider_print.assembly(), and a test looks whether each piece can really go that way.

Usage:  python glider_build.py THREE_JS glider_build.mp4 [4]     the film; 4 browsers at once
        python glider_build.py THREE_JS --sheet glider_build.png  one picture for each step
"""
from __future__ import annotations

import math
import sys
from typing import NamedTuple

import numpy as np

import glider_print as P
from car_film import FPS, _ease
from glider_film import CARD, STEEL, at, made, placed
from ring_film import _mesh, shoot

FAR_OFF = 105.0                    # mm: from so far away a piece comes
FLIES, SCREWED = 1.3, 0.6          # s: a piece comes; its screws come
READ = 0.062                       # s for a letter
SUN = (190, 50, 660)               # high up: one looks at both sides


class Stage(NamedTuple):
    """One step on the screen."""
    says: tuple                    # sentences, one after the other
    step: P.Step
    screws: tuple                  # which of them come now
    view: tuple                    # turn, tip, span, where to look
    tags: tuple = ()               # words with a line to a place: (words, place, so many pixels away)

    @property
    def moves(self) -> float:
        return FLIES + (SCREWED + 0.3 if self.screws else 0) + 0.5

    @property
    def lasts(self) -> float:
        return max(self.moves, sum(self.reads) + (1.0 if not self.step.pieces else 0.0))

    @property
    def reads(self) -> tuple:
        return tuple(max(1.2, READ * len(s)) for s in self.says)


def stages() -> list:
    """Each step, with the screws that can come as soon as their two parts are there."""
    out, all_, done = [], P.screws(), set()
    for step in P.assembly():
        there = {*step.to, *step.pieces}
        now = tuple(i for i, one in enumerate(all_) if i not in done and set(one.parts) <= there)
        done |= set(now)
        says = tuple(s.strip().rstrip(".") for s in step.what.split(".  ")) if step.what else out[-1].says[-1:]
        out.append(Stage(says, step, now, _view(step)))
        if step.pieces[0] in DOTS:
            out.append(_dots(step))
    done_ = P.Step("", (), (0, 0, 1), tuple(there))
    return [*out, Stage(("Done: 40 printed pieces, 36 screws",), done_, (), (52, 20, 520, (20, 0, -25)))]


DOTS = {"disc": ("Two dots side by side keep roller and hopper in step", 1, (P.ROLLER, 8.6, P._mate(P.ROLLER, P.DISC)), (P.DISC, 45.5, P._mate(P.DISC, P.ROLLER)), P.NEAR2[1]),
        "drum_gear": ("Two dots that face each other keep roller and pins in step", -1, (P.ROLLER, 3.0, P._mate(P.ROLLER, P.DRUM)), (P.DRUM, 18.7, P._mate(P.DRUM, P.ROLLER)), P.FAR1[1])}


def _dots(step) -> Stage:
    """From near by: a gear that is one tooth further lets the cards come too soon or too late."""
    says, s, *two, y = DOTS[step.pieces[0]]
    car = float(P.G.place(math.radians(90)))
    spots = [(c[0] + r * math.cos(math.radians(a)) + car, s * y, c[1] + r * math.sin(math.radians(a))) for c, r, a in two]
    middle = tuple(float(v) for v in np.mean(spots, axis=0))
    return Stage((says,), P.Step("", (), step.way, (*step.to, *step.pieces)), (), (s * 80, 8, 130, middle), tuple(("dot", spot, to) for spot, to in zip(spots, ((-170, 120), (170, -120)))))


def _view(step) -> tuple:
    """The camera stands on the side from which the pieces come."""
    if "band_strips" in step.pieces:
        return 152, 30, 230, (-30, 22, 16)
    small = len(step.to) == 1 and "frame" not in step.to and "cheek_far" not in step.to
    frame = "frame" in step.to
    turn = -62 if step.way == (0, -1, 0) and step.pieces != ("tongue",) else 118 if "strips" in step.pieces and small else 62
    if small:
        return turn, 24, 330, (10, 0, 0)
    return turn, 24, 520 + 60 * (turn < 0) if frame else 400, (20, 0, -25 if frame else 15)


def _lift(step) -> float:
    """mm: the hopper is built on the table, not in the air."""
    low = min(LOW[n] for n in {*step.to, *step.pieces} if n in LOW)
    return P.TABLE - low + (60.0 if step.way[2] < 0 else 0.0)


LOW = {}                           # name -> z of its lowest point


def shown(stage: Stage, u: float) -> dict:
    """name -> matrix, u seconds after the step has begun.  What is not in it is not there yet."""
    step, here = stage.step, {*stage.step.to, *stage.step.pieces}
    rest = placed({"crank": 0.0, "plate": 0.0 if "band_near" in here else P.ARMS, "strips": 0.0})
    off = FAR_OFF * (2.4 if step.way[0] > 0 and "frame" in step.to else 0.5 if step.pieces and step.pieces[0].startswith("band") else 1.0) * (1 - _ease(min(1.0, u / FLIES)))
    out = {}
    for n in here:
        shift = off * np.array(step.way, float) if n in step.pieces else np.zeros(3)
        out[n] = _moved(rest.get(n, at((0, 0, 0))), shift)
    come = max(0.0, 1 - max(0.0, u - FLIES - 0.2) / SCREWED)
    for i, one in enumerate(P.screws()):
        if set(one.parts) <= here and (i not in stage.screws or u > FLIES + 0.2):
            way = one.side * (-1 if one.what == "post" else 1)
            shift = np.array([0, way * 60.0 * come if i in stage.screws else 0.0, 0])
            if one.parts[1] in step.pieces and i not in stage.screws:       # it is already in the group that comes
                shift = shift + off * np.array(step.way, float)
            out[f"screw{i}"] = _moved(rest.get(f"screw{i}", at((0, 0, 0))), shift)
    return out


def _moved(matrix, shift) -> list:
    m = list(matrix)                                                        # by columns, as the browser wants them
    m[12:15] = [round(float(a + b), 3) for a, b in zip(m[12:15], shift)]
    return m


def frames(sheet: bool = False) -> list:
    """What the browser draws, one after the other: a whole film, or the middle of each step."""
    out, was = [], None
    for stage in stages():
        lift, view = _lift(stage.step), np.array([*stage.view[:3], *stage.view[3]], float)
        to = np.array([*view, lift])
        was = to if was is None else was
        starts = np.cumsum((0, *stage.reads[:-1]))
        for k in [round(0.55 * FLIES * FPS)] if sheet else range(round(stage.lasts * FPS)):
            u = k / FPS
            c = to if sheet else was + (to - was) * _ease(min(1.0, u / 0.9))
            word = stage.says[int(np.searchsorted(starts, u, side="right")) - 1] if not sheet else ". ".join(stage.says)
            parts = {n: _moved(m, (0, 0, c[6])) for n, m in shown(stage, u).items()}
            out.append({"n": len(out), "says": f"{len(out) + 1}. {word}" if sheet else word, "fade": 1, "look": [float(v) for v in c[3:6] + np.array([0, 0, c[6]])], "span": float(c[2]), "turn": float(c[0]), "tip": float(c[1]),
                        "clear": 1.0, "cards": [], "parts": parts,
                        "tags": [{"says": w, "at": [float(v) for v in np.add(spot, (0, 0, c[6]))], "to": to_, "seen": 1.0 if sheet else min(1.0, max(0.0, (u - 0.8) / 0.3))} for w, spot, to_ in stage.tags]})
        was = to
    names = {n for f in out for n in f["parts"]}
    for f in out:
        f["hide"] = sorted(names - set(f["parts"]))
    return out


def draw(three_js: str, out: str, workers: int = 4, sheet: bool = False) -> int:
    solids = P.built()
    LOW.update({n: s.val().BoundingBox().zmin for n, s in solids.items()})
    parts = made() + [{"names": [n], "color": STEEL, "glass": False, "xyz": np.array(_mesh(s)).round(3).ravel().tolist()} for n, s in P.driven().items()]
    for p in parts:
        p["glass"] = False
    todo = frames(sheet)
    for f in todo:                                                          # the browser keeps what it is not told to hide
        f["parts"] |= {n: at((0, 0, -9999)) for n in f["hide"]}
    return shoot(three_js, todo, parts, [], CARD, out, workers, table=P.TABLE, sheet=f"3x{math.ceil(len(todo) / 3)}" if sheet else False, sharp=1.5, sun=SUN)


if __name__ == "__main__":
    if sys.argv[2] == "--sheet":
        print(draw(sys.argv[1], sys.argv[3], sheet=True), "pictures")
    else:
        print(draw(sys.argv[1], sys.argv[2], int([*sys.argv, 4][3])), "pictures")
