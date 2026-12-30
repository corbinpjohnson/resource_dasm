"""A film of version 6, the wheel: drop the deck in, turn the crank, turn it back, take the deck.

The cards are where the physics put them (wheel.py), and the parts are the ones that a printer would make (wheel_print.py).

Usage:  python wheel_film.py THREE_JS run.npz [wheel.mp4]        run.npz is from `python wheel_film.py --run run.npz`
        python wheel_film.py THREE_JS --still wheel.png          the machine alone, from two sides, and cut open
"""

from __future__ import annotations

import math
import sys

import numpy as np

import wheel_print as W
from car_film import Shot, Tag, frames
from dealer_film import pose_at
from ring_film import _mesh, about, at, shoot
from shuttle import _box
from wheel import Wheel, WheelRig

CARD = WheelRig().rig().d
GREEN, BLUE, ORANGE, RED, DARK, VIOLET, TEAL, STEEL, RUBBER = "#3f9b4f", "#4a78b5", "#f0a030", "#c65a45", "#3b4a57", "#8a6fb8", "#2f7d78", "#a9b4bd", "#22282e"
COLOUR = {"wheel": ORANGE, "disc": ORANGE, "crank_wheel": GREEN, "knob": DARK, "side_far": BLUE, "side_near": BLUE, "shutter": RED, "comb_low": GREEN, "comb_high": GREEN, "stand_far": TEAL, "stand_near": TEAL, "crossbar": TEAL,
          "tray": VIOLET, "apron": VIOLET, "scraper": BLUE, "clip": GREEN, "tray_roller": DARK, "cheek_far": VIOLET, "cheek_near": VIOLET, "floor": VIOLET, "lip": RED, "guard": VIOLET, "strips": GREEN, "strips_arm": GREEN, "lever": RED,
          "roller": DARK, "pinion": DARK, "drive_gear": DARK, "puller_gear": DARK, "fork": GREEN, "front": VIOLET, "plate": DARK, "roof": DARK, "pin_full": RED, "pin_slim": STEEL,
          "rod": STEEL, "tubes": RUBBER, "tread": RUBBER}
GLASS = {"side_near", "crank_wheel", "disc", "stand_near", "cheek_near", "knob"}               # what stands between the eye and the cards


def solids(g: Wheel = Wheel()) -> dict:
    """name -> solid.  The pieces that there are several of appear in all their places."""
    out = {n: p.solid for n, p in W.pieces(g).items() if not n.startswith("pin_")}
    out.update(W.bought(g))
    del out["tray_roller"], out["crossbar"], out["cord_bar"]
    out.update({f"tray_roller{i}": W.tray_roller(g, u) for i, u in enumerate(W.ROLLS)})
    out.update({f"crossbar{i}": W.crossbar(g, i) for i in range(3)})
    return out


def placed(g: Wheel, now: dict) -> dict:
    """name -> 4 x 4 matrix.  now: how far the wheel has turned from where it is drawn, the shutter, the strips (all in degrees), the plate and the tray (mm)."""
    p, k = W.places(g), W.WHEEL_TEETH / W.PINION_TEETH
    (x0, z0), (x1, z1), (_, down, _) = W.spot(g, 0, 0), W.spot(g, 1, 0), W.slide(g)

    def turned(names, about_, deg):                                         # deg: to the left, seen from the side of the crank turned to the right
        t = about("y", -math.radians(deg))
        c = np.array([about_[0], 0, about_[1]])
        return {n: at(c - t @ c, t) for n in names}
    out = turned(("wheel", "disc", "crank_wheel", "knob"), (0, 0), now["wheel"])
    out |= turned(("roller", "tread", "pinion", "drive_gear"), p["roller"], -now["wheel"] * k)
    out |= turned(("puller_gear", "rod", "tubes"), p["puller"], now["wheel"] * k * W.ROLLER_TEETH / W.PULLER_TEETH)
    out |= turned(("shutter", "clip"), (0, 0), now["shutter"]) | turned(("strips", "strips_arm"), p["strips"], now["strips"]) | turned(("lever",), W._lever_line(g)[2], now["strips"] * W._ends(g)[1] / W._out(g))
    out["plate"] = out["roof"] = at(np.array([x1 - x0, 0, z1 - z0]) * now["plate"])
    out["tray"] = at(np.array([down[0], 0, down[1]]) * now["tray"])
    return out


def made(g: Wheel, open_: tuple = (), cut=None) -> list:
    """What the browser draws.  open_: parts that are left out.  cut: everything before this y is cut away."""
    out = []
    for n, s in solids(g).items():
        if cut is not None:
            s = s.intersect(_box(-400, 400, cut, 400, -400, 400))
        if n not in open_ and s.solids().vals():
            out.append({"names": [n], "color": COLOUR[n.rstrip("0123")], "glass": n in GLASS, "xyz": np.array(_mesh(s)).round(3).ravel().tolist()})
    return out


def table(g: Wheel) -> float:
    return W._bars(g)[0][1] - 6.0


def still(three_js: str, out: str, views=None, g: Wheel = Wheel(), open_: tuple = (), clear=1.0, cut=None) -> None:
    """Pictures of the machine at rest.  views: (turn, tip, span, where to look)"""
    views = views or [(62, 20, 960, (0, 0, -25)), (-58, 22, 960, (0, 0, -25))]
    parts = made(g, open_, cut)
    rest = placed(g, {"wheel": 0.0, "shutter": 0.0, "strips": 0.0, "plate": 0.0, "tray": 0.0})
    still_ = {p["names"][0]: rest.get(p["names"][0], at((0, 0, 0))) for p in parts}
    todo = [{"n": i, "says": "", "fade": 1, "look": look, "span": span, "turn": turn, "tip": tip, "clear": clear, "cards": [], "parts": still_, "tags": []} for i, (turn, tip, span, look) in enumerate(views)]
    shoot(three_js, todo, parts, [], CARD, out, 1, table=table(g), sheet=True)


if __name__ == "__main__":
    if sys.argv[2] == "--still":
        still(sys.argv[1], sys.argv[3])
