"""A film of version 7, the glider: drop the deck in, turn the crank, draw the tray out, take the deck.

The cards are where the physics put them (glider.py), and the parts are the ones that a printer would make (glider_print.py).

Usage:  python glider_film.py THREE_JS --still glider.png        the machine alone, from two sides, and cut open
"""
from __future__ import annotations

import math
import sys

import numpy as np
from PIL import Image

import glider_print as P
from dealer_film import pose_at
from glider import GliderRig
from ring_film import _mesh, about, at, shoot
from shuttle import _box
from wheel_film import BLUE, DARK, GREEN, ORANGE, RED, RUBBER, STEEL, TEAL, VIOLET, cropped

CARD = GliderRig().rig().d
COLOUR = {"frame": TEAL, "far_side": TEAL, "post": TEAL, "tongue": TEAL, "tray": ORANGE, "cheek_near": VIOLET, "cheek_far": VIOLET, "cap": DARK, "floor": VIOLET, "lip": RED, "sole_right": VIOLET,
          "sole_left": VIOLET, "shoe": GREEN, "front": VIOLET, "guard": VIOLET, "strips": GREEN, "roller": DARK, "big_gear": DARK, "puller_gear": DARK, "disc": BLUE, "crank_arm": BLUE, "knob": DARK, "drum": BLUE, "drum_gear": BLUE,
          "idler": DARK, "spool_near": GREEN, "spool_far": GREEN, "plate": DARK, "pin": STEEL, "rod": STEEL, "sleeves": RUBBER, "tread": RUBBER, "band_near": RUBBER, "band_far": RUBBER}
GLASS = {"cheek_near", "post", "disc", "crank_arm", "frame", "big_gear"}    # what stands between the eye and the cards
SUN = (260, 480, 620)               # it shines on the side of the crank
FULL = ("pin1", "pin7")             # these two pins are full: no card


def placed(now: dict) -> dict:
    """name -> 4 x 4 matrix.  now: the crank (degrees from where it is drawn), the strips (degrees), the plate and its step, the tray (mm)."""
    r = -now["crank"] * P.DISC_TEETH / P.PINION
    car = np.array([P.G.sway * math.sin(math.radians(now["crank"])), 0, 0])

    def turned(names, about_, deg):                                         # deg: from x to z
        t = about("y", -math.radians(deg))
        c = np.array([about_[0], 0, about_[1]])
        return {n: at(c - t @ c + car, t) for n in names}
    out = {n: at(car) for n in P.HOPPER}
    out |= turned(("disc", "crank_arm", "knob"), P.DISC, now["crank"]) | turned(("roller", "tread", "big_gear"), P.ROLLER, r) | turned(("puller_gear", "rod", "sleeves"), P.PULLER, -r * P.BIG / P.SMALL)
    out |= turned(("idler0",), P.IDLES[0], -r * P.DRIVE / P.IDLER) | turned(("idler1",), P.IDLES[1], r * P.DRIVE / P.IDLER) | turned(("strips",), P.STRIPS, now.get("strips", 0.0))
    out |= turned(("drum", "drum_gear", *(f"pin{i}" for i in range(P.TOMBOLA.notches))), P.DRUM, -r * P.DRIVE / P.DRUM_TEETH)
    out["plate"] = at(car + (now.get("plate", 0.0), 0, -now.get("drop", 0.0)))
    out["tray"] = at((0, -now.get("tray", 0.0), 0))
    return out


def made(open_: tuple = (), cut=None, only=None) -> list:
    """What the browser draws.  open_: parts that are left out.  cut: (axis, from, to): only what is between is left."""
    out = []
    for n, s in P.built().items():
        if n in open_ or only and n not in only:
            continue
        if cut:
            box = [-400, 400, -400, 400, -400, 400]
            box["xyz".index(cut[0]) * 2:"xyz".index(cut[0]) * 2 + 2] = cut[1:]
            s = s.intersect(_box(*box))
        if s.solids().vals():
            colour = RED if n in FULL else COLOUR[n.rstrip("0123456789")]
            out.append({"names": [n], "color": colour, "glass": n in GLASS, "xyz": np.array(_mesh(s)).round(3).ravel().tolist()})
    return out


def still(three_js: str, out: str, views=None, open_: tuple = (), clear=1.0, cut=None, only=None, workers=1, **now) -> None:
    """Pictures of the machine at rest.  views: (turn, tip, span, where to look)"""
    views = views or [(62, 20, 420, (15, 0, -10)), (-58, 22, 420, (15, 0, -10))]
    parts = made(open_, cut, only)
    rest = placed({"crank": 0.0, **now})
    where = {p["names"][0]: rest.get(p["names"][0], at((0, 0, 0))) for p in parts}
    todo = [{"n": i, "says": "", "fade": 1, "look": look, "span": span, "turn": turn, "tip": tip, "clear": clear, "cards": [], "parts": where, "tags": []} for i, (turn, tip, span, look) in enumerate(views)]
    shoot(three_js, todo, parts, [], CARD, out, workers, table=P.TABLE, sheet=True, sun=SUN)
    cropped(Image.open(out).convert("RGB"), len(todo)).save(out)


if __name__ == "__main__":
    if sys.argv[2] == "--still":
        still(sys.argv[1], sys.argv[3])
