"""A film of version 7, the glider: drop the deck in, turn the crank, draw the tray out, take the deck.

The cards are where the physics put them (glider.py), and the parts are the ones that a printer would make (glider_print.py).

Usage:  python glider_film.py --run run.npz [cards [seed]]       one shuffle in the physics engine, first the pins and then the machine
        python glider_film.py THREE_JS run.npz [glider.mp4 [4]]  the film of it; 4 browsers at once
        python glider_film.py THREE_JS --still glider.png        the machine alone, from two sides
"""
from __future__ import annotations

import math
import sys
from copy import copy
from dataclasses import dataclass

import numpy as np
from PIL import Image

import glider_print as P
import pindrum
from car_film import FPS, Shot, Tag, frames
from dealer_film import pose_at
from glider import GliderRig, line
from ring_film import _mesh, about, at, shoot
from shuttle import _box
from wheel import TAU
from wheel_film import BLUE, DARK, GREEN, ORANGE, RED, RUBBER, STEEL, TEAL, VIOLET

CARD = GliderRig().rig().d
COLOUR = {"frame": TEAL, "far_side": TEAL, "post": TEAL, "tongue": TEAL, "tray": ORANGE, "cheek_near": VIOLET, "cheek_far": VIOLET, "cap": DARK, "floor": VIOLET, "lip": RED, "sole_right": VIOLET,
          "sole_left": VIOLET, "shoe": GREEN, "front": VIOLET, "guard": VIOLET, "strips": GREEN, "roller": DARK, "big_gear": DARK, "puller_gear": DARK, "disc": BLUE, "crank_arm": BLUE, "knob": DARK, "drum": BLUE, "drum_gear": BLUE,
          "idler": DARK, "spool_near": GREEN, "spool_far": GREEN, "plate": DARK, "pin": STEEL, "rod": STEEL, "sleeves": RUBBER, "tread": RUBBER, "band_near": RUBBER, "band_far": RUBBER, "band_strips": RUBBER, "screw": STEEL}
GLASS = {"cheek_near", "post", "disc", "crank_arm", "frame", "big_gear", "far_side"}    # what stands between the eye and the cards
SUN = (260, 480, 620)               # it shines on the side of the crank
FULL = ("pin1", "pin7")             # these two pins are full: no card


def placed(now: dict) -> dict:
    """name -> 4 x 4 matrix.  now: the crank (degrees from where it is drawn), the strips (degrees), the plate and its step, the tray (mm)."""
    r = -now["crank"] * P.DISC_TEETH / P.PINION
    car = np.array([float(P.G.place(math.radians(90 + now["crank"]))), 0, 0])

    def turned(names, about_, deg):                                         # deg: from x to z
        t = about("y", -math.radians(deg))
        c = np.array([about_[0], 0, about_[1]])
        return {n: at(c - t @ c + car, t) for n in names}
    out = {n: at(car) for n in (*P.HOPPER, *P.held(P.HOPPER))}
    out |= turned(("disc", "crank_arm", "knob", *P.held(("disc", "crank_arm"))), P.DISC, now["crank"]) | turned(("roller", "tread", "big_gear", *P.held(("roller",))), P.ROLLER, r) | turned(("puller_gear", "rod", "sleeves"), P.PULLER, -r * P.BIG / P.SMALL)
    out |= turned(("idler0",), P.IDLES[0], -r * P.DRIVE / P.IDLER) | turned(("idler1",), P.IDLES[1], r * P.DRIVE / P.IDLER) | turned(("strips",), P.STRIPS, now.get("strips", 0.0))
    out |= turned(("drum", "drum_gear", *(f"pin{i}" for i in range(P.TOMBOLA.notches)), *P.held(("drum",))), P.DRUM, -r * P.DRIVE / P.DRUM_TEETH)
    out["plate"] = at(car + (now.get("plate", 0.0), 0, -now.get("drop", 0.0)))
    out["tray"] = at((0, -now.get("tray", 0.0), 0))
    return out


def loose(hidden: tuple) -> tuple:
    """The screws that would hang in the air without these parts."""
    return tuple(f"screw{i}" for i, one in enumerate(P.screws()) if set(one.parts) & set(hidden))


def made(open_: tuple = (), cut=None, only=None) -> list:
    """What the browser draws.  open_: parts that are left out.  cut: (axis, from, to): only what is between is left."""
    out = []
    for n, s in (P.built() | P.driven()).items():
        if n in open_ or n in loose(open_) or only and n not in only:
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
    views = views or [(62, 20, 470, (15, 0, -28)), (-58, 22, 470, (15, 0, -28))]
    parts = made(open_, cut, only)
    rest = placed({"crank": 0.0, **now})
    where = {p["names"][0]: rest.get(p["names"][0], at((0, 0, 0))) for p in parts}
    todo = [{"n": i, "says": "", "fade": 1, "look": look, "span": span, "turn": turn, "tip": tip, "clear": clear, "cards": [], "parts": where, "tags": []} for i, (turn, tip, span, look) in enumerate(views)]
    shoot(three_js, todo, parts, [], CARD, out, workers, table=P.TABLE, sheet=True, sun=SUN)
    sheet = Image.open(out).convert("RGB")
    tall = sheet.width * 9 // 32                                            # two pictures in a row, each with a line of words below, and there are none here
    sheet.crop((0, 0, sheet.width, tall * ((len(todo) + 1) // 2) - round(tall * 0.12))).save(out)


# ------------------------------------------------------------- one shuffle, with the pins that decided it
AHEAD, REST = 1.5, 0.4             # places before the first one that can get a card; s, the pins come to rest
OUT = 118.0                        # mm: so far the tray is drawn out


def play(n: int = 100, seed: int = 0, **more) -> dict:
    """The drum in the physics engine says which places get a card; then the whole machine runs with that, and the drum once more for the pictures."""
    drum = P.tombola()
    rig = GliderRig(n=n, seed=seed, ahead=AHEAD, first=seed % 4, watch_every=0.01, **more)
    g = rig.g

    def turning(places) -> np.ndarray:
        """How far the drum has turned, step by step, when so many places go by: one notch for each."""
        u = -AHEAD + 4 * in_steps_of(rig, drum.timestep).turned(places / 4, g.angle(rig.first - AHEAD))
        return np.radians(P.NOTCH - 180 / drum.notches + 360 / drum.notches * ((g.angle(rig.first + np.concatenate([np.full(round(REST / drum.timestep), -AHEAD), u])) - 90) / 90))
    path = turning(1.4 * n + 20)
    place = lambda i: round((math.degrees(path[i] - path[0])) * drum.notches / 360 - AHEAD - P.CLOSED)                          # noqa: E731
    by = {place(i): pin >= drum.slim for i, _, pin in pindrum.run(path, seed, drum)[0]}
    rig.pins = [not by.get(j, False) for j in range(max(by))]                                                                    # a full pin: no card
    r = rig.run()
    path = turning(len(rig.gets))
    seen = np.array(pindrum.run(path, seed, drum, watch_every=0.01)[1])
    t = np.array([f[0] for f in r.record])
    at_ = np.clip(((t - rig.WAIT + REST) / 0.01).round().astype(int), 0, len(seen) - 1)
    col = lambda i: np.array([f[i] for f in r.record])                                                                          # noqa: E731
    cards = np.array([f[7] for f in r.record])
    cards[:, :, 0] += col(1)[:, None]                                       # from the hopper's frame to that of the table
    return dict(t=t, crank=g.angle(rig.first + col(2) / TAU) - 90, strips=np.degrees(col(3)), plate=col(5), down=-col(4), push=np.abs(col(6)), cards=cards, pins=seen[at_], slim=drum.slim, thick=np.array(r.thick),
                seconds=r.time, begins=rig.WAIT, says=line(r), clean=len(r.out) == n and not r.wrong and not r.high and r.deck["lean"] < 10)


def in_steps_of(rig, dt):
    """The same hand, reckoned with another time step."""
    other = copy(rig)
    other.timestep = dt
    return other


def times(run) -> tuple:
    """(the crank begins to turn, it stops, the tray begins to move, it is out, the cards are at rest)"""
    t, moves, slides = run["t"], np.flatnonzero(np.diff(run["crank"]) > 1e-3), np.flatnonzero(np.diff(run["down"]) > 1e-3)
    return tuple(float(t[i]) for i in (moves[0], moves[-1] + 1, slides[0], slides[-1] + 1, len(t) - 1))


@dataclass(frozen=True)
class View(Shot):
    hide: tuple = ()               # parts that are left out, so that one sees what is behind them
    takes: tuple = (0.0, 0.0)      # how far the hand has taken the deck out of the tray, from 0 to 1


def in_hand(u: float) -> np.ndarray:
    """Where the deck is then: up out of the tray and away from the machine."""
    return np.array([0, 0, 90.0]) * min(1, 2 * u) + np.array([-40.0, -110.0, 0]) * max(0, 2 * u - 1)


FOOT = P._on(P.TOMBOLA.r + 1.0, P.TOMBOLA.feel)
DRIVE = ("post", "disc", "crank_arm", "knob", "cap", "big_gear", "puller_gear", "band_near", "spool_near", "cheek_near", "frame")         # what stands before the cards, seen from the side of the crank
BEHIND = ("cheek_far", "spool_far", "band_far", "drum_gear", "idler0", "idler1", "far_side", "drum")                                       # and before the pins, seen from the other side


def storyboard(run) -> list:
    """First the whole machine and the names of its parts, then one shuffle from the drop to the finished deck."""
    begins, stops, slides, out, end = times(run)
    whole, feeds = (15, 0, -15), begins + 1.9
    names = (                                                               # the places are those in the drawing; a part that moves takes its label along
        Tag("Hopper: the deck goes in here, on edge", "cheek_near", (30, 46, 60), (-420, -110), 0.4),
        Tag("Crank", "knob", (P._along(90 + P.LEAD, P.HAND)[0], 76, P._along(90 + P.LEAD, P.HAND)[1]), (330, -30), 1.1),
        Tag("Fixed post: its slot makes the hopper glide", "post", (P.DISC[0] + 8, 59, -40), (-300, 20), 1.8),
        Tag("Four piles in one tray. A turn of the crank is a card for each", "tray", (-45, 48, -60), (120, 150), 2.6),
    )
    return [
        View(0, 0, 7, "The whole machine: 20 x 13 x 16.5 cm. It works by hand, without a motor", whole, 460, 62, 18, clear=1.0, glide=7, sweep=360, empty=True),
        View(0, 0, 7, "Drop the deck in, turn the crank, take one deck out", whole, 460, 66, 16, clear=0.3, empty=True, tags=names),
        View(0, begins, 3, "1. Drop in the whole deck", (20, 0, 10), 430, 66, 16, above=170, clear=0.3),
        View(feeds, feeds + 0.72, 12, "2. Turn the crank: the hopper glides, one card falls at a time (slow)", (0, 0, -20), 290, 86, 6, clear=0.12, hide=DRIVE,
             tags=(Tag("Roller: pushes one card down", "cheek_far", (P.ROLLER[0], 25, P.ROLLER[1]), (-260, -110), 1.0), Tag("Puller: shoots it into the slot", "cheek_far", (P.PULLER[0] + 5, 40, P.PULLER[1]), (260, -10), 2.2))),
        View(begins + 4.0, begins + 5.3, 12, "Loose pins, like bingo balls, make the chance (slow)", (P.DRUM[0], 0, 32), 150, -88, 6, clear=0.2, hide=BEHIND,
             tags=(Tag("Which pin lies at the green foot? Grey: a card comes. Red: none", "cheek_far", (FOOT[0], -46, FOOT[1]), (-250, 230), 1.2),)),
        View(begins, stops, stops - begins, f"The whole deck at real speed: {stops - begins:.0f} seconds", whole, 440, 64, 18, clear=0.25),
        View(slides, out, 4, "3. Draw the tray out: the walls stay behind", (10, -60, -50), 430, -52, 30, clear=0.5),
        View(out, end, 4, "Push the four piles together", (0, -118, -60), 300, -62, 38, clear=0.5),
        View(end, end, 4, "4. Take the deck", (-20, -170, -30), 380, -62, 34, clear=0.5, takes=(0.0, 1.0)),
        View(end, end, 5, "The colours show the old order", (-40, -228, 35), 210, -40, 34, clear=0.5, takes=(1.0, 1.0)),
        View(end, end, 4, "Do it three times, and the order is close to pure chance", (-40, -228, 35), 210, -40, 34, clear=0.5, takes=(1.0, 1.0)),
    ]


def scene(run, t: float, above=0.0, takes=0.0) -> tuple:
    """(name -> matrix, the cards) at a time of the run.  The physics lowers the tray away from the walls, because that is quicker to reckon; here it is drawn out sideways, as a hand does it."""
    now = {k: float(np.interp(t, run["t"], run[k])) for k in ("crank", "strips", "plate", "down", "push")}
    if above > 1000:                                                        # no deck yet: the plate stands at the front
        now["plate"] = 1.0
    out = now["down"] / max(1e-9, float(run["down"].max())) * OUT
    where = placed({**now, "tray": out})
    q = pose_at(run["t"], run["cards"], t)
    q[:, 0:3] += np.array([0, -out, now["down"]]) + in_hand(takes) * (takes > 0)
    q[:, 2] += above
    car = np.reshape(where["cheek_near"], (4, 4)).T[:3, 3]
    k = int(np.clip(np.searchsorted(run["t"], t), 1, len(run["t"]) - 1))
    u = (t - run["t"][k - 1]) / (run["t"][k] - run["t"][k - 1])
    for n, (x, z) in enumerate(run["pins"][k - 1] * (1 - u) + run["pins"][k] * u):
        where[f"pin{n}"] = at(car + (P.DRUM[0] + float(x), 0, P.DRUM[1] + float(z)))
    side = P.G.walls[-1] + 4.5
    for s, n in ((-1, "hand0"), (1, "hand1")):
        where[n] = at((s * (side - now["push"] * 1.0), -out, 0)) if t > run["t"][np.argmax(run["push"] > 0.01)] and takes == 0 else at((0, 0, -9999))
    return where, q


def film(three_js: str, run, out: str, workers: int = 4, only=None, sharp: float = 1.5) -> int:
    todo, parts = [], [p for p in made() if not p["names"][0].startswith("pin")]
    mesh = lambda s: np.array(_mesh(s)).round(3).ravel().tolist()           # noqa: E731
    n, slim = run["pins"].shape[1], int(run["slim"])
    for names, colour, pin in ((range(slim, n), RED, P.pins()[0]), (range(slim), STEEL, P.pins()[1])):
        parts.append({"names": [f"pin{i}" for i in names], "color": colour, "glass": False, "xyz": mesh(pin)})
    parts.append({"names": ["hand0", "hand1"], "color": "#d9a27c", "glass": False, "xyz": mesh(_box(-3, 3, -20, 20, P.FELT + 16, P.FELT + 62))})
    shots = storyboard(run)
    whose = [(s, k / max(1, round(s.lasts * FPS) - 1)) for s in shots for k in range(round(s.lasts * FPS))]
    for i, (f, (shot, along)) in enumerate(zip(frames(shots), whose, strict=True)):
        if only is not None and i not in only:
            continue
        moved, q = scene(run, f["t"], f["above"], shot.takes[0] + (shot.takes[1] - shot.takes[0]) * along)
        where = {n: at((0, 0, 0)) for p in parts for n in p["names"]} | moved
        f["tags"] = [{"says": tag.says, "at": (np.reshape(where[tag.on], (4, 4)).T @ [*tag.spot, 1])[:3].round(2).tolist(), "to": tag.to, "seen": seen} for tag, seen in f["tags"]]
        todo.append({**f, "look": [float(v) for v in f["look"]], "n": len(todo), "hide": (*shot.hide, *loose(shot.hide)), "cards": q.round(3).tolist(), "parts": where})
    return shoot(three_js, todo, parts, run["thick"], CARD, out, workers, table=P.TABLE, sheet=only is not None, sharp=sharp, sun=SUN)


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        found = play(*(int(a) for a in sys.argv[3:5]))
        np.savez(sys.argv[2], **found)
        print("clean" if found["clean"] else "NOT clean", found["says"])
    elif sys.argv[2] == "--still":
        still(sys.argv[1], sys.argv[3])
    else:
        shot = dict(np.load(sys.argv[2]))
        if not shot["clean"]:
            sys.exit("this run did not turn one deck into one deck: not a fair film")
        given = dict(zip(("three_js", "run", "out", "workers"), sys.argv[1:]))
        print(film(given["three_js"], shot, given.get("out", "glider.mp4"), int(given.get("workers", 4))), "pictures")
