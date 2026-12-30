"""A film of version 6, the wheel: drop the deck in, turn the crank, turn it back, take the deck.

The cards are where the physics put them (wheel.py), and the parts are the ones that a printer would make (wheel_print.py).

Usage:  python wheel_film.py THREE_JS run.npz [wheel.mp4 [4]]    4 browsers at once; run.npz is from `python wheel_film.py --run run.npz`
        python wheel_film.py THREE_JS --still wheel.png          the machine alone, from two sides, and cut open
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass

import numpy as np
from PIL import Image

import pindrum
import wheel_print as W
from car_film import FPS, Shot, Tag, frames
from dealer_film import pose_at
from ring_film import _mesh, about, at, shoot
from shuttle import _box
from wheel import TAU, Wheel, WheelRig, line

CARD = WheelRig().rig().d
GREEN, BLUE, ORANGE, RED, DARK, VIOLET, TEAL, STEEL, RUBBER = "#3f9b4f", "#4a78b5", "#f0a030", "#c65a45", "#3b4a57", "#8a6fb8", "#2f7d78", "#a9b4bd", "#22282e"
COLOUR = {"wheel": ORANGE, "disc": ORANGE, "crank_wheel": GREEN, "knob": DARK, "side_far": BLUE, "side_near": BLUE, "shutter": RED, "comb_low": GREEN, "comb_high": GREEN, "stand_far": TEAL, "stand_near": TEAL, "crossbar": TEAL,
          "tray": VIOLET, "apron": VIOLET, "scraper": BLUE, "clip": GREEN, "tray_roller": DARK, "cheek_far": VIOLET, "cheek_near": VIOLET, "floor": VIOLET, "lip": RED, "guard": VIOLET, "strips": GREEN, "strips_arm": GREEN, "lever": RED,
          "roller": DARK, "pinion": DARK, "drive_gear": DARK, "puller_gear": DARK, "fork": GREEN, "front": VIOLET, "plate": DARK, "roof": DARK, "plate_arm": DARK, "spool": GREEN, "post": GREEN, "latch": RED, "band": RUBBER, "strand": RUBBER, "pin_full": RED, "pin_slim": STEEL,
          "rod": STEEL, "tubes": RUBBER, "tread": RUBBER}
SUN = (320, 520, 760)               # it shines on the side of the crank
GLASS = {"side_near", "crank_wheel", "disc", "stand_near", "cheek_near", "knob"}               # what stands between the eye and the cards


def solids(g: Wheel = Wheel()) -> dict:
    """name -> solid.  The pieces that there are several of appear in all their places."""
    out = {n: p.solid for n, p in W.pieces(g).items() if not n.startswith("pin_")}
    out.update(W.bought(g))
    for n in ("tray_roller", "crossbar", "cord_bar", "plate_arm", "spool", "post"):
        del out[n]
    for i, s in enumerate((1, -1)):
        y = sorted((s * (W.TIED[0] + 1.6), s * (W.TIED[1] - 0.4)))
        out |= {f"band{i}": W.up(W.band(g, s, whole=False), g), f"strand{i}": W.up(W.plank(*W.strand(), 0.5, *y), g)}
        out |= {f"plate_arm{i}": W.up(W.plate_arm(g, s), g), f"spool{i}": W.up(W.spool(g, s), g), f"post{i}": W.up(W.spool(g, s, W.IN), g)}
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
    out["plate"] = out["roof"] = out["plate_arm0"] = out["plate_arm1"] = at(np.array([x1 - x0, 0, z1 - z0]) * now["plate"])
    out |= turned(("latch",), W.spot(g, *W.LATCH), W.held_by(g, now["plate"]))
    out["strand0"] = out["strand1"] = _stretched(*(W.spot(g, *q) for q in (*W.strand(), W.strand(now["plate"])[1])))
    out["tray"] = at(np.array([down[0], 0, down[1]]) * now["tray"])
    return out


def _stretched(fixed, end, to) -> list:
    """The matrix that leaves one end of a straight band where it is, and takes the other one from `end` to `to`."""
    a, b, c = (np.array([q[0], 0, q[1]]) for q in (fixed, end, to))
    frame = lambda v: np.array([v, (0, 1, 0), np.cross(v, (0, 1, 0)) / np.linalg.norm(v)]).T                                    # noqa: E731  along the band, across, and its thickness
    t = frame(c - a) @ np.linalg.inv(frame(b - a))
    return at(a - t @ a, t)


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
    shoot(three_js, todo, parts, [], CARD, out, 1, table=table(g), sheet=True, sun=SUN)
    cropped(Image.open(out).convert("RGB"), len(todo)).save(out)


def cropped(sheet, n: int):
    """The first `n` pictures of a sheet.  It has room for 12, two in a row, each with a line of words below, and there are none here."""
    tall = sheet.height // 6
    return sheet.crop((0, 0, sheet.width, tall * ((n + 1) // 2) - round(tall * 0.12)))


# ------------------------------------------------------------- one shuffle, with the pins that decided it
AHEAD, REST = 1.5, 0.5             # slots before the first one that can have a pin; s, the pins come to rest


def play(n: int = 100, seed: int = 0, **more) -> dict:
    """The drum in the physics engine says which slots get a card; then the whole machine runs with that, and the drum once more for the pictures."""
    g, drum = Wheel(), pindrum.Drum()
    rig = WheelRig(g=g, n=n, seed=seed, ahead=AHEAD, watch_every=0.01, **more)
    begin = math.radians(W.FEEL - (AHEAD + g.swap[1] - 0.5) * g.step - g.step / 2)          # so that a pin is in the middle of the lever's foot when the strips have to be back

    def turning(gets):
        return begin + TAU * np.concatenate([np.zeros(round(REST / drum.timestep)), rig.turned(gets)])
    path = turning([True] * 240)
    full = random.Random(seed).sample(range(drum.pins), drum.pins - drum.slim)
    slot = lambda i: round((path[i] - begin) / TAU * g.slots - AHEAD - g.swap[1] + 0.5)                                         # noqa: E731
    by = {slot(i): pin in full for i, _, pin in pindrum.run(path, seed, drum)[0]}
    rig.pins = [by.get(j, False) for j in range(max(by))]
    r = rig.run()
    path = turning(rig.gets)
    seen = np.array(pindrum.run(path, seed, drum, watch_every=0.01)[1])
    t = np.array([f[0] for f in r.record])
    at_ = np.clip(((t - rig.WAIT + REST) / 0.01).round().astype(int), 0, len(seen) - 1)
    col = lambda i: np.array([f[i] for f in r.record])                                                                          # noqa: E731
    return dict(t=t, wheel=np.degrees(col(1)), strips=np.degrees(col(3)), shutter=np.degrees(col(4)), plate=col(5), tray=col(6), cards=np.array([f[7] for f in r.record]), pins=seen[at_], full=np.array(sorted(full)),
                thick=np.array(r.thick), slots=np.array(r.slot), seconds=r.time, turns=r.turns, says=line(r), clean=not r.missed and not r.astray and r.tray["tray"] == n and r.singly)


def times(run) -> tuple:
    """(the crank begins to turn, it turns back, it stops, the cards are at rest)"""
    t, w = run["t"], run["wheel"]
    d = np.diff(w)
    return float(t[np.flatnonzero(d > 1e-3)[0]]), float(t[np.flatnonzero(d < -1e-3)[0]]), float(t[np.flatnonzero(d < -1e-3)[-1] + 1]), float(t[-1])


@dataclass(frozen=True)
class View(Shot):
    hide: tuple = ()               # parts that are left out, so that one sees what is behind them
    takes: tuple = (0.0, 0.0)      # how far the hand has taken the deck out of the tray, from 0 to 1


def in_hand(g: Wheel, u: float) -> np.ndarray:
    """Where the deck is then: first up out of the tray, then away from the machine."""
    _, _, up = W.slide(g)
    return np.array([up[0], 0, up[1]]) * 112 * min(1, 2 * u) + np.array([-150, 0, 10]) * max(0, 2 * u - 1)


BEFORE = ("lever", "strips_arm", "pinion", "side_near", "crank_wheel", "cheek_near", "disc", "knob", "scraper", "band0", "strand0", "plate_arm0", "spool0", "post0")         # what stands before the feeder, seen from the side of the crank


def storyboard(run) -> list:
    """First the whole machine and the names of its parts, then one shuffle from the drop to the finished deck."""
    begins, turns, stops, end = times(run)
    whole, top, low = (0, 0, -30), (44, 0, 112), (-50, 0, -110)
    names = (                                                               # the places are those in the drawing; a part that turns takes its label along
        Tag("Hopper: the deck goes in here", "cheek_near", (120, 48, 130), (-90, -130), 0.4),
        Tag("Crank", "knob", (62, 95, 0), (-330, 10), 1.1),
        Tag("Feeder: lets one card go at a time", "guard", (52, 40, 150), (400, 0), 1.8),
        Tag("Wheel with 12 slots", "side_near", (-70, 50, 50), (250, -60), 2.5),
        Tag("Flap", "shutter", (-60, 46, -76), (270, -10), 3.2),
        Tag("Tray: the deck comes out here", "tray", (-60, 46, -140), (300, 60), 3.9),
    )
    x, z = W.places(Wheel())["roller"]
    feeds, pins = begins + 1.2, begins + 2.0
    last = float(run["t"][np.flatnonzero((run["plate"] > 1.0) & (run["t"] < turns))[-1]])                                       # the last card leaves the hopper
    lx, lz = W.spot(Wheel(), 0, 56)
    return [
        View(0, 0, 7, "The whole machine. It works by hand, without a motor", whole, 960, 62, 16, clear=1.0, glide=7, sweep=360, empty=True),
        View(0, 0, 7, "Drop the deck in, turn the crank, take the deck out", whole, 960, 70, 14, clear=0.25, empty=True, tags=names),
        View(0, begins, 3, "1. Drop in the whole deck", (30, 0, 40), 860, 70, 14, above=230, clear=0.25),
        View(feeds, feeds + 0.45, 10, "2. Turn the crank: cards fall one at a time (slow)", top, 270, 86, 5, clear=0.08, hide=BEFORE,
             tags=(Tag("Roller", "side_near", (x, 22, z), (220, -40), 1.2), Tag("Green: lets the deck come when a card may go", "strips", (40, 30, 122), (-150, -190), 2.6))),
        View(pins, pins + 0.9, 11, "Loose pins, like bingo balls, choose the slots (slow)", (14, 0, 8), 330, 88, 6, clear=0.12,
             tags=(Tag("Red pin at the lever: a card comes", "side_near", (43, 60, -8), (-190, 120), 1.4), Tag("Thin grey pin: no card", "side_near", (0, 60, -44), (260, 60), 2.8))),
        View(begins, turns, turns - begins, f"The whole deck at real speed: {turns - begins:.0f} seconds", whole, 900, 66, 18, clear=0.2),
        View(last - 0.7, last + 0.2, 7, "From behind: a latch, so it only turns forward (slow)", (lx, 0, lz), 230, -80, 8, clear=1.0,
             tags=(Tag("It lets go when the last card is gone", "side_far", (lx, -62, lz), (-230, -150), 1.0),)),
        View(turns, turns + 0.9, 7, "3. Turn back: the flap opens, the cards drop out (slow)", low, 520, 78, 10, clear=0.15),
        View(turns + 0.9, end, end - turns - 0.9, "The tray rolls away under the growing deck (real speed)", low, 560, 72, 14, clear=0.2),
        View(end, end, 4, "4. Take the deck", (-110, 0, -90), 640, 78, 22, clear=0.2, takes=(0.0, 1.0)),
        View(end, end, 5, "The colours show the old order", (-255, 0, -45), 330, 112, 38, clear=0.2, takes=(1.0, 1.0)),
        View(end, end, 4, "Do it twice, and the order is close to pure chance", (-255, 0, -45), 330, 112, 38, clear=0.2, takes=(1.0, 1.0)),
    ]


def film(three_js: str, run, out: str, workers: int = 4, only=None, sharp: float = 1.5, g: Wheel = Wheel()) -> int:
    t, todo, parts = run["t"], [], made(g)
    for full, colour in ((True, RED), (False, STEEL)):
        names = [f"pin{i}" for i in range(run["pins"].shape[1]) if (i in run["full"]) == full]
        lone = W.pins(g)[0 if full else 1].translate((-W.at(W.DRUM + W.DEEP - W.PIN / 2, W.notch(g))[0], 0, -W.at(W.DRUM + W.DEEP - W.PIN / 2, W.notch(g))[1]))
        parts.append({"names": names, "color": colour, "glass": False, "xyz": np.array(_mesh(lone)).round(3).ravel().tolist()})
    shots = storyboard(run)
    whose = [(s, k / max(1, round(s.lasts * FPS) - 1)) for s in shots for k in range(round(s.lasts * FPS))]
    for i, (f, (shot, along)) in enumerate(zip(frames(shots), whose, strict=True)):
        if only is not None and i not in only:
            continue
        now = {k: float(np.interp(f["t"], t, run[k])) for k in ("wheel", "strips", "shutter", "plate", "tray")}
        if f["above"] > 1000:                                               # no deck yet: the plate stands at the front
            now["plate"] = 2.0
        q = pose_at(t, run["cards"], f["t"])
        q[:, 2] += f["above"]
        q[:, :3] += in_hand(g, shot.takes[0] + (shot.takes[1] - shot.takes[0]) * along)
        where = {n: at((0, 0, 0)) for p in parts for n in p["names"]} | placed(g, now)
        k = int(np.clip(np.searchsorted(t, f["t"]), 1, len(t) - 1))
        u = (f["t"] - t[k - 1]) / (t[k] - t[k - 1])
        for n, (x, z) in enumerate(run["pins"][k - 1] * (1 - u) + run["pins"][k] * u):
            where[f"pin{n}"] = at((float(x), 0, float(z)))
        f["tags"] = [{"says": tag.says, "at": (np.reshape(where[tag.on], (4, 4)).T @ [*tag.spot, 1])[:3].round(2).tolist(), "to": tag.to, "seen": seen} for tag, seen in f["tags"]]
        todo.append({**f, "look": [float(v) for v in f["look"]], "n": len(todo), "hide": shot.hide, "cards": q.round(3).tolist(), "parts": where})
    return shoot(three_js, todo, parts, run["thick"], CARD, out, workers, table=table(g), sheet=only is not None, sharp=sharp, sun=SUN)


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
        print(film(given["three_js"], shot, given.get("out", "wheel.mp4"), int(given.get("workers", 4))), "pictures")
