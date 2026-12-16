"""A gated loader for the full machine: lets the deck down a few cards at a time.

It replaces the hopper and clips onto the same rim with the same hooks; no
other part changes.  Three printed parts:

* the LOADER: a box as deep as the old throat (76 mm) standing on the rim,
  with a groove at the foot of each side wall and a slot under its back wall;
* the GATE: a 2 mm plate that slides in the grooves and forms the loader's
  floor, just above the blade tips.  Its leading edge is skewed by 4 degrees;
* the FOLLOWER: a paddle on a saddle over the loader's side walls.

Use: close the gate (push it in until it stops in the front wall), drop the
cards in any way you like (they land on the gate, not on the blades), push
the follower up against them so they stand upright against the back wall,
then pull the gate out of the back in one steady stroke.  The gate's edge
runs from the front of the deck to the back and lets the cards down a few at
a time, each straight into the channel below it.

Why it looks like this (each found in the physics engine, see the tests):

* A handful of cards in the old 76 mm throat leans over, and a card leaning
  more than about 8 degrees wedges between the blades.  On the closed gate
  the follower squares any number of cards first.
* The gate has to be at the rim.  A gate on top of the old hopper let the
  cards fall 100 mm and they toppled: 65 of 100 jammed.
* With a square edge, a card that straddles a blade tip has nothing in front
  of it (those cards have gone) and the deck behind it, so it always went
  forward into the channel that had just emptied.  Channels then got 9 cards
  instead of 7 or 8, and 9 do not fit: about one drop in 15 left 9 cards
  wedged on a ramp.  Skewing the edge by 4 degrees releases each card over a
  few millimetres of travel, so neighbours go together and push straddlers
  both ways, as in a whole-deck drop.

Usage:  python gate_loader.py [out_dir]     (default: out_gate_loader)
"""

from __future__ import annotations

from dataclasses import replace

from shuffler_design import Params, _box, _prism

GATE = dict(
    loader_h=80.0,      # loader walls above the rim
    side_t=8.0,         # side walls: thick enough to hold the gate groove
    end_t=2.4,          # front and back walls (as the old hopper: clears the tie-bar wedges)
    gate_t=2.0,         # gate thickness
    groove=5.5,         # groove reaches this far into each side wall
    groove_clear=0.5,   # above the gate, and between gate and groove ends
    skew_deg=4.0,       # the gate's leading edge, turned from square across the cards
    handle_h=14.0,      # grip at the back end of the gate
    handle_len=22.0,    # how far the gate sticks out behind the loader when closed
)


def depth_range(p: Params) -> tuple[float, float]:
    """Inside faces of the loader's back and front walls (the old throat: deck + 6 mm)."""
    back = (p.depth - p.throat) / 2
    return back, p.depth - back


def _tan(g: dict = GATE) -> float:
    import math
    return math.tan(math.radians(g["skew_deg"]))


def gate_half_w(p: Params, g: dict = GATE) -> float:
    return p.cx + g["groove"] - g["groove_clear"]


def gate_travel(p: Params, g: dict = GATE) -> tuple[float, float]:
    """Where the middle of the gate's edge is when closed and when fully open."""
    back, front = depth_range(p)
    reach = _tan(g) * gate_half_w(p, g)
    return front + 0.5 + reach, back - 1.0 - reach


def build_loader(p: Params, g: dict = GATE):
    """The loader in its assembled position: x across, y up from the rim, z = depth."""
    import cadquery as cq
    H, st, et = g["loader_h"], g["side_t"], g["end_t"]
    gc = g["gate_t"] + g["groove_clear"]               # gate slot height
    back, front = depth_range(p)
    out, t = p.px + p.fit, p.hopper_t
    body = None
    for sg in (-1, 1):
        x = lambda v: sg * v
        groove_out = p.cx + g["groove"]
        flare = 6.0 + (out + t - p.cx - st)              # where the wall flares out to the lug, at 45 degrees
        pts = [(p.cx, gc), (p.cx, H), (p.cx + st, H), (p.cx + st, flare), (out + t, 6.0),
               (out + t, -p.tab_h), (out, -p.tab_h), (out, 0.0), (groove_out, 0.0), (groove_out, gc)]
        side = _prism([(x(a), b) for a, b in pts], -et, p.depth + et)
        body = side if body is None else body.union(side)
        for front_end in (False, True):
            hook, w0, w1 = p.hopper_return(sg, front_end)
            body = body.union(_prism(hook, w0, w1))
        body = body.union(_box(*p.hopper_lug(sg)))
    reach = p.cx + st
    body = body.union(_box(-reach, reach, gc, H, -et, back))                 # back wall, over the gate slot
    front_wall = _box(-reach, reach, 0.0, H, front, p.depth + et)
    closed, _ = gate_travel(p, g)
    pocket = _box(-(p.cx + g["groove"]), p.cx + g["groove"], -1.0, gc, front - 1.0,
                  closed + _tan(g) * gate_half_w(p, g) + g["groove_clear"])
    body = body.union(front_wall.cut(pocket))
    # nothing may hang inside the collar
    return body.cut(_box(-p.cx, p.cx, -60, 0, -60, p.depth + 60))


def build_gate(p: Params, edge: float | None = None, g: dict = GATE):
    """The gate with the middle of its leading edge at depth `edge` (default: closed)."""
    closed, _ = gate_travel(p, g)
    edge = closed if edge is None else edge
    hw, tan = gate_half_w(p, g), _tan(g)
    back_end = edge - (closed + g["end_t"] + g["handle_len"])          # closed: sticks out behind the loader
    import cadquery as cq
    outline = [(-hw, edge - tan * hw), (hw, edge + tan * hw), (hw, back_end), (-hw, back_end)]
    plate = cq.Workplane("XY").polyline([(x, -w) for x, w in outline]).close().extrude(g["gate_t"])
    plate = plate.rotate((0, 0, 0), (1, 0, 0), -90)                    # (x, -w) in XY, up z  ->  x, w, up y
    grip = _box(-hw, hw, 0.0, g["handle_h"], back_end, back_end + 3.0)
    return plate.union(grip)


def build_follower(p: Params, face: float, g: dict = GATE):
    """Paddle with its card face at depth `face`, pushing the cards back (towards smaller depth)."""
    from single_print_test import FOLLOWER
    f = FOLLOWER
    t, c = f["face_t"], f["clear"]
    wall_out = p.cx + g["side_t"] + f["wall_clear"]
    paddle = _box(-p.cx + c, p.cx - c, g["gate_t"] + g["groove_clear"] + 1.0, g["loader_h"] + f["saddle_t"],
                  face, face + t)
    y0 = g["loader_h"] + f["wall_clear"]
    saddle = _box(-wall_out - f["saddle_t"], wall_out + f["saddle_t"], y0, y0 + f["saddle_t"], face, face + f["saddle_d"])
    body = paddle.union(saddle)
    for sg in (-1, 1):
        a, b = sorted((sg * wall_out, sg * (wall_out + f["saddle_t"])))
        body = body.union(_box(a, b, y0 - f["lip_h"], y0 + f["saddle_t"], face, face + f["saddle_d"]))
    return body


def follower_travel(p: Params, g: dict = GATE) -> tuple[float, float]:
    """Card face: from 4 cards against the back wall to a full deck."""
    back, _ = depth_range(p)
    return back + 4 * p.card_pitch, back + p.deck_t + 0.5


# --- the same thing in the physics engine -----------------------------------
def sim_setup(p: Params = Params(), speed: float = 300.0, **conditions):
    """Params and Conditions that model this loader in physics_sim (the old hopper removed)."""
    from physics_sim import Conditions
    c = Conditions(gate_speed=speed, gate_t=GATE["gate_t"], loader_h=GATE["loader_h"],
                   loader_clear=p.throat_clear, loader_follower=True, gate_skew_deg=GATE["skew_deg"], **conditions)
    return replace(p, hopper_h=0.0), c


def _fullest_channel(args) -> tuple[int, int]:
    skew, seed, speed = args
    import random
    from collections import Counter
    import physics_sim
    p, c = sim_setup(speed=speed)
    r = physics_sim.Rig(p, conditions=replace(c, gate_skew_deg=skew)).drop(list(range(p.n_cards)), random.Random(seed))
    return max(Counter(r.lane.values()).values()), len(r.stuck) + len(r.escaped)


def overfill_scan(skew: float, seeds, speed: float = 400.0, workers: int = 4) -> list[tuple[int, int]]:
    """(most cards in any one channel, cards left) for each drop of a full deck."""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        return pool.map(_fullest_channel, [(skew, s, speed) for s in seeds])


# --- printing ---------------------------------------------------------------
def as_printed(name: str, solid):
    """loader: upside down, its top on the bed.  gate: flat, grip up.  follower: card face down."""
    if name == "loader":
        solid = solid.rotate((0, 0, 0), (1, 0, 0), -90)
    elif name == "gate":
        solid = solid.rotate((0, 0, 0), (1, 0, 0), 90)
    bb = solid.val().BoundingBox()
    return solid.translate((-bb.xmin, -bb.ymin, -bb.zmin))


def parts(p: Params = Params()) -> dict:
    back, _ = depth_range(p)
    return {"loader": build_loader(p), "gate": build_gate(p), "follower": build_follower(p, back + p.deck_t + 0.5)}


def export(out_dir: str = "out_gate_loader", p: Params = Params()) -> None:
    import os
    import cadquery as cq
    os.makedirs(out_dir, exist_ok=True)
    for name, solid in parts(p).items():
        part = as_printed(name, solid)
        cq.exporters.export(part, os.path.join(out_dir, f"{name}.stl"), tolerance=0.02)
        cq.exporters.export(part, os.path.join(out_dir, f"{name}.step"))


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "out_gate_loader"
    export(out)
    print(f"exported loader, gate and follower to {out}/")
