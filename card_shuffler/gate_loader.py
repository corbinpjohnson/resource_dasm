"""A gated loader: hold any handful of cards upright, then let it down in one pull.

Three printed parts, in two fits:

* fit "one":   slips over the 40 mm hopper of the one-piece print
               (single_print_test.py).  Nothing is cut or reprinted.
* fit "full":  takes the place of the hopper on the 40-part machine.

LOADER    a box with no floor and a slot through its foot, front to back.
GATE      a 2 mm plate that slides in that slot: the floor.
FOLLOWER  a paddle on a saddle over the side walls.

Use: push the gate in until its rib meets the back wall.  Drop the cards in;
they land on the gate, not on the blades.  Slide the follower up against them
so they stand against the back wall.  Pull the gate out of the back BRISKLY,
in about a quarter of a second.  Its edge lets the cards down front to back.

What the physics engine showed (tests: TestTheGatedLoader):

* Loose cards jam because they lean: beyond about 8 degrees they wedge
  between the blades.  Hence gate and follower.
* The back wall stands 12 mm in from the back of the comb.  5 mm further back,
  the last cards went down the end channels, whose blade tips are lowest, and
  8 to 11 of them could wedge on a ramp.
* Pulled slowly (50 mm/s) the end of the deck topples into the space the
  others have left.
* What did NOT help: a guide chute moving with the gate (jammed everything),
  dividers under the gate, and stops at the ramps' top ends.

Usage:  python gate_loader.py [out_dir]     (default: out_gate_loader)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from shuffler_design import Params, _box, _prism


@dataclass(frozen=True)
class Fit:
    name: str
    machine: Params
    base: float          # height of the surface the gate slides on, above the rim
    front: float         # inside face of the front wall
    outer: float         # outside of the loader's side walls
    groove_out: float    # the gate's slot reaches this far from the centre
    back: float = 12.0   # inside face of the back wall: keeps the deck off the end channels
    wall_h: float = 80.0
    end_t: float = 2.4
    gate_t: float = 2.0
    slot: float = 2.5    # height of the gate's slot
    skew_deg: float = 4.0
    paddle_t: float = 3.0

    @property
    def gate_half(self) -> float:
        return self.groove_out - 0.4

    @property
    def reach(self) -> float:
        """How far the corners of the skewed edge run ahead of and behind its middle."""
        return math.tan(math.radians(self.skew_deg)) * self.gate_half

    @property
    def closed(self) -> float:
        return self.front + 0.5 + self.reach

    @property
    def opened(self) -> float:
        return self.back - 1.0 - self.reach

    @property
    def capacity(self) -> int:
        """Cards that fit between the back wall and the follower."""
        return int((self.front - self.paddle_t - self.back - 0.2) / self.machine.card_pitch)


def full_fit(p: Params = Params()) -> Fit:
    return Fit("full", p, base=0.0, front=85.5, outer=p.cx + 8.0, groove_out=p.cx + 5.5)


def one_piece_fit(p: Params | None = None) -> Fit:
    from single_print_test import SINGLE_04
    p = p or SINGLE_04
    hopper_out = p.cx + p.hopper_t
    return Fit("one", p, base=p.hopper_h, front=(p.depth + p.throat) / 2,
               outer=hopper_out + 3.3, groove_out=hopper_out + 0.1)


def build_loader(f: Fit):
    p, slot, top = f.machine, f.base + f.slot, f.base + f.wall_h
    w0, w1 = -f.end_t, p.depth + f.end_t
    body = None
    for sg in (-1, 1):
        if f.name == "full":            # stands on the collar and hooks over the tower, like the old hopper
            out, t = p.px + p.fit, p.hopper_t
            pts = [(p.cx, slot), (p.cx, top), (f.outer, top), (f.outer, 6.0 + out + t - f.outer), (out + t, 6.0),
                   (out + t, -p.tab_h), (out, -p.tab_h), (out, 0.0), (f.groove_out, 0.0), (f.groove_out, slot)]
            side = _prism([(sg * x, z) for x, z in pts], w0, w1).union(_box(*p.hopper_lug(sg)))
            for front in (False, True):
                hook, a, b = p.hopper_return(sg, front)
                side = side.union(_prism([(x, z) for x, z in hook], a, b))
        else:                           # legs outside the hopper stand on the rim; lips stop it sliding off
            foot = 2.9                  # the fan lifts the four corners of the print's rim this much: stand on them
            leg = p.cx + p.hopper_t + 0.3
            pts = [(p.cx, slot), (p.cx, top), (f.outer, top), (f.outer, foot), (leg, foot), (leg, slot)]
            lip = [(f.outer, f.base - 1.0), (leg, f.base - 1.0), (leg - 4.7, f.base - 5.7), (leg - 4.7, foot), (f.outer, foot)]
            a, b = w0 - 0.3, w1 + 0.3
            side = _prism([(sg * x, z) for x, z in pts], a - 3.0, b + 3.0)
            for u, v in ((a - 3.0, a), (b, b + 3.0)):
                side = side.union(_prism([(sg * x, z) for x, z in lip], u, v))
        body = side if body is None else body.union(side)
    for u, v in ((w0, f.back), (f.front, w1)):                     # end walls, over the slot
        body = body.union(_box(-f.outer, f.outer, slot, top, u, v))
    if f.name == "full":
        body = body.cut(_box(-p.cx, p.cx, -60, 0, -60, p.depth + 60))
    return body


def build_gate(f: Fit, edge: float | None = None):
    """The gate, the middle of its edge at depth `edge` (default: closed)."""
    import cadquery as cq
    edge = f.closed if edge is None else edge
    hw = f.gate_half
    shift = edge - f.closed
    rear = -f.end_t - 30.0 + shift
    outline = [(-hw, edge - f.reach), (hw, edge + f.reach), (hw, rear), (-hw, rear)]
    plate = (cq.Workplane("XY").polyline([(x, -w) for x, w in outline]).close().extrude(f.gate_t)
             .rotate((0, 0, 0), (1, 0, 0), -90))
    grip = _box(-hw, hw, 0.0, 14.0, rear, rear + 3.0)
    stop_w = (-f.end_t if f.name == "full" else -f.end_t - 3.3) - 0.3 + shift
    stop = _box(-hw, hw, 0.0, 5.0, stop_w - 2.0, stop_w)           # rib that meets the loader when closed
    return plate.union(grip).union(stop).translate((0, f.base, 0))


def build_follower(f: Fit, face: float):
    """Paddle with its card face at depth `face`; the cards are behind it."""
    p, top = f.machine, f.base + f.wall_h
    wall = f.outer + 0.5
    y0 = top + 0.5
    body = _box(-p.cx + 0.6, p.cx - 0.6, f.base + f.slot + 1.0, y0 + 3.0, face, face + f.paddle_t)
    body = body.union(_box(-wall - 3.0, wall + 3.0, y0, y0 + 3.0, face, face + 24.0))
    for sg in (-1, 1):
        a, b = sorted((sg * wall, sg * (wall + 3.0)))
        body = body.union(_box(a, b, y0 - 12.0, y0 + 3.0, face, face + 24.0))
    return body


def follower_travel(f: Fit) -> tuple[float, float]:
    return f.back + 4 * f.machine.card_pitch, f.front - f.paddle_t


# --- the same thing in the physics engine -----------------------------------
def sim_setup(f: Fit, speed: float = 400.0, **conditions):
    from physics_sim import Conditions
    p = replace(f.machine, hopper_h=0.0) if f.name == "full" else f.machine
    settings = dict(gate_speed=speed, gate_t=f.gate_t, loader_h=f.wall_h, loader_back=f.back,
                    loader_follower=True, gate_skew_deg=f.skew_deg)
    return p, Conditions(**{**settings, **conditions})


def _varied_drop(args) -> int:
    import random
    from physics_sim import Rig
    f, n, seed, overrides = args
    rng = random.Random(1000 + seed)
    settings = {"speed": 400.0, **overrides}
    settings["speed"] *= rng.uniform(0.6, 1.6)
    p, c = sim_setup(f, card_t=rng.uniform(0.55, 0.65), **settings)
    r = Rig(p, n_cards=n, conditions=c).drop(list(range(n)), random.Random(seed), offset=rng.uniform(0.1, 1.0))
    return len(r.stuck) + len(r.escaped)


def varied_drops(f: Fit, n: int, seeds, workers: int = 4, **overrides) -> list[int]:
    """Cards left after each drop, with a different sleeve thickness, deck position and pull speed every time."""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        return pool.map(_varied_drop, [(f, n, s, overrides) for s in seeds], chunksize=1)


# --- printing ---------------------------------------------------------------
def parts(f: Fit) -> dict:
    return {"loader": build_loader(f), "gate": build_gate(f), "follower": build_follower(f, follower_travel(f)[1])}


def as_printed(name: str, solid):
    """loader: upside down.  gate: flat, grip up.  follower: card face down.  No supports."""
    if name == "loader":
        solid = solid.rotate((0, 0, 0), (1, 0, 0), -90)
    elif name == "gate":
        solid = solid.rotate((0, 0, 0), (1, 0, 0), 90)
    bb = solid.val().BoundingBox()
    return solid.translate((-bb.xmin, -bb.ymin, -bb.zmin))


def export(out_dir: str = "out_gate_loader") -> None:
    import os
    import cadquery as cq
    for f, sub in ((one_piece_fit(), "one_piece"), (full_fit(), "full_machine")):
        d = os.path.join(out_dir, sub)
        os.makedirs(d, exist_ok=True)
        for name, solid in parts(f).items():
            for ext in ("stl", "step"):
                cq.exporters.export(as_printed(name, solid), os.path.join(d, f"{name}.{ext}"),
                                    **({"tolerance": 0.02} if ext == "stl" else {}))


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "out_gate_loader"
    export(out)
    print(f"exported both fits to {out}/")
