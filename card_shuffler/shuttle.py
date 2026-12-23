"""The shuttle shuffler: the deck lies flat, and a slider takes three cards at a time off the bottom.

A different machine from the comb, not an add-on to it.  Five kinds of printed part, six pieces:

BODY     a table with a tray under each end, open below: lift it off the two piles.
END      (two) the far end of each tray, separate only so that everything fits the bed.
SLIDER   a plate with a card-shaped window, a few cards deep.
TOWER    holds the deck square above the slider.  Its end walls stop GAP above
         the slider, so only what is in the window can leave.
WEIGHT   lies on the deck.

Use: put the deck in the tower and the weight on top.  Pull the slider out to one
side until it stops, push it back until it clicks, then left or right again as you
please.  Each stroke drops about three cards in that side's tray.

What the physics engine taught (shuttle_sim.py; tests: TestTheShuttle...):

* The cards must stay level until they are out from under the tower.  If the floor
  ends too soon, the packet tips over its edge, its tail rises, and it wedges.
  Hence floor_x and the weight.
* The tray must reach past the window's far edge.  After a fast stroke the top card
  coasts on, and with a short tray its nose lands on the end wall and blocks the slider.
* The gap must be thinner than a card, or the next card is dragged half out.
* The window's edges want a small STEEP bevel.  Grippy cards climb a shallow one.
* The window must be much longer than the card.  Coming back, the slider drags the
  bottom card against the end wall; a sleeve's thin welded edge slips under it, and
  with a short window that edge is left lying on the slider and never drops in.

Frame: x along the stroke, y across it, z up; z = 0 is the table the slider runs on.

Usage:  python shuttle.py [out_dir]     (default: out_shuttle)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Shuttle:
    # the card lies with its short side along the stroke, so the slider pushes its long edge
    card_x: float = 67.0
    card_y: float = 92.0
    # --- slider -----------------------------------------------------------
    depth: float = 1.65            # thickness of the slider = depth of its window: eleven 0.15 mm layers
    chamfer: float = 0.6           # the window's end edges are bevelled this far down ...
    chamfer_run: float = 0.4       # ... at this run per rise
    window_x: float = 81.0         # long: a thin welded edge can be dragged 3 mm under the end walls
    window_y: float = 94.5
    cover: float = 30.0            # at the end of a stroke the slider still reaches this far past the centre
    strip: float = 9.0             # width of the slider either side of the window
    # --- tower ------------------------------------------------------------
    tower_x: float = 69.0
    tower_y: float = 94.0
    tower_h: float = 82.0
    gap: float = 0.35              # between the slider and the tower's end walls; 0.30 to 0.40 will do
    wall: float = 2.4
    # --- weight on the deck -------------------------------------------------
    weight_g: float = 100.0        # 0 = none
    weight_t: float = 14.0
    # --- body ---------------------------------------------------------------
    floor_x: float = 52.0          # the table under the slider ends here, and the tray begins
    floor_t: float = 6.0
    tray_out: float = 136.0        # and ends here: past the window's far edge, so a card that coasts on still lands in it
    body_x: float = 124.9          # half length of the body, which has to fit the bed: the rest is two clip-on ends
    tray_d: float = 78.0           # deep enough that a slowly pushed packet cannot stand on a tall pile and lean on the
                                   # table; much deeper and it has time to turn face down
    # --- fits ---------------------------------------------------------------
    clear: float = 0.3             # sliding fit, each side
    detent: float = 0.6            # height of the bumps that click at the centre

    @property
    def tower_bottom(self) -> float:
        """The opening: what is lower than this can leave."""
        return self.depth + self.gap

    @property
    def stroke(self) -> float:
        """Centre to stop: the window is then wholly past the edge of the table."""
        return self.floor_x + self.window_x / 2 + 1.5

    @property
    def plate_len(self) -> float:
        """Each end of the slider: still holds up the deck at the end of a stroke."""
        return self.stroke + self.cover - self.window_x / 2

    @property
    def slider_half_x(self) -> float:
        return self.window_x / 2 + self.plate_len

    @property
    def slider_half_y(self) -> float:
        return self.window_y / 2 + self.strip

    @property
    def half_y(self) -> float:
        """Outside of the rails and of the table."""
        return self.slider_half_y + self.clear + 7.5

    @property
    def peg_y(self) -> float:
        return self.half_y - 3.7


PEG_IN, PEG_W, PEG_X = 1.7, 3.0, 35.0       # the stop pegs on the rails: reach, width, position


def _box(x0, x1, y0, y1, z0, z1):
    import cadquery as cq
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def _prism_y(xz, y0, y1):
    """An (x, z) outline extruded from y0 to y1."""
    import cadquery as cq
    return cq.Workplane("XZ").polyline(xz).close().extrude(-(y1 - y0)).translate((0, y0, 0))


def _prism_x(yz, x0, x1):
    import cadquery as cq
    return cq.Workplane("YZ").polyline(yz).close().extrude(x1 - x0).translate((x0, 0, 0))


def _both_ways(solid):
    """The part and its copy turned half round: every part here is the same from either end."""
    return solid.union(solid.rotate((0, 0, 0), (0, 0, 1), 180))


def build_slider(s: Shuttle = Shuttle()):
    X, Y, w, d = s.slider_half_x, s.slider_half_y, s.window_x / 2, s.depth
    run = s.chamfer * s.chamfer_run
    body = _box(-X, X, -Y, Y, 0, d)
    body = body.cut(_prism_y([(-w, -1), (w, -1), (w, d - s.chamfer), (w + run, d), (w + run, d + 1), (-w - run, d + 1),
                              (-w - run, d), (-w, d - s.chamfer)], -s.window_y / 2, s.window_y / 2))
    for sg in (-1, 1):                                          # finger holes
        body = body.cut(_box(sg * 110 - 9, sg * 110 + 9, -14, 14, -1, d + 1).edges("|Z").fillet(8.9))
    # a groove in each long edge for the peg: it ends where the slider must stop
    groove = Y - 2.0
    stop = PEG_X - s.stroke - PEG_W / 2 - 0.2
    cut = _box(stop, X + 1, groove, Y + 1, -1, d + 1)
    # ... and a springy finger beside it with two bumps that click either side of the peg
    cut = cut.union(_box(PEG_X - 6, PEG_X + 22, groove - 3.0, groove - 2.0, -1, d + 1)).union(
        _box(PEG_X - 6, PEG_X - 5, groove - 3.0, groove + 1, -1, d + 1))
    bumps = None
    for sg in (-1, 1):
        a, b, c = (PEG_X + sg * (PEG_W / 2 + k) for k in (0.2, 1.4, 2.6))
        import cadquery as cq
        bump = cq.Workplane("XY").polyline([(a, groove - 0.5), (b, groove - 0.5), (c, groove - 0.5), (c, groove),
                                            (b, groove + s.detent + 0.3), (a, groove)]).close().extrude(d)
        bumps = bump if bumps is None else bumps.union(bump)
    for turn in (0, 180):
        body = body.cut(cut.rotate((0, 0, 0), (0, 0, 1), turn)).union(bumps.rotate((0, 0, 0), (0, 0, 1), turn))
    return body


def build_tower(s: Shuttle = Shuttle()):
    x, y, w, b = s.tower_x / 2, s.tower_y / 2, s.wall, s.tower_bottom
    top = b + s.tower_h
    t = _box(-x - w, x + w, -y - w, y + w, b, top).cut(_box(-x, x, -y, y, b - 1, top + 1))
    for sg in (-1, 1):                                          # slots for the weight's tabs
        t = t.cut(_box(-6, 6, *sorted((sg * (y - 1), sg * (y + w + 1))), b + 6, top + 1))
    inner, out = s.slider_half_y + s.clear, s.half_y
    side = _prism_x([(y + 0.5, b), (inner, b), (inner, 0), (out, 0), (out, b + 4), (y + w, b + 4 + out - y - w), (y + 0.5, b + 4)],
                    -x - w, -7).union(_prism_x([(y + 0.5, b), (inner, b), (inner, 0), (out, 0), (out, b + 4), (y + w, b + 4 + out - y - w),
                                                (y + 0.5, b + 4)], 7, x + w))
    side = side.union(_box(-x - w, x + w, y + 0.5, out, b, b + 4)).union(_box(-x - w, x + w, inner, out, 0, b + 0.1))
    side = side.union(_box(PEG_X - PEG_W / 2, PEG_X + PEG_W / 2, inner - PEG_IN, inner + 1, 0, b + 0.1))
    import cadquery as cq
    for px in (-32, 32):                                        # pegs into the body
        side = side.union(cq.Workplane("XY").center(px, s.peg_y).circle(2.9).extrude(-(s.floor_t - 1.0)))
    return t.union(_both_ways(side))


def build_weight(s: Shuttle = Shuttle()):
    x, y = s.card_x / 2 - 0.5, s.card_y / 2 - 0.5
    z = s.tower_bottom + 0.1                                    # lowest it goes: just above the slider
    w = _box(-x, x, -y, y, z, z + s.weight_t)
    return w.union(_box(-5.5, 5.5, -s.tower_y / 2 - s.wall, s.tower_y / 2 + s.wall, s.tower_bottom + 6, z + s.weight_t))


def _tongue(s: Shuttle, grow: float = 0.0):
    """Holds an end on the body's side walls.  Its sloping side lets it print without support."""
    import cadquery as cq
    y, w = s.tower_y / 2, s.wall
    pts = [(108 - grow, y + 0.2 - 2 * grow), (111 + grow, y + 0.2 - 2 * grow), (111 + grow + w + 0.3 + 2 * grow, y + w + 0.5), (108 - grow, y + w + 0.5)]
    return cq.Workplane("XY").polyline(pts).close().extrude(-60 if grow else -58).translate((0, 0, 1 if grow else -0.4))


def build_body(s: Shuttle = Shuttle()):
    import cadquery as cq
    y, w, D = s.tower_y / 2, s.wall, s.tray_d
    b = _box(-s.floor_x, s.floor_x, -s.half_y, s.half_y, -s.floor_t, 0)
    side = _box(-s.body_x, s.body_x, y, y + w, -D, 0)
    for turn in (_tongue(s, 0.15), _tongue(s, 0.15).mirror("YZ")):
        side = side.cut(turn)
    b = b.union(_both_ways(side))
    b = b.union(_both_ways(_box(s.floor_x - 3, s.floor_x, -y - w, y + w, -D, 0)))
    b = b.cut(_box(-s.floor_x + 12, s.floor_x - 12, -200, 200, -D - 1, -s.floor_t - 10))   # save plastic
    holes = cq.Workplane("XY").pushPoints([(px, sy * s.peg_y) for px in (-32, 32) for sy in (-1, 1)]).circle(3.05).extrude(-50)
    return b.cut(holes)


def build_end(s: Shuttle = Shuttle()):
    """The far end of a tray (right-hand one shown; both are alike).  Drops into the body from above."""
    y, w, D, x = s.tower_y / 2, s.wall, s.tray_d, s.body_x
    e = _box(s.tray_out, s.tray_out + w, -y - 2 * w - 0.3, y + 2 * w + 0.3, -D, -0.4)
    e = e.cut(_box(0, 200, -25, 25, -D - 1, -12))               # to see and reach the pile
    arm = _box(105, s.tray_out + 0.1, y + w + 0.3, y + 2 * w + 0.3, -D, -0.4)
    arm = arm.union(_box(x + 0.3, s.tray_out + 0.1, y, y + w + 0.4, -D, -0.4)).union(_tongue(s))
    return e.union(arm).union(arm.mirror("XZ"))


def parts(s: Shuttle = Shuttle()) -> dict:
    return {"body": build_body(s), "slider": build_slider(s), "tower": build_tower(s), "weight": build_weight(s),
            "end": build_end(s)}


def as_printed(name: str, solid):
    """Flat on the bed, without supports."""
    if name in ("body", "tower", "weight"):
        solid = solid.rotate((0, 0, 0), (1, 0, 0), 180)
    if name == "end":
        solid = solid.rotate((0, 0, 0), (0, 1, 0), 90)
    bb = solid.val().BoundingBox()
    return solid.translate((-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin))


def export(out_dir: str = "out_shuttle") -> None:
    import cadquery as cq
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, solid in parts().items():
        solid = as_printed(name, solid)
        cq.exporters.export(solid, str(out / f"{name}.stl"), tolerance=0.02, angularTolerance=0.2)
        cq.exporters.export(solid, str(out / f"{name}.step"))


if __name__ == "__main__":
    export(*sys.argv[1:2])
