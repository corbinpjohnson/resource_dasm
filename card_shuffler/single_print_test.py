"""A one-piece test print for a full sleeved deck (80 to 100 cards).

The full machine is 40 parts, because its comb is made of slices printed flat.
This is the same comb printed as ONE part, standing up:

* 18 channels with the same fan, spacing, chevron of blade tips, collar and
  alternating left/right ramps, so it takes 80 to 100 sleeved cards;
* front and back walls with wide feet, so it stands on its own;
* no bins: cards slide out of both sides onto the table, in two piles;
* a short 40 mm hopper (a full one would make the part too tall for a 250 mm
  printer): hold the deck by its edges, lower it into the hopper until it is
  just above the blades, and let go.

The one compromise: a blade printed standing up is a vertical wall, which
cannot be thinner than one nozzle line.  Print it with a 0.25 mm nozzle: the
blade tips are then one 0.27 mm line (the full machine has a 0.15 mm film)
and three lines (0.81 mm) from 60 mm down.  The blade gaps are kept the same
at the tip.  Simulated, this part then behaves like the full comb: 100
rounded-edge cards clean in 16 drops of 16, sleeve-seam edges leaving cards
in every drop, and rocking clearing them in 14 of 16.

With a 0.4 mm nozzle (``--nozzle 0.4``) the tips are 0.42 mm and stiffer, and
the test is harsher than the real machine: 100 rounded-edge cards were clean
in only 7 drops of 16.

Print it standing up, as exported: no supports.  Every overhang is a 46 degree
ramp or blade edge, and every slice starts on the bed.

Usage:  python single_print_test.py [out_dir] [--nozzle 0.4]   (default: out_single_print, 0.25 mm)
"""

from __future__ import annotations

from dataclasses import replace

from shuffler_design import Params, _box, _place, _prism, build_slice

# One extrusion line for the tips, more below the film; gaps kept as in the
# real comb at the tip (4.95 mm spacing).
SHORT_HOPPER = dict(hopper_h=40.0, throat_h=20.0, finger_slot=0.0)   # its side walls are solid
SINGLE = replace(Params(), tip_land=0.27, layer_h=0.27, blade_t=0.81, channel_w=4.14, **SHORT_HOPPER)
SINGLE_04 = replace(Params(), tip_land=0.42, layer_h=0.42, blade_t=0.84, channel_w=4.11, **SHORT_HOPPER)

FOOT = 90.0          # feet reach this far either side, mm
FOOT_RISE = 75.0     # height over which a foot narrows to the tower


def bed_z(p: Params) -> float:
    """Height of the print bed in the model frame.

    The fan tilts the outer slices, which lifts their lowest corners up to
    about 4 mm; the whole part is trimmed flat 4 mm above the lowest point so
    that every slice starts on the bed.
    """
    return p.z_lo - p.rib_d + 4.0


def end_plate(p: Params, front: bool):
    """Front or back wall with its feet, lying on the outermost fan plane."""
    zb = bed_z(p) - 12.0                      # reaches below the bed; trimmed later
    px = p.px
    pts = [(-px, 0.0), (px, 0.0), (px, zb + FOOT_RISE), (FOOT, zb),
           (-FOOT, zb), (-px, zb + FOOT_RISE)]
    plate = _place(p, _prism(pts, 0.0, p.plate_t), p.n_channels - p.n_channels // 2)
    return plate if front else plate.mirror("XY", (0, 0, p.depth / 2))


def hopper(p: Params):
    """A short hopper standing on the rim: side walls, and front/back walls with a throat at the top.

    The step in to the throat has a 45 degree underside so it prints standing up.
    """
    import cadquery as cq
    t, h, lo = p.hopper_t, p.hopper_h, p.hopper_h - p.throat_h
    inset = (p.depth - p.throat) / 2
    tube = p.tube_inset
    body = None
    for sg in (-1, 1):
        a, b = sorted((sg * p.cx, sg * (p.cx + t)))
        side = _box(a, b, 0.0, h, -t, p.depth + t)
        body = side if body is None else body.union(side)
    back = [(-t, 0.0), (tube, 0.0), (tube, lo), (inset, lo + (inset - tube)), (inset, h), (-t, h)]
    for front in (False, True):
        pts = [(p.depth - w, z) for w, z in back] if front else back
        wall = (cq.Workplane("YZ").workplane(offset=-p.cx - t)
                .polyline([(z, w) for w, z in pts]).close().extrude(2 * (p.cx + t)))
        body = body.union(wall)
    return body


# --- the follower: keeps a handful of any size upright ----------------------
# A small packet in the 76 mm throat leans over before it falls, and a card
# leaning more than about 8 degrees wedges between the blades.  The follower
# is a paddle hanging in the hopper from a saddle on the side walls: slide it
# up against the cards and they stand upright between it and the front wall.
FOLLOWER = dict(
    face_t=3.0,        # paddle thickness
    clear=0.6,         # paddle to side wall, each side
    low=2.0,           # paddle bottom above the rim
    top=75.0,          # paddle top above the rim: steadies the upper half of the cards
    saddle_d=24.0,     # saddle length front to back: stops the paddle tipping
    saddle_t=3.0,      # saddle and lip thickness
    lip_h=12.0,        # lips reach this far down the outside of the side walls
    wall_clear=0.5,    # saddle and lips to the side walls
)


def follower(p: Params, face_z: float, f: dict = FOLLOWER):
    """The follower with its card face at depth face_z, cards in front of it (towards +z)."""
    t, c = f["face_t"], f["clear"]
    wall_out = p.cx + p.hopper_t + f["wall_clear"]
    back = face_z - f["saddle_d"]
    paddle = _box(-p.cx + c, p.cx - c, f["low"], f["top"], face_z - t, face_z)
    y0 = p.hopper_h + f["wall_clear"]
    saddle = _box(-wall_out - f["saddle_t"], wall_out + f["saddle_t"], y0, y0 + f["saddle_t"], back, face_z)
    body = paddle.union(saddle)
    for sg in (-1, 1):
        a, b = sorted((sg * wall_out, sg * (wall_out + f["saddle_t"])))
        body = body.union(_box(a, b, y0 - f["lip_h"], y0 + f["saddle_t"], back, face_z))
    return body


def follower_travel(p: Params, f: dict = FOLLOWER) -> tuple[float, float]:
    """Range of the card face: from a full deck against the back throat wall to 4 cards against the front."""
    inset = (p.depth - p.throat) / 2
    return inset + f["face_t"], p.depth - inset - 4 * p.card_pitch


def follower_as_printed(p: Params, f: dict = FOLLOWER):
    """Card face down on the bed: the saddle and lips stand up from it, no overhangs."""
    solid = follower(p, 0.0, f).rotate((0, 0, 0), (0, 1, 0), 180)
    bb = solid.val().BoundingBox()
    return solid.translate((-bb.xmin, -bb.ymin, -bb.zmin))


def build_single(p: Params = SINGLE):
    """The whole test as one solid, in the model frame (x across, y up, z = depth)."""
    body = None
    for i in range(p.n_channels):
        s = build_slice(p, i)
        body = s if body is None else body.union(s)
    for front in (True, False):
        body = body.union(end_plate(p, front))
    if p.hopper_h > 0:
        body = body.union(hopper(p))
    zb = bed_z(p)
    return body.cut(_box(-400, 400, zb - 100, zb, -300, 400))


def as_printed(solid):
    """Standing up on the bed: model y (up) becomes print z."""
    solid = solid.rotate((0, 0, 0), (1, 0, 0), 90)
    bb = solid.val().BoundingBox()
    return solid.translate((-bb.xmin, -bb.ymin, -bb.zmin))


def export(out_dir: str, p: Params = SINGLE) -> None:
    import os
    import cadquery as cq
    os.makedirs(out_dir, exist_ok=True)
    part = as_printed(build_single(p))
    cq.exporters.export(part, os.path.join(out_dir, "single_print_test.stl"), tolerance=0.02)
    cq.exporters.export(part, os.path.join(out_dir, "single_print_test.step"))
    paddle = follower_as_printed(p)
    cq.exporters.export(paddle, os.path.join(out_dir, "follower.stl"), tolerance=0.02)
    cq.exporters.export(paddle, os.path.join(out_dir, "follower.step"))


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    p = SINGLE_04 if "--nozzle" in sys.argv and sys.argv[sys.argv.index("--nozzle") + 1] == "0.4" else SINGLE
    args = [a for a in args if a != "0.4"]
    out = args[0] if args else "out_single_print"
    export(out, p)
    print(f"exported to {out}/ for a {0.25 if p is SINGLE else 0.4} mm nozzle")
