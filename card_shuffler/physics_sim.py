"""Rigid-body test of the shuffler in MuJoCo.

Builds the machine's card-facing surfaces straight from `Params` (blades with
tapered tips, ramps, collar walls, end walls, bin floors, stops), drops a deck
of thin rigid cards into it and reports where every card ends up.

What this can and cannot tell you:

* It tests the geometry: does a deck split on the chevron, does a packet tip
  over and slide out, do the bins hold the cards, does anything wedge.
* Cards are rigid 0.6 mm plates.  Real sleeved cards bend, trap air and have
  soft edges, so this is harsher on jams and blind to anything that depends
  on flex.  Friction values are guesses.

MuJoCo frame: X = x, Y = depth (w), Z = up.  Built in mm, emitted in metres.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

import numpy as np

from shuffler_design import Params, wall_faces

MM = 1e-3
CARD_T = 0.6          # rigid thickness of one sleeved card
CARD_MASS = 0.0023    # kg


# --------------------------------------------------------------- geometry
def _box(x0, x1, w0, w1, z0, z1) -> str:
    c = ((x0 + x1) / 2 * MM, (w0 + w1) / 2 * MM, (z0 + z1) / 2 * MM)
    h = (abs(x1 - x0) / 2 * MM, abs(w1 - w0) / 2 * MM, abs(z1 - z0) / 2 * MM)
    return f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{h[0]} {h[1]} {h[2]}"/>'


def _bin_box(p: Params, side: str, s0, s1, n0, n1, w0, w1) -> str:
    """Box aligned with a bin floor (s along the slope, n square to it)."""
    cx, cz = p.bin_pt((s0 + s1) / 2, (n0 + n1) / 2, side)
    c, s = math.cos(math.radians(p.ramp_deg)), math.sin(math.radians(p.ramp_deg))
    axes = f"{-c} 0 {-s} 0 -1 0" if side == "L" else f"{c} 0 {-s} 0 1 0"
    return (f'<geom type="box" pos="{cx * MM} {(w0 + w1) / 2 * MM} {cz * MM}" xyaxes="{axes}" '
            f'size="{(s1 - s0) / 2 * MM} {(w1 - w0) / 2 * MM} {(n1 - n0) / 2 * MM}"/>')


def _bin_hull(p: Params, meshes: "_Meshes", side: str, s0, s1, n0, n1, w0, w1) -> str:
    """Like _bin_box, but the floor also falls towards the back by bin_cant_deg."""
    if p.bin_cant_deg <= 0:
        return _bin_box(p, side, s0, s1, n0, n1, w0, w1)
    k = math.tan(math.radians(p.bin_cant_deg))
    pts = []
    for s in (s0, s1):
        for n in (n0, n1):
            for w in (w0, w1):
                x, z = p.bin_pt(s, n - (w1 - w) * k, side)
                pts.append((x, w, z))
    return meshes.hull(pts)


class _Meshes:
    def __init__(self):
        self.assets: list[str] = []

    def hull(self, verts) -> str:
        """Geom that is the convex hull of points given as (x, w, z) in mm."""
        name = f"m{len(self.assets)}"
        flat = " ".join(f"{v * MM:.7f}" for pt in verts for v in pt)
        self.assets.append(f'<mesh name="{name}" vertex="{flat}"/>')
        return f'<geom type="mesh" mesh="{name}"/>'

    def prism(self, pts_xz, w0, w1) -> str:
        return self.hull([(x, w, z) for x, z in pts_xz for w in (w0, w1)])


def _placed(p: Params, geoms: list[str], steps: float) -> str:
    """Move geoms built at the centre plane out to their place: `steps` blade spacings from the centre.

    Parallel comb: a plain shift.  Fan comb: a rotation about the hinge line above the rim.
    """
    c = p.depth / 2
    if p.fan_R > 0:
        th = steps * p.fan_delta
        py, pz = c * MM, p.fan_R * MM
        ry, rz = py * math.cos(th) - pz * math.sin(th), py * math.sin(th) + pz * math.cos(th)
        return (f'<body pos="0 {py - ry} {pz - rz}" quat="{math.cos(th / 2)} {math.sin(th / 2)} 0 0">'
                + "".join(geoms) + "</body>")
    return f'<body pos="0 {steps * p.pitch * MM} 0">' + "".join(geoms) + "</body>"


def _blade_geoms(p: Params, meshes: _Meshes, W, top, blade_E: float, steps: bool) -> list[str]:
    """One blade, flat back on the plane w = 0 of the local frame `W`."""
    g: list[str] = []
    bottom = p.z_lo - p.rib_d
    wb = p.blade_t
    full = p.film_h + p.bevel_h           # depth below the top edge where the blade is full thickness
    base = max(min(z for _, z in top) - full, bottom + 1)
    g.append(_box(-p.bx, p.bx, W(0), W(wb), bottom, base))
    # The taper runs the full width of the blade, ears included, so its face is flush.
    edge = [(-p.px, top[0][1]), *top, (p.px, top[-1][1])]
    t_at = lambda z_top, z: p.tip_land + (wb - p.tip_land) * min(1.0, (z_top - z) / full)
    # With blade_E > 0 the thinnest part of each blade (down to where it gains
    # its second layer) is a separate flap on a sprung hinge: a printed
    # one-layer tip is a film, not a rigid knife.
    n_terr = max(1, round((wb - p.tip_land) / p.layer_h))     # one terrace per printed layer
    if p.film_h > 0:
        # a long film of tip_land first, then one terrace per layer over bevel_h
        bounds = [0.0] + [p.taper_depth(k) for k in range(1, n_terr + 1)]
        film = 1
    else:
        step = full / n_terr                                  # height of each terrace
        bounds = [k * step for k in range(n_terr + 1)]
        film = max(1, round(p.tip_land / p.layer_h))          # terraces thinner than two tip thicknesses flex
    flap_len = bounds[film] if blade_E > 0 else 0.0
    flap: list[str] = []
    for (xa, za), (xb, zb) in zip(edge, edge[1:]):
        lo_a, lo_b = max(za - full, base), max(zb - full, base)
        hinged = flap_len > 0 and abs(xa) <= p.cx + 1e-9 and abs(xb) <= p.cx + 1e-9
        if steps:
            # As printed: the blade gains one 0.2 mm layer at a time, leaving
            # a small ledge on one face at each step.
            for k in range(n_terr):
                t = p.tip_land + k * p.layer_h
                if max(za, zb) - bounds[k] <= base + 0.05:
                    break                                     # the rest of the taper is below the blade
                pts = [(xx, W(w), max(zz - d, base)) for w in (0, t)
                       for d in (bounds[k], bounds[k + 1]) for xx, zz in ((xa, za), (xb, zb))]
                if len({round(q[2], 3) for q in pts}) < 2:
                    continue
                (flap if hinged and k < film else g).append(meshes.hull(pts))
            if min(lo_a, lo_b) > base + 0.5:
                g.append(meshes.hull([(xx, W(w), zz) for w in (0, wb)
                                      for xx, zz in ((xa, lo_a), (xb, lo_b), (xa, base), (xb, base))]))
            continue
        ca, cb = (za - flap_len, zb - flap_len) if hinged else (za, zb)      # top of the rigid part
        g.append(meshes.hull([(xx, W(w), zz) for w in (0, wb) for xx, zz in ((xa, base), (xb, base))]
                             + [(xa, W(w), lo_a) for w in (0, t_at(za, lo_a))]
                             + [(xb, W(w), lo_b) for w in (0, t_at(zb, lo_b))]
                             + [(xa, W(w), ca) for w in (0, t_at(za, ca))]
                             + [(xb, W(w), cb) for w in (0, t_at(zb, cb))]))
        if hinged:
            flap.append(meshes.hull([(xa, W(w), ca) for w in (0, t_at(za, ca))]
                                    + [(xb, W(w), cb) for w in (0, t_at(zb, cb))]
                                    + [(xx, W(w), zz) for w in (0, p.tip_land) for xx, zz in ((xa, za), (xb, zb))]))
    if flap:
        inertia = 2 * p.cx * p.tip_land ** 3 / 12                    # mm^4, of the one-layer film
        k = 3 * blade_E * inertia / flap_len * 1e-3                  # N.m/rad: same tip deflection as a cantilever
        hinge_z = sum(z for _, z in top) / len(top) - flap_len
        g.append(f'<body><joint type="hinge" axis="1 0 0" pos="0 {W(p.tip_land / 2) * MM} {hinge_z * MM}" '
                 f'stiffness="{k}" damping="{0.02 * k}" armature="1e-7" range="-0.5 0.5" limited="true"/>'
                 + "".join(flap) + "</body>")
    for sg in (-1, 1):
        a, b = sorted((sg * p.cx, sg * p.px))
        g.append(_box(a, b, W(0), W(p.tip_land), edge[0 if sg < 0 else -1][1], 0))   # blade ear, one layer
    return g


def machine_xml(p: Params, meshes: _Meshes, blade_E: float = 0.0, steps: bool = True) -> list[str]:
    out: list[str] = []
    c = p.depth / 2
    mid = p.n_channels // 2
    for i in range(p.n_channels):
        # Each slice is built on the centre plane (blade first, then everything
        # that fills its channel) and then moved out to its own plane.
        plane, direction = p.slice_plane(i)
        W = (lambda w: c + w) if direction > 0 else (lambda w: c - w)
        # the channel ends at the next plane, or at the middle divider's face
        shy = p.blade_t if p.blade_outside and plane + direction == 0 and direction < 0 else 0.0
        far = lambda z, shy=shy: p.pitch * p.spread(z) - shy
        side = p.side(i)
        other = "R" if side == "L" else "L"
        exit_sign = -1 if side == "L" else 1
        g = _blade_geoms(p, meshes, W, p.blade_top(i), blade_E, steps)
        for sg in (-1, 1):
            a, b = sorted((sg * p.cx, sg * p.px))
            h = p.collar_h if sg == -exit_sign else p.boss_short
            g.append(meshes.hull([(x, W(w), z) for x in (a, b) for z in (0.0, -h) for w in (0.0, far(z))]))  # collar wall
        x_far = -exit_sign * p.bar_x
        for pts in (p.rib_outline(side), p.rib_outline(other, x_far - 8, x_far + 8)):
            g.append(meshes.hull([(x, W(w), z) for x, z in pts for w in (0.0, far(z))]))
        out.append(_placed(p, g, plane))
    if p.blade_outside:                                   # the extra blade in the middle
        out.append(_placed(p, _blade_geoms(p, meshes, lambda w: c + w, p.divider_top(), blade_E, steps), 0))

    if p.hopper_h > 0:
        t = p.hopper_t
        for front in (False, True):
            for piece in p.hopper_end_pieces(front):
                out.append(meshes.hull([(x, w, z) for w, z in piece for x in (-p.cx - t, p.cx + t)]))
        slot_z = p.hopper_h - p.finger_slot
        for sg in (-1, 1):
            a, b = sorted((sg * p.cx, sg * (p.cx + t)))
            out.append(_box(a, b, p.hopper_shear(slot_z) - t, p.depth, 0, slot_z))          # below the finger slot
            for w0 in (0.0, p.depth - p.post_w) if p.finger_slot > 0 else ():                # corner posts
                out.append(meshes.hull([(x, w0 + dw + p.hopper_shear(z), z) for x in (a, b)
                                        for z in (slot_z, p.hopper_h) for dw in (0.0, p.post_w)]))

    end = p.bin_len + p.stop_t
    notch = p.bin_len / 2 + 2
    for sign in (-1, 1):                               # end walls lie on the outermost blade planes
        wa, wb_ = sorted((c, c + sign * p.plate_t))
        g = [_box(-p.px, p.px, wa, wb_, p.z_base - 20, 0)]                    # tower wall
        for side in "LR":                                                    # bin wall with finger notch
            g.append(_bin_box(p, side, -15, notch - p.notch_w / 2, -p.floor_t - 20, p.wall_h, wa, wb_))
            g.append(_bin_box(p, side, notch + p.notch_w / 2, end, -p.floor_t - 20, p.wall_h, wa, wb_))
            g.append(_bin_box(p, side, notch - p.notch_w / 2, notch + p.notch_w / 2, -p.floor_t - 20, p.notch_floor, wa, wb_))
        out.append(_placed(p, g, sign * (p.n_channels - mid)))
    half = p.depth * p.spread(p.z_base) / 2 + 5
    for side in "LR":
        out.append(_bin_hull(p, meshes, side, p.floor_t * p.tan_ramp, end, -p.floor_t, 0, c - half, c + half))
        out.append(_bin_hull(p, meshes, side, p.bin_len, end, 0, p.stop_h, c - half, c + half))
        out.append(_bin_hull(p, meshes, side, p.bin_len, p.bin_len + p.fence_t, 0, p.fence_h, c - half, c + half))
    return out


@dataclass(frozen=True)
class Conditions:
    """Everything about a drop that is not the machine: the cards and how they are released."""

    card_bottom: str = "round"     # "round": sleeve bottom modelled as a rounded edge (realistic)
                                   # "flat":  a square-cut rigid plate (pessimistic: perches on tips)
    seam_h: float = 1.5            # with card_bottom="seam": depth of the sleeve's welded seam below the card, mm
    seam_t: float = 0.15           # and its thickness
    seam_E: float = 0.0            # Young's modulus of the seam, MPa.  0: rigid (pessimistic).
                                   # About 1500 for polypropylene: the seam then folds like real plastic
    seam_mass: float = 1.3e-5      # kg
    edge_radius: float = 0.0       # with card_bottom="flat": radius on the two bottom corners, mm
    card_t: float = CARD_T
    mu_card: float = 0.22          # card on card
    mu_machine: float = 0.35       # card on printed plastic
    release_height: float = 2.0    # bottom of the deck above the highest blade tip at release
    lean_deg: float = 0.0          # deck leaning by this much more (or less) than the hopper does
    x_jitter: float = 0.5          # cards are not perfectly squared up, +/- this
    blade_steps: bool = True       # blades thicken in one-layer steps, as printed (False: a smooth taper)
    tilt_deg: float = 0.0          # the table is off level: tipped back by this much more than the feet give
    fingers: bool = False          # add the gathering paddles (see Rig.gather)
    follower_mass: float = 0.0     # kg; 0: no follower plate on the deck
    follower_x: float = 66.0       # mm across the card face
    follower_w: float = 72.0       # mm front to back: the deck's thickness plus a little
    follower_t: float = 8.0        # mm thick
    impact_ms: float = 0.0         # how long the machine takes to stop when it lands (0: instantly)
    taps: tuple = ()               # kicks (m/s, as x w z) from tapping the machine, used only if cards remain
    gate_speed: float = 0.0        # mm/s; > 0: the deck stands in a LOADER on top of the hopper, on a
                                   # sliding gate pulled out backwards, which lets cards go a few at a time
    gate_t: float = 2.0            # gate thickness, mm
    loader_h: float = 80.0         # loader walls stand this high above the gate
    loader_tilt_deg: float = 0.0   # the loader leans back by this much: the deck rests on its back wall
    loader_clear: float = 6.0      # loader depth = deck thickness + this
    gate_pull: int = -1            # -1: the gate is pulled out the back (front cards go first); +1: out the front
    gate_skew_deg: float = 0.0     # the gate's edge is turned by this much from square across the cards
    gate_mu: float = 0.35          # friction between the gate and the card edges
    loader_skirt: float = 0.0      # mm: the loader's back wall carries on this far below the rim, under the gate
    loader_follower: bool = False  # a paddle holds whatever is loaded upright against the back wall
    blade_E: float = 2000.0        # Young's modulus of the blades, MPa (PETG).  The one-layer blade
                                   # tips then flex as a printed film would.  0: perfectly rigid
                                   # blades, which is pessimistic for tight decks


def loader_geometry(p: Params, n_cards: int, c: Conditions) -> tuple[float, float, float]:
    """Loader on top of the hopper: (back wall face, front wall face, height of the gate's top)."""
    depth = p.n_cards * p.card_pitch + c.loader_clear       # sized for the full deck, whatever is loaded
    back = (p.depth - depth) / 2
    return back, back + depth, p.hopper_h + 0.2 + c.gate_t


def loader_xml(p: Params, n_cards: int, c: Conditions) -> list[str]:
    """A box that holds the deck square above the hopper; the gate slides under it.

    Its walls start just above the gate, and lean back by loader_tilt_deg.
    """
    back, front, z0 = loader_geometry(p, n_cards, c)
    if c.loader_follower:                           # the paddle's face, up against the front card
        front = back + 0.3 + n_cards * p.card_pitch + 0.4
    t, h = 3.0, c.loader_h
    s = math.tan(math.radians(c.loader_tilt_deg)) * h       # how far back the top of a wall is
    zb = z0 + 0.3
    out = []
    for w, sg in ((back, -1), (front, 1)):
        pts = [(w, zb), (w - s, zb + h), (w - s + sg * t, zb + h), (w + sg * t, zb)]
        out.append(_quad_geom(pts, -p.cx - t, p.cx + t))
    for sg in (-1, 1):
        a, b = sorted((sg * p.cx, sg * (p.cx + t)))
        out.append(_box(a, b, back - s - t - 5, front + t + 5, zb, zb + h))
    if c.loader_skirt > 0:
        out.append(_box(-p.cx, p.cx, back - t, back, -c.loader_skirt, -0.2))
    return out


def _quad_geom(pts_wz, x0, x1) -> str:
    """A wall whose (w, z) section is a parallelogram, as a rotated box."""
    (w0, z0), (w1, z1), (w2, z2), (w3, z3) = pts_wz
    cw, cz = (w0 + w1 + w2 + w3) / 4, (z0 + z1 + z2 + z3) / 4
    length = math.hypot(w1 - w0, z1 - z0)
    thick = abs(w3 - w0)
    ang = math.atan2(-(w1 - w0), z1 - z0)                       # rotation about x from vertical
    q = (math.cos(ang / 2), math.sin(ang / 2), 0, 0)
    return (f'<geom type="box" pos="{(x0 + x1) / 2 * MM} {cw * MM} {cz * MM}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" '
            f'size="{abs(x1 - x0) / 2 * MM} {thick * math.cos(ang) / 2 * MM} {length / 2 * MM}"/>')


def build_xml(p: Params, n_cards: int, timestep: float, c: Conditions = Conditions()) -> str:
    meshes = _Meshes()
    static = machine_xml(p, meshes, c.blade_E, c.blade_steps)
    hx, hy, hz = p.sleeve_w / 2 * MM, c.card_t / 2 * MM, p.sleeve_h / 2 * MM
    if c.card_bottom == "round":
        r = hy
        geoms = (f'<geom class="card" type="box" pos="0 0 {r / 2}" size="{hx} {hy} {hz - r / 2}" mass="{CARD_MASS}"/>'
                 f'<geom class="card" type="capsule" fromto="{-hx + r} 0 {-hz + r} {hx - r} 0 {-hz + r}" '
                 f'size="{r}" mass="1e-6"/>')
    elif c.card_bottom == "seam":
        # a sleeve's welded bottom seam: a thin plastic flange under a square-cut card
        f, ft = c.seam_h * MM, c.seam_t * MM / 2
        geoms = f'<geom class="card" type="box" pos="0 0 {f / 2}" size="{hx} {hy} {hz - f / 2}" mass="{CARD_MASS}"/>'
        flange = f'<geom class="card" type="box" pos="0 0 {-f / 2}" size="{hx} {ft} {f / 2}" mass="{c.seam_mass}"/>'
        if c.seam_E > 0:
            # the seam is a soft plastic flap, hinged where it leaves the card
            inertia = 2 * (hx / MM) * c.seam_t ** 3 / 12                 # mm^4
            k = 3 * c.seam_E * inertia / c.seam_h * 1e-3                # N.m/rad
            geoms += (f'<body pos="0 0 {-hz + f}"><joint type="hinge" axis="1 0 0" stiffness="{k}" '
                      f'damping="{0.05 * k}" armature="1e-9" range="-1.4 1.4" limited="true"/>{flange}</body>')
        else:
            geoms += flange.replace(f'pos="0 0 {-f / 2}"', f'pos="0 0 {-hz + f / 2}"')
    elif c.edge_radius > 0:
        # square-cut card whose two bottom corners are rounded to a given radius
        r = min(c.edge_radius * MM, hy * 0.999)
        geoms = (f'<geom class="card" type="box" pos="0 0 {r / 2}" size="{hx} {hy} {hz - r / 2}" mass="{CARD_MASS}"/>'
                 f'<geom class="card" type="box" pos="0 0 {-hz + r / 2}" size="{hx} {hy - r} {r / 2}" mass="1e-6"/>'
                 + "".join(f'<geom class="card" type="capsule" fromto="{-hx + r} {s * (hy - r)} {-hz + r} '
                           f'{hx - r} {s * (hy - r)} {-hz + r}" size="{r}" mass="1e-6"/>' for s in (-1, 1)))
    else:
        geoms = f'<geom class="card" type="box" size="{hx} {hy} {hz}" mass="{CARD_MASS}"/>'
    cards = "\n".join(f'<body name="c{k}"><freejoint/>{geoms}</body>' for k in range(n_cards))
    if c.fingers:
        # four paddles, two per bin, that come in through the finger notches to gather a pile
        a = math.radians(p.ramp_deg)
        for side in "LR":
            axes = f"{-math.cos(a)} 0 {-math.sin(a)} 0 -1 0" if side == "L" else f"{math.cos(a)} 0 {-math.sin(a)} 0 1 0"
            for end in ("front", "back"):
                cards += (f'\n<body name="finger_{side}_{end}" mocap="true" pos="0 0 -1" xyaxes="{axes}">'
                          f'<geom type="box" size="{10 * MM} {3 * MM} {18 * MM}" friction="0.5 0.001 0.0001" '
                          f'rgba="0.9 0.6 0.5 1"/></body>')
    if c.follower_mass > 0:
        # a loose weighted plate laid on the top edges of the deck in the hopper
        fx, fw, fh = c.follower_x / 2 * MM, c.follower_w / 2 * MM, c.follower_t / 2 * MM
        cards += (f'\n<body name="follower"><freejoint/><geom type="box" size="{fx} {fw} {fh}" '
                  f'mass="{c.follower_mass}" friction="0.3 0.001 0.0001" rgba="0.8 0.3 0.3 1"/></body>')
    if c.gate_speed > 0:
        static = static + loader_xml(p, n_cards, c)
        g = 150.0
        cards += (f'\n<body name="gate" mocap="true" pos="0 0 -1">'
                  f'<geom type="box" size="{(p.cx + 5) * MM} {g / 2 * MM} {c.gate_t / 2 * MM}" pos="0 {c.gate_pull * g / 2 * MM} 0" '
                  f'friction="{c.gate_mu} 0.001 0.0001" rgba="0.9 0.5 0.2 1"/></body>')
    tc = 4 * timestep
    tilt = math.radians(p.machine_tilt_deg + c.tilt_deg)     # the machine leans back: gravity is tilted in its frame
    return f"""
<mujoco>
  <option timestep="{timestep}" gravity="0 {-9.81 * math.sin(tilt)} {-9.81 * math.cos(tilt)}" cone="elliptic">
    <flag multiccd="enable"/>
  </option>
  <size memory="400M"/>
  <default>
    <geom solref="{tc} 1" solimp="0.95 0.99 0.0001" friction="{c.mu_machine} 0.001 0.0001" condim="3" rgba="0.6 0.7 0.9 1"/>
    <default class="card"><geom friction="{c.mu_card} 0.001 0.0001" rgba="1 0.82 0.5 1"/></default>
  </default>
  <asset>{''.join(meshes.assets)}</asset>
  <worldbody>
    <geom type="plane" pos="0 0 {(p.z_base - p.depth_at_base * math.tan(math.radians(p.bin_cant_deg))) * MM}" size="1 1 0.01"/>
    {''.join(static)}
    {cards}
  </worldbody>
</mujoco>"""


# ------------------------------------------------------------------- drop
# Where a card that did not reach a bin ended up.  These are the jam types.
PERCHED = "perched"      # one or two cards standing on blade tips in the hopper
COMB = "comb jam"        # a group of cards wedged in the top of the comb
FLOP = "ramp jam"        # fell through the comb but stuck on the ramps
ESCAPED = "escaped"      # left the machine


@dataclass
class DropResult:
    left: list[int] = field(default_factory=list)     # card ids, back to front
    right: list[int] = field(default_factory=list)
    stuck: list[int] = field(default_factory=list)    # still inside the comb
    escaped: list[int] = field(default_factory=list)  # anywhere else
    lane: dict[int, int] = field(default_factory=dict)  # channel each card went down
    where: dict[int, str] = field(default_factory=dict)  # jam type for each undelivered card
    unseated: list[int] = field(default_factory=list)  # in a bin but not down against the stop
    settle_time: float = 0.0
    taps: int = 0                                      # taps on the machine that were needed
    final_pos: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return not self.stuck and not self.escaped

    @property
    def delivered(self) -> int:
        return len(self.left) + len(self.right)

    def jam_types(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for kind in self.where.values():
            out[kind] = out.get(kind, 0) + 1
        return out


class Rig:
    """Compiled model, reusable for many drops."""

    def __init__(self, p: Params = Params(), n_cards: int | None = None, timestep: float = 1e-4,
                 conditions: Conditions = Conditions()):
        import mujoco
        self.mj = mujoco
        self.p = p
        self.c = conditions
        self.n = n_cards or p.n_cards
        self.model = mujoco.MjModel.from_xml_string(build_xml(p, self.n, timestep, conditions))
        self.data = mujoco.MjData(self.model)
        # Card state, located by name: cards may carry a hinged seam of their own.
        mod = self.model
        self.card_body = np.array([mujoco.mj_name2id(mod, mujoco.mjtObj.mjOBJ_BODY, f"c{k}") for k in range(self.n)])
        free = mod.body_jntadr[self.card_body]
        self.qadr = mod.jnt_qposadr[free]
        self.dadr = mod.jnt_dofadr[free]
        self.q0 = int(self.qadr[0])                    # blade-tip hinges come first, before any card
        self.v0 = int(self.dadr[0])
        self._qidx = (self.qadr[:, None] + np.arange(3)).ravel()
        self._vidx = (self.dadr[:, None] + np.arange(3)).ravel()

    def handle(self, action, active, settle) -> None:
        """Something a person does to the machine after a drop, in the machine's own frame.

        ("drop", h_mm)            lift it h_mm and let it fall flat onto the table.  When it
                                  stops, loose cards keep falling: each gets sqrt(2 g h) downwards.
        ("rock", side, lift_mm)   tip it onto one edge (side +1: lift the front, -1: the back),
                                  hold a moment, let it fall back.  While tipped, gravity leans
                                  in the machine's frame; when it lands each card keeps the
                                  velocity its point of the machine had, which grows with its
                                  distance from the foot it pivots on.
        ("tilt", axis, deg, s)    tip it slowly by deg about axis "x" (front-back) or "w"
                                  (side to side), hold s seconds, set it back down gently.
        (dx, dw, dz)              a raw velocity kick in m/s (kept for comparison).
        """
        p, d, mod = self.p, self.data, self.model
        g0 = mod.opt.gravity.copy()
        vel_idx = self._vidx.reshape(self.n, 3)[active]

        def tilt_gravity(axis, ang):
            """Gravity as seen from the machine after tipping it by ang (front up, or right side up)."""
            ca, sa = math.cos(ang), math.sin(ang)
            gx, gy, gz = g0
            if axis == "x":                 # rotation about the across axis: front (+w) rises
                mod.opt.gravity[:] = [gx, ca * gy + sa * gz, -sa * gy + ca * gz]
            else:                           # rotation about the front-back axis: one side rises
                mod.opt.gravity[:] = [ca * gx - sa * gz, gy, sa * gx + ca * gz]

        if action[0] == "drop":
            self._apply_impact(vel_idx, np.array([0.0, 0.0, -math.sqrt(2 * 9.81 * action[1] * MM)]))
        elif action[0] == "rock":
            side, lift = action[1], action[2] * MM
            c = p.depth / 2
            reach = wall_faces(p, p.z_base)[1] + p.foot_out          # feet run this far front and back
            span = 2 * reach * MM
            ang = math.asin(lift / span)
            tilt_gravity("x", side * ang)
            settle(d.time + 0.3)
            mod.opt.gravity[:] = g0
            w_pivot = (c - side * reach) * MM                         # the foot it pivots on
            omega = math.sqrt(2 * 9.81 * lift) / span                 # rad/s as the free edge lands
            pos = self.card_pos()[active]
            ry = pos[:, 1] - w_pivot
            rz = pos[:, 2] - p.z_base * MM
            # front side coming down: rotation about x with omega_x = -side * omega
            wx = -side * omega
            dv = np.stack([np.zeros_like(ry), -wx * rz, wx * ry], axis=1)
            self._apply_impact(vel_idx, dv)
        elif action[0] == "tilt":
            _, axis, deg, hold = action
            tilt_gravity(axis, math.radians(deg))
            settle(d.time + hold)
            mod.opt.gravity[:] = g0
        else:
            d.qvel[vel_idx] += np.array(action)

    def tip_machine(self, axis: str, deg: float, hold: float = 1.0) -> None:
        """Tip the whole machine slowly by deg (axis "x": front up for deg > 0), hold, set it down."""
        mod, d, mj = self.model, self.data, self.mj
        g0 = mod.opt.gravity.copy()
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        gx, gy, gz = g0
        if axis == "x":
            mod.opt.gravity[:] = [gx, ca * gy + sa * gz, -sa * gy + ca * gz]
        else:
            mod.opt.gravity[:] = [ca * gx - sa * gz, gy, sa * gx + ca * gz]
        mj.mj_step(mod, d, int(hold / mod.opt.timestep))
        mod.opt.gravity[:] = g0
        mj.mj_step(mod, d, int(0.5 / mod.opt.timestep))

    def gather(self, side: str, gap: float, speed: float = 40.0) -> None:
        """Close two fingers on the pile in one bin, through the notches, until they are `gap` mm apart.

        The fingers enter at the middle of the notch, square to the bin floor,
        and move front-to-back at `speed` mm/s; then they open again.
        """
        p, d, mod, mj = self.p, self.data, self.model, self.mj
        s = p.bin_len / 2 + 2
        n = (p.notch_floor + p.wall_h) / 2
        x, z = p.bin_pt(s, n, side)
        half = p.depth * p.spread(z) / 2 + 3.5        # fingers come in through the notch, from the wall
        c = p.depth / 2
        ids = {end: mod.body_mocapid[mj.mj_name2id(mod, mj.mjtObj.mjOBJ_BODY, f"finger_{side}_{end}")]
               for end in ("front", "back")}
        steps = max(1, int((half - gap / 2) / speed / 0.01))
        for k in range(steps + 1):
            reach = half - (half - gap / 2) * k / steps
            d.mocap_pos[ids["front"]] = [x * MM, (c + reach) * MM, z * MM]
            d.mocap_pos[ids["back"]] = [x * MM, (c - reach) * MM, z * MM]
            mj.mj_step(mod, d, int(0.01 / mod.opt.timestep))
        mj.mj_step(mod, d, int(0.3 / mod.opt.timestep))         # hold
        for end in ids:                                           # take the fingers away
            d.mocap_pos[ids[end]] = [0, 0, -1]
        mj.mj_step(mod, d, int(0.5 / mod.opt.timestep))

    def _apply_impact(self, vel_idx, dv) -> None:
        """Give loose cards the velocity change of the machine stopping on the table.

        impact_ms = 0: the machine stops instantly.  Otherwise the stop takes
        that long (a softer table): seen from the machine, the cards feel a
        constant extra acceleration dv / impact time for that long.
        """
        ms = self.c.impact_ms
        if ms <= 0:
            self.data.qvel[vel_idx] += dv
            return
        dt = self.model.opt.timestep
        n = max(1, int(ms * 1e-3 / dt))
        for _ in range(n):
            self.data.qvel[vel_idx] += dv / n
            self.mj.mj_step(self.model, self.data)

    def card_pos(self) -> np.ndarray:
        """(n, 3) card centres, metres."""
        return self.data.qpos[self._qidx].reshape(self.n, 3)

    def card_vel(self) -> np.ndarray:
        """(n, 3) card linear velocities, m/s."""
        return self.data.qvel[self._vidx].reshape(self.n, 3)

    def drop(self, deck: list[int], rng: random.Random, max_time: float = 3.0,
             offset: float | None = None) -> DropResult:
        """Release `deck` (deck[0] at the back) into the hopper and wait for it to settle."""
        p, c, mj, d = self.p, self.c, self.mj, self.data
        mj.mj_resetData(self.model, d)
        throat = p.throat if p.hopper_h > 0 else p.depth
        thickness = len(deck) * p.card_pitch
        slack = max(throat - thickness, 0.7)
        lo = (p.depth - throat) / 2
        # The throat ring positions the TOP of the deck.  A leaning deck has its
        # bottom edges shifted from there (still level, still inside the hopper).
        z_top = max(p.tip_z(i) for i in range(p.n_channels)) + c.release_height + p.sleeve_h
        ring = p.hopper_shear(min(z_top, p.hopper_h)) if p.hopper_h > 0 else 0.0   # the hopper leans, and so does the deck
        top_start = lo + ring + (rng.uniform(0.3, slack - 0.3) if offset is None else offset) + p.card_pitch / 2
        lean = math.radians(c.lean_deg + (p.hopper_lean_deg if p.hopper_h > 0 else 0.0))
        shift = math.sin(lean) * p.sleeve_h                 # bottom relative to top
        room = p.tube_inset if p.hopper_h > 0 else 0.0     # the hopper walls limit the lean
        shift = max(room + 0.5 - top_start, min(shift, p.depth - room - thickness - top_start - 0.5))
        lean = math.asin(shift / p.sleeve_h)
        z0 = max(p.tip_z(i) for i in range(p.n_channels)) + c.release_height + p.sleeve_h / 2
        quat = [math.cos(lean / 2), math.sin(lean / 2), 0, 0]           # rotation about x
        for k, card in enumerate(deck):
            w_top = top_start + k * p.card_pitch
            a = self.qadr[card]
            q = d.qpos[a: a + 7]
            q[:] = [rng.uniform(-c.x_jitter, c.x_jitter) * MM,
                    (w_top + shift / 2) * MM,
                    (z0 - (1 - math.cos(lean)) * p.sleeve_h / 2) * MM, *quat]
        gate_end = None
        if c.gate_speed > 0:
            # The deck stands on the gate in the loader, leaning on its back wall.
            back, front, gz = loader_geometry(p, self.n, c)
            # A part deck can lean further (lean_deg > 0: back, < 0: forward onto the front wall),
            # as far as the loader's walls let it.
            tilt = math.radians(c.loader_tilt_deg)
            slack = (front - back) * math.cos(tilt) - len(deck) * p.card_pitch
            lim = math.asin(max(min(slack / p.sleeve_h, 1.0), 0.0))
            rel = max(-lim, min(lim, math.radians(c.lean_deg)))      # lean relative to the loader's walls
            th = tilt + rel
            quat = [math.cos(th / 2), math.sin(th / 2), 0, 0]
            start = back + (0.3 if offset is None else offset) + max(0.0, math.sin(rel) * p.sleeve_h)
            for k, card in enumerate(deck):
                wb = start + k * p.card_pitch                         # bottom edge, back face
                a = self.qadr[card]
                d.qpos[a: a + 7] = [rng.uniform(-c.x_jitter, c.x_jitter) * MM,
                                    (wb + c.card_t / 2 * math.cos(th) - math.sin(th) * p.sleeve_h / 2) * MM,
                                    (gz + 0.05 + math.cos(th) * p.sleeve_h / 2 + math.sin(th) * c.card_t / 2) * MM,
                                    *quat]
            gid = self.model.body_mocapid[mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "gate")]
            reach = math.tan(math.radians(abs(c.gate_skew_deg))) * (p.cx + 5)
            g_from, g_to = ((front + 1.0 + reach, back - 8.0 - reach) if c.gate_pull < 0
                            else (back - 1.0 - reach, front + 8.0 + reach))
            gate_end = abs(g_from - g_to) / c.gate_speed

            def place_gate(t):
                edge = g_from + c.gate_pull * c.gate_speed * min(t, gate_end)
                d.mocap_pos[gid] = [0.0, edge * MM, (gz - c.gate_t / 2) * MM]
                a = math.radians(c.gate_skew_deg)
                d.mocap_quat[gid] = [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]
            place_gate(0.0)
            mj.mj_forward(self.model, d)
        if c.follower_mass > 0:
            mod = self.model
            fb = mj.mj_name2id(mod, mj.mjtObj.mjOBJ_BODY, "follower")
            fa = mod.jnt_qposadr[mod.body_jntadr[fb]]
            deck_top_mid = top_start + (len(deck) - 1) * p.card_pitch / 2     # the cards' top edges are at w_top
            d.qpos[fa: fa + 7] = [0.0, deck_top_mid * MM,
                                 (z0 + p.sleeve_h / 2 + c.follower_t / 2 + 0.5) * MM, 1, 0, 0, 0]
        for card in set(range(self.n)) - set(deck):                      # unused cards: park them far away
            a = self.qadr[card]
            d.qpos[a: a + 3] = [0.5 + 0.01 * card, 0.5, p.z_base * MM + 0.05]
        res = DropResult()
        z_gate = (p.z_hi + p.sleeve_h / 2) * MM      # card centre height as it reaches the ramps
        steps_per_check = int(0.01 / self.model.opt.timestep)
        active = np.array(sorted(deck))

        def settle(until):
            t_quiet = 0.0
            while d.time < until:
                if gate_end is not None:
                    place_gate(d.time)
                mj.mj_step(self.model, d, steps_per_check)
                pos = self.card_pos()
                for card in deck:
                    if card not in res.lane and pos[card, 2] < z_gate + 0.02:
                        res.lane[card] = p.lane_of(pos[card, 1] / MM, pos[card, 2] / MM)
                speed = np.abs(self.card_vel()[active]).max()
                t_quiet = t_quiet + 0.01 if speed < 0.01 else 0.0
                if t_quiet > 0.15 and (gate_end is None or d.time > gate_end):
                    return

        settle(max_time + (gate_end or 0.0))
        # A tap on the machine moves it briefly; in its own frame every loose
        # card gets the opposite kick.  Done only if a card is left in the comb.
        for action in c.taps:
            pos = self.card_pos() / MM
            if not any(abs(pos[k, 0]) <= p.bx and pos[k, 2] > p.z_lo - p.rib_d for k in deck):
                break
            self.handle(action, active, settle)
            res.taps += 1
            settle(d.time + 1.5)
        res.settle_time = d.time
        pos = self.card_pos() / MM
        res.final_pos = pos.copy()
        floor_z = (min(z for _, z in p.bin_floor_outline()) - 2
                   - p.depth_at_base * math.tan(math.radians(p.bin_cant_deg)))
        in_collar: list[int] = []
        a = math.radians(p.ramp_deg)
        ox, oz = p.bin_origin
        for card in sorted(deck, key=lambda k: pos[k, 1]):
            x, w, z = pos[card]
            inside = abs(w - p.depth / 2) < p.depth * p.spread(z) / 2 + 2 and z > floor_z
            if inside and abs(x) > p.bx:
                (res.left if x < 0 else res.right).append(card)
                s = (ox + abs(x)) * math.cos(a) + (oz - z) * math.sin(a)   # distance down the bin floor
                if s < p.bin_len - p.sleeve_w / 2 - 8:
                    res.unseated.append(card)
            elif abs(x) <= p.bx and z > floor_z:
                res.stuck.append(card)
                if z - p.sleeve_h / 2 > -p.collar_h - 5:
                    in_collar.append(card)
                else:
                    res.where[card] = FLOP
            else:
                res.escaped.append(card)
                res.where[card] = ESCAPED
        for card in in_collar:
            res.where[card] = PERCHED if len(in_collar) <= 2 else COMB
        return res


# ------------------------------------------------------------- evaluation
@dataclass
class Score:
    """Outcome of many independent drops of a fresh deck."""

    drops: int = 0
    cards: int = 0
    delivered: int = 0
    clean: int = 0                       # drops in which every card reached a bin
    jams: dict[str, int] = field(default_factory=dict)        # cards, by jam type
    jam_drops: dict[str, int] = field(default_factory=dict)   # drops affected, by jam type
    unseated: int = 0
    seeds_by_jam: dict[str, list[int]] = field(default_factory=dict)

    def add(self, seed: int, n: int, r: DropResult) -> None:
        self.drops += 1
        self.cards += n
        self.delivered += r.delivered
        self.clean += r.ok
        self.unseated += len(r.unseated)
        for kind, k in r.jam_types().items():
            self.jams[kind] = self.jams.get(kind, 0) + k
            self.jam_drops[kind] = self.jam_drops.get(kind, 0) + 1
            self.seeds_by_jam.setdefault(kind, []).append(seed)

    def merge(self, other: "Score") -> "Score":
        self.drops += other.drops
        self.cards += other.cards
        self.delivered += other.delivered
        self.clean += other.clean
        self.unseated += other.unseated
        for src, dst in ((other.jams, self.jams), (other.jam_drops, self.jam_drops)):
            for k, v in src.items():
                dst[k] = dst.get(k, 0) + v
        for k, v in other.seeds_by_jam.items():
            self.seeds_by_jam.setdefault(k, []).extend(v)
        return self

    @property
    def delivered_frac(self) -> float:
        return self.delivered / max(self.cards, 1)

    @property
    def clean_frac(self) -> float:
        return self.clean / max(self.drops, 1)

    def __str__(self) -> str:
        jams = ", ".join(f"{k}: {self.jams[k]} cards in {self.jam_drops[k]} drops" for k in sorted(self.jams)) or "none"
        return (f"{self.clean}/{self.drops} clean drops, {100 * self.delivered_frac:.1f}% delivered, "
                f"unseated {self.unseated}; jams: {jams}")


def _score_chunk(args) -> Score:
    p, c, n_cards, seeds = args
    rig = Rig(p, n_cards=n_cards, conditions=c)
    score = Score()
    for seed in seeds:
        score.add(seed, rig.n, rig.drop(list(range(rig.n)), random.Random(seed)))
    return score


def evaluate(p: Params = Params(), c: Conditions = Conditions(), seeds=range(1, 17),
             n_cards: int | None = None, workers: int = 4) -> Score:
    """Drop a fresh deck once per seed, in parallel, and tally what happened."""
    import multiprocessing as mp
    seeds = list(seeds)
    chunks = [seeds[k::workers] for k in range(workers) if seeds[k::workers]]
    total = Score()
    if len(chunks) == 1:
        return _score_chunk((p, c, n_cards, chunks[0]))
    with mp.get_context("fork").Pool(len(chunks)) as pool:
        for part in pool.map(_score_chunk, [(p, c, n_cards, ch) for ch in chunks]):
            total.merge(part)
    return total


def packets(deck: list[int], res: DropResult) -> list[tuple[int, int]]:
    """(channel, cards) for each packet, in deck order."""
    out: list[tuple[int, int]] = []
    for card in deck:
        lane = res.lane.get(card, -1)
        if out and out[-1][0] == lane:
            out[-1] = (lane, out[-1][1] + 1)
        else:
            out.append((lane, 1))
    return out


def repeated_drops(rig: Rig, passes: int, seed: int = 0, verbose: bool = False):
    """Drop, stack left on right, drop again.  Yields (deck_after, result) per pass."""
    rng = random.Random(seed)
    deck = list(range(rig.n))
    for k in range(passes):
        res = rig.drop(deck, rng)
        if verbose:
            sizes = [n for _, n in packets(deck, res)]
            print(f"pass {k + 1}: left {len(res.left)} right {len(res.right)} stuck {len(res.stuck)} "
                  f"escaped {len(res.escaped)} settle {res.settle_time:.2f}s packets {sizes}", flush=True)
        deck = res.left + res.right + res.stuck + res.escaped
        yield deck, res


if __name__ == "__main__":
    import sys
    import time
    from shuffle_sim import neighbours_kept
    passes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    t = time.time()
    rig = Rig()
    print(f"model: {rig.model.ngeom} geoms, built in {time.time() - t:.1f}s", flush=True)
    for k, (deck, res) in enumerate(repeated_drops(rig, passes, seed=1, verbose=True)):
        print(f"   neighbours kept {neighbours_kept(deck):.2f}   wall {time.time() - t:.0f}s", flush=True)
