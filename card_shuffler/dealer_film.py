"""The comb dealer as a machine you can see: its shapes, its gear train, and a film of one deck.

The cards in the film are where the physics put them (dealer.py).  The shapes are a display
model: sizes and gears are the real ones, but bearings, screws and snap fits are not drawn,
so these are not files to print.

Usage:  python dealer_film.py THREE_MIN_JS run.npz lifted.npz [out.mp4]
        run.npz is from dealer.py, lifted.npz from lift_comb
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dealer import Dealer
from shuttle import _box, _prism_y

FPS = 30


# ---------------------------------------------------------------- the gear train
@dataclass(frozen=True)
class Train:
    """Where every shaft is (x, z) and how many teeth it carries.  All of it hangs on the pick roller's shaft."""
    d: Dealer = Dealer()
    fine: float = 0.8              # module of the roller gears, mm
    pick_teeth: int = 44           # drives the exit roller ...
    between: int = 20              # ... through this one, so that both turn the same way
    exit_teeth: int = 16
    crank_small: int = 22
    reach: float = 31.0            # from the pick shaft down to the Geneva wheel's

    @property
    def pick(self): return (-self.d.pick_r, self.d.pick_z)
    @property
    def exit(self): return (-self.d.exit_r, self.d.exit_z)
    @property
    def idle(self):
        """Touches both the pick gear and the exit gear, on the side away from the deck."""
        (ax, az), (bx, bz) = self.pick, self.exit
        ra = self.fine * (self.pick_teeth + self.between) / 2
        rb = self.fine * (self.exit_teeth + self.between) / 2
        c = math.dist(self.pick, self.exit)
        along = (ra * ra - rb * rb + c * c) / (2 * c)
        off = math.sqrt(ra * ra - along * along)
        ux, uz = (bx - ax) / c, (bz - az) / c
        return (ax + along * ux + off * uz, az + along * uz - off * ux)
    @property
    def crank_teeth(self): return self.crank_small * self.d.crank_up
    @property
    def crank(self):
        r, a = self.fine * (self.crank_teeth + self.crank_small) / 2, math.radians(120)
        return (self.pick[0] + r * math.cos(a), self.pick[1] + r * math.sin(a))
    @property
    def pin(self): return self.reach * math.sin(math.pi / self.d.geneva)
    @property
    def pin_at(self) -> float:
        """Degrees the arm with the pin is set back on the pick roller's shaft: it points up in the middle of the comb's move."""
        return -360 * (self.d.comb_starts + (0.5 + 1 / self.d.geneva) / 2)
    @property
    def wheel(self): return (self.pick[0], self.pick[1] - self.reach)
    @property
    def coarse(self) -> float:
        """Module of the pair that turns the half-toothed pinion, set so its shaft is level with the comb's middle."""
        middle = (self.d.comb_top + self.d.tray_floor) / 2
        return 2 * (self.wheel[1] - middle) / (self.d.gear_a + self.d.gear_b)
    @property
    def pinion(self): return (self.wheel[0], (self.d.comb_top + self.d.tray_floor) / 2)
    @property
    def pinion_r(self) -> float:
        """Half a turn carries the comb one stroke."""
        return self.d.stroke / math.pi

    def angles(self, turns: float, phase: float) -> dict:
        """Degrees each shaft has turned, clockwise seen from the front, after so many turns of the pick roller."""
        wheel = self.d.geneva_turn(turns)
        half = phase + 2 * wheel * self.d.gear_a / self.d.gear_b
        return {"pick": 360 * turns, "exit": 360 * turns * self.pick_teeth / self.exit_teeth,
                "idle": -360 * turns * self.pick_teeth / self.between, "crank": -360 * turns / self.d.crank_up,
                "wheel": 360 * wheel, "pinion": -180 * half}


def _gear(teeth, module, y0, y1, bore=3.0, start=0.0, only=1.0):
    """A plain gear about the y axis at the origin.  only: the part of the rim that has teeth."""
    r, pts = teeth * module / 2, []
    for i in range(teeth):
        a = 2 * math.pi * (i + start) / teeth
        w = 2 * math.pi / teeth
        high = i < teeth * only - 1e-9
        for f, h in ((-0.34, -1.2), (-0.16, 0.95), (0.16, 0.95), (0.34, -1.2)):
            R = r + (h if high or h < 0 else -1.2) * module
            pts.append((R * math.sin(a + f * w), R * math.cos(a + f * w)))
    import cadquery as cq
    g = _prism_y(pts, y0, y1)
    return g.cut(cq.Workplane("XZ").circle(bore).extrude(-(y1 - y0) - 2).translate((0, y0 - 1, 0))) if bore else g


def _rod(r, y0, y1, x=0.0, z=0.0):
    import cadquery as cq
    return cq.Workplane("XZ").center(x, z).circle(r).extrude(-(y1 - y0)).translate((0, y0, 0))


def shapes(t: Train = Train()) -> dict:
    """name -> (solid, colour, where its shaft is or None).  Turning parts are drawn about the origin."""
    import cadquery as cq
    d, W, F = t.d, t.d.width, t.d.tray_floor
    teal, sand, orange, red, dark, blue = "#2f7d78", "#d8d2c2", "#f0a030", "#c65a45", "#3b4a57", "#4a78b5"
    s = {}
    # --- what stands still
    hop = _box(d.gate, 92, -50, 50, -6, 0).union(_box(-2.4, -d.proud, -50, 50, d.pick_z + 9, 74))
    hop = hop.union(_box(-2.4, -0.3, -50, 50, -6, d.pick_z - 9.5)).union(_box(1.6, 4, -50, 50, d.exit_z - d.throat, d.exit_z - 5.3))
    hop = hop.union(_box(d.gate, d.gate + 2, -50, 50, d.guide_to, -5)).union(_box(-1.6, -0.3, -50, 50, d.guide_to, -5))   # guides
    hop = hop.union(_box(-2.4, -0.3, -50, 50, d.exit_z - d.throat, d.exit_z - 5))
    for y in (-50, 47):
        hop = hop.union(_prism_y([(-27, -36), (6, -36), (6, -6), (92, -6), (92, 74), (-27, 74)], y, y + 3))
    s["hopper"] = (hop, sand, None)
    a = math.radians(d.lean)
    low = (-140) * math.sin(a) + (F - 12) * math.cos(a) - 2                     # the table, along the way up
    foot = lambda x: (x, (low - x * math.sin(a)) / math.cos(a))
    base = _prism_y([foot(-140), foot(150), (150, F - 3.4), (-140, F - 3.4)], -58, 80)
    base = base.cut(_prism_y([(foot(-90)[0], foot(-90)[1] + 6), (142, foot(142)[1] + 6), (142, F - 10), (-90, F - 10)], -70, 74))
    base = base.cut(_box(-160, 170, 51, 59, F - 12, 0))                      # and for the lower rack
    base = base.cut(_box(t.pinion[0] - 60, t.pinion[0] + 60, 61, 74.5, t.pinion[1] - 60, 0))     # room for the big gear
    s["base"] = (base, teal, None)
    back = _prism_y([(-75, F - 3.4), (110, F - 3.4), (92, 74), (-75, 74)], 75, 79)
    back = back.cut(_rod(3.2, 70, 85, *t.crank))
    s["back"] = (back, teal, None)
    # --- comb and tray
    comb = None
    for i in range(d.slots + 1):
        x, f = i * d.pitch, d.fin / 2
        p = _box(x - f, x + f, -46.6, 46.6, F + 0.5, d.comb_top)
        if i < d.slots:
            q = x + d.pitch - f - d.mouth
            p = p.union(_prism_y([(x - f, d.comb_top), (q, d.roof_foot), (q - 0.5, d.roof_foot - 1.4), (x - f, d.comb_top - 1.9)], -46.6, 46.6))
        comb = p if comb is None else comb.union(p)
    for y in (-48.6, 46.6):
        comb = comb.union(_box(-1.6, W + 1.2, y, y + 2, F + 0.5, d.comb_top + 1))
    s["comb"] = (comb, orange, None)
    tray = _box(-4, W + 4, -52, 52, F - 3, F).union(_box(-4, -1.9, -52, 52, F, d.roof_foot)).union(_box(W + 1.6, W + 4, -52, 52, F, d.roof_foot))
    tray = tray.union(_box(-4, W + 4, 49.2, 52, F, d.comb_top)).union(_box(-4, W + 4, -52, -49.2, F, F + 25))
    m, r, z = t.d.stroke / 40, t.pinion_r, t.pinion[1]
    for up in (1, -1):                                                       # the two racks, above and below the half pinion
        x0, x1 = t.pinion[0] + 2.5, t.pinion[0] + 2.5 + d.stroke
        line = z + up * r
        rack = _box(min(-4, x0), max(W + 4, x1), 52, 58, *sorted((line + up * 1.2 * m, line + up * (1.2 * m + 4))))
        for k in range(40):
            c = x0 + (k + 0.5) * m
            if c + m / 2 < x1:
                rack = rack.union(_prism_y([(c - 0.34 * m, line + up * 1.3 * m), (c - 0.16 * m, line - up * 0.8 * m),
                                            (c + 0.16 * m, line - up * 0.8 * m), (c + 0.34 * m, line + up * 1.3 * m)], 52, 58))
        tray = tray.union(rack)
    s["tray"] = (tray, blue, None)
    # --- rollers
    n, R = 28, d.pick_r
    arc = [(0, 0)] + [(R * math.cos(b), -R * math.sin(b)) for b in (-2 * math.pi * d.pick_arc * i / n for i in range(n + 1))]
    drum = _prism_y(arc, -30, 30).union(_rod(8.2, -30, 30)).union(_rod(3, -50, 64))
    s["pick"] = (drum.union(_gear(t.pick_teeth, t.fine, 51, 55, 0)).union(_gear(t.crank_small, t.fine, 56, 60, 0))
                 .union(_box(-3.5, 3.5, 61, 64, -2, t.pin + 3).union(_rod(1.9, 61, 71, 0, t.pin))
                        .rotate((0, 0, 0), (0, 1, 0), t.pin_at)), red, t.pick)
    s["exit"] = (_rod(d.exit_r, -30, 30).union(_rod(2.5, -50, 55)).union(_gear(t.exit_teeth, t.fine, 51, 55, 0)), red, t.exit)
    s["idler"] = (_rod(d.idler_r, -30, 30).union(_rod(2, -50, 50)), dark, (d.idler_r + 0.3, d.exit_z))
    s["idle"] = (_gear(t.between, t.fine, 51, 55, 0).union(_rod(2, 47, 58)), dark, t.idle)
    # --- drive
    c = _gear(t.crank_teeth, t.fine, 56, 60, 0).union(_rod(3, 50, 92)).union(_box(-5, 5, 88, 93, -5, 48)).union(_rod(6, 93, 118, 0, 43))
    s["crank"] = (c, red, t.crank)
    ga, inner, deep = d.gear_a, t.reach * math.cos(math.pi / d.geneva), t.reach + t.pin
    wheel = _gear(ga, t.coarse, 65, 71, 0)
    wheel = wheel.cut(_rod(inner - 3.0, 64, 68))
    for k in range(d.geneva):
        slot = _box(-2.1, 2.1, 64, 70, inner - 4, deep + 0.3).union(_rod(2.1, 64, 70, 0, deep + 0.3))
        wheel = wheel.cut(slot.rotate((0, 0, 0), (0, 1, 0), 360 * (k + 0.5) / d.geneva))
    s["wheel"] = (wheel.union(_rod(4, 70, 75)), dark, t.wheel)
    half = _gear(80, 2 * r / 80, 52.5, 57.5, 0, start=0.5 - 20, only=0.5).union(_rod(5, 57, 75)).union(_gear(d.gear_b, t.coarse, 65, 71, 0))
    s["pinion"] = (half, orange, t.pinion)
    s["weight"] = (_box(0, 8, -40, 40, d.push_from, d.push_to).union(_box(8, 26, -12, 12, 12, 24)), dark, None)
    return s


# ---------------------------------------------------------------- what to show
THREE = (6, 7, 8)                  # the neighbours the film follows, counted from 0


@dataclass(frozen=True)
class Tag:
    """A name on the picture, with a line to what it names."""
    says: str
    at: tuple                      # mm, in the machine's frame, or from the middle of the comb's start or of a card
    dx: float                      # where the words stand from there, in pixels
    dy: float
    on: object = "still"           # "still", "comb", or a card's number


@dataclass(frozen=True)
class Shot:
    start: float                   # s of the run (after its end: s of the lift)
    stop: float
    lasts: float                   # s on the screen
    says: str
    look: tuple                    # where the camera looks (machine frame) ...
    span: float                    # ... how wide it sees, mm ...
    turn: float                    # ... and from where round the machine: 0 in front, 180 behind
    kind: str = "deal"             # "load", "deal" or "lift"
    cut: bool = True               # cut the front away
    paint: str = "three"           # "three": only the followed cards have colour.  "rainbow": all, by their old order
    tags: tuple = ()
    raised: float = 0.0            # mm the followed cards are drawn up out of the deck


def ordinal(n: int) -> str:
    return f"{n}{'th' if n % 100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def places(order) -> dict:
    """For each of the three cards the film follows: its place before and after."""
    order = [int(k) for k in order]
    return {k: (ordinal(k + 1), ordinal(order.index(k) + 1)) for k in THREE}


def storyboard(end: float, lifted: float, cards: int, went: dict) -> list:
    d = Dealer()
    mid, comb = (-12, 0, -62), d.comb_top
    T = lambda turns: 0.05 + turns / 4.0
    k, w = THREE[0], d.width
    roller, gate = Tag("Roller", (-d.pick_r, -30, d.pick_z), -170, -60), Tag("Gate, one card wide", (d.gate, -46, -3), 190, 40)
    return [
        Shot(0, 0, 3.5, "Drop the whole deck in", mid, 840, -28, "load", False),
        Shot(0, T(k - 0.6), 8, "Turn the crank. It drives every part", mid, 760, 0, tags=(
            Tag("Deck", (45, -46, 50), 190, -30), Tag("Rollers", (-8, -46, 0), -210, 10), Tag("Comb with 8 slots", (w, -46, comb - 8), 190, -30, "comb"),
            Tag("Tray", (0, -46, d.tray_floor + 12), -200, 30, "comb"))),
        Shot(T(k - 0.6), T(k - 0.1), 4, "Follow three cards that lie side by side", (4, 0, -2), 130, 0, tags=(
            Tag("Three neighbours", (1.0, -46, 16), -230, 40),)),
        Shot(T(k - 0.1), T(k + 0.25), 7, "One turn of the roller pushes out one card", (4, 0, -2), 130, 0, tags=(roller, gate)),
        Shot(T(k + 0.25), T(k + 0.8), 6, "Two smaller rollers pull it clear of the deck", (4, 0, -26), 170, 0, tags=(
            Tag("Pulls", (-d.exit_r, -30, d.exit_z), -200, 30), Tag("Presses", (d.idler_r + 0.3, -30, d.exit_z), 210, 30))),
        Shot(T(k + 0.8), T(k + 1.25), 5, "The comb is standing still, so the card drops into a slot", (4, 0, -108), 260, 0),
        Shot(T(k + 1.25), T(k + 3.3), 9, "The comb moves on, so the next cards land in other slots", (4, 0, -112), 380, 0),
        Shot(T(k + 3.3), T(k + 14), 8, "From behind: a stop-and-go wheel moves the comb between cards", (-12, 60, -62), 700, 152, "deal", False, tags=(
            Tag("Crank", (Train().crank[0], 92, Train().crank[1]), 260, -30), Tag("Stop-and-go wheel", (-12, 71, -20), -300, -40),
            Tag("Slides the comb to and fro", (-12, 71, -130), -330, 60))),
        Shot(T(k + 14), end, 7, f"All {cards} cards, about {end:.0f} seconds. The colours show the old order", mid, 760, 0, paint="rainbow"),
        Shot(0, lifted, 5, "Lift the comb away: one shuffled deck", (-10, 0, -105), 520, 0, "lift", paint="rainbow"),
        Shot(lifted, lifted, 7, "The three neighbours are now far apart", (-25, 0, -112), 400, -8, "lift", raised=34.0, tags=tuple(
            Tag(f"{was} is now {now}", (0, 0, d.card_z / 2), *stand, c) for stand, (c, (was, now)) in zip(((-240, 0), (-40, -110), (230, -40)), went.items()))),
    ]


def _ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def frames(shots: list, fps: int = FPS) -> list:
    """One entry for each picture: the moment, the camera and the words."""
    out, was = [], np.array([*shots[0].look, shots[0].span, shots[0].turn], float)
    for s in shots:
        n, to = max(1, round(s.lasts * fps)), np.array([*s.look, s.span, s.turn], float)
        for i in range(n):
            u = i / max(n - 1, 1)
            c = was + (to - was) * _ease(min(1.0, u * s.lasts / 1.5))
            fade = min(1.0, i / fps / 0.25)
            out.append({"t": s.start + (s.stop - s.start) * u, "u": u, "kind": s.kind, "cut": s.cut, "says": s.says, "fade": round(fade, 3), "paint": s.paint,
                        "names": s.tags, "raised": s.raised * _ease(min(1.0, i / fps / 1.8)), "named": round(min(1.0, max(0.0, (i / fps - 0.9) / 0.4)), 3),
                        "look": c[:3].round(2).tolist(), "span": round(float(c[3]), 2), "turn": round(float(c[4]), 2)})
        was = to
    return out


def pose_at(times, cards, t: float) -> np.ndarray:
    """Every card at time t, between the two nearest records."""
    i = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
    f = float(np.clip((t - times[i - 1]) / (times[i] - times[i - 1]), 0, 1))
    a, b = cards[i - 1].astype(float), cards[i].astype(float)
    b = np.where((a[:, 3:] * b[:, 3:]).sum(1, keepdims=True) < 0, np.hstack([b[:, :3], -b[:, 3:]]), b)
    q = a + (b - a) * f
    q[:, 3:] /= np.linalg.norm(q[:, 3:], axis=1, keepdims=True)
    return q


def up_of(q) -> np.ndarray:
    """The way a card's top edge points."""
    w, x, y, z = q[3:]
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def tag_places(tags, cards, comb: float, lift: float = 0.0) -> list:
    out = []
    for g in tags:
        at = np.array(g.at, float)
        if g.on == "comb":
            at += (-comb, 0, lift)
        elif g.on != "still":
            at = cards[g.on][:3] + up_of(cards[g.on]) * g.at[2]
        out.append({"says": g.says, "at": at.round(2).tolist(), "dx": g.dx, "dy": g.dy, "card": g.on if isinstance(g.on, int) else -1})
    return out


# ---------------------------------------------------------------- drawing it
PAGE = """<!DOCTYPE html><meta charset="utf-8"><style>
body{margin:0;background:#eef0ee;overflow:hidden}canvas{display:block}
#says{position:absolute;left:0;right:0;bottom:0;height:84px;background:#fff;text-align:center;font:600 29px/80px "DejaVu Sans",Arial,sans-serif;color:#1d2a26}
#tags{position:absolute;left:0;top:0}#tags text{font:600 21px "DejaVu Sans",Arial,sans-serif;text-anchor:middle}
</style><svg id="tags" width="1280" height="636"></svg><div id="says"></div><script src="three.js"></script><script src="scene.js"></script><script>
const S=SCENE,W=1280,H=636,lean=S.lean*Math.PI/180,UP=new THREE.Vector3(Math.sin(lean),0,Math.cos(lean));
const r=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(W,H);r.localClippingEnabled=true;
r.shadowMap.enabled=true;r.shadowMap.type=THREE.PCFSoftShadowMap;document.body.appendChild(r.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color('#eef0ee');
const cam=new THREE.PerspectiveCamera(13,W/H,10,9000);cam.up.copy(UP);
scene.add(new THREE.HemisphereLight('#ffffff','#b9c0bb',1.9));
const sun=new THREE.DirectionalLight('#ffffff',2.0);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);sun.shadow.bias=-0.0006;sun.shadow.normalBias=0.6;
Object.assign(sun.shadow.camera,{left:-300,right:300,top:300,bottom:-300,near:50,far:1600});scene.add(sun);scene.add(sun.target);sun.target.position.set(0,0,-60);
const table=new THREE.Mesh(new THREE.PlaneGeometry(6000,6000),new THREE.MeshStandardMaterial({color:'#dfe3df',roughness:1}));
table.quaternion.setFromUnitVectors(new THREE.Vector3(0,0,1),UP);table.position.copy(UP).multiplyScalar(S.table);table.receiveShadow=true;scene.add(table);
const plane=new THREE.Plane(new THREE.Vector3(0,1,0),46.2),named={};
for(const p of S.parts){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(p.xyz,3));g.computeVertexNormals();
  const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:p.color,roughness:.75,side:THREE.DoubleSide,transparent:p.name=='back',opacity:1}));m.castShadow=m.receiveShadow=true;
  if(p.at)m.position.set(p.at[0],0,p.at[1]);scene.add(m);named[p.name]=m;}
const n=S.thick.length,mark=['#12a150','#2563eb','#d6336c'],plain=k=>new THREE.Color(k%2?'#f3efe4':'#cfc8b8');
const cards=S.thick.map((t,k)=>{const c=new THREE.Color().setHSL(.78*k/(n-1),.72,.5+.08*(k%2));
  const m=new THREE.Mesh(new THREE.BoxGeometry(t*.86,S.card_y,S.card_z),new THREE.MeshStandardMaterial({color:c,roughness:.6}));m.castShadow=m.receiveShadow=true;scene.add(m);return m;});
const rainbow=cards.map(c=>c.material.color.clone());
window.draw=f=>{
  cards.forEach((c,k)=>c.material.color.copy(f.paint=='rainbow'?rainbow[k]:S.three.includes(k)?new THREE.Color(mark[S.three.indexOf(k)]):plain(k)));
  for(const k in f.angles)named[k].rotation.y=f.angles[k]*Math.PI/180;
  named.tray.position.x=named.comb.position.x=-f.comb;named.comb.position.z=f.lift;named.weight.position.set(f.weight,0,f.drop);
  f.cards.forEach((q,k)=>{cards[k].position.set(q[0],q[1],q[2]+f.drop*.92);cards[k].quaternion.set(q[4],q[5],q[6],q[3]);});
  const clip=f.cut?[plane]:[];for(const k in named)named[k].material.clippingPlanes=clip;
  const behind=Math.cos(f.turn*Math.PI/180)<0;named.back.material.opacity=behind?.16:1;named.back.material.depthWrite=!behind;named.back.castShadow=!behind;
  const lifted=f.kind=='lift';for(const k of ['hopper','pick','exit','idler','weight','idle','crank','wheel','pinion','back'])named[k].visible=!lifted;
  const at=new THREE.Vector3(...f.look),D=f.span/2/Math.tan(cam.fov*Math.PI/360)/cam.aspect,a=f.turn*Math.PI/180,e=.2;
  const side=new THREE.Vector3(Math.cos(lean),0,-Math.sin(lean)),dir=new THREE.Vector3(0,-Math.cos(a)*Math.cos(e),0).addScaledVector(side,Math.sin(a)*Math.cos(e)).addScaledVector(UP,Math.sin(e));
  cam.position.copy(at).addScaledVector(dir,D);cam.lookAt(at);
  const l=new THREE.Vector3(0,behind?420:-420,0).addScaledVector(UP,520).addScaledVector(side,behind?200:-200);sun.position.copy(l);
  const s=document.getElementById('says');s.textContent=f.says;s.style.color=`rgba(29,42,38,${f.fade})`;r.render(scene,cam);
  document.getElementById('tags').innerHTML=f.tags.map(g=>{const v=new THREE.Vector3(...g.at).project(cam),x=(v.x+1)/2*W,y=(1-v.y)/2*H,w=g.says.length*13+26;
    const bx=Math.min(W-w/2-8,Math.max(w/2+8,x+g.dx)),by=Math.min(H-26,Math.max(26,y+g.dy)),c=g.card<0?'#1d2a26':mark[S.three.indexOf(g.card)];
    return `<g opacity="${f.named}"><line x1="${x}" y1="${y}" x2="${bx}" y2="${by}" stroke="${c}" stroke-width="2.5"/><circle cx="${x}" cy="${y}" r="5" fill="${c}" stroke="#fff" stroke-width="1.5"/>`+
      `<rect x="${bx-w/2}" y="${by-19}" width="${w}" height="38" rx="8" fill="#fff" stroke="${c}" stroke-width="2"/><text x="${bx}" y="${by+7.5}" fill="${c}">${g.says}</text></g>`;}).join('');};
</script>"""


def scene(thick, t: Train = Train()) -> dict:
    d, out = t.d, []
    for name, (solid, colour, at) in shapes(t).items():
        xyz = []
        for v in solid.vals():
            p, tri = v.tessellate(0.15, 0.25)
            p = np.array([q.toTuple() for q in p])
            xyz += p[np.array(tri)].round(3).ravel().tolist()
        out.append({"name": name, "color": colour, "xyz": xyz, "at": at})
    a = math.radians(d.lean)
    return {"parts": out, "three": list(THREE), "thick": [float(x) for x in thick], "card_y": d.card_y, "card_z": d.card_z, "lean": d.lean,
            "table": -140 * math.sin(a) + (d.tray_floor - 12) * math.cos(a) - 2}


def phase_of(run, d: Dealer = Dealer()) -> float:
    """Where the comb stood when the run began, read from how it moved."""
    turns = [(float(t) - 0.05) * 4 for t in run["t"][10:400:13]]
    seen = run["comb"][10:400:13]
    tries = np.linspace(0, 2, 2001)
    return float(min(tries, key=lambda p: sum((d.comb_at(u, p) - s) ** 2 for u, s in zip(turns, seen))))


def film(three_js: str, run, lifted, out: str, workers: int = 4, only=None) -> int:
    from animate import SHOOT
    train, n = Train(), len(run["thick"])
    phase, todo = phase_of(run), []
    shots = storyboard(float(run["t"][-1]), float(lifted["t"][-1]), n, places(lifted["order"]))
    for i, f in enumerate(frames(shots)):
        if only is not None and i not in only:
            continue
        t, last = f["t"], float(run["t"][-1])
        move = {"lift": 0.0, "drop": 0.0}
        if f["kind"] == "lift":
            q, when = pose_at(lifted["t"], lifted["cards"], t), last
            move["lift"] = float(np.interp(t, lifted["t"], lifted["lift"]))
        else:
            q, when = pose_at(run["t"], run["cards"], t), t
            if f["kind"] == "load":
                move["drop"] = 130 * (1 - min(1.0, f["u"] / 0.6) ** 2)
        for k in THREE:
            q[k, :3] += f["raised"] * up_of(q[k])
        comb = float(np.interp(when, run["t"], run["comb"]))
        f["tags"] = tag_places(f.pop("names"), q, comb, move["lift"])
        todo.append({**f, **move, "n": len(todo), "comb": comb,
                     "weight": float(np.interp(when, run["t"], run["weight"])), "cards": q.round(3).tolist(),
                     "angles": {k: round(a % 360, 3) for k, a in train.angles(max(when - 0.05, 0) * 4, phase).items()}})
    with tempfile.TemporaryDirectory() as tmp:
        D = Path(tmp)
        (D / "three.js").write_bytes(Path(three_js).read_bytes())
        (D / "scene.js").write_text("const SCENE=" + json.dumps(scene(run["thick"], train)))
        (D / "page.html").write_text(PAGE)
        (D / "shoot.js").write_text(SHOOT)
        jobs = []
        for w in range(workers):
            (D / f"frames{w}.json").write_text(json.dumps(todo[w::workers]))
            jobs.append(subprocess.Popen(["node", str(D / "shoot.js"), tmp, str(w)]))
        if any([j.wait() for j in jobs]):
            raise RuntimeError("the browser could not draw the film")
        how = (["-vf", "scale=960:-1,tile=2x5", "-frames:v", "1"] if only is not None else
               ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow", "-movflags", "+faststart"])
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(D / "%05d.jpg"), *how, out], check=True)
    return len(todo)


if __name__ == "__main__":
    three, run, lifted, out = [*sys.argv[1:], "comb_dealer.mp4"][:4]
    run, lifted = np.load(run), np.load(lifted)
    if not run["clean"]:
        sys.exit("this run did not deal every card: not a fair film")
    print(film(three, run, lifted, out), "pictures")
