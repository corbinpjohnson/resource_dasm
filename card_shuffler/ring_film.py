"""A film of the ring: four piles in, 7 or 8 seconds of cranking, one shuffled deck out.

The cards are where the physics put them (ring.py).  The shapes are a display model of a
concept: how one crank reaches the four feeders and the ring is not designed yet, nor drawn.

Usage:  python ring_film.py THREE_MIN_JS run.npz [out.mp4]        run.npz is from ring.py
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

from dealer_film import FPS, _ease, _rod, pose_at
from ring import Ring, RingRig
from shuttle import _box, _prism_y

WAIT, RATE = 0.05, 4.0


@dataclass(frozen=True)
class Shot:
    start: float                   # s of the run
    stop: float
    lasts: float                   # s on the screen
    says: str
    look: tuple                    # mm, where the camera looks ...
    span: float                    # ... how wide it sees ...
    turn: float                    # ... from where round the machine, degrees ...
    tip: float                     # ... and from how high, degrees
    load: bool = False             # the piles come down
    away: float = 0.0              # how far the feeders have gone up at the end, mm
    comb: float = 0.0              # and the comb, beyond where the physics left it
    clear: float = 1.0             # how solid the hoppers and the rim look


def storyboard(done: float, end: float) -> list:
    """done: when the last card has landed.  end: when the comb is out."""
    T = lambda turns: WAIT + turns / RATE
    return [
        Shot(0, 0, 5, "Cut the deck into four rough piles. Drop one in each hopper", (0, 0, 135), 800, -62, 30, True),
        Shot(0, T(2.2), 9, "Each turn, every feeder lets one card go: four at a time", (110, -50, 95), 330, -38, 16, clear=0.3),
        Shot(T(2.2), T(6.2), 10, "Then the ring moves on, one slot or two, with no regular beat", (0, 0, 60), 470, -62, 50, clear=0.3),
        Shot(0, done, done, f"The whole deck at full speed: {done:.1f} seconds", (0, 0, 125), 740, -62, 32, clear=0.55),
        Shot(done, end, 5, "Take the feeders off, and lift out the comb", (0, 0, 100), 700, -62, 38, away=420, clear=0.55),
        Shot(end, end, 6, "Every part of the ring now holds cards from all four piles", (0, 0, 25), 430, -62, 48, away=420, comb=420, clear=0.3),
        Shot(end, end, 5, "Do it once more, and the order comes close to pure chance", (0, 0, 25), 460, -15, 58, away=420, comb=420, clear=0.3),
    ]


def frames(shots: list, fps: int = FPS) -> list:
    out, was, up, high = [], None, 0.0, 0.0
    for s in shots:
        n, to = round(s.lasts * fps), np.array([*s.look, s.span, s.turn, s.tip, s.clear], float)
        was = to if was is None else was
        for i in range(n):
            u = i / max(n - 1, 1)
            c = was + (to - was) * _ease(min(1.0, u * s.lasts / 1.5))
            rise = up + (s.away - up) * _ease(min(1.0, u * s.lasts / 1.6))
            out.append({"t": s.start + (s.stop - s.start) * u, "says": s.says, "drop": 190 * (1 - min(1.0, u / 0.7) ** 2) if s.load else 0.0,
                        "rise": rise, "high": high + (s.comb - high) * _ease(min(1.0, u * s.lasts / 1.6)), "look": c[:3].round(2).tolist(), "span": round(float(c[3]), 2), "turn": round(float(c[4]), 3),
                        "tip": round(float(c[5]), 3), "clear": round(float(c[6]), 3), "fade": round(min(1.0, i / fps / 0.25), 3)})
        was, up, high = to, s.away, s.comb
    return out


# ---------------------------------------------------------------- shapes
def _solid(corners) -> list:
    """Triangles of a block with eight corners: the first four go round one face, the others lie behind them."""
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return [corners[k] for a, b, c, d in faces for k in (a, b, c, a, c, d)]


def _mesh(solid) -> list:
    out = []
    for v in solid.vals():
        p, tri = v.tessellate(0.2, 0.25)
        p = np.array([q.toTuple() for q in p])
        out += list(p[np.array(tri)].reshape(-1, 3))
    return out


def comb(rig: RingRig) -> list:
    """The fins and their roofs: the same corners as in the physics."""
    r, hy, half = rig.r, rig.r.d.card_y / 2 + 0.6, rig.r.fin / 2
    step, top, tri = 2 * math.pi / r.slots, r.foot + r.roof, []
    for i in range(r.slots):
        F, P, G, Q = rig.frame(i * step), rig.foot(i * step), rig.frame((i + 1) * step), rig.foot((i + 1) * step)
        tri += _solid([P + F @ np.array([x, y, z]) for z in (0.6, top) for x, y in ((-half, -hy), (half, -hy), (half, hy), (-half, hy))])
        edge = [P + F @ np.array([-half, -hy, top]), Q + G @ np.array([-half - r.mouth, -hy, r.foot]),
                Q + G @ np.array([-half - r.mouth, hy, r.foot]), P + F @ np.array([-half, hy, top])]
        tri += _solid(edge + [e - np.array([0, 0, r.fin]) for e in edge])
    return tri


def shapes(rig: RingRig) -> dict:
    """name -> (triangles, colour, may be seen through)"""
    import cadquery as cq
    r, d = rig.r, rig.r.d
    sand, red, dark, blue, teal, orange = "#d8d2c2", "#c65a45", "#3b4a57", "#4a78b5", "#2f7d78", "#f0a030"
    disc = lambda a, z0, z1: cq.Workplane("XY").circle(a).extrude(z1 - z0).translate((0, 0, z0))
    walls = _box(d.gate, 62, -50, 50, -6, 0).union(_box(-2.4, -d.proud, -50, 50, d.pick_z + 9, 74))
    walls = walls.union(_box(-2.4, -0.3, -50, 50, -6, d.pick_z - 9.5)).union(_box(1.6, 4, -50, 50, d.exit_z - d.lip, d.exit_z - 5.3))
    walls = walls.union(_box(-2.4, -0.3, -50, 50, d.exit_z - d.throat, d.exit_z - 5))
    for y in (-50, 47):
        walls = walls.union(_prism_y([(-27, -36), (6, -36), (6, -6), (62, -6), (62, 74), (-27, 74)], y, y + 3))
    n, R = 28, d.pick_r
    arc = [(0, 0)] + [(R * math.cos(b), -R * math.sin(b)) for b in (-2 * math.pi * d.pick_arc * i / n for i in range(n + 1))]
    rim = r.foot * math.cos(math.radians(d.lean)) - 1
    return {
        "walls": (_mesh(walls), sand, True), "pick": (_mesh(_prism_y(arc, -30, 30).union(_rod(8.2, -30, 30)).union(_rod(3, -50, 50))), red, False),
        "exit": (_mesh(_rod(d.exit_r, -30, 30).union(_rod(2.5, -50, 50))), red, False),
        "idler": (_mesh(_rod(d.idler_r, -30, 30).union(_rod(2, -50, 50))), dark, False),
        "weight": (_mesh(_box(0, 8, -40, 40, d.push_from, d.push_to).union(_box(8, 22, -12, 12, 12, 24))), dark, False),
        "comb": (comb(rig), orange, False),
        "tray": (_mesh(disc(r.outer + 3, -6, 0).union(disc(r.inner, 0, 104))), blue, False),
        "rim": (_mesh(disc(r.outer + 3, 0, rim).cut(disc(r.outer, -1, rim + 1))), blue, True),
        "base": (_mesh(disc(r.outer + 16, -26, -8)), teal, False),
    }


def at(move, turn=None) -> list:
    """A 4 by 4 matrix, column by column, as three.js wants it."""
    M = np.eye(4)
    M[:3, 3] = move
    if turn is not None:
        M[:3, :3] = turn
    return M.T.round(5).ravel().tolist()


def about(axis: str, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) if axis == "y" else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def placed(rig: RingRig, turns: float, turned: float, lift: float, rise: float, drop: float, weights) -> dict:
    """Where every part is.  A name with a number is that feeder's own."""
    d, up = rig.r.d, np.array([0, 0, 1.0])
    out = {"tray": at((0, 0, 0), about("z", turned)), "rim": at((0, 0, 0), about("z", turned)), "base": at((0, 0, 0)), "comb": at(up * lift, about("z", turned))}
    for j in range(rig.r.feeders):
        P, F = rig.station(j)
        P = P + up * rise
        spin = about("y", 2 * math.pi * turns)
        out[f"walls{j}"] = at(P, F)
        out[f"pick{j}"] = at(P + F @ np.array([-d.pick_r, 0, d.pick_z]), F @ spin)
        out[f"exit{j}"] = at(P + F @ np.array([-d.exit_r, 0, d.exit_z]), F @ spin)
        out[f"idler{j}"] = at(P + F @ np.array([d.idler_r + 0.3, 0, d.exit_z]), F)
        out[f"weight{j}"] = at(P + F @ np.array([weights[j], 0, drop]), F)
    return out


PAGE = """<!DOCTYPE html><meta charset="utf-8"><style>
body{margin:0;background:#eef0ee;overflow:hidden}canvas{display:block}
#says{position:absolute;left:0;right:0;bottom:0;height:84px;background:#fff;text-align:center;font:600 40px/80px "DejaVu Sans",Arial,sans-serif;color:#1d2a26;white-space:nowrap}
#tags{position:absolute;left:0;top:0}#tags text{font:600 25px "DejaVu Sans",Arial,sans-serif;text-anchor:middle;fill:#1d2a26}
</style><svg id="tags" width="1280" height="636"></svg><div id="says"></div><script src="three.js"></script><script src="scene.js"></script><script>
const S=SCENE,W=1280,H=636,r=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setPixelRatio(devicePixelRatio);r.setSize(W,H);
r.shadowMap.enabled=true;r.shadowMap.type=THREE.PCFSoftShadowMap;document.body.appendChild(r.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color('#eef0ee');scene.fog=new THREE.Fog('#eef0ee',2200,7000);
const cam=new THREE.PerspectiveCamera(20,W/H,40,20000);cam.up.set(0,0,1);
scene.add(new THREE.HemisphereLight('#ffffff','#b9c0bb',2.1));
const sun=new THREE.DirectionalLight('#ffffff',2.1);sun.position.set(...(S.sun||[260,-420,760]));sun.castShadow=true;sun.shadow.mapSize.set(4096,4096);sun.shadow.bias=-0.0006;sun.shadow.normalBias=0.6;
Object.assign(sun.shadow.camera,{left:-520,right:520,top:520,bottom:-520,near:50,far:1800});scene.add(sun);
const table=new THREE.Mesh(new THREE.PlaneGeometry(30000,30000),new THREE.MeshStandardMaterial({color:'#dfe3df',roughness:1}));table.position.z=S.table;table.receiveShadow=true;scene.add(table);
const named={};
for(const p of S.parts){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(p.xyz,3));g.computeVertexNormals();
  for(const n of p.names){const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:p.color,roughness:.75,side:THREE.DoubleSide,transparent:p.glass}));
    m.castShadow=!p.glass;m.receiveShadow=true;m.matrixAutoUpdate=false;m.renderOrder=p.glass?2:0;scene.add(m);named[n]=[m,p.glass];}}
const n=S.thick.length,cards=S.thick.map((t,k)=>{const c=new THREE.Color().setHSL(.8*k/(n-1),.75,.5+.06*(k%2));
  const m=new THREE.Mesh(new THREE.BoxGeometry(t*.86,S.card_y,S.card_z),new THREE.MeshStandardMaterial({color:c,roughness:.6}));m.castShadow=m.receiveShadow=true;scene.add(m);return m;});
window.draw=f=>{
  for(const k in f.parts){const [m,glass]=named[k];m.matrix.fromArray(f.parts[k]);m.visible=!(f.hide||[]).includes(k);if(glass){m.material.opacity=f.clear;m.material.depthWrite=f.clear>.95;}}
  f.cards.forEach((q,k)=>{cards[k].position.set(q[0],q[1],q[2]);cards[k].quaternion.set(q[4],q[5],q[6],q[3]);});
  const at=new THREE.Vector3(...f.look),D=f.span/2/Math.tan(cam.fov*Math.PI/360)/cam.aspect,a=f.turn*Math.PI/180,e=f.tip*Math.PI/180;
  cam.position.set(at.x+D*Math.cos(a)*Math.cos(e),at.y+D*Math.sin(a)*Math.cos(e),at.z+D*Math.sin(e));cam.lookAt(at);
  const s=document.getElementById('says');s.textContent=f.says;s.style.color=`rgba(29,42,38,${f.fade})`;r.render(scene,cam);
  pen.font='600 40px "DejaVu Sans",Arial,sans-serif';s.style.fontSize=Math.min(40,40*1240/pen.measureText(f.says).width)+'px';
  pen.font='600 25px "DejaVu Sans",Arial,sans-serif';
  document.getElementById('tags').innerHTML=(f.tags||[]).map(g=>{const v=new THREE.Vector3(...g.at).project(cam),x=(v.x+1)/2*W,y=(1-v.y)/2*H,w=pen.measureText(g.says).width+28;
    const bx=Math.min(W-w/2-8,Math.max(w/2+8,x+g.to[0])),by=Math.min(H-30,Math.max(30,y+g.to[1]));
    return `<g opacity="${g.seen}"><line x1="${x}" y1="${y}" x2="${bx}" y2="${by}" stroke="#1d2a26" stroke-width="2.5"/><circle cx="${x}" cy="${y}" r="6" fill="#1d2a26" stroke="#fff" stroke-width="2"/>`+
      `<rect x="${bx-w/2}" y="${by-22}" width="${w}" height="44" rx="9" fill="#fff" stroke="#1d2a26" stroke-width="2"/><text x="${bx}" y="${by+9}">${g.says}</text></g>`;}).join('');};
const pen=document.createElement('canvas').getContext('2d');
</script>"""


def shoot(three_js: str, todo: list, made: list, thick, d, out: str, workers: int = 4, table: float = -26, sheet: bool = False, sharp: float = 1.0, sun=None) -> int:
    """Draw the pictures in a browser and make a film of them, or with `sheet` one page of them ("3x8": so many side by side and so many rows).  Also used by row_film.py."""
    from animate import SHOOT
    with tempfile.TemporaryDirectory() as tmp:
        D = Path(tmp)
        (D / "three.js").write_bytes(Path(three_js).read_bytes())
        (D / "scene.js").write_text("const SCENE=" + json.dumps({"parts": made, "thick": [float(x) for x in thick], "card_y": d.card_y, "card_z": d.card_z, "table": table, "sun": sun}))
        (D / "page.html").write_text(PAGE)
        (D / "shoot.js").write_text(SHOOT)
        jobs = []
        for w in range(workers):
            (D / f"frames{w}.json").write_text(json.dumps(todo[w::workers]))
            jobs.append(subprocess.Popen(["node", str(D / "shoot.js"), tmp, str(w), str(sharp)]))
        if any([j.wait() for j in jobs]):
            raise RuntimeError("the browser could not draw the film")
        how = (["-vf", f"scale=960:-1,tile={'2x5' if sheet is True else sheet + ':color=0xeef0ee'}", "-frames:v", "1"] if sheet else
               ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow", "-movflags", "+faststart"])
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(D / "%05d.jpg"), *how, out], check=True)
    return len(todo)


def film(three_js: str, run, out: str, workers: int = 4, only=None) -> int:
    rig, todo, t = RingRig(), [], run["t"]
    ends = float(t[np.argmax(run["lift"] > 0) - 1])
    for i, f in enumerate(frames(storyboard(ends, float(t[-1])))):
        if only is not None and i not in only:
            continue
        now = f["t"]
        q = pose_at(t, run["cards"], now)
        for k, j in enumerate(run["pile"]):                              # a pile comes down along its hopper
            q[k, :3] += rig.station(int(j))[1][:, 2] * f["drop"]
        weights = [float(np.interp(now, t, run["weight"][:, j])) for j in range(4)]
        turns = max(min(now, ends) - WAIT, 0) * RATE
        parts = placed(rig, turns, float(np.interp(now, t, run["comb"])), float(np.interp(now, t, run["lift"])) + f["high"], f["rise"], f["drop"], weights)
        todo.append({**f, "n": len(todo), "cards": q.round(3).tolist(), "parts": parts})
    many = ("walls", "pick", "exit", "idler", "weight")
    made = [{"names": [f"{k}{j}" for j in range(4)] if k in many else [k], "color": c, "glass": g, "xyz": np.array(x).round(3).ravel().tolist()}
            for k, (x, c, g) in shapes(rig).items()]
    return shoot(three_js, todo, made, run["thick"], rig.r.d, out, workers, sheet=only is not None)


if __name__ == "__main__":
    three, run, out = [*sys.argv[1:], "ring.mp4"][:3]
    run = np.load(run)
    if not run["clean"]:
        sys.exit("this run did not deal every card: not a fair film")
    print(film(three, run, out), "pictures")
