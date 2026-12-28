"""A film of the shuttle: follow one green card from the deck to its tray.

Nothing is drawn by hand.  record() runs the physics (shuttle_sim.py) and notes where
every card is; storyboard() decides which moments to show, how slowly, and what to say;
film() draws them in a browser (three.js) with the shape of the printed parts, cut
open at the front, and joins the pictures up with ffmpeg.

Usage:  python animate.py THREE_MIN_JS [out.mp4] [run.npz]

THREE_MIN_JS is build/three.min.js of three 0.160 (npm pack three@0.160.0).  A run of
100 cards takes the physics about two minutes; with run.npz it is kept, and used again.
Needs node with playwright, and ffmpeg.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shuttle import Shuttle, parts
from shuttle_sim import MM, Deck, Hand, Rig

GREEN = 10          # counted from 0 at the bottom: the middle card of the fourth stroke
FPS = 30


# ---------------------------------------------------------------- what happened
@dataclass
class Record:
    t: np.ndarray        # (frames,) s
    slider: np.ndarray   # (frames,) mm from the centre
    weight: np.ndarray   # (frames,) mm, underside of the weight
    cards: np.ndarray    # (frames, cards, 7): x y z in mm, then a quaternion w x y z
    thick: np.ndarray    # (cards,) mm
    clean: bool

    def save(self, path) -> None:
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path) -> "Record":
        with np.load(path) as f:
            return cls(**{k: f[k] for k in f.files if k != "clean"}, clean=bool(f["clean"]))


def record(n: int = 100, seed: int = 2) -> Record:
    rig = Rig(Shuttle(), Deck(n=n, edge="flat", card_t=0.58, card_t_spread=0.03), Hand(), seed)
    rows = []

    def watch(r):
        q = r.data.qpos[r.adr[:, None] + np.arange(7)].copy()
        q[:, :3] /= MM
        rows.append((r.data.time, r.data.qpos[r.sq] / MM, r.data.body("weight").xpos[2] / MM, q))
    rig.watch = watch
    done = rig.run()
    t, x, z, q = zip(*rows)
    return Record(np.array(t), np.array(x), np.array(z), np.array(q, dtype=np.float32), np.array(rig.thick), done.clean)


@dataclass(frozen=True)
class Journey:
    """When one card's story turns, in seconds of the run."""
    calls: float         # the stroke before it ends, and the slider starts back
    drops_in: float      # the card lies in the window
    leaves: float        # its own stroke starts
    over_edge: float     # its middle passes the edge of the table
    lands: float         # it has come to rest in the tray
    side: str            # "left" or "right"
    place: int           # its place in its pile, 1 = bottom, when the deck is gone
    pile: int            # and how many cards that pile has


def journey(r: Record, card: int, s: Shuttle = Shuttle()) -> Journey:
    x, z = r.cards[:, card, 0], r.cards[:, card, 2]
    over = int(np.argmax(np.abs(x) > s.floor_x))
    if abs(x[over]) <= s.floor_x:
        raise ValueError(f"card {card} never leaves the table")
    centred = np.abs(r.slider) < 1.0
    leaves = int(np.flatnonzero(centred[:over])[-1])
    out = np.flatnonzero(np.abs(r.slider[:leaves]) > s.stroke - 1.0)
    calls = int(out[-1]) if len(out) else 0
    drops = calls + int(np.argmax(z[calls:over] < s.depth))
    speed = np.linalg.norm(np.diff(r.cards[over:, card, :3], axis=0), axis=1)
    still = np.convolve(speed, np.ones(5), "valid") < 0.5            # 50 ms with hardly a move ...
    low = z[over:over + len(still)] < -s.floor_t                     # ... and below the table
    lands = over + int(np.argmax(still & low))
    end = r.cards[-1]
    mine = np.flatnonzero((end[:, 2] < 0) & (np.sign(end[:, 0]) == np.sign(end[card, 0])))
    return Journey(*(float(r.t[k]) for k in (calls, drops, leaves, over, lands)), "left" if x[over] < 0 else "right",
                   int(np.sum(end[mine, 2] <= end[card, 2])), len(mine))


# ---------------------------------------------------------------- what to show
@dataclass(frozen=True)
class Shot:
    start: float         # of the run, s
    stop: float
    lasts: float         # on the screen, s
    says: str
    look: tuple[float, float, float]     # where the camera looks at the end of the shot, mm
    span: float                          # and how wide it sees, mm


def storyboard(r: Record, card: int = GREEN, s: Shuttle = Shuttle()) -> list[Shot]:
    j = journey(r, card, s)
    way = -1 if j.side == "left" else 1
    wide, middle = 440.0, (0.0, 0.0, 0.0)
    slow = lambda a, b, times: (b - a) * times
    t0, end = float(r.t[0]), float(r.t[-1])
    settled = min(j.lands + 0.05, end)
    return [
        Shot(t0, t0, 2.5, "Follow the green card", middle, wide),
        Shot(t0, j.calls, slow(t0, j.calls, 1.5), "Each push slides three cards off the bottom of the deck", middle, wide),
        Shot(j.calls, j.leaves, slow(j.calls, j.leaves, 9), "The slot comes back, and the next three drop in. Green is one of them",
             (way * 6.0, 0.0, 12.0), 150.0),
        Shot(j.leaves, j.over_edge, slow(j.leaves, j.over_edge, 16), "The slider carries them out. The wall holds back the rest",
             (way * 45.0, 0.0, -4.0), 200.0),
        Shot(j.over_edge, settled, slow(j.over_edge, settled, 14), "Past the edge of the table, they fall into the tray",
             (way * 72.0, 0.0, -32.0), 230.0),
        Shot(settled, end, 7.0, "Left or right, as you like, until the deck is gone", middle, wide),
        Shot(end, end, 4.0, f"Green was card {card + 1} from the bottom. Now it is card {j.place} in the {j.side} pile", middle, wide),
    ]


def _ease(u: float) -> float:
    return u * u * (3 - 2 * u)


def frames(shots: list[Shot], fps: int = FPS) -> list[dict]:
    """One entry for each picture: the moment of the run, the camera and the words."""
    out, look, span = [], np.array(shots[0].look), shots[0].span
    for shot in shots:
        n = max(1, round(shot.lasts * fps))
        settle = min(1.0, 1.6 / shot.lasts)                          # the camera moves early in a shot, then holds
        for k in range(n):
            u = k / n
            c = _ease(min(1.0, u / settle))
            fade = min(1.0, k / fps / 0.3, (n - k) / fps / 0.3)
            out.append({"t": shot.start + (shot.stop - shot.start) * u, "says": shot.says, "fade": round(fade, 3),
                        "look": [float(v) for v in look + (np.array(shot.look) - look) * c],
                        "span": float(span + (shot.span - span) * c)})
        look, span = np.array(shot.look), shot.span
    return out


def pose_at(r: Record, t: float) -> tuple[float, float, np.ndarray]:
    """Slider, weight and cards at any moment, between the ones recorded."""
    i = int(np.clip(np.searchsorted(r.t, t, side="right") - 1, 0, len(r.t) - 2))
    u = float(np.clip((t - r.t[i]) / (r.t[i + 1] - r.t[i]), 0, 1))
    a, b = r.cards[i], r.cards[i + 1].copy()
    b[np.sum(a[:, 3:] * b[:, 3:], axis=1) < 0, 3:] *= -1             # the short way round
    q = a + (b - a) * u
    q[:, 3:] /= np.linalg.norm(q[:, 3:], axis=1, keepdims=True)
    return float(r.slider[i] + (r.slider[i + 1] - r.slider[i]) * u), float(r.weight[i] + (r.weight[i + 1] - r.weight[i]) * u), q


def path_to(r: Record, card: int, t: float, step: float = 0.4) -> list[list[float]]:
    """The way the card has come by time t: points at least step mm apart."""
    now = pose_at(r, t)[2][card, :3]
    pts = [r.cards[0, card, :3]]
    for p in r.cards[r.t <= t, card, :3]:
        if np.linalg.norm(p - pts[-1]) >= step:
            pts.append(p)
    if np.linalg.norm(now - pts[-1]) > 1e-6:
        pts.append(now)
    return [[round(float(v), 3) for v in p] for p in pts]


# ---------------------------------------------------------------- drawing it
PAGE = """<!DOCTYPE html><meta charset="utf-8"><style>
body{margin:0;background:#eef0ee;overflow:hidden}canvas{display:block}
#says{position:absolute;left:0;right:0;bottom:0;height:84px;line-height:80px;background:#fff;text-align:center;font:600 30px/80px "DejaVu Sans",Arial,sans-serif;color:#1d2a26}
</style><div id="says"></div><script src="three.js"></script><script src="scene.js"></script><script>
const S=SCENE, W=1280, H=636, CUT=-46.3;
const r=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true}); r.setSize(W,H); r.localClippingEnabled=true;
r.shadowMap.enabled=true; r.shadowMap.type=THREE.PCFSoftShadowMap; document.body.appendChild(r.domElement);
const scene=new THREE.Scene(); scene.background=new THREE.Color('#eef0ee');
const cam=new THREE.PerspectiveCamera(11,W/H,10,9000); cam.up.set(0,0,1);
scene.add(new THREE.HemisphereLight('#ffffff','#b9c0bb',1.9));
const sun=new THREE.DirectionalLight('#ffffff',2.0); sun.position.set(-160,-420,420); sun.castShadow=true;
sun.shadow.mapSize.set(2048,2048); sun.shadow.bias=-0.0006; sun.shadow.normalBias=0.6;
Object.assign(sun.shadow.camera,{left:-220,right:220,top:220,bottom:-220,near:50,far:1200}); scene.add(sun);
const table=new THREE.Mesh(new THREE.PlaneGeometry(4000,4000),new THREE.MeshStandardMaterial({color:'#dfe3df',roughness:1})); table.position.z=-S.tray_d-0.05; table.receiveShadow=true; scene.add(table);
const clip=[new THREE.Plane(new THREE.Vector3(0,1,0),-CUT)];           // everything printed is cut open at the front
const named={};
for(const p of S.parts){
  const g=new THREE.BufferGeometry(); g.setAttribute('position',new THREE.Float32BufferAttribute(p.xyz,3)); g.computeVertexNormals();
  const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:p.color,roughness:.75,clippingPlanes:clip,clipShadows:true}));
  m.castShadow=m.receiveShadow=true;
  const inside=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:p.cut,side:THREE.BackSide,clippingPlanes:clip}));   // the cut face
  const o=new THREE.Group(); o.add(m,inside); scene.add(o); named[p.name]=o;
}
const cards=S.thick.map((t,k)=>{
  const green=k===S.green, g=new THREE.BoxGeometry(S.card_x,S.card_y,t*0.86);
  const m=new THREE.Mesh(g,new THREE.MeshStandardMaterial({color:green?'#12b04a':(k%2?'#fbfaf5':'#c9cec9'),roughness:.6,emissive:green?'#0a7a30':'#000000',emissiveIntensity:.45}));
  m.castShadow=m.receiveShadow=true; scene.add(m); return m;});
let trail=null; const ink=new THREE.MeshBasicMaterial({color:'#12b04a',transparent:true,opacity:.8,depthTest:false});
const head=new THREE.Mesh(new THREE.SphereGeometry(1,20,14),ink); head.renderOrder=11; scene.add(head);
window.draw=f=>{
  named.slider.position.set(f.slider,0,0.05); named.weight.position.z=f.weight-S.weight_z;
  f.cards.forEach((q,k)=>{cards[k].position.set(q[0],q[1],q[2]); cards[k].quaternion.set(q[4],q[5],q[6],q[3]);});
  if(trail){scene.remove(trail); trail.geometry.dispose(); trail=null;}
  const front=f.path.map(p=>new THREE.Vector3(p[0],-S.card_y/2-1.5,p[2])), w=f.span/440;    // drawn along the card's front edge
  if(front.length>1){const c=new THREE.CurvePath(); for(let i=1;i<front.length;i++)c.add(new THREE.LineCurve3(front[i-1],front[i]));
    trail=new THREE.Mesh(new THREE.TubeGeometry(c,Math.min(600,front.length*3),1.1*w,8,false),ink); trail.renderOrder=10; scene.add(trail);}
  head.position.copy(front[front.length-1]); head.scale.setScalar(2.1*w);
  const at=new THREE.Vector3(...f.look), d=f.span/2/Math.tan(cam.fov*Math.PI/360)/cam.aspect, up=0.20;
  cam.position.set(at.x,at.y-d*Math.cos(up),at.z+d*Math.sin(up)); cam.lookAt(at);
  const says=document.getElementById('says'); says.textContent=f.says; says.style.color=`rgba(29,42,38,${f.fade})`;
  r.render(scene,cam);
};
</script>"""

SHOOT = """const {chromium}=require('playwright'),fs=require('fs');
(async()=>{const [dir,part,sharp]=process.argv.slice(2);const all=JSON.parse(fs.readFileSync(dir+'/frames'+part+'.json'));
const b=await chromium.launch({args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--allow-file-access-from-files']});
const p=await b.newPage({viewport:{width:1280,height:720},deviceScaleFactor:+sharp||1});p.on('pageerror',e=>{console.error(String(e));process.exit(1)});
await p.goto('file://'+dir+'/page.html');
for(const f of all){await p.evaluate(f=>draw(f),f);await p.screenshot({path:dir+'/'+String(f.n).padStart(5,'0')+'.jpg',type:'jpeg',quality:93});}
await b.close();})();"""


def scene(r: Record, card: int, s: Shuttle = Shuttle()) -> dict:
    """The printed parts as triangles, and the cards."""
    looks = {"body": ("#2f7d78", "#1f5a56"), "end": ("#2f7d78", "#1f5a56"), "tower": ("#d8d2c2", "#a49c88"),
             "slider": ("#f0a030", "#c87a10"), "weight": ("#c65a45", "#96402f")}
    built = parts(s)
    built["end2"] = built["end"].rotate((0, 0, 0), (0, 0, 1), 180)
    out = []
    for name, solid in built.items():
        v, tri = solid.val().tessellate(0.1, 0.2)
        xyz = np.array([p.toTuple() for p in v])[np.array(tri)].round(3)
        color, cut = looks[name.rstrip("2")]
        out.append({"name": name, "color": color, "cut": cut, "xyz": xyz.ravel().tolist()})
    return {"parts": out, "green": card, "thick": [float(t) for t in r.thick], "card_x": s.card_x, "card_y": s.card_y,
            "tray_d": s.tray_d, "weight_z": s.tower_bottom + 0.1}


def film(r: Record, three_js: str, out: str, card: int = GREEN, workers: int = 4, only=None) -> int:
    """Draw every frame (or only those numbered) and write the film.  Returns how many were drawn."""
    todo = []
    for n, f in enumerate(frames(storyboard(r, card))):
        if only is None or n in only:
            x, z, q = pose_at(r, f["t"])
            todo.append({**f, "n": len(todo), "slider": x, "weight": z, "cards": q.round(4).tolist(), "path": path_to(r, card, f["t"])})
    with tempfile.TemporaryDirectory() as d:
        D = Path(d)
        (D / "three.js").write_bytes(Path(three_js).read_bytes())
        (D / "scene.js").write_text("const SCENE=" + json.dumps(scene(r, card)))
        (D / "page.html").write_text(PAGE)
        (D / "shoot.js").write_text(SHOOT)
        jobs = []
        for w in range(workers):
            (D / f"frames{w}.json").write_text(json.dumps(todo[w::workers]))
            jobs.append(subprocess.Popen(["node", str(D / "shoot.js"), d, str(w)]))
        if any([j.wait() for j in jobs]):
            raise RuntimeError("the browser could not draw the film")
        if only is not None:                                         # a contact sheet, to check the look
            tile = ["-vf", "scale=960:-1,tile=2x4", "-frames:v", "1"]
        else:
            tile = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "slow", "-movflags", "+faststart"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(D / "%05d.jpg"), *tile, out], check=True)
    return len(todo)


if __name__ == "__main__":
    three, out, kept = [*sys.argv[1:], *["", "green_card.mp4", ""][len(sys.argv) - 1:]]
    if kept and Path(kept).exists():
        run = Record.load(kept)
    else:
        run = record()
        if kept:
            run.save(kept)
    if not run.clean:
        sys.exit("this run did not deal every card: not a fair film")
    print(film(run, three, out), "pictures")
