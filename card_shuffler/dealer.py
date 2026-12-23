"""The comb dealer: drop the whole deck in, turn a crank, lift out one shuffled deck.

A roller feeds the deck one card at a time.  Each card falls into one of eight slots of a
comb that shuttles to and fro below, so cards that were neighbours land in different slots.
Lifting the comb out leaves the cards standing in one tray: no splitting, no piles.

What the physics engine taught (Rig below; tests: TestTheCombDealer...):

* Gravity alone cannot do it.  Dropped together, cards arrive faster than they can settle.
  Something has to let them go one by one: here a roller and a gate one card wide.
* One roller is not enough.  When it lets go of a card, the deck pins the card's tail
  against the wall.  A second pair of rollers under the gate pulls it clear.
* The comb must stand still while a card goes in.  If it creeps, it sweeps the card away.
  So the pick roller is cut away, one turn feeds one card, and an internal Geneva wheel on
  the same shaft moves the comb only between cards.
* Each slot has a sloping roof with its mouth on the uphill side.  The machine leans back,
  so cards in a slot lie downhill, and the next card comes in beside them, not on top.
  It has to lean well back: at 20 degrees 1 card in 90 of a full deck landed on top.

Frame: the machine's own.  x through the deck, y along the rollers, z against the feed;
x = 0 is the face of the first card, z = 0 the floor under the deck.  The machine leans
back by `lean`, so gravity has a part along -x that presses the deck on the roller.

Usage:  python dealer.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field

import numpy as np

MM = 1e-3


@dataclass(frozen=True)
class Dealer:
    # the card stands with its short side along the feed
    card_z: float = 67.0
    card_y: float = 92.0
    lean: float = 30.0             # degrees.  At 20 the cards in a full slot rock across its mouth when the comb stops
    gate: float = 0.80             # one sleeved card goes through; at 0.88 the next one creeps in behind it
    # --- rollers (rubber bands or TPU on the printed drums) -----------------
    pick_r: float = 12.0
    pick_z: float = 11.0
    pick_arc: float = 0.45         # part of a turn in which the pick roller touches the deck
    exit_r: float = 7.0
    exit_z: float = -15.0
    exit_fast: float = 1.6         # surface speed of the exit roller over the pick roller's
    idler_r: float = 5.0
    throat: float = 20.0           # below the exit rollers a guide keeps the card's back straight for this far ...
    lip: float = 8.0               # ... but in front it ends here: a card must be free to follow its nose
    # --- comb ---------------------------------------------------------------
    slots: int = 8
    pitch: float = 18.0            # room for 16 cards beside the mouth: at 17 a full slot sometimes held one up
    mouth: float = 8.0             # opening of a slot, at its uphill side
    roof: float = 18.0             # a roof falls this far to its mouth
    fin: float = 1.2
    comb_top: float = -80.0
    # --- drive ----------------------------------------------------------------
    geneva: int = 8                # slots of the internal Geneva wheel
    comb_starts: float = 1.10      # turns after a card starts, the comb begins to move
    gear_a: int = 68               # teeth round the Geneva wheel ...
    gear_b: int = 80               # ... and on the half-toothed pinion's shaft
    crank_up: int = 3              # turns of the pick roller for one of the crank

    @property
    def roof_foot(self) -> float:
        return self.comb_top - self.roof

    @property
    def tray_floor(self) -> float:
        return self.roof_foot - self.card_z - 3.0

    @property
    def width(self) -> float:
        return self.slots * self.pitch

    @property
    def stroke(self) -> float:
        """Short of the comb's width, so that no card meets an end wall, but far enough to fill the last slot."""
        return self.width - 7.0

    @property
    def strokes_per_card(self) -> float:
        return 2.0 * self.gear_a / self.gear_b / self.geneva

    # --- the drive as a law of motion: everything follows the pick roller -------
    def geneva_turn(self, turns: float) -> float:
        """Turns of the Geneva wheel after so many turns of the pick roller."""
        n, m = self.geneva, math.sin(math.pi / self.geneva)
        moving = 0.5 + 1.0 / n                      # an internal Geneva moves for more than half of each turn
        whole = math.floor(turns - self.comb_starts)
        part = min((turns - self.comb_starts - whole) / moving, 1.0)
        a = (part - 0.5) * 2 * math.pi * moving
        return (whole + 0.5) / n + math.atan2(m * math.sin(a), 1 + m * math.cos(a)) / (2 * math.pi)

    def comb_at(self, turns: float, phase: float = 0.0) -> float:
        """How far the comb stands to the left, mm.  phase: 0 to 2, where it stood at the start."""
        u = (phase + self.geneva_turn(turns) * 2.0 * self.gear_a / self.gear_b) % 2.0
        return 2.5 + self.stroke * (u if u < 1 else 2 - u)

    def crank_turns(self, cards: int) -> float:
        return cards / self.crank_up


# ---------------------------------------------------------------- how well it mixes
def deal(deck: list, d: Dealer, phase: float) -> list:
    """The order in the tray, if every card lands in the slot under the gate."""
    slots = [[] for _ in range(d.slots)]
    for k, card in enumerate(deck):
        s = d.comb_at(k + 0.9, phase)
        slots[min(d.slots - 1, int((s + d.mouth / 2 + d.fin) // d.pitch))].append(card)
    return [c for s in slots for c in s]


def together(order) -> float:
    """The share of neighbours that were neighbours before."""
    return sum(abs(a - b) == 1 for a, b in zip(order, order[1:])) / (len(order) - 1)


def runs(order) -> int:
    """Rising sequences: 1 for a new deck, 2 after one perfect riffle, about n/2 for a random order."""
    at = {c: i for i, c in enumerate(order)}
    return 1 + sum(at[c + 1] < at[c] for c in range(len(order) - 1))


def riffle(deck: list, rng: random.Random) -> list:
    """One hand riffle, as people do them (Gilbert, Shannon and Reeds)."""
    cut = sum(rng.random() < 0.5 for _ in deck)
    a, b, out = deck[:cut], deck[cut:], []
    while a or b:
        out.append(a.pop(0) if rng.random() * (len(a) + len(b)) < len(a) else b.pop(0))
    return out


# ---------------------------------------------------------------- physics
@dataclass
class Result:
    n: int
    out: dict                      # card -> turns of the pick roller when it left the rollers
    slot: list                     # card -> slot, or None if it is not standing in one
    order: list                    # the cards in the tray, from the downhill end
    turns: float
    unstable: bool
    record: list = field(default_factory=list, repr=False)
    thick: list = field(default_factory=list, repr=False)

    @property
    def dealt(self) -> int:
        return len(self.out)

    @property
    def singly(self) -> bool:
        """One at a time, and in the order of the deck."""
        by_time = sorted(self.out, key=self.out.get)
        t = sorted(self.out.values())
        return by_time == sorted(by_time) and all(b - a > 0.3 for a, b in zip(t, t[1:]))

    @property
    def clean(self) -> bool:
        return not self.unstable and self.dealt == self.n and self.singly and None not in self.slot

    @property
    def counts(self) -> list:
        return [self.slot.count(i) for i in range(max((s for s in self.slot if s is not None), default=0) + 1)]


@dataclass
class Rig:
    d: Dealer = Dealer()
    n: int = 20
    seed: int = 0
    rate: float = 4.0              # cards (turns of the pick roller) a second
    card_t: float = 0.58
    spread: float = 0.03
    mu: float = 0.22               # sleeve on sleeve
    mu_print: float = 0.30         # sleeve on print
    rubber: float = 0.9
    weight: float = 0.15           # kg, behind the deck
    nip: float = 2.5                # N, the idler on the exit roller
    exit_roller: bool = True
    comb_creeps: bool = False      # for the tests: the comb moves all the time instead of between cards
    watch_every: float = 0.0       # s; keep every card's place this often
    timestep: float = 1.25e-4
    give_up: float = 1.6           # stop after this many times the turns it should need

    def xml(self, thick) -> str:
        d, hy = self.d, self.d.card_y / 2 + 1

        def box(x0, x1, y0, y1, z0, z1, more=""):
            return (f'<geom type="box" pos="{(x0+x1)/2*MM} {(y0+y1)/2*MM} {(z0+z1)/2*MM}" '
                    f'size="{abs(x1-x0)/2*MM} {abs(y1-y0)/2*MM} {abs(z1-z0)/2*MM}" {more}/>')

        def drum(r, half=30, more=""):
            return f'<geom type="cylinder" size="{r*MM} {half*MM}" euler="{math.pi/2} 0 0" {more}/>'
        top, ez = d.card_z + 6, d.exit_z
        fixed = [box(d.gate, self.n * self.card_t + 30, -hy, hy, -6, 0),
                 box(-2, -0.3, -hy, hy, -6, d.pick_z - 9), box(-2, -0.3, -hy, hy, d.pick_z + 8, top),
                 box(-2, -0.3, -hy, hy, ez - d.throat, ez - 5), box(1.6, 3.4, -hy, hy, ez - d.lip, ez - 5)]
        fixed += [box(-160, 170, s * hy, s * (hy + 3), d.tray_floor - 5, top) for s in (-1, 1)]
        # the pick roller: a drum cut away except for an arc, here a row of thin rods round that arc
        rods, r0 = [], 2.5
        for i in range(15):
            a = 2 * math.pi * d.pick_arc * (i / 14)
            rods.append(f'<geom type="cylinder" size="{r0*MM} {30*MM}" pos="{(d.pick_r-r0)*math.cos(a)*MM} 0 {(d.pick_r-r0)*math.sin(a)*MM}" '
                        f'euler="{math.pi/2} 0 0" friction="{self.rubber} 0.001 0.0001" priority="1" mass="0.3"/>')
        rubber = f'friction="{self.rubber} 0.001 0.0001" priority="1" mass="5"'
        exits = "" if not self.exit_roller else f'''
<body name="exit" pos="{-d.exit_r*MM} 0 {ez*MM}"><joint name="exit" type="hinge" axis="0 1 0"/>{drum(d.exit_r, more=rubber)}</body>
<body name="idler" pos="{(d.idler_r+0.3)*MM} 0 {ez*MM}"><joint name="press" type="slide" axis="1 0 0" stiffness="{self.nip/0.004}" springref="-0.004" limited="true" range="0 0.004" damping="2"/>
 <joint name="spin" type="hinge" axis="0 1 0" damping="1e-6"/>{drum(d.idler_r, more='friction="0.4 0.001 0.0001" priority="1" mass="0.01"')}</body>'''
        comb, f, zt, zr = [], d.fin / 2, d.comb_top, d.roof_foot
        for i in range(d.slots + 1):
            x = i * d.pitch
            comb.append(box(x - f, x + f, -hy, hy, d.tray_floor + 0.5, zt - (1 if i < d.slots else 0)))
            if i < d.slots:
                p, q = (x - f, zt), (x + d.pitch - f - d.mouth, zr)
                l = math.dist(p, q)
                ux, uz = (q[0] - p[0]) / l, (q[1] - p[1]) / l
                comb.append(f'<geom type="box" pos="{((p[0]+q[0])/2+f*uz)*MM} 0 {((p[1]+q[1])/2-f*ux)*MM}" size="{l/2*MM} {hy*MM} {f*MM}" euler="0 {-math.atan2(uz, ux)} 0"/>')
        comb += [box(-f - 1, -f, -hy, hy, zt, zt + 12), box(d.width, d.width + 1.2, -hy, hy, zt - 1, zt + 12)]
        tray = [box(-4, d.width + 4, -hy, hy, d.tray_floor - 3, d.tray_floor),
                box(-4, -f - 0.3, -hy, hy, d.tray_floor, d.roof_foot), box(d.width + f + 0.3, d.width + 4, -hy, hy, d.tray_floor, d.roof_foot)]
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        cards = "".join(f'<body name="c{k}"><freejoint/><geom type="box" class="card" size="{t/2*MM} {d.card_y/2*MM} {d.card_z/2*MM}" mass="0.0023"/></body>'
                        for k, t in enumerate(thick))
        a, dt = math.radians(d.lean), self.timestep
        return f'''<mujoco><compiler angle="radian"/><size memory="600M"/>
<option timestep="{dt}" cone="elliptic" gravity="{-9.81*math.sin(a)} 0 {-9.81*math.cos(a)}"/>
<default><geom solref="{4*dt} 1" solimp="0.95 0.99 0.0001" friction="{self.mu_print} 0.001 0.0001" condim="3" contype="2" conaffinity="1"/>
<default class="card"><geom friction="{self.mu} 0.001 0.0001" contype="1" conaffinity="3"/></default></default>
<worldbody>{''.join(fixed)}
<body name="pick" pos="{-d.pick_r*MM} 0 {d.pick_z*MM}"><joint name="pick" type="hinge" axis="0 1 0"/>{''.join(rods)}</body>{exits}
<body name="tray"><joint name="tray" type="slide" axis="1 0 0"/>{''.join(tray)}{heavy}</body>
<body name="comb"><joint name="comb" type="slide" axis="1 0 0"/><joint name="lift" type="slide" axis="0 0 1"/>{''.join(comb)}{heavy}</body>
<body name="weight"><joint name="weight" type="slide" axis="1 0 0"/>{box(0, 8, -40, 40, 3, d.card_z - 3, f'mass="{self.weight}"')}</body>{cards}</worldbody></mujoco>'''

    def run(self) -> Result:
        import mujoco
        d, rng = self.d, random.Random(self.seed)
        thick = [self.card_t + rng.uniform(-1, 1) * self.spread for _ in range(self.n)]
        phase = rng.random() * 2
        m = mujoco.MjModel.from_xml_string(self.xml(thick))
        sim = mujoco.MjData(m)

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        first = m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "c0")]]
        adr = first + 7 * np.arange(self.n)
        x = 0.02
        for k, t in enumerate(thick):
            sim.qpos[adr[k]:adr[k] + 7] = [(x + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM, (d.card_z / 2 + 0.03) * MM, 1, 0, 0, 0]
            x += t + 0.01
        (pq, pv), (tq, tv), (cq, cv), (lq, lv), (wq, _) = map(joint, ("pick", "tray", "comb", "lift", "weight"))
        ev = joint("exit")[1] if self.exit_roller else None
        sim.qpos[wq] = (x + 0.02) * MM
        spin, wait, dt = 2 * math.pi * self.rate, 0.05, self.timestep

        def comb(t):
            turns = max(t - wait, 0) * self.rate
            if self.comb_creeps:
                u = (phase + turns * d.strokes_per_card) % 2
                return 2.5 + d.stroke * (u if u < 1 else 2 - u)
            return d.comb_at(turns, phase)
        out, record, chunk, last, unstable, done_at = {}, [], 8, 0.0, False, None
        end = wait + (self.n * self.give_up + 3) / self.rate
        while sim.time < end:
            for _ in range(chunk):
                now, nxt = comb(sim.time), comb(sim.time + dt)
                sim.qpos[tq] = sim.qpos[cq] = -now * MM
                sim.qvel[tv] = sim.qvel[cv] = -(nxt - now) * MM / dt
                sim.qpos[lq] = sim.qvel[lv] = 0
                going = sim.time > wait
                # the arc starts at the top of the drum's contact with the deck when a turn starts
                sim.qpos[pq] = spin * max(sim.time - wait, 0)
                sim.qvel[pv] = spin if going else 0
                if ev is not None:
                    sim.qvel[ev] = d.exit_fast * spin * d.pick_r / d.exit_r if going else 0
                mujoco.mj_step(m, sim)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                q = sim.qpos[adr[:, None] + np.arange(7)].copy()
                q[:, :3] /= MM
                record.append((sim.time, -sim.qpos[cq] / MM, sim.qpos[wq] / MM, q.astype(np.float32)))
            last = sim.time
            z = sim.qpos[adr + 2] / MM
            for k in np.flatnonzero(z < d.exit_z - d.card_z / 2):
                out.setdefault(int(k), (sim.time - wait) * self.rate)
            if len(out) == self.n:
                done_at = done_at or sim.time
                if sim.time > done_at + 0.6:
                    break
        q = sim.qpos[adr[:, None] + np.arange(7)]
        rx, up = (q[:, 0] - sim.qpos[tq]) / MM, q[:, 2] / MM - d.tray_floor - d.card_z / 2
        slot = [int(a // d.pitch) if -14 < b < 6 and 0 <= a < d.width else None for a, b in zip(rx, up)]
        order = sorted((k for k in range(self.n) if slot[k] is not None), key=lambda k: (slot[k], rx[k]))
        return Result(self.n, out, slot, order, (sim.time - wait) * self.rate, unstable, record, thick)


def lift_comb(rig: Rig, thick, cards, comb: float, by: float = 105.0, takes: float = 1.0):
    """Lift the comb out of the tray after a deal.  cards: where each lies, as in Result.record.

    Returns (record, order): the cards' places as they settle, and their order in the tray."""
    import mujoco
    d, dt = rig.d, rig.timestep
    m = mujoco.MjModel.from_xml_string(rig.xml(thick))
    sim = mujoco.MjData(m)
    name = mujoco.mjtObj.mjOBJ_JOINT
    at = {j: m.jnt_qposadr[mujoco.mj_name2id(m, name, j)] for j in ("tray", "comb", "lift")}
    vel = {j: m.jnt_dofadr[mujoco.mj_name2id(m, name, j)] for j in at}
    adr = m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "c0")]] + 7 * np.arange(len(thick))
    q = np.array(cards, dtype=float)
    q[:, :3] *= MM
    sim.qpos[adr[:, None] + np.arange(7)] = q
    record, step = [], 0
    while sim.time < takes + 0.8:
        u = min(sim.time / takes, 1.0)
        sim.qpos[at["tray"]] = sim.qpos[at["comb"]] = -comb * MM
        sim.qvel[vel["tray"]] = sim.qvel[vel["comb"]] = 0
        sim.qpos[at["lift"]] = by * u * u * (3 - 2 * u) * MM
        sim.qvel[vel["lift"]] = by * 6 * u * (1 - u) / takes * MM if u < 1 else 0
        mujoco.mj_step(m, sim)
        step += 1
        if step % round(0.01 / dt) == 0:
            q = sim.qpos[adr[:, None] + np.arange(7)].copy()
            q[:, :3] /= MM
            record.append((sim.time, sim.qpos[at["lift"]] / MM, q.astype(np.float32)))
    # the cards lean on each other like books: their order is that of their feet along the tray
    q = record[-1][2]
    foot = q[:, 0] - d.card_z / 2 * 2 * (q[:, 4] * q[:, 6] + q[:, 3] * q[:, 5])
    return record, [int(k) for k in np.argsort(foot)]


if __name__ == "__main__":
    n, seed, keep = [*sys.argv[1:], *["100", "0", ""][len(sys.argv) - 1:]]
    r = Rig(n=int(n), seed=int(seed), watch_every=0.008 if keep else 0).run()
    print(f"dealt {r.dealt} of {r.n}, singly {r.singly}, all in slots {None not in r.slot}, slots {r.counts}, "
          f"turns {r.turns:.1f}, neighbours still together {together(r.order):.0%}, clean {r.clean}")
    if keep:
        t, comb, weight, cards = zip(*r.record)
        np.savez_compressed(keep, t=t, comb=comb, weight=weight, cards=np.array(cards), thick=r.thick,
                            order=r.order, slot=[-1 if s is None else s for s in r.slot], clean=r.clean)
