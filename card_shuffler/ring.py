"""The ring: four comb dealers' feeders over one turning ring of slots.  Four cards at a time.

Cut the deck into four rough piles and drop one into each hopper.  One crank turns all four
feeders; each turn drops four cards, a quarter of the ring apart, into four different slots.
Between drops the ring moves on by 1 or 2 slots, as a cam with 29 uneven steps tells it.

Why a ring: four feeders in a row, each over its own comb, leave every quarter of the deck
where it was.  Here every feeder reaches every slot, and nothing has to turn back.
Why uneven steps: with even ones no neighbours stay together, but the new order follows a
rule that anybody can learn.  The cam, the hand's uneven cuts, and a second pass hide it.

Frame: z up along the ring's axis, z = 0 the tray's floor.  "Downstream" is the way angles
grow.  Every feeder and every fin leans 30 degrees, as in dealer.py, each about its own radius.

Usage:  python ring.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from dealer import MM, Dealer, Result, Rig, runs, together


@dataclass(frozen=True)
class Ring:
    d: Dealer = Dealer()           # the feeder, and the card
    feeders: int = 4
    slots: int = 20
    inner: float = 60.0            # mm, radius of the hub
    mouth: float = 8.0             # opening of a slot, on its uphill side
    foot: float = 70.0             # the roofs' lower edge, along the fin, from the floor: a card stands below it
    roof: float = 18.0             # and rise this far
    fin: float = 1.2
    drop: float = 98.0             # from a feeder's floor to the roofs' lower edge
    # --- the ring's stop and go -------------------------------------------------
    steps: tuple = (1, 2)          # slots the ring may move between drops; jumps of 3 threw the standing cards about
    cam: int = 29                  # uneven steps on the cam before it repeats
    cam_seed: int = 2              # which pattern is cut in it
    starts: float = 1.10           # turns after a card starts, the ring begins to move ...
    moving: float = 0.62           # ... for this part of a turn
    way: int = 1                   # downstream.  Upstream (-1), a late card is caught between the ring and the feeder

    @property
    def middle(self) -> float:
        return self.inner + 1 + self.d.card_y / 2

    @property
    def outer(self) -> float:
        """The tray's wall.  A card is flat, so its corners stand further out than its middle line."""
        return math.hypot(self.inner + 2 + self.d.card_y, (self.foot + self.roof - self.halfway) * math.sin(math.radians(self.d.lean))) + 1

    @property
    def halfway(self) -> float:
        return (self.foot + self.roof) / 2

    @cached_property
    def pattern(self) -> tuple:
        r = random.Random(self.cam_seed)
        return tuple(r.choice(self.steps) for _ in range(self.cam))

    def room(self, r: float) -> float:
        """Millimetres for cards beside the mouth, at this radius."""
        return 2 * math.pi * r / self.slots * math.cos(math.radians(self.d.lean)) - self.fin - self.mouth

    def stands(self, turns: float, start: int = 0) -> float:
        """Slots the ring has moved after so many turns of the feeders.  start: where on the cam it began."""
        whole, p = math.floor(turns - self.starts), self.pattern
        if whole < 0:
            return 0.0
        done = sum(p[(start + i) % self.cam] for i in range(whole))
        u = min((turns - self.starts - whole) / self.moving, 1.0)
        return done + p[(start + whole) % self.cam] * (u - math.sin(2 * math.pi * u) / (2 * math.pi))


# ---------------------------------------------------------------- paper model
def cut(deck: list, k: int, rng: random.Random, sloppy: float = 3.0) -> list:
    """Cut by hand into k piles, each cut a few cards off."""
    at = [0] + [round(len(deck) * j / k + rng.gauss(0, sloppy)) for j in range(1, k)] + [len(deck)]
    return [deck[a:b] for a, b in zip(at, at[1:])]


def deal(piles: list, r: Ring, slot: int, start: int) -> list:
    """The slots after one pass, if every card lands in the slot below it.  slot: which one is under the first feeder."""
    slots = [[] for _ in range(r.slots)]
    for t in range(max(map(len, piles))):
        for j, pile in enumerate(piles):
            if t < len(pile):
                slots[(slot + j * r.slots // r.feeders) % r.slots].append(pile[t])
        slot -= r.way * r.pattern[(start + t) % r.cam]
    return slots


def shuffle(deck: list, r: Ring, rng: random.Random, passes: int = 2) -> list:
    slot, start = rng.randrange(r.slots), rng.randrange(r.cam)
    for _ in range(passes):
        piles = cut(deck, r.feeders, rng)
        deck = [c for s in deal(piles, r, slot, start) for c in s]
        start += max(map(len, piles))
    return deck


# ---------------------------------------------------------------- physics
@dataclass
class RingRig:
    r: Ring = Ring()
    n: int = 40
    seed: int = 0
    rate: float = 4.0              # turns of the feeders a second: four cards each
    timestep: float = 1.25e-4
    watch_every: float = 0.0
    lift: bool = True              # and then lift the comb out
    feeder: dict = field(default_factory=dict)      # more for dealer.Rig: card_t, mu, rubber ...

    def frame(self, angle: float) -> np.ndarray:
        """Columns: a card's x (through it, uphill), y (along its long side) and z (up along it), at this angle of the ring."""
        a = math.radians(self.r.d.lean)
        t, up = np.array([-math.sin(angle), math.cos(angle), 0]), np.array([0, 0, 1.0])
        x, z = math.cos(a) * t + math.sin(a) * up, math.cos(a) * up - math.sin(a) * t
        return np.column_stack([x, np.cross(z, x), z])

    def foot(self, angle: float) -> np.ndarray:
        """Where a fin's own zero is, on the floor.  The slanting fin crosses its radius half way up."""
        c, s, aside = math.cos(angle), math.sin(angle), self.r.halfway * math.sin(math.radians(self.r.d.lean))
        return self.r.middle * np.array([c, s, 0]) + aside * np.array([-s, c, 0])

    def station(self, j: int) -> tuple:
        """(where the feeder's own zero is, its axes): its card falls into the middle of a mouth."""
        r, angle = self.r, 2 * math.pi * j / self.r.feeders
        F = self.frame(angle)
        return self.foot(angle) + F @ np.array([-(r.fin / 2 + r.mouth / 2) - 0.3, 0, r.foot + r.drop]), F

    def _comb(self) -> tuple:
        """(meshes, geoms) of the fins and their roofs, for a ring that has not turned."""
        r, hy = self.r, self.r.d.card_y / 2 + 0.6
        half, step, assets, geoms = r.fin / 2, 2 * math.pi / r.slots, [], []
        for i in range(r.slots):
            F, P = self.frame(i * step), self.foot(i * step)
            G, Q = self.frame((i + 1) * step), self.foot((i + 1) * step)
            q = _quat(F)
            top = r.foot + r.roof
            c = P + F @ np.array([0, 0, (0.6 + top) / 2])
            geoms.append(f'<geom type="box" pos="{_s(c)}" quat="{_q(q)}" size="{half*MM} {hy*MM} {(top-0.6)/2*MM}"/>')
            down = np.array([0, 0, r.fin])
            edge = [P + F @ np.array([-half, s * hy, top]) for s in (-1, 1)] + [Q + G @ np.array([-half - r.mouth, s * hy, r.foot]) for s in (-1, 1)]
            pts = edge + [e - down for e in edge]
            assets.append(f'<mesh name="roof{i}" vertex="{" ".join(_s(p) for p in pts)}"/>')
            geoms.append(f'<geom type="mesh" mesh="roof{i}"/>')
        return "".join(assets), "".join(geoms)

    def xml(self, piles: list) -> str:
        r = self.r
        a = Rig(r.d, n=max(map(len, piles)), timestep=self.timestep, **self.feeder)
        hy, still, inside = r.d.card_y / 2 + 1, [], []
        for j in range(r.feeders):
            fixed, moving = a.feeder(str(j))
            fixed += [a._box(-22, 70, s * hy, s * (hy + 3), r.d.exit_z - r.d.throat, r.d.card_z + 6) for s in (-1, 1)]
            P, F = self.station(j)
            inside.append(f'<body pos="{_s(P)}" quat="{_q(_quat(F))}">{"".join(fixed)}{moving}</body>')
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        top = r.foot * math.cos(math.radians(r.d.lean)) - 1             # the wall ends below the roofs: cards come in over it
        wall = "".join(f'<geom type="box" pos="{r.outer/math.cos(math.pi/40)*math.cos(b)*MM + 1.5*MM*math.cos(b)} {(r.outer+1.5)*math.sin(b)*MM} {top/2*MM}" '
                       f'euler="0 0 {b}" size="{1.5*MM} {(r.outer+3)*math.tan(math.pi/40)*MM} {top/2*MM}"/>' for b in (2 * math.pi * i / 40 for i in range(40)))
        tray = (f'<geom type="cylinder" pos="0 0 {-3*MM}" size="{(r.outer+3)*MM} {3*MM}"/>'
                f'<geom type="cylinder" pos="0 0 {(top+40)/2*MM}" size="{r.inner*MM} {(top+40)/2*MM}"/>{wall}')
        assets, comb = self._comb()
        inside.append(f'<body name="tray"><joint name="tray" type="hinge" axis="0 0 1"/>{tray}{heavy}</body>')
        inside.append(f'<body name="comb"><joint name="comb" type="hinge" axis="0 0 1"/><joint name="lift" type="slide" axis="0 0 1"/>{comb}{heavy}</body>')
        inside += [a._card(k, t) for k, t in enumerate(t for pile in piles for t in pile)]
        return a.world("0 0 -9.81", "".join(inside), f"<asset>{assets}</asset>")

    def run(self) -> "RingResult":
        import mujoco
        r, rng = self.r, random.Random(self.seed)
        card_t, spread = self.feeder.get("card_t", 0.58), self.feeder.get("spread", 0.03)
        thick = [card_t + rng.uniform(-1, 1) * spread for _ in range(self.n)]
        numbers = cut(list(range(self.n)), r.feeders, rng, 3.0 if self.n >= 80 else 0.5)
        start = rng.randrange(r.cam)
        m = mujoco.MjModel.from_xml_string(self.xml([[thick[k] for k in pile] for pile in numbers]))
        sim = mujoco.MjData(m)

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        adr = np.array([m.jnt_qposadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"c{k}")]] for k in range(self.n)])
        strips = self.feeder.get("strips", 1)                           # a bending card is placed by its first strip, watched by its middle one
        off = r.d.card_z * (strips // 2) / strips if strips > 1 else 0.0
        middle = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"c{k}_{strips//2}") for k in range(self.n)] if strips > 1 else None
        of = np.array([j for j, pile in enumerate(numbers) for _ in pile])
        stations = [self.station(j) for j in range(r.feeders)]
        for j, pile in enumerate(numbers):
            (P, F), x = stations[j], 0.02
            for k in pile:
                at = P + F @ np.array([x + thick[k] / 2, rng.uniform(-0.5, 0.5), r.d.card_z / 2 + 0.03 + off])
                sim.qpos[adr[k]:adr[k] + 7] = [*(at * MM), *_quat(F)]
                x += thick[k] + 0.01
            sim.qpos[joint(f"weight{j}")[0]] = (x + 0.02) * MM
        pick = [joint(f"pick{j}") for j in range(r.feeders)]
        exits = [joint(f"exit{j}")[1] for j in range(r.feeders)]
        (tq, tv), (cq, cv), (lq, lv) = map(joint, ("tray", "comb", "lift"))
        wq = [joint(f"weight{j}")[0] for j in range(r.feeders)]
        spin, dt, wait, slot = 2 * math.pi * self.rate, self.timestep, 0.05 if strips == 1 else 0.25, 2 * math.pi / r.slots

        def ring(time):
            return r.way * slot * r.stands((time - wait) * self.rate, start) if time > wait else 0.0
        end = wait + (max(map(len, numbers)) * 1.6 + 3) / self.rate
        out, last, record, unstable, done, chunk = {}, 0.0, [], False, None, max(1, round(0.002 / dt))
        up, takes, by, landed = 0.0, 0.7, 125.0, None

        def places():
            q = sim.qpos[adr[:, None] + np.arange(7)].copy() if middle is None else np.hstack([sim.xpos[middle], sim.xquat[middle]])
            q[:, :3] /= MM
            return q
        while sim.time < end:
            for _ in range(chunk):
                if done is None:
                    now, nxt = ring(sim.time), ring(sim.time + dt)
                    turning = sim.time > wait
                else:                                                    # everything stands; the comb goes up
                    now = nxt = ring(done)
                    turning = False
                    u, v = (min(max(sim.time + e - done - 0.05, 0) / takes, 1.0) for e in (0, dt))
                    up, higher = (by * w * w * (3 - 2 * w) for w in (u, v))
                    sim.qpos[lq], sim.qvel[lv] = up * MM, (higher - up) * MM / dt
                sim.qpos[tq] = sim.qpos[cq] = now
                sim.qvel[tv] = sim.qvel[cv] = (nxt - now) / dt
                if done is None:
                    sim.qpos[lq] = sim.qvel[lv] = 0
                for pq, pv in pick:
                    sim.qpos[pq], sim.qvel[pv] = spin * max(min(sim.time, done or 1e9) - wait, 0), spin if turning else 0
                for ev in exits:
                    sim.qvel[ev] = r.d.exit_fast * spin * r.d.pick_r / r.d.exit_r if turning else 0
                mujoco.mj_step(m, sim)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                record.append((sim.time, sim.qpos[cq], up, [sim.qpos[w] / MM for w in wq], places().astype(np.float32)))
            last = sim.time
            if done is None:
                q = places()
                for j, (P, F) in enumerate(stations):
                    mine = np.flatnonzero(of == j)
                    for k in mine[(q[mine, :3] - P) @ F[:, 2] < r.d.exit_z - r.d.card_z / 2]:
                        out.setdefault(int(k), (sim.time - wait) * self.rate)
                if len(out) == self.n and (sim.time - wait) * self.rate > max(out.values()) + 1.2:
                    turn = (sim.time - wait) * self.rate                 # stop where the ring stands still
                    if (turn - r.starts) % 1 > r.moving + 0.05:
                        landed, done = self.sort(q, sim.qpos[cq]), sim.time
                        if not self.lift:
                            break
                        end = done + takes + 0.6
        if landed is None:
            landed = self.sort(places(), sim.qpos[cq])
        return RingResult(self.n, numbers, out, *landed, unstable, record, thick, places(), float(sim.qpos[cq]), end if done is None else done)

    def sort(self, q, turned: float) -> tuple:
        """(card -> slot or None, the order round the ring)."""
        r, step = self.r, 2 * math.pi / self.r.slots
        slot, x = [None] * len(q), {}
        for k in range(len(q)):
            near = int(round((math.atan2(q[k, 1], q[k, 0]) - turned) / step))
            for i in (near + 1, near, near - 1, near + 2, near - 2):
                F = self.frame(i * step + turned)
                a = F.T @ (q[k, :3] - self.foot(i * step + turned))
                b = self.frame((i + 1) * step + turned).T @ (q[k, :3] - self.foot((i + 1) * step + turned))
                if a[0] > 0 > b[0] and a[2] < r.d.card_z / 2 + 4:
                    slot[k], x[k] = i % r.slots, a[0]
                    break
        return slot, sorted(x, key=lambda k: (slot[k], x[k]))


@dataclass
class RingResult:
    n: int
    piles: list
    out: dict
    slot: list
    order: list
    unstable: bool
    record: list = field(repr=False)
    thick: list = field(repr=False)
    last: np.ndarray = field(repr=False)
    turned: float
    seconds: float                 # until the last card had landed

    @property
    def singly(self) -> bool:
        return all(Result(len(p), {i: self.out[k] for i, k in enumerate(p) if k in self.out}, [], [], 0, False).singly for p in self.piles)

    @property
    def missed(self) -> list:
        return [k for k, s in enumerate(self.slot) if s is None]

    @property
    def clean(self) -> bool:
        return not self.unstable and len(self.out) == self.n and self.singly and not self.missed

    @property
    def counts(self) -> list:
        return [self.slot.count(i) for i in range(20)]


def _s(p) -> str:
    return " ".join(f"{v*MM:.7f}" for v in p)


def _q(q) -> str:
    return " ".join(f"{v:.8f}" for v in q)


def _quat(F) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(F, float).ravel())
    return q


if __name__ == "__main__":
    n, seed, keep = [*sys.argv[1:], *["100", "0", ""][len(sys.argv) - 1:]]
    r = RingRig(n=int(n), seed=int(seed), watch_every=0.004 if keep else 0).run()
    print(f"dealt {len(r.out)} of {r.n}, singly {r.singly}, missed {r.missed}, slots {r.counts}, {r.seconds:.1f} s, "
          f"neighbours still together {together(r.order):.0%}, clean {r.clean}")
    if keep:
        t, comb, up, weight, cards = zip(*r.record)
        np.savez_compressed(keep, t=t, comb=comb, lift=up, weight=weight, cards=np.array(cards), thick=r.thick, order=r.order,
                            pile=[next(j for j, p in enumerate(r.piles) if k in p) for k in range(r.n)], clean=r.clean, seconds=r.seconds)
