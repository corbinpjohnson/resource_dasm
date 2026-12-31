"""The glider, version 7 (first model)."""
from __future__ import annotations

import math
import random
import sys
from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

from dealer import MM, Dealer, Rig
from wheel import TAU, Wheel, WheelRig, slab


@dataclass(frozen=True)
class Glider(Wheel):
    bays: int = 2                  # wide slots; in each of them stand two piles
    slots: int = 0                 # = 2 * bays: so many cards in a turn of the crank
    sway: float = 46.0             # mm: the pin of the crank disc runs so far from its axle, and the hopper glides so far to both sides
    swap: tuple = (0.5, 0.6, 0.74, 0.92)       # of a round of the rubber: from the first to the second the strips go back, from the third to the fourth they come out.  So a pin and its lever do it (pindrum.py)
    aim: float = 34.0              # degrees of the disc: the roller takes hold of a card so long before the hopper is over the middle of a slot
    faster: float = 58 / 11 * 6.6 / 18  # the puller's surface, compared with the roller's: teeth and radii
    puller: float = 6.6
    under: float = -18.4           # the top of the comb, below the floor of the hopper
    floor_: float = -88.0          # the cards in the slots stand here
    rib: tuple = (5.0, 1.2, 10.0)  # mm from the wall of the slot, thick, high: two in each slot.  They stop the foot of a card, and its top goes on and leans on the wall
    ridge: float = 0.0             # mm high: a low wall along the middle of the floor of each slot.  The foot of a card cannot run away over it, so a card in an empty slot does not lie down
    grips: tuple = ()              # (mm, friction): a rough strip so wide along the middle of the floor of each slot, on a slick floor
    gable: float = 0.0             # mm: the floor of a slot is a flat roof, so much higher in the middle than at the walls: the feet of the cards slide to the wall and not away from it
    crown: float = 73.0            # the machine ends so high: its guard ...
    chute: float = 5.0             # ... and the roof of the plate
    rocks: float = 33.0            # the rubber bands draw the plate at this height: they pass over the big gear
    pivot: tuple = (-10.0, 30.0)   # the shaft of the strips
    side: float = 1.2
    bevel_: float = 2.5            # mm: the edges of the slit slope up to the card by 45 degrees: a card that still stands a little high is pushed down, not wedged
    more: float = 0.0              # mm: the two walls inside the comb stand so much further out than the middle between two slots.  There the hopper is slow, and the cards need less room
    sole: tuple = (-17.6, 1.0, 1.2)     # mm: the hopper has a smooth sole over the slots: its lower side, its thickness, and so far beside the card on both sides it ends.  Without it the puller catches the tops of the piles and throws them over

    def __post_init__(self):
        object.__setattr__(self, "slots", 2 * self.bays)

    @property
    def wide(self) -> float:
        """of a slot: the way between two of the places where the hopper lets go of a card (the middle ones)"""
        return {1: 40.0, 2: self.sway * math.sqrt(2), 3: self.sway * math.cos(math.radians(30))}[self.bays]

    @property
    def walls(self) -> tuple:
        """x of the walls of the comb"""
        k, w = self.bays, self.wide
        inner = [(i - k / 2) * w for i in range(1, k)]
        return (-k * w / 2, *[x + math.copysign(self.more, x) if x else x for x in inner], k * w / 2)

    def angle(self, j: float) -> float:
        """degrees of the crank disc when the j-th place is served"""
        return (j + 0.5) * 180 / self.bays - self.aim


@dataclass(frozen=True)
class Turn:
    deal: float = 2.1              # turns a second
    pull: float = 10.0
    halts: tuple = ()              # ((turns, back), ...): when it has turned so far it stops, and turns back so far before it goes on


@dataclass
class GliderRig(WheelRig):
    g: Glider = Glider()
    hand: Turn = Turn()
    pinch: float = 12.0
    cover: float = 0.28            # friction of the tray's floor: soft foam under smooth tape.  The feet of the cards must slide a little, or the piles lean and get too wide (0.5: 140 cards do not fit)
    chance: float = 0.82           # 9 of the 11 pins in the drum are slim: they give a card
    spare: int = 5                 # places that go by after the last card
    brace: float = 0.03            # Nm: a light spring holds the strips open.  Only a full pin shuts them, by a lever, and it does not depend on any spring
    out: float = 1.0               # mm: at the height of the roller's axle a full pin pushes them so far out ...
    bends: float = 0.2             # ... less so much, because their arm bends against the deck
    lift: float = 0.6              # s, the top is lifted off
    push: float = 0.8              # s, two hands push the deck together

    def turned(self, end: float) -> np.ndarray:
        """the crank's way, step by step: from rest to rest over `end` turns"""
        dt, h, out = self.timestep, self.hand, []

        def to(goal):
            at, x, v = out[-1] if out else 0.0, 0.0, 0.0
            far, way = abs(goal - at), math.copysign(1, goal - at)
            while far - x > 1e-7:
                v = min(h.deal, v + h.pull * dt, math.sqrt(2 * h.pull * (far - x)) + 1e-3)
                x = min(x + v * dt, far)
                out.append(at + way * x)
        for turns, back in h.halts:
            if turns < end:
                to(turns)
                to(turns - back)
        to(end)
        return np.array(out)

    def lifted(self, u, gets) -> np.ndarray:
        """1: a full pin holds the strips out; 0: they are back.  u: places gone by; a place that gets no card (gets[j] is False) has a full pin."""
        a, b, c, d = self.g.swap
        full = np.array([True, *(not x for x in gets), True, True])          # and before the first place the gate is shut
        j = np.clip(np.floor(u).astype(int), -1, len(gets) - 1)
        smooth = lambda x: x * x * (3 - 2 * x)                          # noqa: E731
        this, next_ = 1 - smooth(np.clip((u - j - a) / (b - a), 0, 1)), smooth(np.clip((u - j - c) / (d - c), 0, 1))
        return np.maximum(np.where(full[j + 1], this, 0.0), np.where(full[j + 2], next_, 0.0))

    def pile(self, j: int) -> tuple:
        """(slot, 1: its right half or -1: its left) of the pile that is served when the disc is at the j-th place"""
        k = self.g.bays
        j %= 2 * k
        return (j, 1) if j < k else (2 * k - 1 - j, -1)

    def xml(self, thick) -> str:
        g, a = self.g, self.rig()
        d, box = a.d, a._box
        hy = d.card_y / 2
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        k = 1000 * self.foam / 0.0023
        pad = f'solref="{-k} {-2*self.dull*k**0.5}" solimp="0.95 0.99 0.0001" friction="{self.cover} 0.001 0.0001" priority="1"'
        f, zt, zf, L = g.fin / 2, g.under, g.floor_, g.walls[-1]
        comb = [box(x - f, x + f, -hy - 1.2, hy + 1.2, zf - 1, zt) for x in g.walls]
        comb += [box(-L - f, L + f, s * (hy + 1.2), s * (hy + 1.2 + g.side), zf - 1, zt) for s in (-1, 1)]
        comb += [box(*sorted((x + e * g.rib[0], x + e * (g.rib[0] + g.rib[1]))), -hy - 1.2, hy + 1.2, zf - 1, zf + g.rib[2]) for i, x in enumerate(g.walls) for e in (-1, 1) if (i, e) not in ((0, -1), (g.bays, 1))]
        if g.ridge:
            comb += [box((p + q) / 2 - 0.6, (p + q) / 2 + 0.6, -hy - 1.2, hy + 1.2, zf - 1, zf + g.ridge) for p, q in zip(g.walls, g.walls[1:])]
        tray = [box(-L - 6, L + 6, -hy - 6, hy + 6, zf - 20, zf, pad)]
        if g.grips:
            wide, rough = g.grips
            how = pad.replace(f'friction="{self.cover} ', f'friction="{rough} ')
            c = [(p + q) / 2 for p, q in zip(g.walls, g.walls[1:])]
            tray = [box(u, v, -hy - 6, hy + 6, zf - 20, zf, w) for u, v, w in
                    [(-L - 6, c[0] - wide / 2, pad), *[(x - wide / 2, x + wide / 2, how) for x in c], *[(x + wide / 2, y - wide / 2, pad) for x, y in zip(c, c[1:])], (c[-1] + wide / 2, L + 6, pad)]]
        if g.gable:
            for p, q in zip(g.walls, g.walls[1:]):
                a0, a1, c = p + g.rib[0], q - g.rib[0], (p + q) / 2
                for u, v in ((a0, c), (c, a1)):
                    h = (0, g.gable) if u == a0 else (g.gable, 0)
                    l = math.hypot(v - u, g.gable)
                    k_ = ((h[1] - h[0]) / l * 5, -(v - u) / l * 5)          # its axis lies 5 mm below its face
                    tray.append(slab((u + k_[0], zf + h[0] + k_[1]), (v + k_[0], zf + h[1] + k_[1]), hy + 6, 10, pad))
        ends = "".join(f'<body name="end{s}"><joint name="end{s}" type="slide" axis="1 0 0"/>{heavy}{box(*sorted((s*(L+f+0.3), s*(L+f+4))), -hy-1, hy+1, zf+0.3, zf+55)}</body>' for s in (-1, 1))
        below, y_ = [], [((y0 + y1) / 2, (y1 - y0) / 2) for y0, y1 in g.fingers]
        back, tip = a.card_t + g.tooth, g.nip + 0.5
        tape = f'friction="{g.slick} 0.001 0.0001" priority="1"'
        z0, t, e = g.sole
        right, left = a.card_t + e, -e
        b = g.bevel_
        below += [box(right + b, 60, -hy - 1, hy + 1, z0, z0 + t, tape), box(-45, left - b, -hy - 1, hy + 1, z0, z0 + t, tape)]
        if b:
            below += [slab((right + b, z0 + t / 2), (right, z0 + t / 2 + b), hy + 1, t, tape), slab((left - b, z0 + t / 2), (left, z0 + t / 2 + b), hy + 1, t, tape)]
        for y, half in y_:                                              # funnels between the bands of the puller, down to the slit
            below += [slab((back + 0.4, z0 + t + b), (back + 0.4, tip), half, 0.8, y=y), slab((-1.0, z0 + t + b), (-1.0, tip + 3.2), half, 0.8, y=y)]
        cards = "".join(a._card(i, t) for i, t in enumerate(thick))
        return a.world("0 0 -9.81", f'<body name="comb"><joint name="comb" type="slide" axis="1 0 0"/>{heavy}{"".join(comb)}</body>'
                       f'<body name="tray"><joint name="tray" type="slide" axis="1 0 0"/><joint name="down" type="slide" axis="0 0 1"/>{heavy}{"".join(tray)}{ends}</body>'
                       f'<body>{self.feeds(-12.0, below)}</body>' + cards)

    def run(self) -> "Dealt":
        import mujoco
        g, rng, dt, a = self.g, random.Random(self.seed), self.timestep, self.rig()
        W = a.d.card_z
        thick = [a.card_t + rng.uniform(-1, 1) * a.spread for _ in range(self.n)]
        m = mujoco.MjModel.from_xml_string(self.xml(thick))
        sim = mujoco.MjData(m)

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)       # noqa: E731
        adr = np.array([m.jnt_qposadr[m.body_jntadr[body(f"c{k}")]] for k in range(self.n)])
        off = W * (a.strips // 2) / a.strips if a.strips > 1 else 0.0
        middle = [body(f"c{k}_{a.strips//2}") for k in range(self.n)] if a.strips > 1 else None
        strips = np.array([[body(f"c{k}" + (f"_{i}" if i else "")) for i in range(a.strips)] for k in range(self.n)])
        gets, first, n = [], rng.randrange(g.slots), 0
        while n < self.n:
            hit = self.pins[len(gets)] if self.pins else rng.random() < self.chance
            gets.append(hit)
            n += hit
        self.due = due = [i for i, x in enumerate(gets) if x]
        plan = [self.pile(first + j) for j in due]
        gets = gets + [True] * self.spare
        ahead = 1.0 + rng.random() if self.ahead is None else self.ahead
        L = g.walls[-1]
        x, full = g.eaves[0] + 0.2, {}
        begin = due[self.already] - 1.6 if self.already else -ahead     # with cards in the slots already: a little before the first one that is still to come
        u = begin + g.slots * self.turned((len(gets) - ahead - begin) / g.slots)
        disc = np.radians(g.angle(first + u))
        car = -g.sway * np.cos(disc)
        car0 = float(car[0])
        for k, t in enumerate(thick):
            if k < self.already:
                s, side = plan[k]
                e = full.get(plan[k], 0.0)
                full[plan[k]] = e + t + 0.02
                wall = g.walls[s + (side > 0)] - side * g.fin / 2       # it leans on this wall, its foot at the rib
                lean = math.asin((g.rib[0] + g.rib[1] + 0.3) / W)
                far = (e + t / 2 + 0.2) / math.cos(lean) + (W / 2 + off) * math.sin(lean) - 2 * off * math.sin(lean)
                c = (wall - side * far - car0, g.floor_ + 0.3 + W / 2 * math.cos(lean) + off * math.cos(lean))
                sim.qpos[adr[k]:adr[k] + 7] = [c[0] * MM, rng.uniform(-.5, .5) * MM, c[1] * MM, math.cos(side * lean / 2), 0, math.sin(side * lean / 2), 0]
                continue
            sim.qpos[adr[k]:adr[k] + 7] = [(x + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM, (self.above + W / 2 + off + rng.uniform(0, 1)) * MM, 1, 0, 0, 0]
            x += t + 0.01
        self.car = car
        acc = np.gradient(np.gradient(car, dt), dt) if len(car) > 2 else np.zeros_like(car)
        spin = u * TAU
        lifter = (self.lifted(u, gets) * (self.out + 0.4) - 0.4 - self.bends) / (g.pivot[1] - g.axle)            # with no full pin it does not touch them
        _, sv = joint("shoe")
        _, gv = joint("lip")
        series = {"comb": -car * MM, "tray": -car * MM, "roller": spin, "puller": spin * g.roller * g.faster / g.puller}
        named = {name: joint(name) for name in series}
        pq, pv = joint("plate")
        fq, fv = joint("lifter")
        (dq, dv), ends = joint("down"), {s: joint(f"end{s}") for s in (-1, 1)}
        chunk, last, record, out, unstable, landed = max(1, round(0.001 / dt)), 0.0, [], {}, False, None
        effort, (rv, pv_) = [], (named["roller"][1], named["puller"][1])
        stop = self.WAIT + len(u) * dt
        end = stop + 0.3 + (self.lift + self.push + 0.5 if self.upto == "deck" else 0)
        back = min(x + 25.0, max(g.bay, x + 14.0))
        smooth = lambda x: (lambda c: c * c * (3 - 2 * c))(min(max(x, 0), 1))              # noqa: E731
        most_push = L - (sum(thick) / 2 + 3)

        def at_(s, i):
            return s[min(max(i, 0), len(s) - 1)]

        def places():
            q = sim.qpos[adr[:, None] + np.arange(7)].copy() if middle is None else np.hstack([sim.xpos[middle], sim.xquat[middle]])
            q[:, :3] /= MM
            return q
        while sim.time < end and not (self.only and len(out) >= self.only):
            work = 0.0
            for _ in range(chunk):
                t = sim.time
                i = int(round((t - self.WAIT) / dt))
                for name, (q, v) in named.items():
                    one, two = at_(series[name], i), at_(series[name], i + 1)
                    sim.qpos[q], sim.qvel[v] = one, (two - one) / dt
                m.opt.gravity[0] = -acc[i] * MM if 0 <= i < len(acc) else 0.0
                down = lambda t: -(W + 12) * MM * smooth((t - stop - 0.3) / self.lift)            # noqa: E731
                sim.qpos[dq], sim.qvel[dv] = down(t), (down(t + dt) - down(t)) / dt
                shove = lambda t: most_push * MM * smooth((t - stop - 0.4 - self.lift) / self.push)      # noqa: E731
                for s, (q, v) in ends.items():
                    sim.qpos[q], sim.qvel[v] = -s * shove(t), -s * (shove(t + dt) - shove(t)) / dt
                sim.qfrc_applied[sv], sim.qfrc_applied[gv] = self.pinch, -self.press
                sim.qfrc_applied[fv] = -self.brace
                least, then = at_(lifter, i), at_(lifter, i + 1)
                if sim.qpos[fq] < least:
                    sim.qpos[fq], sim.qvel[fv] = least, max(sim.qvel[fv], (then - least) / dt)
                hold = back if t < self.HOLD else back - self.close * (t - self.HOLD)
                sim.qfrc_applied[pv] = -self.band - self.stretch * sim.qpos[pq] / MM
                if sim.qpos[pq] < hold * MM and hold > 0:
                    sim.qpos[pq], sim.qvel[pv] = hold * MM, 0 if t < self.HOLD else -self.close * MM
                elif sim.qpos[pq] < 0:
                    sim.qpos[pq], sim.qvel[pv] = 0, 0
                mujoco.mj_step(m, sim)
                work -= sim.qfrc_constraint[rv] + sim.qfrc_constraint[pv_] * g.roller * g.faster / g.puller
            effort.append(work / chunk)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            i = int(round((sim.time - self.WAIT) / dt))
            q = places()
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                record.append((sim.time, float(at_(car, i)), float(at_(spin, i)), float(sim.qpos[fq]), float(sim.qpos[dq] / MM), sim.qpos[pq] / MM, float(sim.qpos[ends[1][0]] / MM), q.astype(np.float32),
                               *([sim.xpos[strips][:, :, ::2] / MM] if middle else [])))
            for k in np.flatnonzero(q[:, 2] < -W / 2 - 2):
                if k >= self.already:
                    out.setdefault(int(k), float(at_(u, i)))
            if landed is None and sim.time >= stop + 0.25:
                landed = self.sort(q, car[-1])
            last = sim.time
        q = places()
        return Dealt(self.n, plan, out, *(landed or self.sort(q, car[-1])), unstable, self.gather(q, car[-1], sim.qpos[dq] / MM), self.already, self.due, len(u) * dt, record, thick, q, np.array(effort))

    def sort(self, q, car) -> tuple:
        """([card -> (slot, side) or None], [how far the card's top stands out of the comb, mm])"""
        g = self.g
        x, up = q[:, 0] + car, 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
        tx = 2 * (q[:, 4] * q[:, 6] + q[:, 3] * q[:, 5])                 # x of the card's long way up
        a = self.rig()
        off = 0
        top = q[:, 2] + a.d.card_z / 2 * np.abs(up)
        where = []
        for k in range(len(q)):
            s = int(np.searchsorted(g.walls, x[k])) - 1
            ok = 0 <= s < g.bays and up[k] > 0.8 and q[k, 2] < g.under - 25
            where.append((s, 1 if 2 * x[k] > g.walls[s] + g.walls[s + 1] else -1) if ok else None)
        return where, [float(t - g.under) for t in top]

    def gather(self, q, car, down) -> dict:
        g = self.g
        nx = 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2)
        lean = np.degrees(np.arccos(np.clip(np.abs(nx), 0, 1)))
        order = [int(k) for k in np.argsort(q[:, 0])]
        return dict(lean=float(lean.max()), high=float((q[:, 2] - down - g.floor_).max() - self.rig().d.card_z / 2), order=order, long=float(np.ptp(q[:, 0])))


@dataclass
class Dealt:
    n: int
    plan: list
    out: dict
    where: list
    proud: list                    # mm that a card stands out of the comb
    unstable: bool
    deck: dict
    already: int
    due: list
    time: float
    record: list = field(repr=False)
    thick: list = field(repr=False)
    last: np.ndarray = field(default=None, repr=False)
    effort: np.ndarray = field(default=None, repr=False)               # Nm: what the roller and the puller need, every millisecond, at the roller's shaft

    @property
    def late(self) -> list:
        return [round(self.out[k] - self.due[k], 2) if k in self.out else None for k in range(self.already, self.n)]

    @property
    def wrong(self) -> list:
        """not in a slot at all"""
        return [k for k, w in enumerate(self.where) if w is None]

    @property
    def astray(self) -> list:
        """in another pile than planned"""
        return [k for k, (w, p) in enumerate(zip(self.where, self.plan)) if w is not None and w != p]

    @property
    def ideal(self) -> list:
        """the deck if every card went where the pins say: pile by pile from the left; in a left one the oldest card is on the left, in a right one on the right"""
        piles = {}
        for k, p in enumerate(self.plan):
            piles.setdefault(p, []).append(k)
        return [k for (_, side), pile in sorted(piles.items()) for k in pile[::-side]]

    @property
    def misplaced(self) -> int:
        """so many cards one would have to take out and put elsewhere, to make the ideal deck of the real one"""
        place, tails = {k: i for i, k in enumerate(self.ideal)}, []
        for k in self.deck["order"]:                                    # the longest run that is in order
            i = bisect_left(tails, place[k])
            tails[i:i + 1] = [place[k]]
        return self.n - len(tails)

    @property
    def high(self) -> list:
        return [k for k, p in enumerate(self.proud) if p > 0]


def line(r) -> str:
    late = [x for x in r.late if x is not None]
    return (f"dealt {len(r.out)}/{r.n-r.already}, late max {max(late, default=0)}, not in a slot {r.wrong[:9]}, other pile {r.astray[:12]}, proud {[(k, round(r.proud[k])) for k in r.high][:9]}, misplaced {r.misplaced} | "
            f"lean {r.deck['lean']:.0f} high {r.deck['high']:.1f} long {r.deck['long']:.0f} | {r.time:.1f} s{' UNSTABLE' if r.unstable else ''}")


if __name__ == "__main__":
    import time
    t = time.time()
    print(line(GliderRig(**eval(f"dict({' '.join(sys.argv[1:])})")).run()), f"({time.time()-t:.0f} s)")
