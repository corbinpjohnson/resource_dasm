"""The glider, version 7 (first model)."""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field

import numpy as np

from dealer import MM, Dealer, Rig
from wheel import TAU, Wheel, WheelRig, slab


@dataclass(frozen=True)
class Glider(Wheel):
    slots: int = 6                 # piles: two in each of three wide slots
    sway: float = 50.0             # mm: the pin of the crank disc runs so far from its axle, and the hopper glides so far to both sides
    aim: float = 22.0              # degrees of the disc: the roller takes hold of a card so long before the hopper is over the middle of a slot
    faster: float = 2.2            # the puller
    puller: float = 6.6
    under: float = -18.4           # the top of the comb, below the floor of the hopper
    floor_: float = -88.0          # the cards in the slots stand here
    rib: tuple = (8.0, 1.2, 10.0)  # mm from the wall of the slot, thick, high: two in each slot.  They stop the foot of a card, and its top goes on and leans on the wall
    side: float = 1.2
    sole: tuple = (-17.6, 1.0, 1.2)     # mm: the hopper has a smooth sole over the slots: its lower side, its thickness, and so far beside the card on both sides it ends.  Without it the puller catches the tops of the piles and throws them over

    @property
    def wide(self) -> float:
        """of a slot"""
        return self.sway * math.cos(math.radians(30))


@dataclass(frozen=True)
class Turn:
    deal: float = 2.0              # turns a second
    pull: float = 10.0


@dataclass
class GliderRig(WheelRig):
    g: Glider = Glider()
    hand: Turn = Turn()
    pinch: float = 12.0
    lift: float = 0.6              # s, the top is lifted off
    push: float = 0.8              # s, two hands push the deck together

    def turned(self, gets) -> np.ndarray:
        dt, h, end = self.timestep, self.hand, len(gets) / self.g.slots
        x, v, out = 0.0, 0.0, []
        while end - x > 1e-7:
            v = min(h.deal, v + h.pull * dt, math.sqrt(2 * h.pull * (end - x)) + 1e-3)
            x = min(x + v * dt, end)
            out.append(x)
        return np.array(out)

    def pile(self, j: int) -> tuple:
        """(slot, 1: its right half or -1: its left) of the pile that is served when the disc is at the j-th place"""
        j %= 6
        return (j, 1) if j < 3 else (5 - j, -1)

    def xml(self, thick) -> str:
        g, a = self.g, self.rig()
        d, box = a.d, a._box
        hy, w = d.card_y / 2, g.wide
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        k = 1000 * self.foam / 0.0023
        pad = f'solref="{-k} {-2*self.dull*k**0.5}" solimp="0.95 0.99 0.0001" friction="{self.cover} 0.001 0.0001" priority="1"'
        f, zt, zf, L = g.fin / 2, g.under, g.floor_, 1.5 * w
        comb = [box(i * w - L - f, i * w - L + f, -hy - 1.2, hy + 1.2, zf - 1, zt) for i in range(4)]
        comb += [box(-L - f, L + f, s * (hy + 1.2), s * (hy + 1.2 + g.side), zf - 1, zt) for s in (-1, 1)]
        comb += [box(*sorted((s * w + e * (w / 2 - g.rib[0]), s * w + e * (w / 2 - g.rib[0] - g.rib[1]))), -hy - 1.2, hy + 1.2, zf - 1, zf + g.rib[2]) for s in (-1, 0, 1) for e in (-1, 1)]
        tray = [box(-L - 6, L + 6, -hy - 6, hy + 6, zf - 20, zf, pad)]
        ends = "".join(f'<body name="end{s}"><joint name="end{s}" type="slide" axis="1 0 0"/>{heavy}{box(*sorted((s*(L+f+0.3), s*(L+f+4))), -hy-1, hy+1, zf+0.3, zf+55)}</body>' for s in (-1, 1))
        below, y_ = [], [((y0 + y1) / 2, (y1 - y0) / 2) for y0, y1 in g.fingers]
        back, tip = a.card_t + g.tooth, g.nip + 0.5
        tape = f'friction="{g.slick} 0.001 0.0001" priority="1"'
        z0, t, e = g.sole
        right, left = a.card_t + e, -e
        below += [box(right, 60, -hy - 1, hy + 1, z0, z0 + t, tape), box(-45, left, -hy - 1, hy + 1, z0, z0 + t, tape)]
        for y, half in y_:                                              # funnels between the bands of the puller, down to the slit
            below += [slab((back + 0.4, z0 + t), (back + 0.4, tip), half, 0.8, y=y), slab((-1.0, z0 + t), (-1.0, tip + 6), half, 0.8, y=y)]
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
        gets, first, n = [], rng.randrange(6), 0
        while n < self.n:
            hit = self.pins[len(gets)] if self.pins else rng.random() < self.chance
            gets.append(hit)
            n += hit
        self.due = due = [i for i, x in enumerate(gets) if x]
        plan = [self.pile(first + j) for j in due]
        gets = gets + [True] * self.spare
        ahead = 1.0 + rng.random() if self.ahead is None else self.ahead
        L = 1.5 * g.wide
        x, full = g.eaves[0] + 0.2, {}
        disc0 = 30 + 60 * (first - ahead) - g.aim                       # degrees at the start
        car0 = -g.sway * math.cos(math.radians(disc0))
        for k, t in enumerate(thick):
            if k < self.already:
                s, side = plan[k]
                e = full.get(plan[k], 0.0)
                full[plan[k]] = e + t + 0.02
                foot, top = 17.5 - e, 0.0                                # from the fin
                lean = math.asin(min(1, 16.0 / W)) if False else math.atan2(foot * 0.0 + 4.0, W)
                c = ((s - 1) * g.wide + side * (g.wide / 2 - g.fin / 2 - e - t / 2 - 0.4 - 2.2) - car0, g.floor_ + W / 2 + 0.6 + off)
                sim.qpos[adr[k]:adr[k] + 7] = [c[0] * MM, rng.uniform(-.5, .5) * MM, c[1] * MM, math.cos(side * lean / 2), 0, math.sin(side * lean / 2), 0]
                continue
            sim.qpos[adr[k]:adr[k] + 7] = [(x + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM, (self.above + W / 2 + off + rng.uniform(0, 1)) * MM, 1, 0, 0, 0]
            x += t + 0.01
        start_u = due[self.already] - ahead if self.already else -ahead
        path = self.turned(gets)
        u = path * 6 - ahead
        if self.already:                                                # begin a little before the first card that is still to come
            i0 = int(np.argmax(u >= due[self.already] - 1.6))
            u = np.concatenate([np.full(1, u[i0]), u[i0:]])
        disc = np.radians(30 + 60 * (first + u) - g.aim)
        car = -g.sway * np.cos(disc)
        self.car = car
        acc = np.gradient(np.gradient(car, dt), dt) if len(car) > 2 else np.zeros_like(car)
        spin = u * TAU
        lifter = np.maximum(self.lifted(u, gets) * (g.lift + g.behind) - g.behind + self.bends, -g.ledge) / (g.pivot[1] - g.axle)
        _, sv = joint("shoe")
        _, gv = joint("lip")
        series = {"comb": -car * MM, "tray": -car * MM, "roller": spin, "puller": spin * g.roller * g.faster / g.puller}
        named = {name: joint(name) for name in series}
        pq, pv = joint("plate")
        fq, fv = joint("lifter")
        (dq, dv), ends = joint("down"), {s: joint(f"end{s}") for s in (-1, 1)}
        chunk, last, record, out, unstable, landed = max(1, round(0.001 / dt)), 0.0, [], {}, False, None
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
        while sim.time < end:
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
                sim.qfrc_applied[fv] = self.brace
                most_, then = at_(lifter, i), at_(lifter, i + 1)
                if sim.qpos[fq] > most_:
                    sim.qpos[fq], sim.qvel[fv] = most_, min(sim.qvel[fv], (then - most_) / dt)
                hold = back if t < self.HOLD else back - self.close * (t - self.HOLD)
                sim.qfrc_applied[pv] = -self.band - self.stretch * sim.qpos[pq] / MM
                if sim.qpos[pq] < hold * MM and hold > 0:
                    sim.qpos[pq], sim.qvel[pv] = hold * MM, 0 if t < self.HOLD else -self.close * MM
                elif sim.qpos[pq] < 0:
                    sim.qpos[pq], sim.qvel[pv] = 0, 0
                mujoco.mj_step(m, sim)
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
        return Dealt(self.n, plan, out, *(landed or self.sort(q, car[-1])), unstable, self.gather(q, car[-1], sim.qpos[dq] / MM), self.already, self.due, len(u) * dt, record, thick, q)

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
            s = math.floor((x[k] + 1.5 * g.wide) / g.wide)
            ok = 0 <= s < 3 and up[k] > 0.8 and q[k, 2] < g.under - 25
            where.append((s, 1 if x[k] > (s - 1) * g.wide else -1) if ok else None)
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
    def high(self) -> list:
        return [k for k, p in enumerate(self.proud) if p > 0]


def line(r) -> str:
    late = [x for x in r.late if x is not None]
    return (f"dealt {len(r.out)}/{r.n-r.already}, late max {max(late, default=0)}, not in a slot {r.wrong[:9]}, other pile {r.astray[:12]}, proud {[(k, round(r.proud[k])) for k in r.high][:9]} | "
            f"lean {r.deck['lean']:.0f} high {r.deck['high']:.1f} long {r.deck['long']:.0f} | {r.time:.1f} s{' UNSTABLE' if r.unstable else ''}")


if __name__ == "__main__":
    import time
    t = time.time()
    print(line(GliderRig(**eval(f"dict({' '.join(sys.argv[1:])})")).run()), f"({time.time()-t:.0f} s)")
