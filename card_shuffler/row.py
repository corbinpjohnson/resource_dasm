"""The row: drop one deck in, slide, crank, and lift one deck out.

The ring (ring.py) deals four cards at a time, but wants four piles and leaves the cards standing in
a circle.  Here the four feeders stand in a straight row over one straight comb instead:

* The slide.  The deck drops into a box that slides along the row.  Its floor is a plate that is
  drawn out from under the deck in eight steps, so that an eighth of the deck falls into a hopper
  at each stop, in this order: 4 3 1 2 2 4 3 1.  So the slide does not just load the feeders, it also
  scrambles the eighths.  Without that, a straight row leaves every quarter about where it was.
  Nothing parts the packets.  Blades jammed: cards came to stand on their edges and held up the
  rest.  Eight trapdoors caught cards that stood across two of them.  The plate has one edge, and
  uncovers the deck from its uphill side: the deck leans downhill, so nothing presses on those cards.
* The deal.  As in the ring: four cards a turn, the comb still while they land, then one step or two.
* The squeeze.  Lift the comb out, push the end wall along the tray: one squared deck.

Frame: as in dealer.py, x along the row and uphill, z along the cards.  x = 0 is the first gate.

Usage:  python row.py [cards] [seed] [run.npz]
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field

import numpy as np

from dealer import MM, Dealer, Result, Rig, runs, together     # noqa: F401  (runs, together: for users of this file)


@dataclass(frozen=True)
class Row:
    d: Dealer = Dealer()
    feeders: int = 4
    gap: int = 3                   # slots from one feeder to the next: a feeder is 50 mm deep, three slots are 54
    # --- the slide ----------------------------------------------------------
    order: tuple = (3, 2, 0, 1, 1, 3, 2, 0)    # the hoppers the packets go to, the uphill packet first
    packet: float = 7.6            # mm, 13 cards: the plate moves this far at a stop
    first: float = 11.0            # the uphill packet has more room, for thicker sleeves
    over: float = 3.0              # the plate passes this far over the hoppers
    enter: float = 0.8             # how far behind the gate's wall the first packet comes in ...
    second: float = 11.0           # ... and the second, behind it
    calm: float = 0.05             # s, standing still over a hopper before the plate moves ...
    nudge: float = 0.18            # then it goes back under the deck by this much, so that no card is left on its very edge ...
    back: float = 2.0              # mm.  Without it such a card slips off on the way and lies across the hoppers
    dwell: float = 0.26            # s after the plate's first move the slide may leave downhill ...
    clear: float = 0.34            # ... and uphill, when the plate sweeps over the hopper it has just filled
    pull: float = 3.0              # m/s2, at most.  At 4 with a jerky start the deck rocked uphill (it leans with 4.9)
    slick: float = 0.15            # friction of the box's downhill wall: it wants smooth tape.  On bare print the first card hangs back
    parked: float = 23.0           # the weights wait here until the hoppers are full
    ahead: float = 0.4             # turns: the pick rollers rest this far back, their cut-away side to the falling cards: on
                                   # rubber a card would stop and stand too high
    # --- the comb -------------------------------------------------------------
    places: int = 8                # the comb stops in this many places
    cam: int = 37                  # ... in an uneven order that repeats after so many turns
    cam_seed: int = 1
    starts: float = 1.10           # turns after a card starts, the comb begins to move
    moving: float = 0.62           # of a turn

    @property
    def slots(self) -> int:
        return self.places + self.gap * (self.feeders - 1)

    @property
    def apart(self) -> float:
        """mm from feeder to feeder."""
        return self.gap * self.d.pitch

    @property
    def box(self) -> float:
        """mm for the deck in the slide."""
        return self.packet * (len(self.order) - 1) + self.first

    @property
    def bin_floor(self) -> float:
        return self.d.card_z + 6 + self.over

    @property
    def stops(self) -> list:
        """Where the slide (its downhill end) stands as each packet drops: [(x, packet)].  Packet 0 is the downhill one."""
        seen, at = set(), []
        for i, h in zip(reversed(range(len(self.order))), self.order):
            at.append((self.apart * h + (self.second if h in seen else self.enter) - self.packet * i, i))
            seen.add(h)
        return at

    def walk(self) -> tuple:
        """The places the comb goes to, turn by turn.  Never the same twice running, one step or two, all used alike, and closed."""
        return _walk(self.places, self.cam, self.cam_seed)

    def stands(self, turns: float, start: int = 0) -> float:
        """Place of the comb, in slots, after so many turns: still while cards fall, then a smooth move."""
        w, whole = self.walk(), math.floor(turns - self.starts)
        if whole < 0:
            return w[start % self.cam]
        a, b = w[(start + whole) % self.cam], w[(start + whole + 1) % self.cam]
        u = min((turns - self.starts - whole) / self.moving, 1.0)
        return a + (b - a) * (u - math.sin(2 * math.pi * u) / (2 * math.pi))


_walks: dict = {}


def _walk(places: int, length: int, seed: int) -> tuple:
    if (places, length, seed) not in _walks:
        rng, best = random.Random(seed), None
        for _ in range(300):
            w = [rng.randrange(places)]
            use = [0] * places
            use[w[0]] = 1
            for _ in range(length - 1):
                q = min((q for q in range(max(0, w[-1] - 2), min(places, w[-1] + 3)) if q != w[-1]), key=lambda q: use[q] + rng.random() * 1.2)
                w.append(q)
                use[q] += 1
            if 0 < abs(w[0] - w[-1]) <= 2 and (best is None or max(use) - min(use) < best[0]):
                best = (max(use) - min(use), tuple(w))
        _walks[places, length, seed] = best[1]
    return _walks[places, length, seed]


# ---------------------------------------------------------------- how well it mixes
def split(deck: list, r: Row, rng: random.Random, card_t: float = 0.58) -> list:
    """The four hoppers' piles, each from its gate back.  The deck lies downhill, so the uphill packet has the fewest cards."""
    piles, end = [[] for _ in range(r.feeders)], len(deck)
    for i, h in zip(reversed(range(len(r.order))), r.order):
        start = min(end, round(r.packet * i / card_t + rng.uniform(-0.8, 0.8))) if i else 0
        piles[h] += deck[start:end]
        end = start
    return piles


def deal(piles: list, r: Row, start: int) -> list:
    slots, w = [[] for _ in range(r.slots)], r.walk()
    for t in range(max(map(len, piles))):
        for j, pile in enumerate(piles):
            if t < len(pile):
                slots[w[(start + t) % r.cam] + r.gap * j].append(pile[t])
    return slots


def shuffle(deck: list, r: Row, rng: random.Random, passes: int = 2) -> list:
    start = rng.randrange(r.cam)
    for _ in range(passes):
        piles = split(deck, r, rng)
        deck = [c for s in deal(piles, r, start) for c in s]
        start += max(map(len, piles))
    return deck


# ---------------------------------------------------------------- physics
@dataclass
class RowRig:
    r: Row = Row()
    n: int = 100
    seed: int = 0
    rate: float = 4.0              # turns of the feeders a second: four cards each
    timestep: float = 1.25e-4
    watch_every: float = 0.0
    upto: str = "deck"             # or stop after the "slide" or the "deal"
    above: float = 25.0            # mm: how far over the plate the deck is let go
    feeder: dict = field(default_factory=dict)      # more for dealer.Rig: card_t, mu, rubber ...

    def rig(self) -> Rig:
        return Rig(self.r.d, n=1, timestep=self.timestep, **self.feeder)

    def xml(self, thick: list) -> str:
        r, d, a = self.r, self.r.d, self.rig()
        hy, box, inside = d.card_y / 2 + 1, a._box, []
        heavy = '<inertial pos="0 0 0" mass="50" diaginertia="1 1 1"/>'
        zb, long = r.bin_floor, r.box
        left, right = -r.places * d.pitch - 30, r.slots * d.pitch + 60
        inside += [box(left, right, s * hy, s * (hy + 3), d.tray_floor - 5, zb - r.over + 1) for s in (-1, 1)]
        for j in range(r.feeders):
            fixed, moving = a.feeder(str(j), weight_x=5)
            # beside the roller the wall goes on down: into the hollow of a roller turned away the cards' feet would slide
            (x0, z0), (x1, z1) = (-0.3, d.pick_z - 9), (-d.proud, d.pick_z + 8)
            l, lean = math.dist((x0, z0), (x1, z1)), math.atan2(x1 - x0, z1 - z0)
            fixed += [f'<geom type="box" pos="{((x0+x1)/2-0.6)*MM} {s*(32+hy)/2*MM} {(z0+z1)/2*MM}" size="{0.6*MM} {(hy-32)/2*MM} {l/2*MM}" euler="0 {lean} 0"/>'
                      for s in (-1, 1)]
            inside.append(f'<body pos="{j*r.apart*MM} 0 0">{"".join(fixed)}{moving}</body>')
        top = zb + d.card_z + 40                                         # the slide: a box without a floor, and the plate below it
        slick = f'friction="{r.slick} 0.001 0.0001" priority="1"'
        bins = [box(-2, 0, -hy, hy, zb + 0.2, top, slick), box(long, long + 2, -hy, hy, zb + 0.2, top)]
        bins += [box(-2, long + 2, s * hy, s * (hy + 3), zb + 0.2, top) for s in (-1, 1)]
        inside.append(f'<body name="slide"><joint name="slide" type="slide" axis="1 0 0"/>{"".join(bins)}{heavy}</body>')
        # the hoppers' floors reach over their gates until they are full: two cards falling into an open gate wedge in it
        # a hair below the floor: a lip there, even of 0.02 mm, held back the feet of the whole packet, and the roller slipped
        gates = [box(j * r.apart - 0.3, j * r.apart + d.gate + 0.5, -hy + 1, hy - 1, -2, -0.05) for j in range(r.feeders)]
        inside.append(f'<body name="gates"><joint name="gates" type="slide" axis="1 0 0"/>{"".join(gates)}{heavy}</body>')
        inside.append(f'<body name="plate"><joint name="plate" type="slide" axis="1 0 0"/>{box(-long, 0, -hy + 1, hy - 1, zb - 1, zb)}{heavy}</body>')
        # comb and tray, as in dealer.py but longer, with an end wall that can be pushed along
        comb, f, zt, zr, wide = [], d.fin / 2, d.comb_top, d.roof_foot, r.slots * d.pitch
        for i in range(r.slots + 1):
            x = i * d.pitch
            comb.append(box(x - f, x + f, -hy, hy, d.tray_floor + 0.5, zt - (1 if i < r.slots else 0)))
            if i < r.slots:
                p, q = (x - f, zt), (x + d.pitch - f - d.mouth, zr)
                l = math.dist(p, q)
                ux, uz = (q[0] - p[0]) / l, (q[1] - p[1]) / l
                comb.append(f'<geom type="box" pos="{((p[0]+q[0])/2+f*uz)*MM} 0 {((p[1]+q[1])/2-f*ux)*MM}" size="{l/2*MM} {hy*MM} {f*MM}" euler="0 {-math.atan2(uz, ux)} 0"/>')
        tray = [box(-4, wide + 7, -hy, hy, d.tray_floor - 3, d.tray_floor), box(-4, -f - 0.3, -hy, hy, d.tray_floor, zr)]
        inside.append(f'<body name="tray"><joint name="tray" type="slide" axis="1 0 0"/>{"".join(tray)}{heavy}</body>')
        inside.append(f'<body name="push"><joint name="push" type="slide" axis="1 0 0"/>{box(wide+f+0.3, wide+4, -hy, hy, d.tray_floor+0.3, zr)}{heavy}</body>')
        inside.append(f'<body name="comb"><joint name="comb" type="slide" axis="1 0 0"/><joint name="lift" type="slide" axis="0 0 1"/>{"".join(comb)}{heavy}</body>')
        inside += [a._card(k, t) for k, t in enumerate(thick)]
        g = math.radians(d.lean)
        return a.world(f"{-9.81*math.sin(g)} 0 {-9.81*math.cos(g)}", "".join(inside))

    # --- the machine's own motions, by time --------------------------------------
    FALL = 0.45                    # s for the deck to settle in the slide
    DRAW = 0.03                    # s for the plate to uncover one packet: a card let go 0.04 s late is pinned by those that have landed
    BACK = 0.04                    # ... and to go back under the next

    def slide_plan(self) -> tuple:
        """([(time, x)] of the slide's stops, {packet: when the plate lets it go}, {packet: when the plate goes back under the rest}, when the hoppers are full)."""
        r, t, plan, opens, shuts = self.r, self.FALL, [], {}, {}
        stops = r.stops
        for (x, k), (then, _) in zip(stops, [*stops[1:], (-math.inf, None)]):
            opens[k] = t + r.calm
            shuts[k] = opens[k] + r.nudge
            plan += [(t, x), (opens[k] + (r.clear if then > x else r.dwell), x)]
            t = plan[-1][0] + math.sqrt(2 * math.pi * min(abs(then - x), 1e3) * MM / r.pull)
        t = plan[-1][0]
        return plan, opens, shuts, t + 0.20

    def run(self) -> "RowResult":
        import mujoco
        r, d, rng, dt = self.r, self.r.d, random.Random(self.seed), self.timestep
        card_t, spread, strips = (self.feeder.get(k, v) for k, v in (("card_t", 0.58), ("spread", 0.03), ("strips", 1)))
        thick = [card_t + rng.uniform(-1, 1) * spread for _ in range(self.n)]
        start = rng.randrange(r.cam)
        m = mujoco.MjModel.from_xml_string(self.xml(thick))
        sim = mujoco.MjData(m)

        def joint(name):
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            return m.jnt_qposadr[j], m.jnt_dofadr[j]
        body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)       # noqa: E731
        adr = np.array([m.jnt_qposadr[m.body_jntadr[body(f"c{k}")]] for k in range(self.n)])
        off = d.card_z * (strips // 2) / strips if strips > 1 else 0.0
        middle = [body(f"c{k}_{strips//2}") for k in range(self.n)] if strips > 1 else None
        plan, opens, shuts, full = self.slide_plan()
        when, where = np.array([p[0] for p in plan]), [p[1] for p in plan]
        x = where[0] + 0.3 + rng.uniform(0, 1.0)
        for k, t in enumerate(thick):
            sim.qpos[adr[k]:adr[k] + 7] = [(x + t / 2) * MM, rng.uniform(-0.5, 0.5) * MM,
                                           (r.bin_floor + self.above + d.card_z / 2 + off + rng.uniform(0, 1)) * MM, 1, 0, 0, 0]
            x += t + 0.01
        feeders = range(r.feeders)
        pick, weight = [joint(f"pick{j}") for j in feeders], [joint(f"weight{j}") for j in feeders]
        exits = [joint(f"exit{j}")[1] for j in feeders]
        (sq, sv), (fq, fv), (gq, gv), (tq, tv), (pq, pv), (cq, cv), (lq, lv) = map(joint, ("slide", "plate", "gates", "tray", "push", "comb", "lift"))
        spin = 2 * math.pi * self.rate
        LIFT, REST, PUSH = 0.7, 0.25, 0.9
        done, landed, stopped, comb_x = None, None, None, 0.0
        shut = r.slots * d.pitch - sum(thick) - 1.5                       # how far the end wall is pushed

        def slide(t):
            i = int(np.searchsorted(when, t, side="right"))
            if i == 0 or i == len(when):
                return where[min(i, len(when) - 1)]
            u = (t - when[i - 1]) / (when[i] - when[i - 1])
            return where[i - 1] + (where[i] - where[i - 1]) * (u - math.sin(2 * math.pi * u) / (2 * math.pi))

        def turns(t):
            return max(t - full, 0) * self.rate - r.ahead

        def comb(t):
            return -(d.pitch * r.stands(turns(t), start) + d.pitch - d.fin / 2 - d.mouth / 2 - 0.3)

        def ease(t, t0, takes):
            u = min(max((t - t0) / takes, 0), 1)
            return u * u * (3 - 2 * u)

        def plate(t):
            """Its uphill edge, from the slide's downhill end.  It is drawn against a stop: slowing down, it let go the last card late."""
            go = r.box
            for i, at in opens.items():                                  # it uncovers a packet, then goes a little way back
                more = r.first if i == len(opens) - 1 else r.packet + r.back
                go += r.back * (ease(t, shuts[i], self.BACK) if i else 0) - more * min(max((t - at) / self.DRAW, 0), 1) ** 2
            return go

        def hold(q, v, law, t):
            a, b = law(t), law(t + dt)
            sim.qpos[q], sim.qvel[v] = a, (b - a) / dt

        def places():
            q = sim.qpos[adr[:, None] + np.arange(7)].copy() if middle is None else np.hstack([sim.xpos[middle], sim.xquat[middle]])
            q[:, :3] /= MM
            return q
        chunk, last, record, out, of, unstable = max(1, round(0.002 / dt)), 0.0, [], {}, [None] * self.n, False
        end = full + (self.n / r.feeders * 1.9 + 3) / self.rate
        while sim.time < end:
            for _ in range(chunk):
                t = sim.time
                hold(sq, sv, lambda t: slide(t) * MM, t)
                hold(fq, fv, lambda t: (slide(t) + plate(t)) * MM, t)
                hold(gq, gv, lambda t: 1.3 * MM * ease(t, full - 0.06, 0.04), t)
                if t < full:
                    for q, v in weight:
                        sim.qpos[q], sim.qvel[v] = r.parked * MM, 0
                if done is None:
                    hold(cq, cv, lambda t: comb(t) * MM, t)
                    sim.qpos[lq] = sim.qvel[lv] = 0
                    sim.qpos[tq], sim.qvel[tv] = sim.qpos[cq], sim.qvel[cv]
                    sim.qpos[pq], sim.qvel[pv] = sim.qpos[cq], sim.qvel[cv]
                else:                                                    # everything stands: comb up, end wall in
                    sim.qpos[cq] = sim.qpos[tq] = comb_x
                    sim.qvel[cv] = sim.qvel[tv] = 0
                    hold(lq, lv, lambda t: 115 * MM * ease(t, done, LIFT), t)
                    hold(pq, pv, lambda t: comb_x - shut * MM * ease(t, done + LIFT + REST, PUSH), t)
                going = full < t and done is None
                turned = spin * max(min(t, done or 1e9) - full, 0) - 2 * math.pi * r.ahead
                for q, v in pick:
                    sim.qpos[q], sim.qvel[v] = turned, spin if going else 0
                for v in exits:
                    sim.qvel[v] = d.exit_fast * spin * d.pick_r / d.exit_r if going else 0
                mujoco.mj_step(m, sim)
            if sim.time < last or sim.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
                unstable = True
                break
            q = places()
            if self.watch_every and int(sim.time / self.watch_every) != int(last / self.watch_every):
                record.append((sim.time, sim.qpos[sq] / MM, (sim.qpos[fq] - sim.qpos[sq]) / MM, [sim.qpos[w] / MM for w, _ in weight],
                               sim.qpos[pick[0][0]], sim.qpos[cq] / MM, sim.qpos[lq] / MM, sim.qpos[pq] / MM, q.astype(np.float32)))
            if last < full <= sim.time:                                  # which hopper is each card in, and where?
                hopper = [int((c[0] + 3) // r.apart) if -4 < (c[0] + 3) % r.apart < 25 and -13 < c[2] - d.card_z / 2 < 12 else None for c in q]
                of, loaded = hopper, q
                if self.upto == "slide":
                    break
            last = sim.time
            if sim.time > full and done is None:
                for k in np.flatnonzero(q[:, 2] < d.exit_z - d.card_z / 2):
                    out.setdefault(int(k), turns(sim.time))
                turn = turns(sim.time)
                if len(out) == self.n and turn > max(out.values()) + 1.2 and (turn - r.starts) % 1 > r.moving + 0.05:
                    done, comb_x, landed = sim.time, sim.qpos[cq], self.sort(q, sim.qpos[cq] / MM)
                    if self.upto == "deal":
                        break
                    end = done + LIFT + REST + PUSH + 0.25
        q = places()
        slot, order = landed or self.sort(q, sim.qpos[cq] / MM)
        piles = [sorted((k for k in range(self.n) if of[k] == j), key=lambda k: loaded[k, 0]) for j in feeders] if any(o is not None for o in of) else []
        final = None
        if done is not None and self.upto == "deck" and not unstable:
            up = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)                   # how upright each card stands: 1 is squared up
            final = (sorted(range(self.n), key=lambda k: q[k, 0]), q[:, 0].max() - q[:, 0].min(), up.min(), np.ptp(q[:, 2]))
        return RowResult(self.n, piles, [k for k in range(self.n) if of[k] is None], out, slot, order, unstable, final, full,
                         (done or sim.time) - full, record, thick, start, q)

    def sort(self, q, comb: float) -> tuple:
        """(card -> slot or None, the order along the tray)."""
        d, x, up = self.r.d, q[:, 0] - comb, q[:, 2] - self.r.d.tray_floor - self.r.d.card_z / 2
        slot = [int(a // d.pitch) if -14 < b < 6 and 0 <= a < self.r.slots * d.pitch else None for a, b in zip(x, up)]
        return slot, sorted((k for k in range(len(q)) if slot[k] is not None), key=lambda k: (slot[k], x[k]))


@dataclass
class RowResult:
    n: int
    piles: list                    # the four hoppers' cards, each from its gate back
    spilt: list                    # cards that were in no hopper when the slide was done
    out: dict                      # card -> turn in which it left its feeder
    slot: list
    order: list                    # in the comb
    unstable: bool
    final: tuple | None            # the squeezed deck: its order, how thick it is (between middles), its worst card's uprightness and height
    loading: float                 # s until the hoppers were full
    dealing: float                 # s of cranking
    record: list = field(repr=False)
    thick: list = field(repr=False)
    start: int = 0
    last: np.ndarray = field(default=None, repr=False)

    @property
    def split(self) -> bool:
        """Every card is in a hopper, and each hopper holds two packets at most, their cards still in order."""
        return not self.spilt and sum(map(len, self.piles)) == self.n and all(sum(b != a + 1 for a, b in zip(p, p[1:])) <= 1 for p in self.piles)

    @property
    def missed(self) -> list:
        return [k for k, s in enumerate(self.slot) if s is None]

    @property
    def singly(self) -> bool:
        return all(Result(len(p), {i: self.out[k] for i, k in enumerate(p) if k in self.out}, [], [], 0, False).singly for p in self.piles)

    @property
    def clean(self) -> bool:
        return not self.unstable and len(self.out) == self.n and self.singly and not self.missed

    @property
    def squared(self) -> bool:
        """One deck again: in the comb's order, upright and level."""
        return self.final is not None and self.final[0] == self.order and self.final[2] > 0.995 and self.final[3] < 3


if __name__ == "__main__":
    n, seed, keep = [*sys.argv[1:], *["100", "0", ""][len(sys.argv) - 1:]]
    res = RowRig(n=int(n), seed=int(seed), watch_every=0.004 if keep else 0).run()
    print(f"split {res.split} into {[len(p) for p in res.piles]} in {res.loading:.1f} s, dealt {len(res.out)} of {res.n} in {res.dealing:.1f} s, "
          f"missed {res.missed}, clean {res.clean}, one deck again {res.squared}")
    if keep:
        t, slide, plate, weight, turned, comb, lift, push, cards = zip(*res.record)
        np.savez_compressed(keep, t=t, slide=slide, plate=plate, weight=weight, turned=turned, comb=comb, lift=lift, push=push, cards=np.array(cards),
                            thick=res.thick, order=res.order, hopper=[next((j for j, p in enumerate(res.piles) if k in p), -1) for k in range(res.n)],
                            loading=res.loading, dealing=res.dealing, clean=res.clean and res.squared)
