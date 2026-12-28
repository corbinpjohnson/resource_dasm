"""The marble that decides where the car turns round.

A flat box at the upper end of the rails, under the nose of the car, with pins standing on its floor and one marble in it.  A bumper
hangs from the nose of the car on two arms, through two slots in the lid.  On the way up it pushes the marble ahead of it, until the marble is caught in one of the cups (a cup is a little
roof, open downhill, with its ridge uphill) or against the end wall.  Then the car cannot go on, and the hand turns round.  When the
car leaves, the marble tumbles down through the pins, and where it ends up is anybody's guess: a hair's breadth decides on which side of a
pin it falls.  So the machine, not the hand, chooses the slot after which the car turns.

Places in the box are in mm: x uphill from the lip, y across, z up from the floor.

Usage:  python marble.py [strokes] [seed]
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field, replace

MM = 1e-3


@dataclass(frozen=True)
class MarbleBox:
    r: float = 7.0                          # the marble: 14 mm, a common size
    dense: float = 2.5                      # g/cm3, glass
    half: float = 47.0                      # half the room between the side walls
    pin: float = 2.5                        # radius
    pair: float = 4.5                       # a cup: two pins stand so far to the left and right of its middle,
    roof: float = 5.5                       # a third so far uphill of them, and walls join it to the other two.  Without this roof the marble came to rest on top of a cup
    cups: tuple = ((48.1, -4.7), (53.1, 24.8))
    nails: tuple = ((7.6, -15.2), (7.6, 5.8), (7.6, 26.8), (27.8, -29.6), (27.8, -9.85), (27.8, 9.85), (27.8, 29.6), (9.0, -47.0), (9.0, 47.0))
    long: float = 105.3                     # from the lip to the end wall
    steps: tuple = (48.0, 24.0, 16.0, 32.0, 8.0, 0.0)  # the end wall is a stair across the box: each step stands so far out from it
    pin_top: float = 9.2                    # pins, cups and steps are so high: they hold the marble at its waist, 7 mm up, and the bumper passes over them
    under: float = 0.7                      # with so much to spare, and presses the marble on to the floor
    lid: float = 15.2                       # the marble has 1.2 mm to spare below it.  Without a lid it jumped out in two runs of three
    arm: tuple = (30.0, 4.0, 6.0)           # the two arms of the bumper: so far from the middle, so wide, and the slot for each in the lid
    travel: float = 14.0                    # the bumper has a strip of soft foam on its face, 20 mm thick, that gives way so far
    spring: float = 2.5                     # N/mm.  A strip of 10 mm with 8 N/mm lost no cards either, but it stops the car twice as hard

    @property
    def mass(self) -> float:
        """kg"""
        return 4 / 3 * math.pi * self.r ** 3 * self.dense * 1e-6

    @property
    def sits(self) -> float:
        """A marble in a cup lies so far downhill of the lower pins."""
        return math.sqrt((self.r + self.pin) ** 2 - self.pair ** 2)

    @property
    def short(self) -> list:
        """So far before the end of its way each cup stops the car, mm.  Then the same for the steps of the end wall."""
        return [self.long - self.r - (x - self.sits) for x, _ in self.cups] + list(self.steps)

    @property
    def shortest(self) -> float:
        """No stroke can end earlier than this, mm before the end of the car's way: a marble that is caught not in a cup but on a
        single nail of the upper row.  That happens when it is pushed slowly.  (Below the lower row there is no room for it.)"""
        reach = self.r + self.pin
        return max(self.short + [self.long - self.r - (x - reach) for x, y in self.nails if abs(y) < self.half and x - reach > self.r])

    @property
    def stair(self) -> list:
        """(x, y from, y to) of each step's face."""
        w = 2 * self.half / len(self.steps)
        return [(self.long - s, i * w - self.half, (i + 1) * w - self.half) for i, s in enumerate(self.steps)]

    @property
    def groups(self) -> list:
        """The pins, as (x, y); those of one cup together."""
        return ([[(x, y - self.pair), (x, y + self.pair), (x + self.roof, y)] for x, y in self.cups] + [[p] for p in self.nails])

    def room(self, y: float) -> bool:
        """Can the marble lie on the lip, so far to the side of the middle?"""
        return abs(y) < self.half - self.r and all(math.dist((self.r + 0.5, y), n) >= self.r + self.pin + 0.4 for n in self.nails)

    @property
    def gaps(self) -> list:
        """What is free between two groups of pins, and between a group and a wall (but not a nail that stands in the side wall)."""
        g, out = self.groups, []
        for i, a in enumerate(g):
            out += [math.dist(p, q) - 2 * self.pin for b in g[:i] for p in a for q in b]
            out += [w for w in (self.half - abs(y) - self.pin for _, y in a) if w > 0]
            out += [math.hypot(max(face - x, 0), max(lo - y, y - hi, 0)) - self.pin for x, y in a for face, lo, hi in self.stair]
        return out


@dataclass(frozen=True)
class Push:
    """A hand that goes at a steady speed, and turns round when it feels that the car has stopped."""
    speed: float = 0.5                      # m/s
    pull: float = 6.0                       # m/s2
    force: float = 30.0                     # N, the most it pushes with
    arm: float = 1.2                        # kg: hand and forearm.  A guess, as is the wrist
    wrist: tuple = (1.5, 30.0)              # N/mm, and N per m/s: it gives way, and it swallows the knock
    notice: float = 0.15                    # s after the knock
    unsteady: float = 0.002                 # part of the speed.  A hand like clockwork: 1 mm/s more or less


@dataclass
class MarbleRig:
    """The box, the bumper, the car as a weight on rails, and the marble, in the physics engine."""
    box: MarbleBox = field(default_factory=MarbleBox)
    hand: Push = Push()
    lean: float = 30.0
    seed: int = 0
    made: int = 0                           # another number, another print
    off: float = 0.1                        # mm: the pins are that far from their places
    level: float = 0.3                      # degrees: the table is not quite level
    bounce: float = 0.7
    mu: float = 0.25                        # glass on plastic
    rubber: float = 0.8                     # glass on the soft strip
    car: float = 0.85                       # kg, with the deck
    low: float = -222.0                     # the car's other turning place, mm from its last one uphill
    start: float = -315.0
    first: float = None                     # where the marble lies at the start, mm across (None: anywhere)
    timestep: float = 1e-4

    def xml(self) -> str:
        b, made = self.box, random.Random(self.made)
        z = -math.log(self.bounce)
        z, w = z / math.hypot(math.pi, z), math.pi / 0.0015                         # a knock takes 1.5 ms
        solid = f'solref="{-w * w:.0f} {-2 * z * w:.1f}" solimp=".98 .98 .001"'
        side, lean = math.radians(made.gauss(0, self.level)), math.radians(self.lean)
        touch = 'contype="1" conaffinity="2"'

        def block(x0, x1, y0, y1, z0, z1, more=""):
            at, size = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
            return f'<geom type="box" {touch} pos="{" ".join(str(v * MM) for v in at)}" size="{" ".join(str(v * MM) for v in size)}" {more}/>'

        def pin(x, y):
            return f'<geom type="cylinder" {touch} pos="{x * MM} {y * MM} {b.pin_top / 2 * MM}" size="{b.pin * MM} {b.pin_top / 2 * MM}"/>'

        def leg(p, q):                                                              # joins two pins of a cup
            (x0, y0), (x1, y1) = p, q
            return (f'<geom type="box" {touch} pos="{(x0 + x1) / 2 * MM} {(y0 + y1) / 2 * MM} {b.pin_top / 2 * MM}" '
                    f'size="{math.dist(p, q) / 2 * MM} {b.pin * MM} {b.pin_top / 2 * MM}" euler="0 0 {math.atan2(y1 - y0, x1 - x0)}"/>')
        h, top = b.half, b.lid
        a, slot = b.arm[0], b.arm[2] / 2
        fixed = [block(-5, b.long + 5, -h - 4, h + 4, -3, 0), block(-4, 0, -h, h, 0, b.pin_top), block(b.long, b.long + 5, -h, h, 0, top)]
        fixed += [block(-5, b.long + 5, *sorted((s * h, s * (h + 4))), 0, top) for s in (-1, 1)]
        fixed += [block(-5, b.long + 5, y0, y1, top, top + 2) for y0, y1 in ((-h, -a - slot), (slot - a, a - slot), (a + slot, h))]
        fixed += [block(face, b.long, lo, hi, 0, b.pin_top) for face, lo, hi in b.stair if face < b.long]
        for group in b.groups:
            group = [(x + made.gauss(0, self.off), y + made.gauss(0, self.off)) for x, y in group]
            fixed += [pin(x, y) for x, y in group] + [leg(p, group[-1]) for p in group[:-1]]
        nose = b.long - 2 * b.r + b.travel                                          # with the car at 0 the marble is on the end wall, and the bumper has given way all it can
        bumper = block(nose - 4, nose, 1 - h, h - 1, b.pin_top + b.under, top - 0.5, f'mass=".02" friction="{self.rubber} .001 .00003"')
        give = (f'range="{-b.travel * MM} 0" limited="true" solreflimit=".002 1" solimplimit=".95 .99 .0005" '
                f'stiffness="{b.spring / MM}" damping="2"')
        return f'''<mujoco><compiler angle="radian"/>
<option timestep="{self.timestep}" integrator="implicitfast" cone="elliptic"
 gravity="{-9.81 * math.sin(lean)} {9.81 * math.sin(side)} {-9.81 * math.cos(lean)}"/>
<default><geom {solid} friction="{self.mu} .001 .00003" condim="6"/></default>
<worldbody>{"".join(fixed)}
<body name="car"><joint name="car" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="{self.car}" diaginertia="1 1 1"/>
<body name="bumper"><joint name="bumper" type="slide" axis="1 0 0" {give}/>{bumper}</body></body>
<body name="hand"><joint name="hand" type="slide" axis="1 0 0"/><inertial pos="0 0 0" mass="{self.hand.arm}" diaginertia="1 1 1"/></body>
<body name="marble"><freejoint/><geom type="sphere" size="{b.r * MM}" mass="{b.mass}" contype="2" conaffinity="1"/></body>
</worldbody></mujoco>'''

    def run(self, strokes: int = 6, watch_every: float = None) -> "Stops":
        import mujoco
        b, h, rng = self.box, self.hand, random.Random(self.seed)
        m = mujoco.MjModel.from_xml_string(self.xml())
        s, dt = mujoco.MjData(m), m.opt.timestep
        y = rng.choice([y for y in range(-38, 39) if b.room(y)]) if self.first is None else self.first
        if not b.room(y):                                                           # the engine would shoot it out, and that would look like chance
            raise ValueError(f"the marble cannot lie {y} mm to the side: there is a nail")
        marble = m.jnt_qposadr[m.body("marble").jntadr[0]]
        s.qpos[0], s.qpos[marble:marble + 4] = self.start * MM, ((b.r + 0.5) * MM, (y + rng.gauss(0, 0.1)) * MM, (b.r + 0.05) * MM, 1)

        def pace():
            return h.speed * (1 + rng.gauss(0, h.unsteady))
        out, (stiff, damp) = Stops(b), h.wrist
        car, arm, bump = (m.joint(n).qposadr[0] for n in ("car", "hand", "bumper"))
        (dcar, darm, dbump) = (m.joint(n).dofadr[0] for n in ("car", "hand", "bumper"))
        carry = 9.81 * math.sin(math.radians(self.lean))                            # muscles carry the arm itself, and through the wrist the car
        s.qpos[arm] = self.start * MM + self.car * carry * MM / stiff
        up, v, top, knock, since, turn, shot = True, 0.0, pace(), None, 0.0, self.low, 0.0
        while len(out.rest) < strokes and s.time < 4.0 * strokes:
            x, speed = s.qpos[car], s.qvel[dcar]
            if up:
                v = min(v + h.pull * dt, top)
                if knock is None and speed < 0.03 and s.time - since > 0.15:
                    knock = s.time
                    out.at.append(x / MM)
                if knock and s.time - knock > h.notice:
                    out.held.append((s.qpos[marble] / MM, s.qpos[marble + 1] / MM))
                    up, v, since, top, turn = False, 0.0, s.time, pace(), self.low + rng.gauss(0, 0.2)
                out.squeeze = max(out.squeeze, -(s.qfrc_passive[dbump] + s.qfrc_constraint[dbump]))
            else:
                v = max(v - h.pull * dt, -top, -math.sqrt(2 * h.pull * max(x - turn * MM, 0)) - 0.0005)
                if x <= turn * MM + 2e-4:
                    out.rest.append((s.qpos[marble] / MM, s.qpos[marble + 1] / MM))
                    up, v, since, knock, top = True, 0.0, s.time, None, pace()
            pull = stiff / MM * (s.qpos[arm] - x) + damp * (s.qvel[darm] - speed)     # through the wrist
            muscles = min(max(150 * (v - s.qvel[darm]) + self.car * carry, -h.force), h.force)
            s.qfrc_applied[dcar], s.qfrc_applied[darm] = pull, muscles - pull + h.arm * carry
            mujoco.mj_step(m, s)
            if up:
                out.squeeze = max(out.squeeze, abs(s.joint("bumper").qfrc_passive[0] + s.joint("bumper").qfrc_constraint[0]))
            out.hop = max(out.hop, s.qpos[marble + 2] / MM - b.r)
            if watch_every and s.time >= shot:
                out.film.append((s.time, x / MM, s.qpos[bump] / MM, *(s.qpos[marble:marble + 3] / MM), *s.qpos[marble + 3:marble + 7], pull))
                shot += watch_every
        out.time = s.time
        return out


@dataclass
class Stops:
    box: MarbleBox
    at: list = field(default_factory=list)          # where the car stood when the hand turned round, mm from its last place uphill
    held: list = field(default_factory=list)        # and where the marble was
    rest: list = field(default_factory=list)        # where the marble was when the car set out again
    film: list = field(default_factory=list)
    hop: float = 0.0                                # mm: the highest that the marble jumped
    squeeze: float = 0.0                            # N: the hardest that the marble was pressed
    time: float = 0.0

    @property
    def by(self) -> list:
        """What held the marble: the number of a cup, or len(cups) + the number of a step of the end wall; None if it was a nail."""
        b, out = self.box, []
        for x, y in self.held:
            near = min(range(len(b.cups)), key=lambda i: math.dist((x, y), (b.cups[i][0] - b.sits, b.cups[i][1])))
            step = [i for i, (face, lo, hi) in enumerate(b.stair) if lo - 3 < y < hi + 3 and abs(face - b.r - x) < 1.5]
            cup = math.dist((x, y), (b.cups[near][0] - b.sits, b.cups[near][1])) < 2.5
            out.append(near if cup else len(b.cups) + step[0] if step else None)
        return out


if __name__ == "__main__":
    strokes, seed = (int(v) for v in (sys.argv[1:] + ["10", "0"][len(sys.argv) - 1:])[:2])
    run = MarbleRig(seed=seed, made=seed).run(strokes)
    for at, by in zip(run.at, run.by):
        print(f"the car stops {-at:5.1f} mm before the end: " + ("a nail" if by is None else f"cup {by + 1}" if by < len(run.box.cups) else f"step {by + 1 - len(run.box.cups)} of the end wall"))
