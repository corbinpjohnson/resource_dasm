# Gravity comb shuffler for sleeved cards

A fully 3D-printed shuffler with no motor, springs, screws or moving parts.
Drop a 90 to 100 card sleeved deck into the top, rock the machine front and
back on the table, gather the two piles, stack them, repeat.

**Status: designed and simulated, not printed.** The geometry is checked by
the test suite and by a rigid-body physics simulation (MuJoCo). The design has
been through ten versions, each driven by a failure in that simulation. The
current one delivers at least 99.5% of cards in every condition simulated,
and every card in 31 or 32 drops of 32 in most of them. The exception is the
bottom edge of the cards: a sleeve's welded seam can leave a card or two
standing on the blades. Rocking the machine onto its front and back edges
clears every card in 60 drops of 64 (see below). A simulation of rigid cards is
not a print.

![section](section.png)
![assembly](assembly.png)

**The newest and best machine here is another one: [version 7, the glider](#the-glider-version-7-smaller-quicker-to-print-and-it-mixes-better).** Drop the deck in, turn a crank, take the deck: 100 sleeved cards in 15 seconds. It has never been built.
The rest of this file tells how it got there.

## How it works

1. **Hopper.** The deck goes in short edge down. It can be lowered by its
   edges through the finger slots or simply dropped in from the top.
2. **Comb.** Seventeen blades, 5 mm apart at the rim, slice the deck into
   packets of about seven cards.
3. **Ramps.** Each channel has a 46 degree floor. Channels alternate left,
   right, left, right. A packet free-falls one card height, lands on a corner,
   tips onto its short edge and slides out sideways.
4. **Bins.** Left-going and right-going packets collect in two tilted bins
   against a full-height fence, with finger notches for lifting them out. The
   bins are 35 mm longer than a card.
5. **Repeat.** Put the left pile on the right pile and go again.

## What makes the comb not jam

Getting 60 cards through a comb under their own weight was the whole problem.
Seven things turned out to matter, and removing any one of them brings the jams
back (each is a test in section 9 of `test_shuffler.py`):

- **The blades fan out.** They are tilted like the ribs of a fan hinged 400 mm
  above the rim, under a degree apart. The bottoms of the cards can then spread
  by the thickness of all the blades while the tops stay together, and every
  channel gets wider on the way down. With parallel blades the same comb
  delivers 49% of cards.
- **Each blade is a film at the top and thickens slowly.** The top 60 mm of
  each blade is a 0.15 mm film; below that it thickens one 0.1 mm layer at a
  time to 0.95 mm, 80 mm further down. No channel ever narrows on the way down,
  so whatever the tips let in can fall. Thickening over 20 mm delivered 28%.
- **Blade faces are flush.** The taper runs right across each blade, ears
  included. A 0.5 mm step there caught cards as they swung out sideways.
- **Nothing leans.** Two earlier versions leaned the hopper, then the whole
  machine, to stop cards balancing on blade tips and arriving late. A leaning
  hopper tilts the cards against half the channels, and a deck dropped from
  the top then locked solid in 8 drops of 16. Once the bins were fixed (below)
  neither lean was needed.
- **The film gives way to a squeezed packet.** Modelled as rigid knives,
  blades jam a deck with a tenth of its thickness air in 25 drops of 32;
  modelled as the PETG film they would be, they give by under a millimetre and
  the deck goes through. The film has to be long: eight cards squeezed to
  6% air are 5.3 mm, and the channel is only that wide 45 mm down. With the
  film ending at 27 mm such decks lost a card in ten; at 60 mm they lose one in
  two hundred. The result holds for plastic half or twice as stiff as PETG. A
  75 mm film is too floppy. Do not thicken the tips.

- **The comb is printed in 0.1 mm layers.** A blade printed flat thickens one
  layer at a time, and every layer is a small ledge on the wall cards slide
  down. With 0.2 mm ledges a deck with a tenth air went from 32 clean drops in
  32 to 29, and a nearly solid one from 90% delivered to 78%.
- **Cards must get clear of the tower.** With 40 degree ramps and bins barely
  longer than a card, some cards stopped short of the fence with a corner
  still under the tower, and later cards landed on them. Steeper ramps and
  longer bins took a drop from the top of the hopper from 21 clean drops in
  32 to 32, and a tight deck from 19 to 31.

The slices that make up the comb have slightly wedge-shaped spacers, so
stacking them builds the fan. The machine is 90 mm deep inside at the rim and
152 mm at the table.

## Simulation results

`physics_sim.py` builds the card-facing surfaces from the same parameters as
the CAD and drops rigid cards into them. Two modelling choices change the
outcome, so both are explicit: card edges are rounded (a sleeve's folded edge)
or square (a rigid cut plate), and blade tips are flexible films or rigid.
Unless stated, results are for rounded edges and flexible tips, 32 drops each.

![physics](physics.png)

Blades modelled as printed, thickening in 0.1 mm steps, with flexible film
tips, rounded card edges:

| Condition | Clean drops | Cards delivered | What went wrong |
|---|---|---|---|
| 100 cards | 32 of 32 | 100% | |
| 90 cards | 32 of 32 | 100% | |
| 60 cards | 32 of 32 | 100% | |
| Dropped from 30 mm | 32 of 32 | 100% | |
| Dropped from 50 mm | 32 of 32 | 100% | |
| Dropped from the top of the hopper (90 mm) | 32 of 32 | 100% | |
| Deck leaning 4 degrees in the hopper | 31 of 32 | 99.7% | |
| Table 3 degrees off level, either way | 32 of 32 each | 100% | |
| Slippery cards (friction 0.12 / 0.20) | 32 of 32 | 100% | |
| Grippy cards (friction 0.35 / 0.50) | 31 of 32 | 100.0% | |
| Tight deck, 12% air | 32 of 32 | 100% | |
| Tight deck, 10% air | 31 of 32 | 100.0% | |
| Tight deck, 6% air | 24 of 32 | 99.5% | a card left in 8 drops |

### The bottom edge of the cards

How the bottom edge of a card meets a 0.2 mm blade tip turns out to matter
more than anything else left. Four edge models, nominal conditions:

| Bottom edge | Clean drops | Cards delivered |
|---|---|---|
| Rounded (radius half the card's thickness) | 32 of 32 | 100% |
| Square, corners rounded 0.2 mm | 24 of 32 | 99.8% (earlier blade model) |
| Square | 10 of 32 | 98.7% |
| Sleeve seam: a 1.5 mm x 0.15 mm welded flange under the card | 2 of 32 | 97.3% |

A sleeve is welded shut below the card, so the seam is probably the closest
model to sleeved cards, and the worst. Modelling the seam as hinged
polypropylene instead of rigid changes nothing: a 1.5 mm flap is stiff on the
scale of a 2 g card. What goes wrong is always the same: the last few cards to
leave have room to lean, and one comes to rest with its edge on a blade tip and
its top against the hopper.

**Rocking the machine clears them.** Lift the front about a centimetre, so it
pivots on its back feet, and let it drop; then the same with the back. In the
simulation this is modelled from the motion itself: while the machine is
tipped, gravity leans in its frame; when it lands, every card keeps the
velocity its own part of the machine had, which is largest high up and far
from the pivot.

| Condition | No handling | Rocked front and back (1 cm) |
|---|---|---|
| Sleeve seam (64 drops) | about 1 in 16 clean | 60 of 64, 99.9% |
| Sleeve seam, deck dropped from the top | 8 of 32, 98.8% | 31 of 32, 100.0% |
| Sleeve seam, 90 cards | | 30 of 32, 99.9% |
| Square edges | 10 of 32, 98.7% | 29 of 32, 99.9% |
| Tight deck, 6% air (rounded edges) | 24 of 32, 99.5% | 26 of 32, 99.7% |

Rocking by only 5 mm cleared 28 of 32. On a soft table, where the machine takes
15 or 30 ms to stop instead of stopping at once, it cleared 29 and 26 of 32. Other handling, simulated the same way,
does not work:

| Handling of seam-edged cards | Clean drops |
|---|---|
| None | 1 of 16 |
| Lift 1 cm and drop it flat, twice | 1 of 16 (the cards just keep falling onto the tips) |
| Tip it slowly 15 or 25 degrees front and back, no landing | 7 of 16 |
| Tip it slowly side to side | 1 of 16 |
| Rock it front and back | 16 of 16 |

Corners rounded to 0.2 mm, the sweep shows, do most of the work too:

| Corner radius on a square edge | Clean drops |
|---|---|
| 0 | 12 of 32 |
| 0.05 mm | 9 of 32 |
| 0.10 mm | 11 of 32 |
| 0.15 mm | 20 of 32 |
| 0.20 mm | 24 of 32 |
| 0.30 mm (fully round) | 32 of 32 |

### Print tolerances

Each dimension below was changed by a realistic printing or assembly error and
the key conditions rerun (16 drops each). Nominal decks stayed at 16 clean
drops of 16 in every case, and seam-edged cards with rocking at 99.8% or
better. Only the nearly solid deck is sensitive, and only to film thickness:

| Error | Tight deck, 6% air |
|---|---|
| None (film 0.2 mm, the previous design) | 99.5% |
| Film printed 0.05 mm too thick (0.25 mm) | 90.8% |
| Blades 0.1 mm too thick or too thin | 97.4 to 97.9% |
| Blade gaps 0.2 mm narrower or wider | 96.8 to 98.9% |
| Fan angle 10% off (slices not pressed together evenly) | 98.8 to 99.7% |

That result moved the film to 0.15 mm, so a first layer 0.05 mm off either
way stays inside the band that works: printed at 0.1 mm it delivered 99.5%,
at 0.2 mm 99.8%.

### Loads

- **Blades.** The film at the top of each blade is checked by the test suite
  to stay under 5 MPa of bending stress in the harshest cases, against roughly
  50 MPa that PETG can take. Not
  modelled: a card corner denting the film locally.
- **Cards.** The fastest card moves at 1.6 m/s when the deck is lowered in and
  1.9 m/s when it is dropped from the top: the same as a card dropped onto a
  table from 13 to 18 cm.

## Known limits

- **Sleeve seams.** Simulated with a welded seam, a card or two is left on the
  blades in most drops, and rocking the machine front and back clears it in
  60 drops of 64. Real seams vary; only a real deck will say whether the routine is
  needed every time or never. Design changes tried instead (steeper blade
  roof, thinner tips, a weighted plate on the deck) did not help.
- **Drop count.** About 15 drops for casual play and two dozen for a thorough
  shuffle of 100 cards. By the same measure, hand riffles of a 100-card deck
  need about 6: a drop is worth about a quarter of a riffle, because a riffle
  separates neighbouring cards at about every other card and a drop only where
  a blade cuts. That is set by the seven-card packets; finer combs were tried
  again with the long film and still left stray cards; smaller packets
  brought the jams back. Restacking habits (turning the deck round, either pile
  on top, cutting) make no difference, and neither would three or four output
  piles: packets go to the piles in a fixed rotation, so extra piles add no
  randomness.
- **Piles need gathering.** Cards land standing in their own lanes, so a
  50-card pile is spread across about 100 mm of a 150 mm-deep bin. Pushing it
  together with a finger through each of the two notches (front and back
  walls) gathers about 94% of the cards into a stack in the simulation (8
  drops); the rest lean against a wall and have to be picked up or pushed in.
  No card leaves its bin. Tilting the bin floors did not help, and tipping the
  whole machine gathers only partly even at 70 degrees.
- **Simulation limits.** Cards are rigid and friction is guessed. Blade-film
  flexibility is modelled as a sprung hinge, which captures bending but not
  buckling or creasing.

### If cards are left behind

1. Rock the machine: lift the front about a centimetre and let it drop, then
   the back. Lifting it flat and dropping it does not help.
2. Lift the hopper off. Cards standing in the comb can be picked out and added
   to the deck for the next drop.
3. A packet stuck lower down can be pushed through with the printed
   `jam_key`, which is thin enough for any channel and long enough to reach
   the ramps.

## How many drops

One drop is an inverse riffle shuffle done in seven-card clumps, so it takes
more drops than a hand riffle. Removing the jams also removed a side effect
that had been helping: early versions delayed a card at about half the cuts,
which moved single cards around.

| Drops | Adjacent pairs still together, 100 cards (model) |
|---|---|
| 1 | 82% |
| 5 | 37% |
| 10 | 15% |
| 15 | 6% |
| 20 | 3% |
| 25 | 2% |

A fully random 100-card deck scores 1%. By eight drops every card is equally
likely to be at any position. Fifteen drops is reasonable for casual play;
about two dozen is thorough. A finer comb needs fewer (about 16 with
five-card packets) but is less tolerant of tight decks. The model is
`shuffle_sim.py`, calibrated against consecutive simulated drops of the
60-card version.

## Test before you build

The one thing the simulation cannot tell you is how the bottom edges of your
sleeves behave on a 0.15 mm blade tip. `python make_test_kit.py` exports a
30-card, 6-channel version to `out_test_kit/`: the same blades, film, fan,
ramps, bins and hopper, in 28 pieces and about half the plastic.

Drop 30 of your sleeved cards through it ten times, without rocking, and count
the cards left standing in the comb. The simulation predicts, over ten drops:

| Cards left standing | Your sleeves behave like | What it means for the full machine |
|---|---|---|
| about 1 | a rounded edge | rocking is rarely needed |
| about 10 | a welded seam | rock it after every drop; with rocking the test kit left none in 32 drops |
| about 30 | a square-cut edge | rock it after every drop; with rocking the test kit left about 0.3 cards in ten drops (31 clean drops of 32) |

The test kit is also a usable shuffler for smaller decks.

### A one-piece test for a full deck

`python single_print_test.py` exports the full 18-channel comb as **one part**
(`out_single_print/`), to try 80 to 100 of your sleeved cards before printing
40 pieces. It has the same fan, blade spacing, chevron of tips, collar and
alternating ramps, front and back walls with wide feet, and a short 40 mm
hopper. There are no bins: cards slide out of both sides onto the table.

![single print](single_print.png)

171 x 140 x 240 mm standing up as exported; no supports. A blade printed
standing up is a vertical wall, so its tip is one nozzle line rather than the
machine's 0.15 mm film:

| Nozzle | Blade tip | Simulated, 16 drops of 100 cards | Print time (0.2 mm layers, 2 perimeters, 10% infill) |
|---|---|---|---|
| 0.25 mm (default) | 0.27 mm | rounded edges 16 clean; seam edges 0, with rocking 14 (like the full machine) | about 1 day 22 h, 107 m of filament |
| 0.4 mm (`--nozzle 0.4`, `out_single_print_04/`) | 0.42 mm | rounded edges 7 clean; seam edges with rocking 8: a harsher test than the machine | about 1 day 14 h, 150 m of filament |

Use: stand it on a table, hold the deck by its edges, lower it into the hopper
until it is just above the blades, and let go. Count the cards left standing
in the comb. With the 0.25 mm nozzle, a clean drop nearly every time means
your sleeves behave like rounded edges; a few cards left every drop means a
seam, and the machine will need rocking. To rock it, tip it about 1 cm onto
its back feet and let it drop, then onto its front feet. With the 0.25 mm nozzle, sliced at 0.2 mm layers,
PrusaSlicer prints one line along every blade near the tips (checked in the
G-code), so the tips are really there.

## Gated loader

The first test print jammed whenever more than a few cards were dropped in
together. Loose cards lean, and beyond about 8 degrees they wedge between the
blades. The gated loader holds any handful upright and then lets it down in one
pull. `python gate_loader.py` exports two fits to `out_gate_loader/`:

* `one_piece/` slips over the hopper of the one-piece test print, which needs no changes;
* `full_machine/` takes the place of the hopper on the 40-part machine.

![gated loader](gate_loader.png)

| Part | One-piece fit | Full-machine fit | Orientation (no supports) |
|---|---|---|---|
| `loader` | 81 x 101 x 117 mm | 99 x 101 x 90 mm | upside down |
| `gate` | 74 x 121 x 14 mm | 80 x 124 x 14 mm | flat, grip up |
| `follower` | 88 x 80 x 24 mm | 93 x 80 x 24 mm | card face down |

Use: push the gate in until its rib meets the loader. Drop the cards in; they
land on the gate. Slide the follower up against them so they stand against the
back wall. Pull the gate straight out of the back **briskly**, in about a
quarter of a second. The one-piece fit holds up to 96 cards, the full one 100.

Simulated, 24 drops each, with a different sleeve thickness (0.55 to 0.65 mm),
deck position and pull speed (240 to 640 mm/s) every time, rounded sleeve edges:

| | Clean drops | Most cards left |
|---|---|---|
| full machine, 100 cards | 24 of 24 | 0 |
| one-piece print (0.4 mm nozzle), 90 cards | 12 of 24 | 6 |
| the same, then rocked front and back | 19 of 24 | 5 |
| one-piece print, 40 cards | 22 of 24 | 1 |

So on the one-piece print, load half the deck at a time. Its blade tips are
0.42 mm; the machine's are a 0.15 mm film.

What mattered, and what did not:

* **The back wall is 12 mm in from the back of the comb.** 5 mm further back,
  the last cards went down the end channels, whose tips are lowest, and wedged
  8 to 11 at a time.
* **Pull briskly.** At 50 mm/s the end of the deck topples into the space the
  others have left: up to 16 cards stuck.
* The gate's edge is skewed 4 degrees. On the full machine that took clean
  drops from 12 to 16 of 16; on the one-piece print it made no difference.
* Tried and dropped: a guide chute moving with the gate (jammed everything),
  dividers above and below the gate, and stops at the top ends of the ramps.

Not printed or tested for real yet. The gate has no end stop: it pulls right out.

## A different machine: the shuttle

`green_card.mp4` follows one card from the deck to its tray (made by `animate.py` from a 100-card physics run).

The comb stands the deck on edge and asks every card to find a 4 mm slot. All
its jams come from that. The shuttle lays the deck flat instead. A slider with a
card-shaped window, three cards deep, runs under the stack; each stroke carries
the bottom few cards out to the left or right and drops them in a tray. There
are no blades and no slots. It does not reuse any part of the comb.

![shuttle](shuttle.png)

`python shuttle.py` exports to `out_shuttle/` (already oriented, no supports):

| Part | Qty | Size as printed | Layers |
|---|---|---|---|
| `body` | 1 | 250 x 128 x 78 mm | 0.28 mm, with a 3 mm brim |
| `end` | 2 | 78 x 104 x 33 mm | 0.2 mm |
| `slider` | 1 | 248 x 113 x 1.65 mm | **0.15 mm, first layer too**, solid |
| `tower` | 1 | 74 x 128 x 89 mm | 0.2 mm, 5 mm brim |
| `weight` | 1 | 66 x 99 x 14 mm | any, **100% infill** (it has to weigh 100 g) |

About 450 g of filament and 30 hours by PrusaSlicer's estimate. It stands 277 x 128 x 162 mm; the slider reaches 218 mm
either side of the middle.

**Put together:** drop an `end` into the slots at each end of the body, lay the
slider on it (bevelled side of the window up), press the tower's four pegs into the body.

**Use:** put the deck in the tower, square or not, and the weight on top. Pull
the slider out to one side until it stops, push it back until it clicks, and
again, left or right as you please, mostly changing sides. Take about half a second a
stroke; go all the way to the stop. When the tower is empty lift the
machine off the two piles, put one on the other, repeat.

**Check the first print:** with the slider in, one unsleeved card
(0.3 mm) should slip between it and the tower's end walls, and two should not.

### Against the gated loader

Eight attacks, the same for each machine, sleeves of 0.55 to 0.65 mm. The comb was
allowed its two rocks afterwards, the shuttle one jiggle of the slider.

| Attack (7 decks each) | Shuttle, 100 cards | Comb + gated loader, 40-part machine, 100 | Comb + gated loader, one-piece print, 90 |
|---|---|---|---|
| ordinary | 7 of 7 clean | 6 of 7 clean, worst 9 left | 6 of 7 clean, worst 1 left |
| grippy sleeves | 7 of 7 clean | 7 of 7 clean | 4 of 7 clean, worst 9 left |
| welded edges | 7 of 7 clean | 5 of 7 clean, worst 1 left | 6 of 7 clean, worst 2 left |
| square-cut edges | 7 of 7 clean | 7 of 7 clean | 7 of 7 clean |
| ragged deck | 7 of 7 clean | 7 of 7 clean | 7 of 7 clean |
| slow hand | 7 of 7 clean | 7 of 7 clean | 5 of 7 clean, worst 4 left |
| fast hand | 7 of 7 clean | 7 of 7 clean | 6 of 7 clean, worst 1 left |
| table 5 deg off | 7 of 7 clean | 6 of 7 clean, worst 9 left | 7 of 7 clean |
| **all** | **56 of 56 clean** | **52 of 56 clean, worst 9 left** | **48 of 56 clean, worst 9 left** |

Four of the seven decks were also used to find and fix the shuttle's faults, so they flatter it.
On the three decks no machine had seen: shuttle 24 of 24 clean; 40-part comb 24 of 24 clean;
one-piece comb 19 of 24 clean, worst 4 left. Slow is 100 mm/s, fast 700 (900 for the loader's gate).

Mixing, by the model in `shuffle_sim.py` (100 cards, neighbours still together):

| | after one pass | passes to 10% | passes to 5% |
|---|---|---|---|
| comb | 82% | 12 | 16 |
| shuttle, mostly changing sides | 76% | 10 | 13 |
| shuttle, side chosen at random | 84% | 15 | 20 |

The comb is quicker: a drop is over in a second. A pass of the shuttle is 34 strokes,
roughly half a minute to a minute of work.

### Faster: three candidates

![candidates](concepts.png)

Plans only, no parts yet (`concepts.py`; tests: `TestFasterCandidates`). Same hand speed for all, 100 cards.

| | Pushes a pass | Seconds a pass | Passes to 10% neighbours | Pushing time to get there | Clean, up to 600 mm/s | Clean, 700 mm/s and thin sleeves |
|---|---|---|---|---|---|---|
| today | 67 | 29 | 8 | 3 min 50 s | see above | 3 of 4 |
| two-slot slider | 34 | 16 | 6 | 1 min 35 s | 7 of 7 | 3 of 4 |
| twin stacks | 18 | 8 | 6 | 50 s | 7 of 7 | 3 of 4 |
| wheel | 12 | 7 | 8 | 1 min | 7 of 7 | 0 of 4 |

Seconds leave out picking up the piles. Mixing assumes a cut between passes: packets are exactly
three cards, and without a cut a deck of 99 keeps the same threes together for ever.
The wheel's slots need 6 mm of extra length and bevels all round, or card corners catch on them.

### What it still does not like

* **Stopping short.** 8 mm short of the stop jammed 4 decks in 12. Hence the stops.
* **A dawdling hand.** Pushed at 100 mm/s, packets go over the edge nose first. It
  worked with the piles about even, but once a pile was within about 40 mm of the
  slider, cards were left leaning in its way. At 300 mm/s that never happened.
* **Thick sleeves** (0.7 mm a card and up): they came out, but with pushes of 15 N
  (1.5 kg), the most the simulated hand would give. Usual sleeves took 3 to 8 N.
* **Sleeves bowed or puffed with air.** Cards are simulated as flat and rigid.

### What the simulation taught

Each of these was a jam first (tests: `TestWhyTheShuttleIsShapedLikeThis`):

* The table must reach far enough that a packet is out from under the tower before
  it can tip. Before that, its tail rose and wedged under the tower's foot.
* A weight on the deck, for the last cards, which have nothing on them.
* The gap under the tower must be thinner than a card, and the opening
  (slider + gap) must not come just short of a whole number of cards: from about
  n - 0.17 to n + 0.07 it jammed. 2.0 mm suits 0.50 to 0.65 mm a card.
* A steep bevel on the window. Grippy cards climbed a shallow one.
* A window 14 mm longer than the card. A sleeve's thin welded edge can be dragged
  under the tower, and with a short window was left lying on the slider.
* A tray that reaches past the window, for cards that coast on after a fast stroke.
* Trays 78 mm deep: shallower and slow packets lean on the pile, 100 mm and they turn over.
* Tried and dropped: a flared foot on the tower, end walls that float up out of the
  way, a gap thicker than a card, a 200 g weight.

Designed and simulated, not printed.

## The comb dealer: drop the deck in, turn a crank

[Film: comb_dealer.mp4](comb_dealer.mp4)

The easiest design here: it needs neither a split deck nor piles to gather. (Faster: the ring, below.)
A roller feeds the deck one card at a time, and each card falls into one of eight slots of a
comb that shuttles below. Lift the comb out of its tray and one shuffled deck is left.

**Status: simulated, with a display model. There are no print files yet**: bearings, fasteners
and snap fits are not designed. The two rollers need rubber bands or TPU sleeves for grip.

| | Neighbours still together | Runs (a random deck has about 50) |
|---|---|---|
| one pass | 6% | 47.5 |
| two passes | 2% | 49.9 |

One pass is 34 turns of the crank, about 26 s at four cards a second. (`deal` in `dealer.py`.)
There are no dice in it. Even after two passes a card's likeliest follower can be guessed 1 time in 13;
in a random deck it is 1 in 100. Fine for a game at home, not for a casino.

Full 100-card decks of stiff cards in the physics engine, final design:

| | Decks clean | Cards in a slot |
|---|---|---|
| normal sleeves | 2 of 2 | 200 of 200 |
| thick sleeves, 0.63 mm | 1 of 1 | 100 of 100 |
| very grippy sleeves, friction 0.35 | 1 of 1 | 100 of 100 |

Cards that bend (`strips` in `Rig`: stiff strips joined by springs, checked against beam theory):
6 of 6 decks of 12 clean, curled 2 mm or with every third card's edge bent 10 degrees either way.
Full decks of bending cards were not finished on the final design.

A card that misses lies on top of the comb. It did not stop the machine: put it in any slot.

What it does not like:

- **Haste.** Five cards a second lost 21 of 100 (measured before the last change).
- **A loose gate.** It must be 0.80 mm. At 0.88 the next card creeps in, so it wants a screw to set it.
- **A weak or a fierce grip.** The lower rollers must squeeze with about 2 N. At 1 N they slip on curled
  cards, and from 3 N a bent nose cannot push in.
- **Static, dust and torn sleeves** are not in the simulation.

Tried on the way and rejected: six layouts with gravity alone (cards arrive faster than they
settle, and clump or bridge), one roller without a second pair (the deck pins the card's tail),
a comb that never stops (3 of 6 short decks clean, against 5 of 6), a 20 degree lean (3 of 8 full
decks clean, against 7 of 8 at 30; one of those 8 was also run faster).

    python dealer.py 100 0 run.npz        # one full deck, about five minutes
    pytest test_shuffler.py -k "CombDealer or DealersFilm"     # two minutes

## The ring: four feeders at once

[Film: ring.mp4](ring.mp4)

Four of the comb dealer's feeders stand over one turning ring of 20 slots. Cut the deck into four
rough piles, drop one in each hopper, and turn the crank: every turn drops four cards into four
different slots, then the ring moves on by one slot or two, as a cam with 29 uneven steps tells it.

**Status: a simulated concept.** How one crank reaches the four feeders and the ring is not designed
(the simulation simply turns them in step), nor are the frame, the cam or the bearings. It is about
350 mm across, so the ring has to be printed in parts.

| 100 cards | Cranking | Neighbours together | Runs | Likeliest follower guessed |
|---|---|---|---|---|
| ring, one pass | 7 to 8.5 s | 0% | 91 | often: it follows a pattern |
| **ring, two passes** | **about 15 s** | 0.4% | 50.5 +- 2.9 | 2.7% |
| comb dealer, one pass | 26 s | 6% | 47.4 +- 1.5 | 22% |
| comb dealer, two passes | 52 s | 2% | 49.7 +- 3.0 | 7.7% |
| a random order | | 2% | 50.4 +- 2.9 | 1.4% |

(The last column is measured over 600 to 6000 shuffles; few shuffles make it look a little larger.)
Loading, and lifting the feeders and the comb off between passes, comes on top and is not simulated,
except the comb: it lifts out and leaves the cards standing. On paper every card lands where the
physics put it (`test_the_cards_land_where_the_paper_model_says`).

Full decks in the physics engine, at 4 turns a second unless noted:

| | Decks clean | Cards in a slot |
|---|---|---|
| normal sleeves (some at 3.2 turns a second) | 13 of 13 | 1300 of 1300 |
| thick sleeves, worn rubber | 2 of 2 | 200 of 200 |
| 5 turns a second | 1 of 2 | 199 of 200 |
| very grippy sleeves, friction 0.35, 3.2 to 4 turns a second | 1 of 6 | 584 of 600 |
| bent edges, decks of 40 | 2 of 2 | 80 of 80 |
| curled 1 to 1.5 mm, decks of 40 | 0 of 2 | 74 of 80 |

A card that misses lies on top of the ring; put it in any slot. Curled cards and grippy sleeves are
the weak spots, and cranking slower did not help the curled ones.

What the simulation taught:

- **Four feeders over four combs in a row do not work.** After two passes 81% of the cards are still in
  the quarter of the deck they came from. In a ring every feeder reaches every slot.
- **Steps of one or two slots, not three.** Jumps of three threw the standing cards under the mouths:
  5 of 8 decks clean. Turning the ring the other way was worse: late cards were caught against the feeders.
- **Uneven steps.** With even ones the order is easy to predict, even after two passes.

    python ring.py 100 0 run.npz                    # one full deck, about two minutes
    pytest test_shuffler.py -k "TestTheRing"        # twenty seconds

## The glider, version 7: smaller, quicker to print, and it mixes better

[Film: glider.mp4](glider.mp4) (a walk round the machine, the names of its parts, then one shuffle)

![glider](glider.png)

Version 6 mixed better than the best known printable shuffler for sleeved cards, the [hand-cranked riffle machine](https://makerworld.com/en/models/497170-card-shuffler) by Josh-3D, but it was bigger and took longer to print.
Version 7 is made to be better there, too. **In the simulation and on paper it is now ahead or level on every count that can be compared. But nobody has built it, and his is built and liked. That decides more than any table here.**

1. **Pull the plate back until it catches, drop the whole deck in** on edge, and lift the plate's handle: a rubber band presses it against the deck.
2. **Turn the crank**, two turns a second, with the other hand on the frame. The hopper glides to and fro over a tray, and every quarter of a turn one card drops on another of four piles. 100 cards: 15 s, or 12 s with a fast hand.
3. **Draw the tray out.** The walls between the piles stay behind. Push the four piles together with two hands.
4. **Take the deck.** For a full shuffle, do it three times.

**The machine makes the chance, not your hand.** In a drum on the side of the hopper lie 11 loose pins, 9 slim and 2 thick, which tumble like bingo balls. One of them falls into a notch for each card. A slim one lets the card go, a thick one keeps it back, and the next card
gets another pile than it would have.

| | Crank machine (as its users and its page tell) | Version 7 (simulated) | Better |
|---|---|---|---|
| Passes for a full shuffle | 5 to 7 | **3** | **ours** |
| In one pass you | split the deck in two, put both halves in, crank, take the deck out | drop the deck in, crank, draw the tray out, push the piles together | even |
| Two shuffles of the same deck have in common, of 99 pairs (chance: 2) | 48 after one pass, 23 after two, 12 after three, 4 after five | **29 after one, 6.4 after two, 2.4 after three** | **ours** |
| Old neighbours that are still neighbours (chance: 2) | 68 after one pass, 32 after three, 16 after five | **about 1 after one, two or three** | **ours** |
| Time to crank 100 cards | not stated | 15 s at an easy 2.1 turns a second, 12 s at 2.6; 45 s for three passes | open |
| Single-sleeved cards | about 120, at most 140 | **140** | even or ours |
| Double-sleeved cards | not with this model: somebody else drew [another one](https://www.printables.com/model/1106745-card-shuffler-for-double-sleeved-magic-the-gatheri) for them | **100**, with another lip under the gate (4 g, 11 minutes to print) | **ours** |
| Bent cards | not stated | bowed by 2 mm, or by 1 mm both ways: **9 of 10 whole decks clean**, one jammed | open |
| Printing, layers of 0.2 mm | 21.7 to 23.3 h | **15.1 h**, 346 g, by a slicer, 2 walls, speeds like those of a Bambu printer | **ours** |
| Size | about 24 x 13 x 16.5 cm (one [seller](https://www.etsy.com/nz/listing/1744171190/hand-crank-card-shuffler-steampunk-style)) | **20 x 13 x 16.5 cm; 24 cm** with the hopper at both ends of its way | **ours**, by a little |
| Bought parts | 9 to 12 ball bearings, 36 screws, O-rings | no ball bearings, 36 screws, a steel rod, silicone tube, foam, springs, rubber bands | even |
| Built and used | **hundreds of times, 4.9 stars** | **never** | **his** |

The rows about mixing come from the same count for both (600 shuffles; the riffle throws one to five cards at a time). If the riffle always throws one to three, it needs about 4 passes, not 5 to 7.

### Results

MuJoCo, final geometry, with a model of a hand at the crank: 0.5 kg, it wants to go round evenly at 2.1 turns a second and can push with at most 60 N. A deck is "clean" when each card fell singly on a pile and the piles, pushed together, are one deck.

| Whole deck | Clean | Time, from the first turn of the crank |
|---|---|---|
| 100 cards | 3 of 3 | 15.3 to 16.1 s |
| 100 cards, a frantic hand (2.6 turns a second) | 1 of 1 | 12.4 s |
| 100 cards, a slow hand (1.0) | 1 of 1 | 31.7 s |
| 100 cards, a hand that stops five times and turns back, farther than the pawl allows | 1 of 1 | 20.4 s |
| 60 cards | 1 of 1 | 9.4 s |
| 120 cards | 1 of 1 | 19.6 s |
| 140 cards | 2 of 2 | 20.6 s and 21.2 s |
| 140 cards, a frantic hand | 1 of 1 | 17.5 s |
| 100 cards, double-sleeved | 2 of 2 | 14.3 s and 15.0 s |
| 100 cards, double-sleeved, a frantic hand | 1 of 1 | 13.0 s |
| 100 cards, grippy sleeves; slippery ones; thin ones; thick ones; a worn roller | 5 of 5 | 14.3 to 17.2 s |
| 100 cards, bowed 2 mm forward; bowed 2 mm back; bent 1 mm, both ways mixed | 5 of 6 | 14.0 to 15.8 s |
| 100 bent cards *and* a frantic hand | 4 of 4 | 12.2 to 13.3 s |
| **100 cards in a machine with errors** (see below) | **35 of 36** | 12.6 to 20.5 s |

**Machines with errors.** Nobody prints a part as it is drawn. So each of these 36 decks went through another machine, in which every measure was off by chance: the gate by up to 0.12 mm, the walls by 0.6 mm, the timing by 2.5 degrees, the springs and bands by a quarter, the friction of sleeves,
foam and tape by a fifth or more, and the hand made between 1.6 and 2.6 turns a second. (`as_printed` in `glider.py`.) 35 dealt all 100 cards singly, one jammed. The cause was most likely the stiff plates that stand for cards in these runs (see "A stiff plate is not a card" below): with cards that bend, the same machine dealt four whole decks out of four.

Small decks, to find the rare faults. "Late" is a card that left the gate clearly later than the others. Most of them still fall on their own pile, some on the next one, and nobody will notice. Bent cards are bowed by 2 mm, or by 1 mm with both ways mixed, and counted with a finer time step (why: see "Nor is a row of strips" below).

| | Decks | Cards | Lost or jammed | Late | On the next pile |
|---|---|---|---|---|---|
| Normal | 24 | 576 | 0 | 0 | 0 |
| A fast hand, 2.6 turns a second | 24 | 576 | 0 | 0 | 0 |
| A frantic one, 2.8 | 24 | 576 | 0 | 0 | 0 |
| A slow one, 1.0 | 24 | 576 | 0 | 0 | 0 |
| A hand that stops six times and turns back as far as the pawl lets it, at 2.1 and at 2.6 turns a second | 48 | 1152 | 0 | 6 | 6 |
| A heavy hand (1 kg), a soft one | 24 | 576 | 0 | 0 | 0 |
| Double sleeves (0.8 mm), a fast hand | 24 | 576 | 0 | 0 | 0 |
| Thin sleeves (0.5 mm) and thick ones (0.63 mm), a fast hand | 48 | 1152 | 0 | 3 | 2 |
| Slippery sleeves (friction 0.15) | 12 | 288 | 0 | 0 | 0 |
| Very grippy ones (0.35) | 24 | 576 | 0 | 4 | 0 |
| Rough rails, a rough floor in the tray | 24 | 576 | 0 | 1 | 0 |
| The last 20 of 140 cards, the tray nearly full; the same with a fast hand | 24 | 480 | 0 | 0 | 0 |
| The last 18 of 100 double-sleeved cards | 12 | 216 | 0 | 0 | 0 |
| Bent cards | 72 | 1152 | 0 | 1 | 0 |
| Bent cards, a fast hand | 72 | 1152 | 0 | 5 | 0 |
| Bent cards in double sleeves | 24 | 384 | 0 | 0 | 0 |
| Bent cards in double sleeves, a fast hand | 144 | 2304 | **3** | 19 | 1 |
| Bent cards in thin sleeves, a fast hand | 24 | 384 | 0 | 0 | 0 |
| Worn roller (friction 0.6 instead of 0.9) | 24 | 576 | 0 | 19 | 2 |
| Worn roller *and* a fast hand | 24 | 576 | 0 | 37 | 3 |
| **All** | **720** | **14,424** | **3** | 95 | 14 |

**These two tables are from just before the last change, when the low walls stood 2 mm further in. All of it is being run again.**

**At the crank** the hand pushes with 11 N on average and 33 N at the worst moment, when the hopper turns round (the weight of a full mug is 5 N). With very smooth tape on the rails (friction 0.2 instead of 0.3) it is 9 and 29 N, and at 1.5 turns a second 9 and 22 N. The knob goes round a loop of about 8 x 9 cm.

### What the simulation taught

Most of these are tests in `TestWhatTheGliderTaught` and `TestTheHandAtItsCrank`, which make the mistake again on purpose.

- **Move the hopper, not the cards.** Version 6 carried each card on a wheel into its slot, and the wheel was what made it big. Here the slots stand still and the cards need no transport at all. The deck is out with one pull.
- **Four piles in two slots.** A hopper that stops over the middle of a pile gives a card nothing to lean on, and it may fall to either side. Now it lets go while it still moves, to the outside for the outer piles, to the inside for the inner ones: the card tips the way it should.
- **A pendulum is in the wrong place.** With a straight slot for the crank pin, the hopper is equally far out over all four piles. The slot is a flat S now: further out over the outer piles, slower over the inner ones.
- **A slot that slopes too much locks the machine.** The first S had a slope of 2 to 1. The post then presses the hopper down on its rails so hard that with a friction of 0.4 no hand can move it. The physics engine did not show it, because there the hopper is moved whatever
  force it takes. A sum on paper did. The slope is now 1.4 to 1.
- **A bent card hops when it lands**, by 3 to 5 mm, sometimes by 10. If its top stands out of the tray just then, the hopper folds it over the wall. So the top of the machine went down by 2.6 mm, and the floor of the tray too.
- **The low wall between two piles must be there, and thin.** Without it a bent card falls to the other side and lies across the slot. With an edge of 1.2 mm now and then the foot of a bent card stood on it; now the edge is 0.5 mm, one line of plastic.
- **A slower puller is better.** The rubber sleeves that pull a card out of the gate ran 2.5 times as fast as the roller. At 2.0 the cards landed more gently, and bent ones stopped crossing their feet. Every single trouble had been tried by then, but not two at once. Bent cards *and* a fast hand lost cards in 4 of 32 small decks:
  a bent card lands, bends further, jumps up like a bow, and the passing hopper folds it over the middle wall. At 1.8 that still happened in one deck of 120. At 1.6 it did not happen in any of 120, with the timing of the next point.
- **Change one thing, and check what hangs on it.** The slower puller let go of the cards later. By then the hopper was already on its way back, and of the cards for the two outer piles most leaned on the low wall instead of the outer one. Small decks did not mind. Of whole decks with bent cards and a fast hand, one in four jammed: the tops of those cards stood where the next one comes down.
  Now the roller takes hold a little earlier, and the low wall is 9 mm lower, so that an early card does not land on top of it. From the time when too many cards lean the wrong way to the time when the first one hits the wall it is four degrees of the crank. The timing sits in the middle.
- **The roller's foam and the rubber bands must match.** The bands press the deck against the roller, and with 5 N when the hopper was nearly empty a worn roller slipped there: in a whole deck the last six cards came late, and two jammed. So the bands got 8 N, and that was fine in 432 small decks.
  In whole decks it was not: of 100 cards bent forward many stayed where they were, turn after turn. The roller reaches 0.8 mm through the guard, and its soft foam could press with no more than 8 N. A full hopper pushed with 13 N; the guard got the rest, and clamped the card. Now the foam is a little firmer, and the bands are longer: they pull with 10 N at the end and 14 N behind 140 cards, and the roller presses with 10 N.
- **What pulls must be much stronger than what holds.** When the bands got firmer, nobody looked at the puller under the gate. In one of 24 machines with random errors its springs were weak, its rubber was worn and the bands were strong: a card stayed halfway out, and the hopper struck it against a wall. So the springs of the shoe went from 12 to 18 N. That makes the crank heavier, by 2 or 3 N.
- **A stiff plate is not a card.** Most runs here have cards like stiff plates, because those are quick to compute. In one machine with errors such a plate stood a little askew between the lip and the pile, 0.4 mm away from the puller, so nothing pulled it. The hopper moved on, used the plate as a post and broke the whole pile with 16,000 N.
  A real sleeved card buckles at 2 N, and bends those 0.4 mm with less than half a newton. With cards that bend (they take five times as long to compute) the same machine dealt the same deck without a fault, and three others. So nothing was changed for it. But it shows that a simulation can be wrong in both directions.
- **Nor is a row of strips.** A bent card is five strips on hinges here. One of ten whole decks of them jammed: just when a hinge of one card came past the foot of the next, it hooked that card and tore it through the gate. Of 912 cards four got such a jolt, all of them at a hinge. With seven strips it was 21, and the places moved along with the hinges. With half the time step it was one.
  So that is a fault of the arithmetic, and no real card has hinges. But the finer step also showed something that the coarse one had hidden, and that is real: in a full hopper of bent cards the roller sometimes finds no card. Some cards at the front hang on the roller after they were dropped in, up to 9 mm too high, and lean on the upper edge of the guard. Nothing jams, the beat just stays empty.
  Flat cards behave alike with both steps. So everything with bent cards is counted with half the step here. With the coarse one, one of ten whole decks and one small deck jammed, both at a hinge.
- **The last look found a real one.** With the finer step a whole deck of bent cards jammed, and so did a small one in double sleeves with a frantic hand. No hinge was to blame this time. A bent card that lands on an outer pile springs up again like a bow, and its top then leans over the low wall. Just there the next card comes down, for the inner pile, only 3 mm from the wall's edge. Its foot lands on the wrong side, the card hangs across the wall, and the next one runs into it. Of 768 bent cards four passed the edge on the wrong side, two of each bend.
  So the low walls moved 2 mm out. That cured the bent cards, and a flat deck jammed instead: a card for an outer pile met the tops of the cards that lean there. What the inner piles got, the outer ones had lost. So now it is 1.5 mm, the roller lets go 1.2 degrees later, when the hopper is further out, and the slot in the post is a little different.
  The foot of a bent card now passes the edge at a distance of 3.6 mm at least (it was on the wrong side by 0.6), that of a flat one at 4.6 mm (4.1).
- **Look at the scales.** One small deck of bent cards jammed at the usual speed. The first card had snatched the second one along, and its foot knocked the lip under the gate aside. The springs pushed the lip back too late. In the simulation it weighed 10 g, like that of version 6. The printed one weighs 5 g at most, and it is back in time: then not one of 900 next cards slipped through.
  So the lip must be light. There is a test for that now.
- **Not every idea helps.** Two strips of soft film under the hopper should have swept the landing place clear. They stirred up the piles: three of four trays jammed. They are gone again.
- **A short cut in the tests was too kind.** To save time, "the last 20 of 140 cards" were tried with 120 cards already in the tray, neatly stacked. All fine. Then came whole decks, and two out of three with 140 cards jammed, two out of four with double sleeves, too.
  A leaning card pushes its own foot away from its wall. In a real pile the feet had crept to the low wall, the next card had to stand on them, and the hopper folded it over the wall. Now the low wall gets wider at the bottom, like a steep roof: each card slides down on it and
  pushes the feet back. The same decks went through, and 16 new ones.
- **A heavy deck in a fast hand needs a firm band.** At 2.6 turns a second the hopper turns round five times a second, and 140 cards weigh a third of a kilogram. With the soft band of version 6 the deck left the guard for a moment, and a card fell in front of it: four of four jammed.
  With a band that pulls harder the thicker the deck is, four of four came out clean.
- **A stronger spring was the wrong cure.** About once in a hundred bowed cards the foot of the next card slips into the gate beside the first one. The lip gives way and squeezes both. When a whole deck jammed that way, the lip got springs of 40 N instead of 20. That deck went through, a test was written for it, and it passed.
  Then a longer run had a deck jam in the same manner. The squeeze itself brakes the first card, with 0.4 of the springs' force, and the puller had only 11 N then. So now the springs are weak, 10 N. The second foot still slips in, but the first card does not even get late, and the rubber edge under the lip holds the second one back.
- **Parts that fit are not yet a machine.** No two parts were ever in the same place, whatever the crank did, and still nobody could have put this one together: the arm of the strips had a foot wider than the window it reaches through. A search that takes the model apart
  one piece at a time found that, and two more like it. Then the screws, one by one: three were too long and would have stopped the shoe, the puller and the pins, two would have come out where the cards are, one did not hold its gear. And one rubber band had no hook, and the lip and the strips had nothing to stop them where the
  simulation stops them: their springs would have shut the gate. In a physics engine a force needs no hook, and a stop is a number.
- **A post that is strong enough does not look it.** The first one would have bent by 4 mm under the hopper's weight. With 10 mm of plastic on both sides of its slot it is 1 mm.

### The parts

30 different pieces, 40 in all, on three beds of 256 x 256 mm. A test turns the crank all the way round and looks whether two of them are ever in the same place, and whether anything ever reaches out of 24 x 13 x 16.5 cm.
Others look whether each piece can be brought to its place past those that are there already, whether a screwdriver reaches each screw, and whether each screw bites deep enough and ends before it hits something.

**To print:** [`out_glider`](out_glider) holds the pieces, each lying as it is printed. 0.2 mm layers, 2 walls, 15 % infill, PLA or PETG. The frame, the tray and the strips need supports, the others none. Two idlers, 2 thick pins (`pin_full`) and 9 slim ones (`pin_slim`), of all others one.

**To buy:** 36 screws M3 (sunk heads: 22 of 12 mm, 4 of 10 mm, 5 of 8 mm; flat heads: 1 of 12 mm, 1 of 8 mm, 3 of 6 mm); a steel rod of 5 mm, 10.1 cm long; silicone tube on it (outside 13 mm); 3 mm of medium sponge rubber for the roller (a strip of 1 cm2 needs about 4 N to give by a quarter); 2 mm of slow foam with smooth tape on it for the tray's floor; a strip of cork, 1 mm, for the plate; a strip of rubber, 1 mm, for the lip;
4 soft springs of 2.5 N for the lip, about as strong as those in ballpoint pens, and 3 of 6 N for the shoe; 2 long rubber bands for the plate (long and thin, so that they pull nearly alike all the way: together 10 N with the hopper empty, 14 N with 140 cards in it); a small one for the strips (2 N when it is 33 mm long). Smooth tape for the rails.

**Putting it together:** the [film](glider_build.mp4) or the pictures below, 32 steps. Before you start, glue the foam rubber on the roller, the cork on the plate, the rubber on the lip, and the foam with its tape into the tray. All that is needed is a screwdriver and a drop of glue.

- **The two pairs of dots matter most** (pictures 17 and 20). They keep the roller in step with the hopper, and with the pins. All other gears and the crank arm go on their shafts in one way only.
- **Four screws stay a little loose**, a quarter of a turn: those of the two spools and the two small gears. They are axles.
- Before the first deck, turn the crank ten times without cards. It must go lightly, and only one way: a pawl clicks behind the disc.
- **Do not leave the pawl out.** It lets the crank go back by 1/24 of a turn at most, and then a hand may stop as often as it likes. Without it, in decks where the hand turned back by 0.1 or 0.15 of a turn, the same place went by twice and gave a second card, and 2 of 36 small decks jammed.

![how to put it together](glider_build.png)

### What to know

- **It is a design that can be printed, not one that has been.** Friction, foam and rubber are guesses from data sheets. Machines with errors in every part still work in the simulation (see above), and that is a good sign. But a simulation only knows the troubles that somebody thought of. The first real one will need some filing and other rubber bands.
- **Hold the frame with the other hand.** The hopper weighs 0.3 kg and goes to and fro twice a second. At full speed it pushes the frame sideways with up to 16 N, and the whole machine weighs less than that.
- **The hopper moves while you turn.** Keep fingers and sleeves away from its sides.
- **Tap the deck on the table** at the end. Some cards stand up to 1 cm higher than the others, because their feet rest on the ribs in the tray.
- **Push bent cards down after you have dropped them in, and if at first no card comes, just go on turning.** Some at the front may hang on the roller, up to 9 mm too high. With a full hopper of bent cards and a frantic hand up to 14 beats stayed empty, which is about a second. That alone jams nothing, the cards just come later.
- **Strongly bent cards could jam it.** The low walls have been moved since, and the cause seems to be gone (see "The last look found a real one" above). The long runs with the new geometry are not finished yet.
- **Keep the roller's rubber clean and fresh.** With a worn one (friction 0.6 instead of 0.9) about one card in 30 comes late, and with a fast hand one in 16. Some of them fall on the next pile. That does no harm, but it is the sign to wipe or change it. With very grippy sleeves (0.35) as well, every deck jams.
- Double-sleeved cards need another lip (`lip_double`, 4 g). It goes in the place of the other one.

      python glider.py "n=100, seed=1"                     # one whole deck, some minutes
      python glider_print.py out_glider                    # its pieces, lying as they are printed
      python glider_print.py --pins                        # the drum with its pins in the physics engine
      python glider_build.py THREE_JS --sheet glider_build.png          # how to put it together
      python glider_film.py --run run.npz 100 1 && python glider_film.py THREE_JS run.npz glider.mp4
      pytest test_shuffler.py -k "Glide or Crank"          # its tests, section 23

## The wheel, version 6: drop it in, turn, turn back, take it

[Film: wheel.mp4](wheel.mp4) (79 seconds: a walk round the machine, the names of its parts, then one shuffle)

![wheel](wheel.png)

The goal was to beat the best known printable shuffler for sleeved cards, the [hand-cranked riffle machine](https://makerworld.com/en/models/497170-card-shuffler) by Josh-3D, in as many ways as possible.
**It mixes better and leaves less to do for the hands. But it is bigger, takes a little longer to print, and nobody has built it.**

1. **Drop the whole deck** into the hopper on top. Nothing can fall through: the gate is closed.
2. **Turn the crank forward**, a good turn a second (1.3 in the tables below), until the last card is gone. A wheel with 12 slots goes by under the hopper, and the feeder drops single cards into it, never two at a time.
3. **Turn it back, calmly:** a turn and a half, in two to three seconds. A flap opens under the wheel, and slot by slot the cards slide into a tray, which rolls away under the growing deck.
4. **Take the deck.** For a full shuffle, do it twice.

**The machine makes the chance, not your hand.** In the hub of the wheel lie 20 loose pins, 14 thick and 6 thin, which tumble like bingo balls. Behind each slot one pin falls into a notch. A thick one pushes a lever, and that slot gets a card. A thin one
does not, and the slot stays empty that time round.

| | Crank machine (as its users and its page tell) | Version 6 (simulated) | Better |
|---|---|---|---|
| What you do | split the deck in two, crank, gather, again | drop the deck in, crank, crank back, take it, again | **ours** |
| Two shuffles of the same deck have in common, of 99 pairs (chance: 2) | 48 after one pass, 23 after two, 4 after five | **9 after one, 2.8 after two** | **ours** |
| Old neighbours that are still neighbours (chance: 2) | 68 after one pass, 47 after two, 16 after five | **none after one, 9 after two, 3 after three** | **ours** |
| Time for one pass of 100 cards | not stated | 11 s of cranking, 13 to 14 s from the drop to the finished deck | open |
| Single-sleeved cards | about 120, at most 140 | **140** | even or ours |
| Double-sleeved cards | not with this model: somebody else drew [another one](https://www.printables.com/model/1106745-card-shuffler-for-double-sleeved-magic-the-gatheri) for them | **100**, with the gate set wider (`gate=1.14`) | **ours** |
| Bent cards | not stated | 2 mm of bow: none lost. Bent both ways, mixed: about one in 800 cards gets stuck | open |
| Bought parts | 9 to 12 ball bearings, 36 screws, O-rings | no ball bearings, but 61 screws, a steel rod, silicone tube, foam, springs, rubber bands | even |
| Printing | 21.7 to 23.3 h | 22.6 h with layers of 0.28 mm, 946 g. **With layers of 0.2 mm, like his, 28.8 h.** By a slicer, 2 walls, speeds like those of a Bambu printer | **his** |
| Size | about 24 x 13 x 16.5 cm (one [seller](https://www.etsy.com/nz/listing/1744171190/hand-crank-card-shuffler-steampunk-style)) | **33 x 17 x 41 cm** | **his** |
| Built and used | **hundreds of times, 4.9 stars** | **never** | **his** |

The rows about mixing come from the same count for both (`python pindrum.py`, 400 shuffles; the riffle throws one to five cards at a time). If the riffle always throws one to three, it needs about 4 passes, not 5 to 7. Ours needs 2, or 3 for the last bit.

### Results

MuJoCo, final geometry. A deck is "clean" when each card went singly into its slot and all of them came out in the tray as one deck. 20 full decks, 2060 cards, and none was lost.

| Full deck | Clean | Time, from the first turn of the crank |
|---|---|---|
| 100 cards | 4 of 4 | 12.4 to 14.0 s |
| 100 cards, a quick hand (2.2 turns a second) | 1 of 1 | 9.1 s |
| 100 cards, a hand that stops eight times and turns back | 1 of 1 | 11.4 s |
| 60 cards, a slow hand (0.4 turns a second) | 1 of 1 | 22.4 s |
| 120 cards | 1 of 1 | 14.8 s |
| 140 cards | 2 of 2 | 16.5, 18.3 s |
| 100 cards, double-sleeved | 2 of 2 | 12.8, 13.2 s |
| 100 cards, grippy sleeves | 1 of 1 | 13.7 s |
| 100 cards, worn roller | 1 of 1 | 13.4 s |
| 100 cards, bowed 2 mm forward | 2 of 2 | 13.2, 13.9 s |
| 100 cards, bowed 2 mm back | 2 of 2 | 13.2, 13.7 s |
| 100 cards, bent 1 mm, both ways mixed | 2 of 2, but the last one or two cards leaned in the tray | 13.3, 13.6 s |

Small decks, to find the rare faults (24 cards, 32 decks each, 768 cards; how many went wrong):

| Normal | Frantic hand, 2.4 turns/s | Grippy sleeves | Worn roller | Thin, 0.5 mm | Thick, 0.63 mm | Double, 0.8 mm | Bowed 2 mm forward | Bowed 2 mm back | Bent 1 mm, both ways mixed (decks of 12) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** |

And a slot that already holds 12 cards still takes one more: 48 of 48.

**The way back is the one place where a fast hand does harm.** Straight cards, normal, grippy and double-sleeved, small and full decks:

| Turns a second, backwards | 0.3 to 0.7 | 0.8 | 1.0 | 1.15 | 1.3 |
|---|---|---|---|---|---|
| Cards that did not reach the tray | none | none | 1 of 1696 | 72 of 432: **packets get caught** | 172 of 432 |
| The deck | tidy | leans | untidy, some cards may face the wrong way | | |

### What the simulation taught

Each of these is a test in `TestWhatTheWheelTaught`, which makes the mistake again on purpose.

- **The gate must open and close exactly in line.** Two strips beside the roller hold the deck off it. If they stop 0.3 mm too far forward, the gate is too narrow; 0.2 mm too far back, and next to a bent card the foot of the following one slips in. A printed lever
  bends by three quarters of a millimetre here, so no lever can place them that well. Now it pulls them against a ledge.
- **The drawing and the physics did not agree.** The first lever was so thin that it would have bent more than twice as far as the physics had it. It took a calculation of the drawn part to see that. It is wider now, and a test does the sum.
- **Weak springs let bent cards through in pairs.** That goes for the strips (0.4 Nm instead of 0.25) and for the lip under the gate (20 N instead of 8).
- **The last card jammed, not the first.** When a slot holds ten cards, the pile pushes against the new one while the gate still has its tail. Its foot swung to the wrong side of the fin. The wheel now comes 2 degrees earlier. The first run for the film found this.
- **Turning back with cards in the hopper jams it.** So a latch only lets the crank turn forward until the hopper is empty. Decks with eight stops and turns back come out clean.
- **A frantic hand turns back frantically, too.** For a long time only the way forward was tried with one. A packet needs 0.15 s to fall out, and at 0.9 turns a second the opening had gone by before that: of 324 bent cards 170 stayed behind. Now the flap opens by 84 degrees
  instead of 60, as far as there is room, and at that speed none does. No flap helps against 1.3 turns a second.
- **A harder pull on the deck does not make it safer.** With 7 N instead of 5 there were more late cards, not fewer.

### The parts

40 different pieces, 65 in all, each fits a bed of 256 mm; the largest is 211 x 253 mm. A test puts them together in ten positions and looks whether two of them are in the same place, and another whether every screw has enough to hold on to.

**To buy:** 61 screws M3; a steel rod of 5 mm; silicone tube 5 x 12 mm; for the roller 3 mm of foam rubber (EPDM) with a rubber skin; 5 mm of slow foam for the hub, where the cards land; a strip of cork for the plate; a strip of rubber, 1 mm, for the lip;
4 small springs of 5 N for the lip and 3 of 10 N for the fork; 2 long thin rubber bands for the plate (one on each side, together 5 N at the front and 8 N at the back); a rubber band for the strips' arm (15 N); elastic cord for the tray.

**Putting it together:**

1. Lay the far wall flat. Lower the wheel and the feeder on to it together. The dot on the pinion must stand beside one of the dots on the crank wheel: that is what keeps the roller in step with the slots.
2. The shutter with its clip, the near disc, the near wall.
3. The lever, then the arm of the strips over it, and its rubber band.
4. The arms of the plate, spools, posts, and the two long bands.
5. The latch on the far side. Turn its set screw until the crank just turns back when the hopper is empty.
6. Put the 20 pins into the hub; the crank wheel is the lid.
7. The stand, the apron, the tray and its cord.

### What to know

- **It is a design that can be printed, not one that has been.** Friction, foam and rubber are guesses from data sheets and from the range that was tried. Real rubber bands vary by more than the numbers above suggest.
- **Bent both ways is the weak spot that is left.** The roller slips for a moment when the second card is pinched together with the first. A card that comes a quarter of a slot too late hits a fin and gets stuck, and may hold another one back.
  And the last few of such cards may lie on their side in the tray, because no others follow that hold them up. Straighten them before you take the deck.
- **Turn back calmly.** If it blocks, do not force it: turn a little forward, then back again. (That last advice has not been simulated.)
- Double-sleeved cards need another gate: print the floor and the lip from `pieces(Wheel(gate=1.14))`. One machine does not do both.
- The slots have no soft bottom but the foam in the hub. Leave that out, and the cards bounce.

      python wheel.py "n=100, seed=1"                      # one whole deck, some minutes
      python wheel_print.py stl                            # its pieces, lying as they are printed
      python pindrum.py                                    # the table of passes
      python wheel_film.py --run run.npz && python wheel_film.py THREE_JS run.npz wheel.mp4
      pytest test_shuffler.py -k "Wheel or Pins"           # its tests, section 22

## The car, version 5: against the crank machine

Version 5 is version 4 made bigger, softer to the cards and quicker to print. The measure was the best known printable shuffler for sleeved cards, a
[hand-cranked riffle machine](https://makerworld.com/en/models/497170-card-shuffler) by Josh-3D. There is **no new moving part**.

| | Crank machine (as its users and its page tell) | Version 5 (simulated) |
|---|---|---|
| What you do | split the deck, crank, take it out, again | drop the deck in, push to and fro, lift the top off, again |
| Passes until two shuffles of the same deck hardly look alike | 4 to 6 (see below) | **2** |
| Single-sleeved cards | about 120, at most 140; one user has trouble with 100 | **120**, 140 with sleeves of 0.58 mm |
| Double-sleeved cards (0.8 mm) | not stated | **100**, with another strip in front of the deck |
| Bought parts | 9 to 12 ball bearings, 36 screws, O-rings | a marble, a dead foam pad with a smooth cover, a strip of rubber, a rubber band, perhaps two bearings |
| Printing, 0.2 mm layers, 3 walls | 21.7 to 23.3 hours | about 21.5 hours and 860 g by a slicer (PrusaSlicer, with speeds like those of a Bambu printer), without the joints, which are still missing. **No real difference** |
| Size | not stated | **a little over 50 cm long. It will hardly win here** |
| Built and used | **hundreds of times, 4.9 stars** | **never** |

**Passes, on paper** (`python rival.py`). Pairs of neighbours that are still neighbours, of 99. By chance it is 2.0:

| Passes | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Crank, 1 to 3 cards at a time | 53 | 28 | 15 | 7.9 | 4.4 | 3.1 | 2.4 |
| Crank, 1 to 5 cards at a time | 68 | 47 | 32 | 22 | 16 | 11 | 7.9 |
| Version 5 | 2.1 | 4.5 | 1.3 | | | | |

That count flatters a machine that deals: after one pass of ours no neighbours are left, but the deck is not random yet, two shuffles of the same deck still share 22 pairs. Counted that way (chance 2.0) two passes of
ours leave 3.1. The crank gets there in 4 passes if it always throws 1 to 3 cards, and in 6 if it throws 1 to 5. And have the deck cut once: after two passes the front card can still be guessed in 14% of the cases (chance 7%).

What changed:

- **Slots 17 mm apart, their walls two lines thin.** So a slot holds 15 thick single sleeves or 12 double ones.
- **A dead pad under the slots.** The cards shoot down at about 3 m/s. On the pad the blow on the edge is about a quarter of that on bare print.
- **The rack for the way up begins one slot later,** and the slots have side walls of their own (both: see below).
- **Parts that lie flat on the bed** (`car5_print.py`): 33 pieces, each fits a 256 mm bed. The slots are printed on their head.

**Results** (MuJoCo, final geometry):

| Test | Cards lost | Else |
|---|---|---|
| 16 full decks, 1820 cards: 100, 120 and 140 cards, 100 double-sleeved, thin, thick, grippy, a worn roller, a gentle and a hasty hand | **none** | each slid into one deck. With the hasty hand a push slipped once, and the rest went one slot further |
| Turning round, where it used to jam: 112 decks of 40 cards, 1319 turns, with double sleeves, a worn roller and a hasty hand (0.65 m/s) among them | none up to 0.65 m/s | at 0.8 m/s, a frantic hand, 2 of 12 decks lost a card. **That is too fast** |
| 72 small decks: normal, hasty, grippy, thick | none | |
| 16 small decks bowed by half a millimetre | none | but they come late, and go one slot further |
| 24 small decks bowed by a millimetre | **23 of 432 cards** stuck or lost | version 4, same decks: 7. With half a millimetre it lost 12 of 288. So both do not like them |

**What the simulation taught, also about version 4:**

- **Nothing may bounce.** Versions 1 to 4 were simulated on a floor that swallows every blow. That was a mistake in the model. If a card keeps half of its speed, as it may on bare print, it jumps out of its slot up into the way of the
  car: version 4 then lost cards in 6 of 14 small decks. With 30% it lost none at normal speed. So version 4 needs the pad, too.
- **Two cards in a row into the same slot, that is how it jams.** At the low end the first card was still swinging when the second came. The second landed on its edge, stood there, and the roller caught it: in 2 of 26 full decks. Version 4 turns round
  at the same place, so expect it there, too. Small test decks never came to the low end, and so did not show it. Now the next card always goes one slot farther. At the upper end it still happens, but there the hand waits for a moment after the knock.
- **A low wall lets cards out.** The films of versions 2 to 4 show a tray with one low side; in the physics both sides were high. With low sides cards got out in 4 of 4 small decks. Now the side walls hang from the slots and are lifted off with them.
- **Bowed cards are the weak spot that is left.** The bowed decks once reported for version 4 were not bowed: the test forgot to cut the cards in strips, and without strips they cannot bend.
- **Lively foam is worse than none.** Take the kind that comes back slowly (memory foam, Sorbothane), and test it: a card dropped on its edge from half a metre should jump back less than 3 cm.
- **The cover may not be too smooth.** At a friction of 0.22 the cards' feet slid away when the top was lifted, from 0.4 on the deck stayed an open fan. 0.26 to 0.36 is right.

**Still to do before it can be printed for real:** joints between the pieces, play in the bearings, the catch, the stand. None of it has been built.

      python car5.py 120 1 run.npz                         # one whole cycle, about two minutes
      python car5_print.py stl                             # its pieces, lying as they are printed
      python rival.py                                      # the table of passes
      pytest test_shuffler.py -k "FifthCar or ThePad"      # its tests, section 21

## The car, version 4: a marble makes the chance

[Film: car4.mp4](car4.mp4) (53 seconds: a walk round the machine, the names of its parts, then one shuffle)

In version 3 all the chance in the shuffle comes from your hand. A hand that turns the car round at the same places every time makes the same deck every time. Version 4 is the same machine with
**one more moving part, a 14 mm glass marble,** and now the machine decides where the car turns round. You only push until it stops, pull back all the way, and so on.

The marble lies in a flat box of pins at the upper end of the rails. A bar on the nose of the car pushes it uphill ahead of it, until the marble is caught in one of two little roofs or on a step of
the stair in front of the end wall. There the car stops. When you pull it back, the marble tumbles down through two rows of nails and starts the next stroke from somewhere else.

**Does it work?** The hardest test: a hand like clockwork, no cut, the same starting order, and even the marble starts from the same place each time. 40 runs with each of 8 machines (each printed with its own
small errors) in the physics engine. Between two runs of a machine the marble starts 0.1 mm off, the hand is 0.2% faster or slower, and it turns round 0.2 mm off at the lower end; nothing else.

![marble](marble.png)

| The same clockwork hand, no cut | Version 3 | Version 4, one pass | Version 4, two passes | Version 4, three passes | Pure chance |
|---|---|---|---|---|---|
| Of 99 pairs of neighbours, so many come back in the next shuffle | 99 | 23 | **3.0** | **2.1** | 2.0 |
| The same with the best and the worst of the 8 machines | 99 | 15 to 28 | 2.3 to 4.1 | 2.0 to 2.1 | |
| Front card guessed by somebody who has seen 40 shuffles of this machine | always | always | 16% | 8% | 7% |
| Of 40 cards of a kind that lay together, in the first ten | | 6.0 +- 1.2 | 3.5 +- 1.8 | 3.9 +- 1.6 | 4.0 +- 1.5 |

- **Two passes come near to chance, three can hardly be told from it.** With a cut before each, two passes are enough for the front card, too: guessed in 7%, and 2.4 pairs come back.
- **One pass is still not a shuffle to play with.** The front card stays in front.
- The marble is no perfect die. It stops the car at some places five times as often as at others, and 29% of the strokes end where the last one did (14% if they knew nothing of each other). The table has all that in it.

| 100 cards | Version 3 | Version 4 |
|---|---|---|
| Moving parts | 5 | 6 |
| Pushing, one pass | 4.6 s | 5.5 s (4.5 s hasty, 7.9 s gentle) |
| From the drop to one finished deck | 7.0 s | 7.3 s in the film |
| Two passes, and about 3 s (a guess) to put the deck back in | about 17 s | about 18 s |
| Length of the rails | 444 mm | 498 mm |

**Results** (MuJoCo, final geometry. The marble is played first, and the cards then ride along the path that the car took, knocks and all):

- 12 long decks, 1190 cards: normal, thin, thick and grippy sleeves, a worn roller, a gentle and a hasty hand. Every card came out one at a time and in the right slot. 11 slid into one tidy deck; the one with grippy
  sleeves was fanned by 4.6 cm.
- 174 small decks of 18 cards, among them 20 with a worn roller: no card lost. (Bowed cards: see version 5. Those counted here before were not bowed.) Once, with a hasty hand, a push slipped and the cards went one slot further.
- The marble alone, 196 runs of 8 strokes, with other hands, tables 2 degrees askew, untidy prints, dull and lively marbles of 13.6 to 14.4 mm: it never got stuck. No slot got more cards than its roof can cover (13).

What the simulation taught:

- **A cup must be a roof.** Single nails rarely hold a marble that is pushed uphill, and an open cup also catches it on the way down, from above.
- **The bar has to push above the marble's waist.** At the waist it slid under the marble. A little higher it presses the marble on to the floor, and passes over the pins.
- **It needs a lid.** Without one the marble jumped out in two runs of three.
- **No nail right below a cup, and no free fall along a wall.** The marble then came down the same way each time, and one print repeated itself for ever.
- **The stop must not come too early,** or some slots get more cards than their roofs can cover. The box is so short that no stroke ends more than 8 cm before the end.
- **A soft bumper and a stronger band.** 2 cm of foam take the knock out of the stop. The band behind the plate pulls with 8 N instead of 4, or a hasty hand sometimes throws out the very last card.
- **Two mistakes in the model that looked like something else.** A marble that was started inside a nail was shot out, and that looked like chance: one pass seemed to bring back 11 pairs, in truth it is 23. And the simulated
  roller jumped when the car was stopped in the middle of a throw. That looked like cards lost by the machine.

**What to know:**

- **Hold the stand with the other hand.** You push against a stop now, with up to 30 N (3 kg). By a rough estimate the machine would slide away.
- The marble, the foam and the hand are guesses in the model: how lively the marble is, how soft the foam, how a wrist gives way. Softer, livelier and other sizes were tried, but none of it was measured on real parts.
- It clicks and rattles. How loud it is, nobody knows.
- **A simulated concept, not ready to print,** like version 3. The catch for the parked car has to be stiffer, too (12 N).

      python marble.py 10 1                                # the marble alone: where it stops the car, ten strokes
      python car4.py 100 42 run.npz                        # one whole cycle, about two minutes
      python randomness.py marble                          # the table and the picture above
      pytest test_shuffler.py -k "Marble or FourthCar"     # its tests, section 20, about four minutes

## The car, version 3: a deck in five seconds

[Film: car3.mp4](car3.mp4)

Version 2 was too slow: 16 seconds of pushing for one pass, and a good shuffle takes two. Version 3 needs **less than 5 seconds** a pass, with the same five moving parts,
used the same way: drop the deck in, scrub the car to and fro, lift the top off, take one deck.

| 100 cards | Version 2 | Version 3 |
|---|---|---|
| Moving parts | 5 | 5 |
| Pushing, one pass | 14.7 s | **4.6 s** (4.0 s hasty, 6.7 s gentle) |
| The same, both pushed by the same quick hand | 6.8 s | 4.6 s |
| From the drop to one finished deck | 17.7 s | **7.0** s |
| A good shuffle: two passes, cut before each, and about 3 s (a guess) to put the deck back in | about 38 s | about **17 s** |

Where the time went:

1. **The hand.** Version 2 was only ever pushed at 0.2 m/s. Now it is a scrub: two strokes a second, at 0.5 m/s.
2. **Two rubbers on the roller.** The old roller ran idle for 60% of its round. The new one is bigger (80 mm across) and deals two cards in each turn. A pinion makes half a turn for each
   slot, so the pinions are a third bigger, too, and easier to print.
3. **Slots every 16 mm** instead of 24: 15 of them on the same length. The car moves a third less for each card.

What the simulation taught, in the order it went wrong:

- **Roofs have to cover the whole stack.** At this speed cards came down on top of the cards that were in the slot already. Now every roof is a long, steep funnel, and its mouth is only as wide as
  the room that is always free. That took the lost cards from dozens to almost none.
- **A bigger roller drops a card while the car moves less.** With 60 mm across, a card in the way down was laid on the roof for a moment, and the next one came down on its head.
- **A jump in the model, not in the machine,** made whole decks fly off the wall. When the car turned round before the cam was done, the simulated roller jerked back for a ten-thousandth of a second. Version 2 never met it.
- **The rubber may not be longer than a card's way out,** which is 59 mm. With 70 mm, what was left of it began to push the next card. That one left earlier, so even more was left for the one after it,
  and so on until two came at once. Twenty long decks went well like that, and three of the next twenty were ruined. With 62 mm nothing drifts, not even with a new roller and a slow push.
- **When the deck is dropped, only one card may fit into the gate.** The wall stood 0.4 mm behind the rubber, so with the roller at rest the gate was wider by that much. Sometimes the second card's
  foot slipped in beside the first, and the roller threw the whole deck over: 6 small decks of 96. With 0.3 mm none of 96. With 0.2 mm more bowed cards got lost.
- **A bowed deck is a spring.** The plate closes 16 mm before the first card now, so that the deck has come to rest.
- **The lowest slot stays empty,** for a bowed card that follows the roller round and lands a slot too low.
- **A card that goes down askew has to find its slot.** Thin cards, pushed slowly, sometimes came down two degrees askew, and the corner stood on the side wall of the slots. Half of such decks jammed. Now those
  walls lean outward at the top, like a funnel.
- **Tried and dropped:** slots every 12 mm (cards jam) and 14 mm (now and then), a hinged lid instead of lifting the top off (it tips the last cards over backwards), a chute under the gate (it holds
  the cards when they have to give way), a sloping edge at the gate (two flat cards at once).

**Results** (MuJoCo, final geometry):

- 24 long decks, 2350 cards, with thick, thin and grippy sleeves, a worn and a brand-new roller, pushed at 0.15 to 0.8 m/s: no jam, no card lost, never two at once. Two faults: the last card of the
  deck with the worn roller came a stroke late, and at 0.8 m/s two cards needed a second push, so that those after them went one slot further on than meant.
- With the top off, 21 of them slid into one tidy deck. The two with grippy sleeves ended in the right order, but fanned by about 4 cm: tap them together. The last card with the worn roller fell over.
- Turning round at every millimetre of a slot, at both ends, with thick cards: 832 cards, not one fault.
- Any sleeve, over slots that already hold 11 or 12 cards: no fault. One run with grippy sleeves broke down in the calculation; in smaller steps of time it was perfect, like 23 others.

**What it does not like:**

- **Bowed cards.** Small decks, 252 cards each. Bowed by half a millimetre, 2 went wrong at full speed (late, stuck or in a wrong slot) and 1 at 0.3 m/s. Bowed by a whole one, 15 and 7, and another 8 and 3
  times two came down together. So bend a deck like that flat first, and push it gently (7 seconds a pass).
- **A worn roller.** The very last card then often needs another stroke or two: in 16 of 100 tiny decks. With a good one in none of 60.
- **Frantic pushing.** At 0.65 m/s 2 of 312 cards came one slot late. In small decks the very last card, which has only the light plate behind it, went wrong (late, or thrown out) in 5 of 40. At 0.5 m/s in none
  of 40. Version 4 has a stronger band for this.
- **Snatching the top off.** The highest slot sometimes holds just one card. If the top is lifted off in 0.7 s, that card can fall on its face in front of the deck: twice in 16 tries with the deck that
  did it first. Lifted in 1.4 s: never in 16. (Tried shortly before the last changes, which do not touch this.)
- **It takes some force.** By a rough estimate about 15 N (1.5 kg) uphill, half as much again as version 2, with short peaks of 30 to 40 N as the rubber takes hold of a card. Hold the stand with the other hand.

| 100 cards | Neighbours together | Runs | Likeliest follower guessed | Chance to move from any tenth of the deck to any other |
|---|---|---|---|---|
| one pass, and cut | 5.9% | 45.4 +- 1.4 | 8.1% | 7 to 13% |
| **two passes, and cut** | 5.4% | 51.2 +- 2.0 | 3.5% | 10 to 11% |
| three passes, and cut | 1.9% | 50.5 +- 3.1 | 1.5% | 10% |
| a random order | 2.0% | 50.5 +- 2.9 | 1.5% | 10% |

(3000 shuffles each, on paper.) Two passes leave about five pairs of neighbours together, where chance leaves two. A third pass removes that. **All this takes it for granted that you turn the
car round at irregular places,** anywhere in the last 7 cm. The next section shows what happens if you do not, and why the deck should be cut before each pass.

**Status: a simulated concept, not ready to print,** just like version 2: the tongues, the finger on the cam, the catch, bearings and snap fits are not designed yet. It is 425 mm long, 132 mm deep and 377 mm
high with the car at the far end. The tray still fits a 256 mm printer. The rails are 444 mm long and need a joint.

    python car3.py 100 1 run.npz                         # one whole cycle, about two minutes
    pytest test_shuffler.py -k "ThirdCar"                # its tests, about five minutes

## Is it the same shuffle every time?

If the deck always starts in the same order, does version 3 always end with nearly the same shuffle? It looks like it, and **for a single pass that is true.** The machine adds no chance of its own: the slot of every
card follows from the places where you turn the car round. (Twelve long decks in the physics engine ended card by card in the order that this simple rule gives.) All the chance comes from your hands.
(In version 4 it comes from the machine.)

![randomness](randomness.png)

Two shuffles from the same start, compared by their neighbours: of the 99 pairs of cards that lie next to each other after one, how many do so after the other? By chance 2.

| How much your turning place varies | 1 pass | 2 passes, no cut | 3 passes, no cut | 2 passes, cut before each | 3 passes, cut before each |
|---|---|---|---|---|---|
| not at all | 99 | **99** | **99** | 4.6 | 2.5 |
| 1 mm | 68 | 54 | 48 | 4.1 | 2.4 |
| 2 mm | 37 | 12 | 4.8 | 3.2 | 2.1 |
| 5 mm | 17 | 3.5 | 2.1 | 2.5 | 2.0 |
| 10 mm | 10 | 2.5 | 2.0 | 2.3 | 2.0 |
| 20 mm | 7 | 2.2 | 2.0 | 2.2 | 1.9 |

(Standard deviation; 2400 shuffles for each number, on average over eight habitual turning places. A cut is about in the middle, up to 10 cards off.)

- **One pass is not a shuffle to play with.** Without a cut the front card always stays in front, and 40 cards of a kind that lay in front leave 6 or 7 in the first ten instead of 4.
- **A hand like clockwork, such as one that always bangs into the end of the rails, makes the very same deck each time,** however many passes. How regular a real hand is, was not measured.
- **The cure is a cut before each pass.** After two passes the front card can not be guessed any better than by chance. Cards of a kind are spread evenly on average, but still a bit more in clumps than by chance
  (4.1 +- 2.1 of 40 in the first ten; chance: 4.0 +- 1.5). After three passes none of these measures can be told from chance, except for a small rest with a hand like clockwork.
- That is not a proof that every order is equally likely. It can not be: a few turning places and cuts do not hold enough chance to reach every order of 100 cards.

`python randomness.py` prints the whole table and draws the picture, in less than a minute. Its tests are section 19 of `test_shuffler.py`.

## The car, version 2: five moving parts

[Film: car2.mp4](car2.mp4)

Used just like version 1 below: drop the deck in, push the car to and fro, lift the top off, take one deck.

| | Version 1 | Version 2 |
|---|---|---|
| Moving parts | car, 2 wheel axles, 3 rollers, plate, 2 one-way clutches, ratchet: **10** | car, 1 roller, 2 pinions, plate: **5** |
| Gears between wheels and rollers | several, never designed | none |
| Turning round | only between two slots | anywhere, even in the middle of a card |
| Before the next deck | hold the plate back | push the car to its parking place, and it is open |

(Both also have a rubber band.)

1. **The car** has no wheels. It slides on two rails.
2. **One big roller,** cut away over more than half of its round, pushes a card all the way into its slot. Version 1 needed two more rollers for that.
3. **Two pinions** sit loosely on the ends of the roller's shaft. One runs on top of a rack, the other along the underside of one. So whichever
   way the car goes, one of them turns forwards. A springy tongue in each catches in the only notch of the shaft and pushes the roller
   on, never back. A pinion makes one turn for each slot, so the roller always starts on a card at the same place over a slot. It cannot get out of step.
4. **The plate** behind the deck is pulled by the rubber band. At the parking place a fixed post holds it back, and the car is open for the next deck.

And a finger, a springy part of the car's wall, rests on a cam on the roller's shaft. It holds the roller still between two pushes, and snaps it on over the last few
millimetres of a card, like a light switch, so that a card is always thrown clear.

**Status: a simulated concept, not ready to print.** As drawn it is 405 mm long, 132 mm deep and 365 mm high with the car at the far end.
The tray is 252 mm long and fits a 256 mm printer.
The rails are 421 mm long and need a joint. The shapes in the film have the simulated sizes, and a test checks that no moving part runs into another one.
Not designed yet: the tongues, the finger, the catch that holds the parked car, bearings and snap fits. The teeth are small (3 mm apart, on a 3 mm shaft).
By a rough estimate the hand has to push with about 10 N uphill, which they should stand.

| 100 cards | Neighbours together | Runs | Likeliest follower guessed | Chance to move from any tenth of the deck to any other |
|---|---|---|---|---|
| one pass, and cut | 8.2% | 45.0 +- 1.3 | 9.9% | 8 to 12% |
| **two passes,** the deck turned round between them, **and cut** | 2.7% | 51.4 +- 2.1 | 2.2% | 9 to 11% |
| three passes, turned round between them | 2.0% | 50.3 +- 2.9 | 1.5% | 9 to 11% |
| a random order | 2.0% | 50.5 +- 2.9 | 1.5% | 10% |

(3000 shuffles each, on paper, for a hand that turns round up to three slots from the ends, at random. As with version 1, that is the only dice.)

**Drop the deck in the other way round for the second pass, and cut it at the end.** The car always starts at the low end, so the front card always goes into the first
slot, and comes out as the front card again, however many passes you make. Turned round, no card comes to one place in more than 6% of the shuffles, and after a cut in no more than 2%, as by chance.

Pushing took 15 to 16 s at an easy 0.2 m/s and 11 s at 0.3 m/s, for each pass.

| Simulated with the final dimensions | Dealt one at a time | One deck at the end, in the right order, none turned over |
|---|---|---|
| 8 decks of 100, normal sleeves | 800 of 800 | 8 of 8 |
| 6 decks of 100: thick (0.63 mm, twice), thin (0.52 mm) and grippy sleeves (twice), a worn roller | 600 of 600 | 6 of 6. The two grippy ones as an open fan, to be pushed together by hand |
| 1 deck of 100 at 0.3 m/s, 1 with a roller that runs on by a fifth of a turn, 1 deck of 60 | 260 of 260 | 3 of 3 |
| 92 short decks (normal, thick, thin, grippy and slick sleeves) that turn round at random places | 784 of 784 | not simulated |
| 9 times 16 or 24 cards curled by 1 mm, towards the roller, away from it or mixed, over slots that already hold 14 | **165 of 168** | not simulated |

Every card of the first three rows landed in the slot that the paper model says.

**What it does not like: curled cards.** This is the price of fewer parts. Cards bowed by 1 mm mostly go through, but now and then two come out together (in two of the nine decks above). A whole stack bowed by 2 mm towards
the roller does not feed at all, because the feet of the cards stay behind the wall, where the roller does not reach them. Version 1 copes with that. Flatten such cards first.
And it has only been simulated, never printed.

What the simulation taught, in the order it went wrong:

- **A plate as tall as the deck.** The roller pushes at the foot of the deck. Held only at its middle, the deck tipped over, above all with curled cards or a worn roller.
- **Rubber that rises gently** from behind the wall, and stands only 0.4 mm out of it. Beginning with a step, it hit the deck like a hammer.
- **Drop the cards a little uphill of the middle of a slot.** In the middle they caught on the stack in slots that held 18 cards already.
- **Check the shapes, too.** The physics engine does not notice when two driven parts pass through each other. The drawing did: the roller swept through the shelf that
  holds a dropped deck, and scraped the wall.
- **The rarest fault was the most instructive.** Of the first eleven long decks one lost two cards, and short ones never did. If you turned round within one millimetre of the place where the roller lets go of a card,
  the card fell from rest while the car was off already, and came to lie across a fin. A test that turns round exactly there, again and again, showed it in seconds.
  Other sizes only moved the bad place. The cam removed it: then no turning place over a whole slot made a card miss.
- **The first and the last card are special.** Nothing pushes from behind on the last one: the plate has to press until it is level with the rubber. And the first one got only half a push
  if the roller was parked in the middle of its work. So one rack ends a little earlier than the other.
- **Without the plate,** which would leave four moving parts, the last three cards slip out early. It stays.

    python car2.py 100 1 run.npz                         # one whole cycle, about five minutes
    pytest test_shuffler.py -k "SecondCar"               # about four minutes

## The car: roll it over the slots, lift the top off

[Film: car.mp4](car.mp4)

The row works, but it takes a while to see how. This one has three parts, and each does what it looks like:

1. **Drop the whole deck into the car.** It is a box on wheels, and it can stand anywhere on its rails.
2. **Roll it to and fro.** The wheels turn the rollers of the feeder, so the car puts one card into every slot
   it passes, both ways. Turn round wherever you like. That is the dice.
3. **Lift the top off,** slots, car and all. The cards stay in the tray, and as it leans 30 degrees they slide
   together into one deck.

**Status: a simulated concept.** Not designed yet: the gears and the two one-way clutches between wheels and rollers,
and a ratchet (like that of a crimping tool) that lets the car turn round only between two slots. As drawn it is about
403 mm long, 114 mm deep and 359 mm high, with the car at the far end. The tray is 252 mm long and fits a 256 mm printer; the rails are longer and need a joint.

| 100 cards | Neighbours together | Runs | Likeliest follower guessed | Chance to move from any tenth of the deck to any other |
|---|---|---|---|---|
| one pass | 14% | 42.1 +- 1.4 | 16% | 4 to 17% |
| **two passes** | 4.7% | 48.6 +- 2.1 | 3.4% | 9 to 11% |
| three passes | 2.3% | 50.1 +- 2.9 | 1.8% | 9 to 11% |
| a random order | 2.0% | 50.5 +- 2.9 | 1.5% | 10% |

(3000 shuffles each, on paper, for a hand that starts and turns round up to three slots from the ends, at random.
**The machine has no dice of its own:** whoever always rolls from end to end gets the same order every time.)

In the simulation rolling took 14 to 15 s at an easy 0.2 m/s and 11 s at 0.3 m/s, for each pass. Dropping the deck in and lifting the top off come on top.

| Simulated with the final dimensions | Dealt one at a time | One deck at the end, none turned over |
|---|---|---|
| 8 decks of 100, normal sleeves | 800 of 800 | 8 of 8 |
| 4 decks of 100: thick (0.63 mm), thin (0.52 mm) and grippy sleeves, worn rollers | 400 of 400 | 4 of 4 |
| 1 deck of 100 at 0.3 m/s, 1 deck of 60 | 160 of 160 | 2 of 2 |
| 4 times 24 bending cards over slots that already hold 14, all bowed 2 mm towards the roller, or all 1 mm away from it, or 1 mm in mixed directions | 96 of 96 | 4 of 4 |
| the same, curled 2 mm in mixed directions | **23 of 48** | **0 of 2** |

Three of the 1360 cards in the first three rows slipped into another slot than planned. That does no harm, the order is random anyway.

What it does not like: strongly curled cards in mixed directions (last row: one deck did not feed at all), and a whole deck bowed
2 mm away from the roller. Load such a deck the other way round. And it has only been simulated, never printed.

What the simulation taught, in the order it went wrong:

- **Cards must not fall freely from something that moves.** The first version was a box with a ledge: slide it over the slots and
  the cards drop off one by one, with no rollers at all. Now and then a card came down on a fin, tripped and somersaulted. A wide slot at the
  low end caught those, so nothing jammed, but 41 of 240 cards lay face up in the deck.
- **Nor may they be held from both sides.** A chute from the box down to the slots cut the cards off like scissors.
- **So the wheels turn the rollers.** Then a card can only come out over the mouth of a slot, and the rollers hold it until its
  foot is well inside. It does not matter how fast you roll.
- **A rubber band, not a weight,** has to press the deck on the roller. At 8 cards a second a weight is kicked away.
- **Tape on the wall in front of the deck.** The bare wall held on to the first card of a deck that was dropped in.
- **A gate of 0.6 mm, not 0.8.** The second card stood on an edge a tenth of a millimetre deep, and quick rolling shook it off.
  This also cured cards curled by 1 mm, which had beaten the row.
- **Test with full slots.** Short decks never failed. Two of eight full decks did, near the end, because the middle
  slots hold 14 cards or more by then. `CarRig(filled=14)` starts with full slots and shows it in seconds.

    python car.py 100 4 run.npz                          # one whole cycle, about four minutes
    pytest test_shuffler.py -k "TheCar"                  # about four minutes

## The row: one deck in, one deck out

[Film: row.mp4](row.mp4)

The ring wants four piles and leaves the cards standing in a circle. The row keeps its four feeders,
but in a straight line over one straight comb, 17 slots long:

1. **Drop the whole deck in.** It lands in a box that slides along the row. The box's floor is a plate
   that is drawn out from under the deck in eight steps, one at each stop, so an eighth of the deck
   falls into a hopper each time, in the order 4 3 1 2 2 4 3 1. (5.5 s)
2. **Crank.** Four cards a turn. The comb stands still while they land, then moves a step or two. (7 to 10 s)
3. **Pull out the tray and lift out the comb.** The tray leans 30 degrees, so the cards slide together by
   themselves: in the filmed run from a 289 mm row to a 79 mm stack in under a second, still in order.
   Push in the end wall and lift out one squared deck. (2 s, without the handling)

**Status: a simulated concept.** What moves the slide, the plate, the comb and the rollers from one crank
is not designed, nor are frame and bearings. As drawn it is about 48 cm long, 49 cm high and 11 cm deep.

| 100 cards | Neighbours together | Runs | Likeliest follower guessed | Chance to move from any tenth of the deck to any other |
|---|---|---|---|---|
| one pass | 0.2% | 51.1 +- 2.6 | 11% | 0 to 41% |
| **two passes** | 2.5% | 50.2 +- 2.7 | 2.5% | 5 to 17% |
| three passes | 2.1% | 50.7 +- 2.9 | 1.5% | 8 to 12% |
| a random order | 2.0% | 50.5 +- 2.9 | 1.3% | 10% |

(6000 shuffles each, on paper. In the physics engine every card landed in the slot the paper model gives
for the turn it left its feeder; now and then a roller slips and a card goes a turn late.)

Whole cycles in the physics engine, from the dropped deck to the squared one:

| | Decks clean | Cards in the deck at the end |
|---|---|---|
| 100 cards, normal sleeves | 7 of 9 | 894 of 900 |
| 100 cards, thick sleeves 0.63 mm / worn rubber / very grippy sleeves | 3 of 3 | 300 of 300 |
| 100 cards, the slide a third harder on the gas (`pull=4`, saves 0.4 s) | 0 of 2 | 197 of 200 |
| 60 cards, normal sleeves | 0 of 1 | 58 of 60 |
| **40 cards that bend, curled 1 mm** | 0 of 1 | **28 of 40** |

Curled cards are the open problem: the slide was designed on stiff ones.

What the simulation taught, in the order it went wrong:

- **Blades cannot part a deck.** Cards came to stand on their edges and held up everything above.
- **Nor can trapdoors.** A card that stood across two of them hung on the hinge of the open one.
- **A plate with one edge can**, if it uncovers the deck from its uphill side, where nothing presses on the cards,
  and if it stops dead. A card let go 0.04 s late is pinned by the ones that have landed.
- **Before the box travels the plate must go 2 mm back under the deck**, or the card on its very edge slips off on the way.
- **The gates must be shut while the hoppers fill.** Two cards that arrive together wedge in an open one.
- **No lips.** One of 0.02 mm on the hopper floor held back the whole packet, and the rollers slipped.
- **A straight row does not mix from end to end.** The scrambled order of the slide does that.

    python row.py 100 4 run.npz                                  # one whole cycle, about four minutes
    pytest test_shuffler.py -k "TestTheRow or TestTheSlide"      # two minutes

## Size and printing

Assembled: 361 wide x 158 deep x 369 tall mm (277 without the hopper). Needs a
bed of at least 250 x 250 mm; the largest pieces are 180 x 232 mm. Roughly
650 g of filament at 15% infill (estimated from 1,130 cm3 of solid volume). No
supports. 40 pieces in all.

| File (in `out/`) | Qty | Orientation (files are already oriented) |
|---|---|---|
| `slice_00` ... `slice_17` | 1 each | blade on the bed, rib up |
| `back_L`, `back_R`, `front_L`, `front_R` | 1 each | wall on the bed, half a bin floor standing up |
| `upper_front`, `upper_back` | 1 each | flat |
| `hopper` | 1 | upside down, throat ring on the bed |
| `bar_ear`, `bar_low`, `bar_bin` | 2 each | lying down, slot vertical (115, 153 and 172 mm long) |
| `wedge` | 6 | flat |
| `foot` | 2 | on its side |
| `jam_key` | 1 | flat |

`out/assembly.step` is the whole machine for viewing or editing in CAD.

Settings: 0.4 mm nozzle, 3 perimeters. Print the comb slices with
`print/comb_slices_prusaslicer.ini` (0.1 mm layers, a 0.15 mm first layer, and
at least 0.6 mm of solid shell top and bottom: with PrusaSlicer's default three
solid layers the middle of each blade is printed as sparse infill; the test
suite slices a comb slice to check this). Print them in PETG at **0.1 mm
layers**: the top 60 mm of each blade is a 0.15 mm film that is meant to flex,
and the blade thickens one layer at a time below it. The film is the first
layer on the bed, so its thickness is your first-layer height: anything from
0.1 to 0.2 mm works, but a 0.25 mm film (nozzle set too high) lost a card in
ten from a tight deck in simulation. Use a smooth flexible plate and let it
cool before peeling the slice off, so the film is not creased.

PETG is preferred for the slices, but PLA works: simulated with PLA's
stiffness (about 75% stiffer), normal and 10%-air decks stay clean in 32
drops of 32, a nearly solid deck delivers 98.2% (99.1% in PETG), and
seam-edged cards with rocking clear in 25 drops of 32 (28 in PETG). PLA is
more brittle, so take extra care peeling the films off the plate. Everything else can
be 0.2 mm layers in PLA.

## Assembly

1. Stack slices 00 to 17 in order. Slices 00 to 08 go blade towards the front,
   09 to 17 blade towards the back, so the two middle blades touch. The stack
   fans out towards the bottom; that is intended. The small notches on the
   right-hand edge form one diagonal line when the order is correct.
2. Stand the stack between the four lower wall pieces; the two halves of each
   bin floor meet in the middle. Add the two upper wall plates, which overlap
   the lower pieces in a half lap.
3. Push the six bars through from the back (short ones at the top, longest
   through the bin fences) and tap a wedge, narrow end first, into each slot
   until snug. Do not over-drive them; squeezing the stack bows the blades.
4. Press the two feet onto the bottom edges and set the hopper on top.

## Use

Hold the deck by its long edges, short edge down. Lower it through the finger
slots until it is just above the blades and let go, or drop it in from the top
of the hopper. Then rock it front and back (see "If cards are left behind").
Push each pile together with a finger through each notch, lift it out, put
left on right, square up, repeat.

## Changing it

All dimensions are fields of `Params` in `shuffler_design.py`.

```
pip install cadquery mujoco pytest matplotlib
python shuffler_design.py out     # regenerate STL + STEP
python make_test_kit.py           # the 30-card test version, to out_test_kit/
python render.py .                # regenerate the pictures
python shuttle.py                 # the other machine, to out_shuttle/
python physics_sim.py 12          # 12 simulated drops, about a minute
pytest test_shuffler.py           # everything, over an hour on 4 cores
pytest test_shuffler.py -k Shuttle   # the shuttle only, 2 minutes
pytest test_shuffler.py -k "not Physics and not Limits"    # geometry only, 15 s
```

- **Larger or double sleeves:** set `sleeve_w`, `sleeve_h`, `card_pitch`
  (about 0.8 for double-sleeved) and `n_channels=22`, then re-run the physics.
- **Fan angle:** hinge heights of 300 to 550 mm all worked; 250 squeezes the
  tops of the packets together and 1500 is too close to parallel.
- **Leaning the machine:** `machine_tilt_deg` cuts the feet as wedges. Not
  needed with the current bins.
- **Smaller decks:** set `n_cards` and `n_channels` (60 cards needs 12).
- **Very tight decks:** `channel_w=4.5` (5.5 mm blade spacing) suits a deck
  known to be squeezed nearly solid; it costs a little for normal decks.
- **Larger beds:** the end walls are in three pieces each only to fit 250 mm
  beds.

## Tried and rejected

Each of these was simulated and made things worse or no better: raked
(scissor-like) blade tips, a deeper chevron, a two-stage comb with alternate
blades starting lower, lane walls reaching into the bins at two heights, a
hopper flared below the ring, a ring raised above the deck, a hopper that
leans on its own, a single leading centre blade, wider blade spacing,
thinner lower blades, a forward-shifted hopper, a finer comb, blades on the
outer side of their channels, a second row of short blades halfway down, and
one-layer (0.1 mm) blade tips, bin floors tilted towards the back, a steeper
blade roof, a 75 mm blade film, three or four output piles, a weighted
plate laid on top of the deck to stop the last cards leaning, and, with the
long film, finer combs (4.5 and 4.0 mm spacing: about 22 and 19 drops instead
of 24, but 11 or 12 clean drops in 16 instead of 16).
