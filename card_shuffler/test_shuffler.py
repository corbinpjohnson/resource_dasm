"""Tests for the gravity comb shuffler.

Read top to bottom, these follow a deck through the machine:

    1. the deck fits the hopper and collar
    2. the comb splits it - and cannot jam it
    3. each packet falls, tips over and slides out
    4. the bins catch the cards and let you pick them up
    5. the parts clamp together with printed hardware only
    6. every part can actually be printed, and nothing collides
    7. repeating the drop really does shuffle the deck (statistical model)
    8. a rigid-body physics engine agrees
    9. every fault the physics engine found on the way here, reproduced on
       purpose, so the reason for each design decision stays on record
   10. a different machine, the shuttle: its parts, what it does, and why
   11. the film that follows one card through the shuttle
   12. three ideas for a faster shuttle
   13. the comb dealer: drop the deck in, turn a crank, lift out one shuffled deck
   14. the ring: four feeders at once over a turning ring of slots
   15. the row: one deck in and one deck out, with four feeders at once
   16. the car: roll it over the slots, lift the top off, take one deck
   17. the car, version 2: the same with five moving parts
   18. the car, version 3: still five, and three times as fast
   19. the same starting order again and again: does the car always make the same shuffle?
   20. the car, version 4: a marble decides where it turns round, so the machine makes the chance itself
   21. the car, version 5: for bigger decks and double sleeves, softer to the cards, quicker to print; and against a crank machine
   22. the wheel, version 6: the feeder stands still and the slots go round; loose pins make the chance
   23. the glider, version 7: as small as the best crank machine; the feeder glides over four piles

Run with:  pytest test_shuffler.py                   (about an hour on 4 cores)
           pytest test_shuffler.py -k "Mixes or OnPaper or SameStart or CarsParts or DealersDrive or TheSlide or RingsMotion"
                                                       (half a minute: the newer machines on paper, no physics)
"""

import itertools
import math
import random
import re
from dataclasses import replace

import pytest

from shuffle_sim import (CombModel, cut_into_packets, mean_neighbours_kept,
                         neighbours_kept, one_pass, passes_needed,
                         position_bias, restack, shuffle)
from shuffler_design import (BAR_KINDS, CANONICAL, PRINT_ROTATION, Params, _box, _unplace,
                             as_printed, bar_length, bar_positions,
                             build_jam_key, build_parts, print_list,
                             resting_pile, slice_steps, wall_faces)

P = Params()
MID = P.n_channels // 2
CARD_SOLID = 0.6          # thickness of one sleeved card squeezed flat


# ------------------------------------------------------- 1. hopper & collar
class TestDeckFitsTheHopperAndCollar:
    def test_a_hundred_sleeved_cards_are_about_70mm_thick(self):
        assert P.n_cards == 100
        assert P.deck_t == pytest.approx(70.0)

    def test_a_ninety_card_deck_is_only_a_little_loose_in_the_throat(self):
        assert P.throat - 90 * P.card_pitch < 3 * P.pitch

    def test_card_has_clearance_across_its_width(self):
        assert 2 * P.cx - P.sleeve_w == pytest.approx(2 * P.side_clear)
        assert P.side_clear >= 1.0

    def test_throat_holds_the_deck_upright_but_lets_it_land_anywhere_on_the_comb(self):
        # Where the deck lands decides where the blades cut; that is the
        # machine's source of randomness, so the slack must cover a full pitch.
        slack = P.throat - P.deck_t
        assert P.pitch <= slack <= 10

    def test_throat_is_level_with_the_top_of_a_deck_resting_on_the_tips(self):
        deck_top = -P.tip_guard + P.sleeve_h
        assert P.hopper_h - P.throat_h < deck_top <= P.hopper_h

    def test_nothing_leans(self):
        # Version 5 leaned the hopper and version 6 leaned the whole machine,
        # both to stop cards arriving late.  Bins that clear the tower made
        # both unnecessary (section 9), and a leaning hopper was harmful.
        assert P.hopper_lean_deg == 0.0
        assert P.machine_tilt_deg == 0.0
        assert P.hopper_shear(P.hopper_h) == 0.0

    def test_hopper_walls_stop_the_deck_leaning_far(self):
        play = (P.throat + P.tube_clear - P.deck_t) / 2 + (P.throat - P.deck_t) / 2
        extra_lean = math.degrees(math.atan(play / (P.hopper_h - P.throat_h)))
        assert extra_lean < 9
        assert P.tube_inset > 0

    def test_finger_slots_let_you_lower_the_deck_to_the_blades_by_its_edges(self):
        # Dropping it from the top of the hopper works less well, and holding
        # it by its faces squeezes it tight, which the comb cannot take.
        deck_top_at_release = -P.tip_guard + 2 + P.sleeve_h
        slot_bottom = P.hopper_h - P.finger_slot
        assert deck_top_at_release - slot_bottom >= 40, "room for fingertips on the deck's edges"
        assert slot_bottom >= 30, "enough wall left below the slot to guide the cards"
        assert P.depth - 2 * P.post_w >= P.deck_t

    def test_collar_is_no_deeper_than_the_deck_needs(self):
        used = P.deck_t + (P.throat - P.deck_t) + P.pitch       # deck, where it may land, one spare lane
        assert P.depth <= used + 2 * P.pitch

    def test_comb_is_deeper_than_the_deck_so_cards_have_room_to_spread(self):
        assert P.depth > P.deck_t + P.n_channels * P.blade_t

    def test_double_sleeved_deck_still_fits(self):
        thick = Params(card_pitch=0.80, n_channels=22)
        assert thick.deck_t < thick.capacity
        assert thick.throat < thick.depth


# ------------------------------------------------------------------ 2. comb
class TestCombSplitsTheDeck:
    def test_channels_can_swallow_the_whole_deck_with_margin(self):
        assert P.capacity >= P.deck_t                      # even at the rim, at full blade thickness
        half_way_down = sum(P.channel_width(i, -60.0) for i in range(P.n_channels))
        assert half_way_down >= 1.2 * P.deck_t             # and the fan adds room below

    def test_a_packet_is_about_seven_cards(self):
        assert 6 <= P.cards_per_channel <= 8

    def test_half_the_channels_feed_each_bin(self):
        sides = [P.side(i) for i in range(P.n_channels)]
        assert sides.count("L") == sides.count("R")

    def test_neighbouring_channels_go_opposite_ways(self):
        assert all(P.side(i) != P.side(i + 1) for i in range(P.n_channels - 1))

    def test_every_blade_is_on_the_centre_side_of_its_own_channel(self):
        # Back-half slices are mirrored, so the two halves of the comb are
        # mirror images and the two middle blades sit back to back.
        centre = P.depth / 2
        for i in range(P.n_channels):
            blade_mid = sum(P.blade_w(i)) / 2
            channel_mid = sum(P.channel_range(i)) / 2
            assert abs(blade_mid - centre) < abs(channel_mid - centre)
        assert P.blade_w(MID - 1)[1] == pytest.approx(P.blade_w(MID)[0])

    def test_exactly_one_blade_leads(self):
        # Two equal-height tips back to back make a flat a card can sit on.
        tips = [P.tip_z(i) for i in range(P.n_channels)]
        assert tips.count(max(tips)) == 1
        assert P.tip_z(MID) == max(tips)

    def test_tips_step_down_outwards_in_a_chevron(self):
        for i in range(MID, P.n_channels - 1):
            assert P.tip_z(i + 1) == pytest.approx(P.tip_z(i) - P.chevron_step)
        for i in range(MID, 0, -1):
            assert P.tip_z(i - 1) == pytest.approx(P.tip_z(i) - P.chevron_step)

    def test_blade_tips_are_below_the_rim(self):
        assert all(P.tip_z(i) <= -P.tip_guard for i in range(P.n_channels))

    def test_blade_tops_slope_away_from_a_central_peak(self):
        left, peak, right = P.blade_top(MID)
        assert peak[0] == 0 and peak[1] == P.tip_z(MID)
        assert left[1] == right[1] == pytest.approx(peak[1] - P.top_drop)
        assert P.roof_deg >= 10

    def test_every_blade_edge_ends_inside_the_collar(self):
        lowest_edge = min(z for i in range(P.n_channels) for _, z in P.blade_top(i))
        assert -P.collar_h < lowest_edge


class TestCombCannotJam:
    """The three rules the physics test forced on the comb (see section 9)."""

    def test_blade_tip_and_blade_are_whole_numbers_of_layers(self):
        # The film is one first layer; every layer after it adds layer_h.
        assert 0.1 <= P.tip_land <= 0.2
        extra = (P.blade_t - P.tip_land) / P.layer_h
        assert extra == pytest.approx(round(extra))

    def test_the_film_tolerates_a_first_layer_printed_005mm_off_either_way(self):
        # A first layer 0.05 mm too thick made a 0.2 mm film 0.25 mm, which lost
        # a card in ten from a tight deck.  At 0.15 mm the whole 0.1-0.2 mm band works.
        assert P.tip_land - 0.05 >= 0.1 - 1e-9
        assert P.tip_land + 0.05 <= 0.2 + 1e-9

    def test_comb_is_printed_in_fine_layers_so_the_steps_on_the_blade_faces_are_small(self):
        # Every layer the blade gains is a ledge on the wall cards slide down.
        # At 0.2 mm a deck with a tenth air went from 32 clean drops in 32 to 29;
        # a sleeve's edge has a radius of about 0.3 mm.
        assert P.layer_h <= 0.1

    def test_rule_1_blades_fan_out_from_a_hinge_far_above_the_rim(self):
        assert P.fan_R > 3 * P.sleeve_h
        assert P.spread(0.0) == 1.0
        assert P.spread(P.z_base) > 1.4            # machine is 40%+ deeper at the table than at the rim
        assert math.degrees(P.fan_delta) < 1.0     # under a degree between neighbouring blades

    def test_the_fan_spreads_card_bottoms_by_about_the_thickness_of_all_the_blades(self):
        # While a card's bottom is at the tips its top is one card height nearer
        # the hinge.  The fan must let the bottoms of the deck spread by roughly
        # what the blades add, while the tops stay together.  Too little and the
        # deck wedges; too much and the tops are squeezed instead.
        bottoms_spread = P.depth * P.sleeve_h / P.fan_R
        blades_add = P.n_channels * P.blade_t
        assert 0.9 * blades_add <= bottoms_spread <= 1.5 * blades_add

    def test_the_fan_angle_is_inside_the_window_the_physics_test_passed(self):
        assert 350 <= P.fan_R <= 550

    def test_rule_2_no_channel_ever_gets_narrower_on_the_way_down(self):
        for i in (MID, MID + 3, P.n_channels - 1):
            z = P.tip_z(i)
            widths = []
            while z > P.z_base:
                widths.append(P.channel_width(i, z))
                z -= 1.0
            assert all(b >= a - 1e-9 for a, b in zip(widths, widths[1:])), f"blade {i}"

    def test_the_blade_stays_a_film_until_the_channel_can_take_a_squeezed_packet(self):
        # Eight cards squeezed to 0.66 mm each are 5.3 mm.  Until the channel
        # is that wide the blade is a film that can give way; below that it
        # may thicken.  With the film stopping at 27 mm, such decks lost one
        # card in ten (section 9).
        squeezed_packet = 8 * 0.66
        for i in range(P.n_channels):
            z_film_ends = P.tip_z(i) - P.taper_depth(1)
            assert P.channel_width(i, z_film_ends) >= squeezed_packet

    def test_the_narrowest_point_holds_a_packet_plus_a_card_split_by_the_tip(self):
        narrowest = min(P.channel_width(i, P.tip_z(i)) for i in range(P.n_channels))
        packet = (P.cards_per_channel + 0.5) * CARD_SOLID
        assert narrowest >= packet + 0.2

    def test_rule_3_a_blade_is_well_into_the_deck_before_the_next_one_starts(self):
        assert P.chevron_step >= 3.0

    def test_blade_faces_are_flush_right_across_including_the_ears(self):
        # The taper line runs past the ears.  When it stopped at the collar
        # opening the ears stood proud of the blade and caught cards.
        xs = [x for x, _ in P.above_taper_line(MID, 30.0)]
        assert min(xs) < -P.px and max(xs) > P.px

    def test_a_point_further_down_a_channel_is_further_out(self):
        c = P.depth / 2
        for z in (-10.0, -100.0, -200.0):
            assert P.lane_of(c + 2.5 * P.spread(z), z) == MID
            assert P.lane_of(c + 7.5 * P.spread(z), z) == MID + 1
            assert P.lane_of(c - 2.5 * P.spread(z), z) == MID - 1


# ------------------------------------------------------------- 3. card path
class TestPacketFallsTipsAndSlidesOut:
    def test_ramp_is_much_steeper_than_friction(self):
        assert P.ramp_deg >= P.friction_deg + 15

    def test_card_is_clear_of_the_collar_before_it_tips(self):
        # A card pivots on its landing corner and swings towards the exit.
        # The collar wall on that side must already be above it.
        assert P.landing_card_top() <= -P.boss_short

    def test_left_and_right_ramps_are_mirror_images(self):
        for x in (-30.0, 0.0, 12.5, 30.0):
            assert P.ramp_z(x, "L") == pytest.approx(P.ramp_z(-x, "R"))

    def test_left_ramp_descends_to_the_left(self):
        assert P.ramp_z(-P.bx, "L") < P.ramp_z(P.bx, "L")
        assert P.ramp_z(P.bx, "L") == pytest.approx(P.z_hi)

    def test_blade_separates_channels_all_the_way_down_both_ramps(self):
        bottom = min(z for _, z in P.blade_outline(3))
        assert bottom <= P.z_lo - P.rib_d + 1e-9

    def test_bin_floor_never_presents_a_lip_to_a_sliding_card(self):
        x, z = P.bin_origin
        assert z < P.ramp_z(x, "L")
        assert x < -P.bx

    def test_bin_floor_stops_short_of_the_comb(self):
        gap = -P.bx - max(x for x, _ in P.bin_floor_outline("L"))
        assert gap == pytest.approx(P.bin_gap)

    def test_card_at_rest_has_left_the_comb_completely(self):
        assert max(x for x, _ in P.resting_card("L")) < -P.bx
        assert min(x for x, _ in P.resting_card("R")) > P.bx


# ------------------------------------------------------------------ 4. bins
class TestBinsCatchAndReleaseTheCards:
    def test_bin_is_longer_than_a_card_is_wide(self):
        assert P.bin_len > P.sleeve_w

    def test_a_card_that_stops_an_inch_short_of_the_fence_is_still_clear_of_the_comb(self):
        # Cards left with a corner under the tower are what later cards got
        # caught on (section 9).
        assert P.bin_extra >= 25

    def test_end_fence_is_taller_than_a_card(self):
        # A card arrives at well over 1 m/s.  A 26 mm stop tripped it and it
        # somersaulted out; a 60 mm one held until the deck was dropped from
        # the top of the hopper (see section 9).
        assert P.fence_h > P.sleeve_h

    def test_walls_are_above_a_cards_centre_of_gravity(self):
        assert P.wall_h > P.sleeve_h / 2 + 5

    def test_cards_stick_out_above_the_walls_to_be_pinched(self):
        assert P.sleeve_h - P.wall_h >= 25

    def test_finger_notch_is_wide_enough_for_a_thumb_but_not_a_card(self):
        assert 22 <= P.notch_w < P.sleeve_w

    def test_end_stop_is_square_to_the_floor(self):
        a = P.bin_pt(P.bin_len, 0)
        b = P.bin_pt(P.bin_len, P.fence_h)
        c = P.bin_pt(0, 0)
        dot = (b[0] - a[0]) * (c[0] - a[0]) + (b[1] - a[1]) * (c[1] - a[1])
        assert dot == pytest.approx(0, abs=1e-9)

    def test_machine_stands_on_a_flat_base_below_the_bins(self):
        lowest_floor = min(z for _, z in P.bin_floor_outline())
        assert P.z_base < lowest_floor


# -------------------------------------------------------------- 5. hardware
class TestPrintedHardwareClampsTheStack:
    def test_six_bars_three_in_each_half(self):
        xs = [x for x, _ in bar_positions(P)]
        assert len(xs) == len(BAR_KINDS) == 6
        assert sum(x < 0 for x in xs) == sum(x > 0 for x in xs) == 3

    def test_each_bar_reaches_through_both_walls_with_room_for_the_wedge(self):
        for at in bar_positions(P):
            assert bar_length(P, at) >= 2 * wall_faces(P, at[1])[1] + P.slot_len

    def test_lower_bars_are_longer_because_the_machine_fans_out(self):
        ear, _, low, _, bin_, _ = (bar_length(P, at) for at in bar_positions(P))
        assert ear < low < bin_
        assert bin_ - ear > 20

    def test_wedge_seats_part_way_along_its_taper(self):
        usable_slot = P.slot_len - 1.5        # the slot starts 1.5 mm inside the wall (see build_bar)
        assert P.wedge_narrow < usable_slot < P.wedge_wide

    def test_wedge_taper_is_self_locking(self):
        assert P.wedge_deg < 10

    def test_wedge_slides_in_its_slot(self):
        assert P.slot_w - P.wedge_t >= 2 * P.fit - 1e-9

    def test_lower_bar_holes_sit_inside_a_rib(self):
        z_top = P.ramp_z(P.bar_x, "R")
        assert z_top - P.rib_d < P.bar_z_low - P.hole / 2
        assert P.bar_z_low + P.hole / 2 < z_top

    def test_lower_bars_are_out_of_the_card_path(self):
        # In a LEFT channel the bar at +bar_x passes underneath the left rib,
        # so no card ever meets it.
        underside_of_left_rib = P.ramp_z(P.bar_x, "L") - P.rib_d
        assert P.bar_z_low + P.hole / 2 < underside_of_left_rib

    def test_feet_are_flat_but_can_be_cut_as_wedges_to_lean_the_machine(self):
        from shuffler_design import build_foot
        flat = build_foot(P, "L").val().BoundingBox()
        assert flat.ylen == pytest.approx(P.foot_h, abs=0.01)
        leaning = build_foot(replace(P, machine_tilt_deg=2.0), "L").val().BoundingBox()
        assert leaning.ylen == pytest.approx(P.foot_h + flat.zlen * math.tan(math.radians(2.0)), abs=0.05)

    def test_bin_bar_passes_through_the_end_stop(self):
        assert P.stop_t > P.hole * 1.5

    def test_jam_key_reaches_from_the_hopper_rim_to_the_ramps_and_fits_any_channel(self):
        bb = build_jam_key(P).val().BoundingBox()
        assert bb.ylen > P.hopper_h - P.z_hi
        narrowest = min(P.channel_width(i, P.tip_z(i) - 5) for i in range(P.n_channels))
        assert bb.zlen < narrowest / 2


# ---------------------------------------------------------- 6. printability
@pytest.fixture(scope="module")
def parts():
    return build_parts(P)


def _volume(solid):
    return solid.val().Volume()


def _boxes_overlap(a, b):
    A, B = a.val().BoundingBox(), b.val().BoundingBox()
    return (A.xmin < B.xmax and B.xmin < A.xmax and A.ymin < B.ymax and
            B.ymin < A.ymax and A.zmin < B.zmax and B.zmin < A.zmax)


def _overlap_volume(a, b):
    hit = a.intersect(b)
    return hit.val().Volume() if hit.vals() else 0.0


class TestEveryPartIsPrintableAndNothingCollides:
    def test_print_list_names_every_distinct_part(self):
        files = print_list(P)
        assert sum(n for f, n in files.items() if f.startswith("slice")) == P.n_channels
        assert files["bar_ear"] == files["bar_low"] == files["bar_bin"] == 2
        assert files["wedge"] == 6
        assert files["foot"] == 2
        assert files["hopper"] == files["jam_key"] == 1
        assert files["upper_front"] == files["upper_back"] == 1

    def test_every_part_is_one_valid_solid(self, parts):
        for name, s in parts.items():
            assert s.val().isValid(), name
            assert len(s.solids().vals()) == 1, f"{name} is in pieces"
            assert _volume(s) > 0, name

    def test_every_part_fits_the_bed_in_its_print_orientation(self, parts):
        for name, s in parts.items():
            bb = as_printed(name, s, P).val().BoundingBox()
            assert bb.xlen <= P.bed[0] and bb.ylen <= P.bed[1] and bb.zlen <= P.bed[2], name

    def test_every_slice_prints_with_its_blade_on_the_bed(self, parts):
        # ...including the mirrored back-half slices, which are turned over.
        for i in (0, MID - 1, MID, P.n_channels - 1):
            printed = as_printed(f"slice_{i:02d}", parts[f"slice_{i:02d}"], P)
            bb = printed.val().BoundingBox()
            first_layer = _box(bb.xmin, bb.xmax, bb.ymin, bb.ymax, 0.0, 0.2)
            last_layer = _box(bb.xmin, bb.xmax, bb.ymin, bb.ymax, bb.zlen - 0.2, bb.zlen)
            assert _overlap_volume(printed, first_layer) > 3 * _overlap_volume(printed, last_layer)

    def test_slice_spacers_are_wedges_thicker_at_the_bottom(self, parts):
        # This is what builds the fan: stack the slices and they splay out.
        printed = as_printed(f"slice_{MID:02d}", parts[f"slice_{MID:02d}"], P)
        thickest = printed.val().BoundingBox().zlen
        assert thickest == pytest.approx(P.pitch * P.spread(P.z_lo - P.rib_d), abs=0.2)
        assert thickest > 1.35 * P.pitch

    def test_blade_is_one_layer_thick_at_its_tip_and_full_thickness_low_down(self, parts):
        local = _unplace(P, parts[f"slice_{MID:02d}"], slice_steps(P, MID))
        tip = P.tip_z(MID)
        near_tip = _box(-10, 10, tip - 4, tip - 2, -1, 5)
        full = P.film_h + P.bevel_h
        # low down the ramp ribs fill the channel, so measure only within the blade's own band
        low_down = _box(-10, 10, tip - full - 6, tip - full - 4, -1, P.blade_t - 1e-3)
        assert local.intersect(near_tip).val().BoundingBox().zlen == pytest.approx(P.tip_land, abs=0.01)
        assert local.intersect(low_down).val().Volume() / (20 * 2) == pytest.approx(P.blade_t, abs=0.01)
        film_end = _box(-10, 10, tip - P.film_h + 3, tip - P.film_h + 5, -1, 5)
        assert local.intersect(film_end).val().BoundingBox().zlen == pytest.approx(P.tip_land, abs=0.01)

    def test_collar_wall_is_cut_short_on_the_side_the_cards_leave_by(self, parts):
        for i in (MID, MID + 1):
            local = _unplace(P, parts[f"slice_{i:02d}"], slice_steps(P, i))
            sg = -1 if P.side(i) == "L" else 1
            lo, hi = sorted((sg * P.cx, sg * P.px))
            below_short_wall = _box(lo, hi, -P.collar_h + 1, -P.boss_short - 0.5, P.blade_t + 0.1, 3.0)
            assert _overlap_volume(local, below_short_wall) < 1e-6
            assert _overlap_volume(local, below_short_wall.mirror("YZ")) > 50

    def test_hopper_prints_upside_down_with_the_throat_ring_on_the_bed(self, parts):
        printed = as_printed("hopper", parts["hopper"], P)
        bb = printed.val().BoundingBox()
        assert bb.zlen == pytest.approx(P.hopper_h + P.tab_h)
        slab = lambda z0, z1: _box(bb.xmin, bb.xmax, bb.ymin, bb.ymax, z0, z1)
        ring, wall = _overlap_volume(printed, slab(5, 6)), _overlap_volume(printed, slab(50, 51))
        assert ring > wall, "the thick ring must be at the bottom of the print"

    def test_the_four_shells_are_mirror_images(self, parts):
        volumes = [_volume(parts[n]) for n in ("back_L", "back_R", "front_L", "front_R")]
        assert max(volumes) == pytest.approx(min(volumes), rel=1e-6)

    def test_a_shell_prints_wall_down_with_half_a_bin_floor_standing_on_it(self, parts):
        for name in ("back_L", "front_R"):
            bb = as_printed(name, parts[name], P).val().BoundingBox()
            assert bb.zlen == pytest.approx(P.plate_t + P.depth_at_base / 2, abs=4.0)

    def test_end_walls_are_split_so_the_lower_pieces_fit_the_bed(self, parts):
        lower = parts["back_L"].val().BoundingBox()
        upper = parts["upper_back"].val().BoundingBox()
        assert lower.ymax == pytest.approx(P.wall_split + P.wall_lap, abs=4)      # the walls lean with the fan
        assert upper.ymin == pytest.approx(P.wall_split, abs=4)
        assert lower.ymax - lower.ymin < P.bed[1]
        assert P.wall_split < -P.collar_h, "the seam is below the collar, where only the outermost channels pass"

    def test_the_two_wall_pieces_overlap_in_a_half_lap(self, parts):
        # same height range, different halves of the wall thickness: no clash
        assert P.wall_lap >= 8
        local_upper = _unplace(P, parts["upper_front"], P.n_channels - MID)
        lap_zone = _box(-P.px, P.px, P.wall_split + 1, P.wall_split + P.wall_lap - 1, -1, P.plate_t + 1)
        assert local_upper.intersect(lap_zone).val().BoundingBox().zlen == pytest.approx(P.plate_t / 2, abs=0.05)

    def test_bin_floor_halves_meet_on_the_centre_plane(self, parts):
        c = P.depth / 2
        assert parts["front_L"].val().BoundingBox().zmin == pytest.approx(c, abs=1e-6)
        assert parts["back_L"].val().BoundingBox().zmax == pytest.approx(c, abs=1e-6)

    def test_everything_is_flush_with_the_rim_and_the_table(self, parts):
        for name in ("slice_00", f"slice_{MID:02d}", "back_L", "front_R"):
            bb = parts[name].val().BoundingBox()
            assert bb.ymax <= 1e-6, name
            assert bb.ymin >= P.z_base - 1e-6, name

    def test_no_two_parts_occupy_the_same_space(self, parts):
        clashes = []
        for (na, a), (nb, b) in itertools.combinations(parts.items(), 2):
            if _boxes_overlap(a, b):
                v = _overlap_volume(a, b)
                if v > 0.5:      # mm^3
                    clashes.append((na, nb, round(v, 1)))
        assert not clashes

    def test_resting_piles_do_not_touch_any_part(self, parts):
        for side in "LR":
            pile = resting_pile(P, side)
            for name, s in parts.items():
                if _boxes_overlap(pile, s):
                    assert _overlap_volume(pile, s) < 0.5, name

    def test_overall_size(self):
        assert P.width < 365
        assert P.height < 285            # taller than a 250 mm bed, which is why the end walls are in two pieces
        assert P.height + P.hopper_h < 375
        assert P.depth_at_base + 2 * P.plate_t < 185


# ------------------------------------------------ 7. shuffle (statistical model)
N = P.n_cards
MODEL = CombModel(cards_per_channel=P.cards_per_channel)
IDEAL = replace(MODEL, straggle=0.0)


class TestRepeatedDropsShuffleTheDeck:
    def test_cuts_account_for_every_card(self):
        rng = random.Random(1)
        for _ in range(200):
            sizes = cut_into_packets(N, MODEL, rng)
            assert sum(sizes) == N and min(sizes) >= 1

    def test_packets_are_six_or_seven_cards(self):
        rng = random.Random(2)
        sizes = [s for _ in range(200) for s in cut_into_packets(N, MODEL, rng)[1:-1]]
        assert set(sizes) <= {6, 7}

    def test_one_drop_loses_and_duplicates_nothing(self):
        left, right = one_pass(list(range(N)), MODEL, random.Random(3))
        assert sorted(left + right) == list(range(N))

    def test_piles_are_roughly_equal(self):
        rng = random.Random(4)
        sizes = [len(one_pass(list(range(N)), MODEL, rng)[0]) for _ in range(300)]
        assert 0.4 * N <= min(sizes) and max(sizes) <= 0.6 * N

    def test_without_stragglers_each_pile_keeps_its_cards_in_order(self):
        # ...which makes an ideal drop an inverse riffle shuffle.
        left, right = one_pass(list(range(N)), IDEAL, random.Random(5))
        assert left == sorted(left) and right == sorted(right)

    def test_a_straggler_moves_only_within_its_own_packet(self):
        left, right = one_pass(list(range(N)), replace(MODEL, straggle=1.0), random.Random(5))
        assert left != sorted(left) or right != sorted(right)
        for pile in (left, right):
            assert all(abs(a - b) <= 2 * 8 for a, b in zip(sorted(pile), pile))

    def test_restack_puts_left_on_right(self):
        assert restack([1, 2], [3]) == [1, 2, 3]

    def test_same_seed_same_shuffle(self):
        a = shuffle(list(range(N)), 8, MODEL, random.Random(6))
        b = shuffle(list(range(N)), 8, MODEL, random.Random(6))
        assert a == b and a != list(range(N))

    def test_neighbour_metric_endpoints(self):
        assert neighbours_kept(list(range(N))) == 1.0
        assert neighbours_kept(list(range(N - 1, -1, -1))) == 0.0

    def test_one_drop_separates_about_a_sixth_of_neighbours(self):
        assert 0.78 < mean_neighbours_kept(N, 1, MODEL, 300) < 0.88

    def test_more_drops_always_mix_more(self):
        kept = [mean_neighbours_kept(N, k, MODEL, 300) for k in (1, 3, 6, 10, 15)]
        assert kept == sorted(kept, reverse=True)

    def test_fifteen_drops_leave_under_a_tenth_of_neighbours_together(self):
        assert mean_neighbours_kept(N, 15, MODEL, 300) < 0.10

    def test_about_two_dozen_drops_is_indistinguishable_from_random_by_neighbours(self):
        assert 20 <= passes_needed(N, MODEL) <= 28

    def test_stragglers_were_doing_some_of_the_shuffling(self):
        # The jam-prone comb delayed a card at about half its cuts and needed
        # 13 drops.  Removing the jams removed that, and the price is more drops.
        assert passes_needed(N, replace(MODEL, straggle=0.45)) < 0.75 * passes_needed(N, MODEL)
        assert passes_needed(N, IDEAL) > passes_needed(N, MODEL)

    def test_after_eight_drops_any_card_can_be_anywhere(self):
        trials = 2000
        noise_floor = math.sqrt(N / (2 * math.pi * trials))
        assert position_bias(N, 8, MODEL, trials) < 1.15 * noise_floor

    def test_strict_alternation_beats_pairing_channels_up(self):
        paired = replace(MODEL, pattern="LLRR")
        assert mean_neighbours_kept(N, 6, MODEL, 300) < mean_neighbours_kept(N, 6, paired, 300)

    def test_restacking_habits_do_not_change_how_many_drops_are_needed(self):
        # Turning the deck round every other drop, putting either pile on top
        # at random, or cutting the deck: by 15 drops all mix the same.  Only
        # the packet size matters.
        def kept_after(habit, passes=15, trials=200):
            rng = random.Random(9)
            total = 0.0
            for _ in range(trials):
                deck = list(range(N))
                for k in range(passes):
                    left, right = one_pass(deck, MODEL, rng)
                    deck = left + right if (habit != "random" or rng.random() < 0.5) else right + left
                    if habit == "turn" and k % 2 == 0:
                        deck = deck[::-1]
                    if habit == "cut":
                        c = rng.randrange(N)
                        deck = deck[c:] + deck[:c]
                total += sum(1 for a, b in zip(deck, deck[1:]) if abs(a - b) == 1) / (N - 1)
            return total / trials
        plain = kept_after("plain")
        for habit in ("turn", "random", "cut"):
            assert kept_after(habit) == pytest.approx(plain, abs=0.03), habit

    def test_more_output_piles_would_not_mix_faster(self):
        # Packets are dealt to the piles in a fixed rotation, so extra piles
        # add no randomness: neighbours are only separated where a blade cuts.
        def kept_after(piles, passes=15, trials=200):
            rng = random.Random(4)
            total = 0.0
            for _ in range(trials):
                deck = list(range(N))
                for _ in range(passes):
                    sizes = cut_into_packets(N, MODEL, rng)
                    start = rng.randrange(piles)
                    out = [[] for _ in range(piles)]
                    pos = 0
                    for j, size in enumerate(sizes):
                        out[(start + j) % piles].extend(deck[pos:pos + size])
                        pos += size
                    deck = [c for pile in out for c in pile]
                total += sum(1 for a, b in zip(deck, deck[1:]) if abs(a - b) == 1) / (N - 1)
            return total / trials
        two = kept_after(2)
        assert kept_after(3) >= two - 0.02
        assert kept_after(4) >= two - 0.02

    def test_a_drop_is_worth_about_a_quarter_of_a_hand_riffle(self):
        # A riffle (Gilbert-Shannon-Reeds model) separates neighbours at about
        # every other card; a drop only where a blade cuts, every seventh.
        def riffle(deck, rng):
            cut = sum(rng.random() < 0.5 for _ in deck)
            a, b, out = deck[:cut], deck[cut:], []
            while a or b:
                out.append(a.pop(0) if rng.random() < len(a) / (len(a) + len(b)) else b.pop(0))
            return out

        def riffles_needed():
            for k in range(1, 20):
                rng = random.Random(3)
                kept = 0.0
                for _ in range(150):
                    d = list(range(N))
                    for _ in range(k):
                        d = riffle(d, rng)
                    kept += neighbours_kept(d)
                if kept / 150 <= 2 / N:
                    return k
        ratio = passes_needed(N, MODEL) / riffles_needed()
        assert 3 <= ratio <= 5

    def test_a_finer_comb_needs_fewer_drops(self):
        assert passes_needed(N, replace(MODEL, cards_per_channel=5.0)) < passes_needed(N, MODEL)


# --------------------------------------------------- 8. rigid-body physics
# MuJoCo drops rigid cards into the real geometry.  Two modelling choices
# change the outcome a great deal, so both are explicit:
#   card edges:  "round" (a sleeve's folded edge) or "flat" (a square-cut plate)
#   blade tips:  flexible one-layer films (blade_E = 2000 MPa, PETG) or rigid
# Thresholds are loose because contact dynamics are chaotic; the README has
# the 32-drop statistics.
physics_sim = pytest.importorskip("physics_sim")
pytest.importorskip("mujoco")
from physics_sim import COMB, ESCAPED, FLOP, PERCHED, Conditions  # noqa: E402

ROUND, FLAT = Conditions(card_bottom="round"), Conditions(card_bottom="flat")
SMOOTH = replace(ROUND, blade_steps=False)          # blades as a smooth taper: how versions 1 to 7 were tested
RIGID = replace(SMOOTH, blade_E=0.0)
SEEDS = (1, 2, 3)


def _drops(p, conditions=ROUND, seeds=SEEDS, n_cards=None):
    rig = physics_sim.Rig(p, n_cards=n_cards, conditions=conditions)
    deck = list(range(rig.n))
    return [rig.drop(deck, random.Random(s)) for s in seeds]


def _jammed(drops, *kinds):
    return sum(r.jam_types().get(k, 0) for r in drops for k in kinds)


@pytest.fixture(scope="module")
def drops():
    return _drops(P)


@pytest.fixture(scope="module")
def flat_drops():
    return _drops(P, FLAT)


class TestPhysicsEngineAgrees:
    def test_nearly_every_card_of_a_hundred_reaches_a_bin(self, drops):
        for r in drops:
            assert r.delivered >= 98

    def test_a_ninety_card_deck_works_too(self):
        for r in _drops(P, seeds=(1, 2), n_cards=90):
            assert r.delivered >= 88

    def test_nothing_jams_in_the_comb(self, drops):
        assert _jammed(drops, COMB) == 0

    def test_no_card_leaves_the_machine(self, drops, flat_drops):
        assert _jammed(drops + flat_drops, ESCAPED) == 0

    def test_square_edged_cards_can_perch_on_a_blade_tip_but_only_a_few(self, flat_drops):
        # A fault that is still there.  It needs a square, rigid card edge;
        # the card stays in the hopper in plain view.
        for r in flat_drops:
            assert r.delivered >= 95
            assert r.jam_types().get(PERCHED, 0) <= 4

    def test_piles_are_roughly_equal(self, drops):
        for r in drops:
            assert 38 <= len(r.left) <= 62 and 38 <= len(r.right) <= 62

    def test_even_channels_feed_the_left_bin_and_odd_the_right(self, drops):
        for r in drops:
            assert all(r.lane[c] % 2 == 0 for c in r.left)
            assert all(r.lane[c] % 2 == 1 for c in r.right)

    def test_packets_are_seven_cards_as_the_statistical_model_assumes(self, drops):
        for r in drops:
            sizes = [n for _, n in physics_sim.packets(list(range(P.n_cards)), r)]
            assert max(sizes) <= 9
            assert sum(6 <= n <= 8 for n in sizes) >= len(sizes) // 2

    def test_piles_are_in_order_apart_from_a_few_stragglers(self, drops):
        for r in drops:
            for pile in (r.left, r.right):
                out_of_order = sum(1 for a, b in zip(pile, pile[1:]) if b < a)
                assert out_of_order <= 5

    def test_one_drop_keeps_about_five_sixths_of_neighbours(self, drops):
        kept = [neighbours_kept(r.left + r.right + r.stuck) for r in drops]
        assert 0.75 < sum(kept) / len(kept) < 0.92

    def test_cards_settle_within_three_seconds(self, drops):
        assert all(r.settle_time < 3.0 for r in drops)

    def test_blade_tips_give_by_less_than_a_millimetre(self):
        import mujoco
        import numpy as np
        rig = physics_sim.Rig(P)
        rig.drop(list(range(rig.n)), random.Random(3), max_time=0.0)
        assert rig.q0 == P.n_channels, "one sprung hinge per blade tip"
        worst = 0.0
        while rig.data.time < 0.6:
            mujoco.mj_step(rig.model, rig.data, 25)
            worst = max(worst, float(np.abs(rig.data.qpos[:rig.q0]).max()))
        film = P.taper_depth(1)
        assert 0.0 < math.sin(worst) * film < 1.0


# ----------------------------------- 9. faults found, reproduced on purpose
# Jams are occasional, so these run 8 or 16 drops each (in parallel) and
# compare rates.  Every threshold is well clear of what was measured.
# Versions 1 to 4 were 60-card machines tested with rigid blades, so they are
# reproduced that way.  Version 5 was the first 100-card machine.
V9_BLADES = dict(film_h=0.0, bevel_h=110.0, tip_land=0.2, blade_t=1.0)   # blades before the long film
SHORT_BINS = dict(ramp_deg=40.0, bin_extra=5.0, **V9_BLADES)
SIXTY = replace(P, n_cards=60, n_channels=12, hopper_lean_deg=4.0, machine_tilt_deg=0.0, **SHORT_BINS)
V5 = replace(P, hopper_lean_deg=4.0, machine_tilt_deg=0.0, **SHORT_BINS)      # 100 cards, leaning hopper, level machine
V6 = replace(P, machine_tilt_deg=2.0, **SHORT_BINS)                           # machine leaning back, short shallow bins
OLD_BODY = dict(n_channels=14, hopper_lean_deg=0.0, fence_h=60.0, tube_clear=22.0, finger_slot=0.0)
V1 = replace(SIXTY, fan_R=0.0, blade_t=1.2, channel_w=3.5, tip_land=0.4, bevel_h=3.0, **OLD_BODY)
V2 = replace(SIXTY, fan_R=0.0, blade_t=0.8, channel_w=4.2, tip_land=0.2, bevel_h=2.0, **OLD_BODY)
RIGID_FLAT = replace(FLAT, blade_E=0.0, blade_steps=False)
FROM_THE_TOP = replace(ROUND, release_height=90.0)


def _score(p, conditions=ROUND, drops=16):
    return physics_sim.evaluate(p, conditions, range(1, drops + 1))


@pytest.fixture(scope="module")
def today():
    return _score(P)


@pytest.fixture(scope="module")
def v4():
    """The 60-card machine as it stood before the deck size changed, rigid blades."""
    return _score(SIXTY, RIGID)


class TestPhysicsExplainsTheDesign:
    """Each test is a version of the machine that failed, and how."""

    def test_today_sixteen_drops_of_a_hundred_cards_with_no_comb_jam(self, today):
        assert today.jams.get(COMB, 0) == 0
        assert today.clean >= 14
        assert today.delivered_frac > 0.995

    def test_v4_was_just_as_clean_with_sixty_cards(self, v4):
        assert v4.jams.get(COMB, 0) == 0
        assert v4.clean >= 14

    def test_v1_thick_parallel_blades_jam_most_of_the_deck(self):
        # Blades were 26% of their spacing.  The deck cannot spread that much
        # in the instant it is cut, so it fans out and locks.
        assert _score(V1, RIGID_FLAT, drops=8).delivered_frac < 0.70

    def test_v1_a_26mm_end_stop_lets_cards_somersault_out_of_the_bins(self):
        assert _score(replace(SIXTY, fence_h=26.0), RIGID, drops=8).jams.get(ESCAPED, 0) > 50

    def test_v2_thin_parallel_blades_pass_square_edges_but_jam_rounded_ones(self):
        # A square edge that does not fit is held out on the blade tip.  A
        # rounded edge wedges in.  So v2 only looked good with unrealistic cards.
        assert _score(V2, RIGID_FLAT).delivered_frac > 0.85
        assert _score(V2, RIGID).delivered_frac < 0.75

    def test_without_the_fan_todays_blades_jam(self):
        assert _score(replace(SIXTY, fan_R=0.0), RIGID, drops=8).delivered_frac < 0.75

    def test_too_strong_a_fan_squeezes_the_tops_of_the_packets_together(self):
        strong = _score(replace(SIXTY, fan_R=250.0), RIGID)
        assert strong.jam_drops.get(COMB, 0) >= 2

    def test_a_blade_that_thickens_too_quickly_narrows_its_channel_and_jams(self):
        short_taper = replace(SIXTY, film_h=0.0, bevel_h=20.0)
        z = P.tip_z(MID)
        assert short_taper.channel_width(MID, z - 20) < short_taper.channel_width(MID, z)
        assert _score(short_taper, RIGID).delivered_frac < 0.60

    def test_an_upright_hopper_leaves_more_stray_cards_than_a_leaning_one(self, v4):
        upright = _score(replace(SIXTY, hopper_lean_deg=0.0), RIGID)
        assert upright.clean < v4.clean

    def test_v3_a_60mm_stop_holds_until_the_deck_is_dropped_from_the_top_of_the_hopper(self, v4):
        from_the_top = replace(RIGID, release_height=90.0)
        assert v4.jams.get(ESCAPED, 0) == 0
        over_the_60mm_stop = _score(replace(SIXTY, fence_h=60.0), from_the_top, drops=8).jams.get(ESCAPED, 0)
        over_the_full_fence = _score(SIXTY, from_the_top, drops=8).jams.get(ESCAPED, 0)
        assert over_the_60mm_stop >= over_the_full_fence + 5

    def test_v4_looked_hopeless_on_tight_decks_only_because_its_blades_were_modelled_rigid(self):
        # With a tenth of the deck air, a packet plus half a card is as wide as
        # the mouth of a channel.  A rigid knife jams; a one-layer printed tip
        # gives by a fraction of a millimetre and lets it through.
        tight = replace(ROUND, card_t=0.63)
        v4 = replace(P, **V9_BLADES)                  # the blades of that time: 0.2 mm tip, 1 mm body
        narrowest = min(v4.channel_width(i, v4.tip_z(i)) for i in range(v4.n_channels))
        assert narrowest - (v4.cards_per_channel + 0.5) * tight.card_t < 0.1     # no margin left
        assert _score(v4, replace(tight, blade_E=0.0, blade_steps=False), drops=8).delivered_frac < 0.92
        assert _score(v4, tight, drops=8).delivered_frac > 0.98


class TestTheHundredCardMachine:
    """What changed between version 5 and today, and why."""

    def test_v5_locked_solid_when_the_deck_was_dropped_from_the_top_of_the_hopper(self):
        assert _score(V5, replace(SMOOTH, release_height=90.0), drops=8).delivered_frac < 0.90

    def test_today_a_drop_from_the_top_never_jams_the_comb(self):
        from_the_top = _score(P, FROM_THE_TOP)
        assert from_the_top.jams.get(COMB, 0) == 0
        assert from_the_top.delivered_frac > 0.99
        assert from_the_top.clean >= 14

    def test_v6_short_shallow_bins_left_cards_under_the_tower_for_later_ones_to_catch_on(self, today):
        from_the_top_v6 = _score(V6, replace(SMOOTH, release_height=90.0))
        from_the_top_today = _score(P, FROM_THE_TOP)
        assert sum(from_the_top_v6.jams.values()) >= sum(from_the_top_today.jams.values()) + 5
        assert today.clean >= 15

    def test_v6_needed_its_lean_only_because_of_those_bins(self, today):
        # With short bins a level machine left more stray cards than a leaning
        # one.  With today's bins a level machine leaves none, so it is level.
        v6_level = _score(replace(V6, machine_tilt_deg=0.0), SMOOTH, drops=32)
        v6_leaning = _score(V6, SMOOTH, drops=32)
        assert sum(v6_level.jams.values()) >= sum(v6_leaning.jams.values()) + 4
        assert sum(today.jams.values()) == 0


class TestBladesAsPrinted:
    """Version 7 modelled each blade as a smooth taper.  Printed, it thickens one layer at a time."""

    def test_coarse_layer_steps_on_the_blade_faces_catch_a_tight_deck(self):
        nearly_solid = replace(ROUND, card_t=0.66)
        coarse = _score(replace(P, layer_h=0.2, **V9_BLADES), nearly_solid, drops=8)
        fine = _score(replace(P, **V9_BLADES), nearly_solid, drops=8)
        assert coarse.delivered_frac < fine.delivered_frac - 0.04


class TestItSurvivesUse:
    """Loads on the machine and on the cards during the harshest drops."""

    def _peak(self, conditions, seeds=(1, 2)):
        import mujoco
        import numpy as np
        rig = physics_sim.Rig(P, conditions=conditions)
        bend, speed = 0.0, 0.0
        for s in seeds:
            rig.drop(list(range(rig.n)), random.Random(s), max_time=0.0)
            while rig.data.time < 0.8:
                mujoco.mj_step(rig.model, rig.data, 10)
                bend = max(bend, float(np.abs(rig.data.qpos[:rig.q0]).max()))
                v = rig.card_vel()
                speed = max(speed, float(np.linalg.norm(v, axis=1).max()))
        return bend, speed

    def test_blade_films_bend_far_below_what_petg_can_take(self):
        # Root bending stress of the flexible part of a blade, modelled as a
        # cantilever film.  PETG yields at about 50 MPa.
        flex_len = P.taper_depth(1)          # the one-film-thick top of the blade
        for conditions in (replace(ROUND, release_height=90.0), replace(ROUND, card_t=0.66)):
            bend, _ = self._peak(conditions)
            deflection = math.sin(bend) * flex_len
            stress = 3 * ROUND.blade_E * P.tip_land * deflection / (2 * flex_len ** 2)
            assert stress < 5.0

    def test_cards_land_no_harder_than_a_card_dealt_onto_a_table(self):
        _, speed = self._peak(replace(ROUND, release_height=90.0))
        assert speed < 2.2          # m/s: a free fall of about 25 cm


class TestGatheringThePiles:
    """Cards land standing in their own lanes, so each pile is spread out.  Fingers through the notches gather it."""

    def test_fingers_through_the_notches_gather_most_of_each_pile(self):
        # Simulated fingers are two rigid paddles pushed through the notches.
        # They gather most cards into a stack; a few lean on a wall and are
        # missed, which a real hand would push in.  No card leaves its bin.
        import numpy as np
        stray, total = 0, 0
        for seed in (1, 2, 4, 8):
            rig = physics_sim.Rig(P, conditions=Conditions(fingers=True))
            r = rig.drop(list(range(rig.n)), random.Random(seed))
            assert r.delivered == rig.n
            rig.gather("L", 45.0)
            rig.gather("R", 45.0)
            pos = rig.card_pos() / 1e-3
            for pile in (r.left, r.right):
                w = pos[pile, 1]
                stray += int(np.sum(np.abs(w - np.median(w)) > 25))     # outside a 50 mm stack
                total += len(pile)
                assert all(abs(pos[k, 0]) > P.bx for k in pile), "no card pushed back into the comb"
        assert stray / total < 0.1


class TestTheSlicerPrintsTheBlades:
    """Slices a comb slice with PrusaSlicer, if installed, and compares plastic per layer with the part."""

    def _per_layer(self, gcode):
        import re
        layers, z, e_prev, rel = {}, None, 0.0, False
        for line in open(gcode):
            if line.startswith("M83"):
                rel = True
            if line.startswith("M82"):
                rel = False
            if line.startswith(";Z:"):
                z = round(float(line[3:]), 3)
            if line.startswith("G92") and "E" in line:
                e_prev = float(re.search(r"E([-\d.]+)", line).group(1))
            m = re.match(r"G1 .*E([-\d.]+)", line)
            if m and z is not None:
                e = float(m.group(1))
                de = e if rel else e - e_prev
                if not rel:
                    e_prev = e
                if de > 0:
                    layers[z] = layers.get(z, 0.0) + de
        return layers

    def test_with_the_profile_the_films_and_every_blade_layer_are_printed_solid(self, tmp_path):
        import shutil
        import subprocess
        from pathlib import Path
        if not shutil.which("prusa-slicer"):
            pytest.skip("PrusaSlicer not installed")
        import cadquery as cq
        here = Path(__file__).parent
        stl, gcode = tmp_path / "slice.stl", tmp_path / "slice.gcode"
        part = as_printed(f"slice_{MID:02d}", build_parts(P)[f"slice_{MID:02d}"], P)
        cq.exporters.export(part, str(stl), tolerance=0.02)
        subprocess.run(["prusa-slicer", "--load", str(here / "print" / "comb_slices_prusaslicer.ini"),
                        "--export-gcode", "--output", str(gcode), str(stl)], check=True, capture_output=True)
        layers = self._per_layer(gcode)
        filament = math.pi * (1.75 / 2) ** 2
        bb = part.val().BoundingBox()
        for z in sorted(layers)[:9]:
            h = P.tip_land if z <= P.tip_land + 1e-6 else P.layer_h
            hit = part.intersect(_box(bb.xmin - 1, bb.xmax + 1, bb.ymin - 1, bb.ymax + 1, z - h, z))
            section = hit.val().Volume() / h
            assert layers[z] * filament / h > 0.95 * section, f"layer at {z} mm is not solid"


class TestTheTestKit:
    """A 30-card, 6-channel version to try your own sleeves on before printing the whole machine."""

    def test_it_builds_and_needs_about_half_the_plastic(self):
        from make_test_kit import KIT
        kit = build_parts(KIT)
        assert all(s.val().isValid() and len(s.solids().vals()) == 1 for s in kit.values())
        def volume(p, parts):
            return sum(parts[CANONICAL.get(f, f)].val().Volume() * n
                       for f, n in print_list(p).items() if f != "jam_key")
        assert volume(KIT, kit) < 0.6 * volume(P, build_parts(P))

    def test_ten_drops_tell_rounded_edges_from_a_welded_seam(self):
        from make_test_kit import KIT
        rounded = _score(KIT, ROUND)
        seam = _score(KIT, Conditions(card_bottom="seam"))
        per_ten = lambda s: 10 * (s.cards - s.delivered) / s.drops
        assert per_ten(rounded) < 3
        assert per_ten(seam) > 5


class TestTriedAndRejected:
    """Ideas that looked promising and failed in simulation."""

    def test_a_second_row_of_short_blades_cannot_take_an_uneven_split(self):
        # A short blade halfway down cuts each packet wherever it happens to
        # land, so one side often gets most of it, and its lane is only half a
        # channel wide.  The lanes would need a fan hinged ~80 mm up to fit.
        two_stage = replace(replace(P, **V9_BLADES), n_channels=32, channel_w=2.6, blade_t=0.4, sub_blade_z=-80.0)
        assert _drops(two_stage, seeds=(1,))[0].delivered < 80

    def test_tilting_the_bin_floors_back_does_not_gather_the_cards(self):
        # Cards land standing in their own lanes and friction holds them there.
        import numpy as np

        def spread(p):
            rig = physics_sim.Rig(p)
            r = rig.drop(list(range(rig.n)), random.Random(1))
            w = np.array([r.final_pos[k][1] for k in r.left])
            return w.max() - w.min()
        assert spread(replace(P, bin_cant_deg=10.0)) > 0.8 * spread(P)

    def test_a_finer_comb_still_leaves_cards_even_with_the_long_film(self):
        # 4.5 mm spacing would cut 24 drops to about 22, but brings stray cards back.
        finer = _score(replace(P, channel_w=3.5, n_channels=22))
        assert finer.clean <= 14

    def test_a_one_layer_blade_tip_is_too_floppy_for_a_tight_deck(self):
        nearly_solid = replace(ROUND, card_t=0.66)
        assert (_score(replace(replace(P, **V9_BLADES), tip_land=0.1), nearly_solid, drops=8).delivered_frac
                < _score(replace(P, **V9_BLADES), nearly_solid, drops=8).delivered_frac)


class TestTheLongFilm:
    """Version 9 thickened the blades from 27 mm down.  A nearly solid deck lost a card in ten."""

    def test_a_short_film_loses_cards_from_a_nearly_solid_deck_and_the_long_one_does_not(self):
        nearly_solid = replace(ROUND, card_t=0.66)
        short = _score(replace(P, **V9_BLADES), nearly_solid, drops=8)
        long = _score(P, nearly_solid, drops=8)
        assert short.delivered_frac < 0.95
        assert long.delivered_frac > 0.98

    def test_the_long_film_works_whether_the_plastic_is_half_or_twice_as_stiff(self):
        for stiffness in (1000.0, 4000.0):
            s = _score(P, replace(ROUND, card_t=0.66, blade_E=stiffness), drops=8)
            assert s.delivered_frac > 0.97

    def test_too_long_a_film_is_too_floppy(self):
        floppy = _score(replace(P, film_h=75.0, bevel_h=70.0), drops=8)
        assert floppy.clean <= 4


ROCK = (("rock", 1, 10.0), ("rock", -1, 10.0))   # tip it 1 cm onto its back feet and let it drop, then the front


class TestSleeveSeamsAndRocking:
    """A sleeve is welded shut below the card.  That thin seam behaves like a square edge."""

    def test_a_sleeve_seam_leaves_cards_on_the_blade_tips_whether_rigid_or_flexible(self):
        # A 1.5 mm flap of 0.15 mm plastic is stiff on the scale of a 2 g card:
        # modelling it as hinged polypropylene changes nothing.
        for seam in (Conditions(card_bottom="seam"), Conditions(card_bottom="seam", seam_E=1500.0)):
            assert _score(P, seam, drops=8).clean <= 3

    def test_rocking_the_machine_front_and_back_clears_them(self):
        # Lift the front 1 cm (it pivots on its back feet) and let it drop,
        # then the same at the back.  While tipped gravity leans; on landing
        # each card keeps the velocity its part of the machine had.
        rocked = _score(P, Conditions(card_bottom="seam", taps=ROCK))
        assert rocked.clean >= 15
        assert rocked.delivered_frac > 0.998

    def test_rocking_still_works_when_the_landing_is_soft(self):
        # The impact spread over 30 ms instead of instant, as on a soft table.
        soft = _score(P, Conditions(card_bottom="seam", taps=ROCK, impact_ms=30.0))
        assert soft.clean >= 11
        assert soft.delivered_frac > 0.995

    def test_dropping_it_flat_onto_the_table_does_not_help(self):
        # When it lands the cards keep falling: a downward kick, which only
        # presses a perched card harder onto its tip.
        flat = _score(P, Conditions(card_bottom="seam", taps=(("drop", 10.0), ("drop", 10.0))), drops=8)
        assert flat.clean <= 3

    def test_a_slow_tilt_without_the_landing_is_not_enough(self):
        tilted = _score(P, Conditions(card_bottom="seam", taps=(("tilt", "x", 25.0, 0.6), ("tilt", "x", -25.0, 0.6))))
        rocked = _score(P, Conditions(card_bottom="seam", taps=ROCK))
        assert tilted.clean < rocked.clean - 4

    def test_tilting_it_side_to_side_does_nothing(self):
        sideways = _score(P, Conditions(card_bottom="seam", taps=(("tilt", "w", 15.0, 0.6), ("tilt", "w", -15.0, 0.6))), drops=8)
        assert sideways.clean <= 3

    def test_a_weighted_plate_on_top_of_the_deck_does_not_help(self):
        # Meant to stop the last cards leaning; it lands on the comb with them
        # and holds them there instead.
        import numpy as np
        rig = physics_sim.Rig(P, conditions=Conditions(card_bottom="seam", follower_mass=0.08))
        assert np.mean([rig.drop(list(range(rig.n)), random.Random(s)).delivered for s in (9, 13, 17)]) < 99.5


class TestTheSinglePrintTest:
    """The same comb printed as ONE upright part, to try a full 80 to 100 card deck before building the machine."""

    @pytest.fixture(scope="class")
    def single(self):
        from single_print_test import SINGLE, as_printed, build_single
        return as_printed(build_single(SINGLE))

    def test_it_is_one_solid_that_fits_a_250_mm_printer(self, single):
        assert single.val().isValid() and len(single.solids().vals()) == 1
        bb = single.val().BoundingBox()
        assert max(bb.xlen, bb.ylen, bb.zlen) <= 250.0
        assert bb.zmin == pytest.approx(0.0, abs=1e-6)

    def test_its_blades_are_one_nozzle_line_at_the_tip_on_the_full_machines_spacing(self):
        # Standing up, a blade is a vertical wall: no thinner than one line.
        from single_print_test import SINGLE, SINGLE_04
        for p, nozzle in ((SINGLE, 0.25), (SINGLE_04, 0.4)):
            assert nozzle <= p.tip_land <= 1.1 * nozzle
            assert p.channel_w + p.blade_t == pytest.approx(P.channel_w + P.blade_t)
            assert p.n_channels == P.n_channels and p.n_cards >= 80

    def test_its_hopper_is_short_enough_to_fit_the_printer(self):
        from single_print_test import SINGLE
        assert SINGLE.hopper_h < P.hopper_h

    def test_with_a_quarter_mm_nozzle_it_behaves_like_the_full_comb(self):
        from single_print_test import SINGLE
        assert _score(SINGLE, ROUND).clean >= 14
        seam_rocked = _score(SINGLE, Conditions(card_bottom="seam", taps=ROCK))
        assert seam_rocked.clean >= 10
        assert _score(SINGLE, Conditions(card_bottom="seam"), drops=8).clean <= 2

    def test_with_a_04_mm_nozzle_the_stiffer_tips_make_it_a_harsher_test(self):
        from single_print_test import SINGLE, SINGLE_04
        assert _score(SINGLE_04, ROUND).clean < _score(SINGLE, ROUND).clean


class TestTheFollowerKeepsAHandfulUpright:
    """A handful in the wide throat leans over and wedges in the comb; a sliding paddle holds it upright."""

    def test_a_leaning_handful_jams_and_an_upright_one_does_not(self):
        # Why the follower exists: the same 12 cards, upright and leaning 15 degrees.
        from single_print_test import SINGLE_04
        def left(lean, seed):
            rig = physics_sim.Rig(SINGLE_04, n_cards=12, conditions=Conditions(lean_deg=lean))
            r = rig.drop(list(range(12)), random.Random(seed))
            return len(r.stuck) + len(r.escaped)
        assert sum(left(15.0, s) for s in (1, 3)) >= 8       # these two drops jam with a lean
        assert sum(left(0.0, s) for s in (1, 3)) <= 2       # upright: at most an odd card on a ramp

    def test_it_is_one_part_that_prints_without_supports(self):
        from single_print_test import SINGLE, follower_as_printed
        part = follower_as_printed(SINGLE)
        assert part.val().isValid() and len(part.solids().vals()) == 1
        bb = part.val().BoundingBox()
        assert bb.zlen < 30 and max(bb.xlen, bb.ylen) < 100

    def test_it_slides_from_a_full_deck_to_four_cards_without_touching_the_part(self):
        from single_print_test import SINGLE_04, build_single, follower, follower_travel
        p = SINGLE_04
        body = build_single(p)
        lo, hi = follower_travel(p)
        inset = (p.depth - p.throat) / 2
        assert (p.depth - inset) - lo >= p.deck_t          # room for the whole deck in front of it
        assert (p.depth - inset) - hi <= 4 * p.card_pitch + 1e-6
        for z in (lo, (lo + hi) / 2, hi):
            assert not body.intersect(follower(p, z)).solids().vals()

    def test_its_paddle_reaches_above_the_middle_of_the_cards(self):
        from single_print_test import FOLLOWER, SINGLE
        card_middle = max(SINGLE.tip_z(i) for i in range(SINGLE.n_channels)) + SINGLE.sleeve_h / 2
        assert FOLLOWER["top"] > card_middle and FOLLOWER["low"] < SINGLE.hopper_h


def _fits():
    import gate_loader
    return {"one": gate_loader.one_piece_fit(), "full": gate_loader.full_fit()}


@pytest.fixture(scope="module")
def machines():
    """What each fit of the loader is mounted on."""
    from single_print_test import SINGLE_04, build_single
    return {"one": {"print": build_single(SINGLE_04)},
            "full": {k: v for k, v in build_parts(P).items() if k != "hopper"}}


@pytest.mark.parametrize("name", ["one", "full"])
class TestTheGatedLoaderFits:
    """The gated loader as an object, on the one-piece print and on the 40-part machine."""

    def test_each_part_is_one_solid_that_fits_the_printer(self, name):
        import gate_loader as gl
        for part, solid in gl.parts(_fits()[name]).items():
            assert solid.val().isValid() and len(solid.solids().vals()) == 1, part
            bb = gl.as_printed(part, solid).val().BoundingBox()
            assert max(bb.xlen, bb.ylen, bb.zlen) <= 250

    def test_nothing_collides_wherever_the_gate_and_follower_are(self, name, machines):
        import gate_loader as gl
        f = _fits()[name]
        loader = gl.build_loader(f)
        gates = [gl.build_gate(f, e) for e in (f.closed, (f.closed + f.opened) / 2, f.opened)]
        followers = [gl.build_follower(f, w) for w in gl.follower_travel(f)]
        for moving in gates + followers:
            assert not loader.intersect(moving).solids().vals()
        for part in [loader] + gates + followers:
            for other, solid in machines[name].items():
                assert not part.intersect(solid).solids().vals(), other

    def test_closed_the_gate_is_the_whole_floor_and_open_it_is_clear_of_the_cards(self, name):
        f = _fits()[name]
        assert f.closed - f.reach > f.front
        assert f.opened + f.reach < f.back
        assert f.gate_half > f.machine.cx + 1.0          # its edges rest on something

    def test_it_holds_a_full_deck(self, name):
        f = _fits()[name]
        assert f.capacity >= {"one": 95, "full": 100}[name]


class TestTheGatedLoader:
    """How it behaves.  Every drop has its own sleeve thickness, deck position and pull speed.

    Compare "left", the cards left in the machine after each drop: a single
    card can be lifted out; a wedge of eight or more is a jam.
    """

    ONE = property(lambda self: _fits()["one"])
    FULL = property(lambda self: _fits()["full"])

    def test_a_handful_dropped_in_loose_jams_without_it(self):
        def left(lean, seed):
            rig = physics_sim.Rig(self.ONE.machine, n_cards=12, conditions=Conditions(lean_deg=lean, release_height=20.0))
            return len(rig.drop(list(range(12)), random.Random(seed)).stuck)
        assert max(left(lean, s) for lean in (-30.0, 30.0) for s in (1, 2, 3)) >= 8

    def test_a_handful_goes_through_clean_with_it(self):
        from gate_loader import varied_drops
        left = varied_drops(self.ONE, 12, range(40, 48))
        assert left.count(0) >= 7 and max(left) <= 2

    def test_the_full_machine_takes_a_whole_deck_clean(self):
        from gate_loader import varied_drops
        left = varied_drops(self.FULL, 100, range(100, 108))
        assert left.count(0) >= 7 and max(left) <= 1

    def test_the_one_piece_print_leaves_odd_cards_from_a_whole_deck_but_few_from_half_of_one(self):
        # Its 0.42 mm blade tips are stiffer than the machine's 0.15 mm film, so single
        # cards perch.  Measured over 24 drops: 90 cards 12 clean, worst 6; 40 cards 22 clean, worst 1.
        from gate_loader import varied_drops
        whole = varied_drops(self.ONE, 90, range(100, 108))
        half = varied_drops(self.ONE, 40, range(100, 108))
        assert sum(whole) <= 0.03 * 90 * 8
        assert half.count(0) >= 6 and max(half) <= 2

    def test_against_the_old_back_position_the_last_cards_can_wedge(self):
        # 5 mm further back they go down the end channels, whose tips are lowest.
        from gate_loader import varied_drops
        old = replace(self.ONE, back=6.55, skew_deg=0.0)
        assert max(varied_drops(old, 90, range(20, 36), speed=150.0)) >= 6

    def test_pull_it_briskly_a_slow_pull_topples_the_end_of_the_deck(self):
        from gate_loader import varied_drops
        assert max(varied_drops(self.ONE, 90, range(20, 32), speed=50.0)) >= 6


# ------------------------------------------- 10. a different machine: the shuttle
class TestTheShuttleIsPrintable:
    """The deck lies flat and a slider takes three cards at a time off the bottom (shuttle.py)."""

    @pytest.fixture(scope="class")
    def built(self):
        from shuttle import Shuttle, parts
        return Shuttle(), parts(Shuttle())

    @staticmethod
    def _overlap(a, b) -> float:
        both = a.intersect(b)
        return sum(v.Volume() for v in both.vals()) if both.vals() else 0.0

    def test_every_part_is_a_single_solid_that_fits_a_250_mm_bed(self, built):
        from shuttle import as_printed
        _, parts = built
        assert sorted(parts) == ["body", "end", "slider", "tower", "weight"]
        for name, solid in parts.items():
            box = as_printed(name, solid).val().BoundingBox()
            assert solid.solids().size() == 1 and solid.val().isValid()
            assert max(box.xlen, box.ylen, box.zlen) <= 250

    def test_the_slider_runs_free_between_its_stops_and_hits_them_at_the_end(self, built):
        # Stopping 10 mm early jams the simulated machine, so the end must be felt, not judged.
        s, parts = built
        for x in (0, 20, -20, s.stroke, -s.stroke):
            moved = parts["slider"].translate((x, 0, 0))
            for other in ("body", "end", "tower", "weight"):
                assert self._overlap(moved, parts[other]) < 0.01, (x, other)
        for x in (s.stroke + 1, -s.stroke - 1):
            assert self._overlap(parts["slider"].translate((x, 0, 0)), parts["tower"]) > 1

    def test_the_parts_do_not_run_into_each_other(self, built):
        _, parts = built
        for a, b in itertools.combinations(("body", "end", "tower", "weight"), 2):
            assert self._overlap(parts[a], parts[b]) < 0.01

    def test_the_weight_stops_above_the_slider(self, built):
        s, parts = built
        assert parts["weight"].val().BoundingBox().zmin > s.depth

    def test_the_weight_is_as_heavy_as_simulated_when_printed_solid_in_PLA(self, built):
        s, parts = built
        assert parts["weight"].val().Volume() / 1000 * 1.24 == pytest.approx(s.weight_g, rel=0.1)

    def test_one_tray_holds_the_whole_deck(self, built):
        s, _ = built
        assert s.tray_d >= 100 * 0.7

    def test_the_tray_reaches_past_the_window_so_a_card_that_coasts_on_still_lands_in_it(self, built):
        s, _ = built
        assert s.tray_out > s.stroke + s.window_x / 2


class TestTheShuttleDealsCards:
    """What it does, in the order it does it."""

    def test_a_tidy_deck_leaves_three_cards_at_a_time_and_in_order(self):
        from shuttle_sim import varied_passes
        for r in varied_passes(range(4)):
            assert r.clean
            assert set(n for _, n in r.packets[:-1]) <= {3, 4}      # packets lists (side, cards) stroke by stroke
            assert r.left == sorted(r.left) and r.right == sorted(r.right), "each tray keeps the deck's order"

    def test_handfuls_dumped_in_crooked_lie_flat_and_come_out_clean(self):
        # This is what jammed the printed comb: more than about six cards dropped in together.
        from shuttle_sim import varied_passes
        assert all(r.clean for r in varied_passes(range(4), n=24, dumped_deg=30.0))

    @pytest.mark.parametrize("sleeves", [
        dict(edge="seam"), dict(mu=0.45, mu_machine=0.6), dict(card_t_spread=0.12), dict(card_t=0.52), dict(card_t=0.72)],
        ids=["welded edge", "grippy", "uneven", "thin", "thick"])
    def test_one_slider_takes_all_sorts_of_sleeves(self, sleeves):
        from shuttle_sim import varied_passes
        assert all(r.clean for r in varied_passes(range(4), **sleeves))

    @pytest.mark.parametrize("hand", [dict(speed=100.0), dict(speed=900.0, dwell=0.0), dict(centre_err=2.0), dict(tilt_deg=8.0)],
                             ids=["slow", "fast", "misses the centre", "table off level"])
    def test_it_does_not_care_how_it_is_pushed(self, hand):
        # Unlike the gated loader, which must be pulled briskly.
        from shuttle_sim import Hand, varied_passes
        assert all(r.clean for r in varied_passes(range(4), hand=Hand(**hand)))

    def test_the_last_card_comes_out_too_though_nothing_lies_on_it(self):
        from shuttle_sim import varied_passes
        assert all(r.clean for r in varied_passes(range(8), n=4, edge="seam"))

    def test_it_forgives_a_printer_that_is_a_twentieth_of_a_millimetre_out(self):
        from shuttle import Shuttle
        from shuttle_sim import varied_passes
        for gap in (0.30, 0.40):
            assert all(r.clean for r in varied_passes(range(4), Shuttle(gap=gap), edge="seam"))


class TestWhyTheShuttleIsShapedLikeThis:
    """Each test undoes one decision and gets the jam back."""

    @staticmethod
    def _jams(change: dict, hand: dict = {}, **deck) -> int:
        from shuttle import Shuttle
        from shuttle_sim import Hand, varied_passes
        return sum(not r.clean for r in varied_passes(range(4), Shuttle(**change), Hand(**hand), **deck))

    def test_a_gap_thicker_than_a_card_drags_the_next_card_half_out(self):
        assert self._jams(dict(gap=1.0)) >= 3

    def test_a_short_window_leaves_a_welded_edge_lying_on_the_slider(self):
        assert self._jams(dict(window_x=70.0), edge="seam") >= 3

    def test_a_table_that_ends_too_soon_lets_the_packet_tip_and_wedge(self):
        assert self._jams(dict(floor_x=36.0, weight_g=0.0)) >= 3

    def test_a_short_tray_lets_a_fast_card_land_on_its_end_wall(self):
        from shuttle import Shuttle
        from shuttle_sim import Hand, varied_passes
        fast = Hand(speed=900.0, dwell=0.03)
        short = varied_passes(range(8), Shuttle(tray_out=122.5), fast)
        assert sum(r.clean for r in short) < sum(r.clean for r in varied_passes(range(8), hand=fast))

    def test_a_slow_push_onto_a_tall_pile_leaves_cards_leaning_but_a_normal_one_does_not(self):
        # A packet pushed slowly goes over the edge nose first.  With the pile 30 mm below, its nose
        # lands before its tail is off the table.  Hence deep trays, and half a second a stroke.
        assert self._jams(dict(tray_d=30.0), dict(speed=100.0)) >= 3
        assert self._jams(dict(tray_d=30.0), dict(speed=300.0)) == 0

    def test_a_stroke_cut_short_jams_hence_the_stops(self):
        assert self._jams({}, dict(short=20.0)) >= 3


class TestKnownLimits:
    """Faults that are still there.  These tests document them; they do not excuse them."""

    def test_a_deck_squeezed_nearly_solid_still_leaves_the_odd_card(self):
        nearly_solid = _score(P, replace(ROUND, card_t=0.66), drops=16)
        assert nearly_solid.delivered_frac > 0.98
        assert nearly_solid.clean < 16

    def test_square_edged_cards_perch_in_a_fair_share_of_drops(self):
        assert _score(P, FLAT, drops=8).jam_drops.get(PERCHED, 0) >= 2

    def test_perching_fades_as_the_bottom_edge_gets_rounder(self):
        # A sleeve's folded edge is about fully round (radius = half the
        # thickness) and never perches.  The machine cannot fix a square edge.
        square = _score(P, replace(FLAT, blade_steps=False), drops=16)
        rounded = _score(P, replace(FLAT, blade_steps=False, edge_radius=0.2), drops=16)
        assert rounded.clean > square.clean


# ----------------------------------------- 11. the film: one green card, from deck to tray
import numpy as np  # noqa: E402

from shuttle import Shuttle  # noqa: E402


@pytest.fixture(scope="module")
def filmed():
    """A short real run: the green card is the middle one of the third stroke."""
    import animate
    return animate.record(n=12, seed=2)


class TestTheFilmFollowsOneCard:
    """animate.py shows a recorded run of the physics; it adds slow motion, a camera and words, but no movement."""
    CARD = 7

    def test_the_card_drops_in_then_goes_out_then_falls_then_lies_still(self, filmed):
        import animate
        j = animate.journey(filmed, self.CARD)
        assert j.calls < j.drops_in < j.leaves < j.over_edge < j.lands < filmed.t[-1]
        i = np.searchsorted(filmed.t, j.drops_in)
        assert filmed.cards[i, self.CARD, 2] < Shuttle().depth            # in the window ...
        assert abs(filmed.cards[i, self.CARD, 0]) < 5                     # ... under the deck
        assert filmed.cards[-1, self.CARD, 2] < -60                       # and at last at the foot of a tray

    def test_its_place_in_the_pile_is_counted_from_the_real_ending(self, filmed):
        import animate
        j = animate.journey(filmed, self.CARD)
        end = filmed.cards[-1]
        same = [k for k in range(12) if np.sign(end[k, 0]) == np.sign(end[self.CARD, 0])]
        assert j.pile == len(same)
        assert sorted(same, key=lambda k: end[k, 2])[j.place - 1] == self.CARD
        assert j.side == ("left" if end[self.CARD, 0] < 0 else "right")

    def test_a_card_that_never_leaves_has_no_story(self, filmed):
        import animate
        from dataclasses import replace
        stays = replace(filmed, cards=np.repeat(filmed.cards[:1], len(filmed.t), axis=0))
        with pytest.raises(ValueError):
            animate.journey(stays, self.CARD)

    def test_the_shots_cover_the_run_once_in_order_and_slow_down_for_the_green_card(self, filmed):
        import animate
        shots = animate.storyboard(filmed, self.CARD)
        assert shots[0].start == filmed.t[0] and shots[-1].stop == filmed.t[-1]
        assert all(a.stop == b.start for a, b in zip(shots, shots[1:]))   # nothing left out
        slowness = {s.says: s.lasts / (s.stop - s.start) for s in shots if s.stop > s.start}
        carried = next(v for k, v in slowness.items() if "carries" in k)
        assert carried > 10 and carried == max(slowness.values())

    def test_time_never_runs_backwards_and_the_camera_never_jumps(self, filmed):
        import animate
        f = animate.frames(animate.storyboard(filmed, self.CARD))
        assert all(a["t"] <= b["t"] for a, b in zip(f, f[1:]))
        assert max(np.linalg.norm(np.subtract(a["look"], b["look"])) for a, b in zip(f, f[1:])) < 8
        assert len(f) == sum(round(s.lasts * animate.FPS) for s in animate.storyboard(filmed, self.CARD))

    def test_between_two_records_the_cards_are_between_them(self, filmed):
        import animate
        x, _, q = animate.pose_at(filmed, float(filmed.t[40]))
        assert x == pytest.approx(filmed.slider[40]) and np.allclose(q, filmed.cards[40], atol=1e-4)
        _, _, mid = animate.pose_at(filmed, float(filmed.t[40] + filmed.t[41]) / 2)
        assert np.allclose(mid[:, :3], (filmed.cards[40, :, :3] + filmed.cards[41, :, :3]) / 2, atol=1e-3)
        assert np.allclose(np.linalg.norm(mid[:, 3:], axis=1), 1)

    def test_the_green_line_is_where_the_card_has_been_and_no_further(self, filmed):
        import animate
        j = animate.journey(filmed, self.CARD)
        for t in (j.leaves, j.over_edge, j.lands):
            line = np.array(animate.path_to(filmed, self.CARD, t))
            assert np.allclose(line[0], filmed.cards[0, self.CARD, :3], atol=1e-3)
            assert np.allclose(line[-1], animate.pose_at(filmed, t)[2][self.CARD, :3], atol=2e-3)
        assert abs(line[-1][0]) > Shuttle().floor_x

    def test_a_kept_run_comes_back_the_same(self, filmed, tmp_path):
        import animate
        filmed.save(tmp_path / "run.npz")
        again = animate.Record.load(tmp_path / "run.npz")
        assert again.clean == filmed.clean and np.array_equal(again.cards, filmed.cards)

    def test_the_picture_has_every_printed_piece(self, filmed):
        import animate
        s = animate.scene(filmed, self.CARD)
        assert sorted(p["name"] for p in s["parts"]) == ["body", "end", "end2", "slider", "tower", "weight"]
        assert len(s["thick"]) == 12 and s["green"] == self.CARD


# ----------------------------------------- 12. three ideas for a faster shuttle
class TestFasterCandidates:
    """concepts.py: share the work out.  Plans first, then mixing with lists of cards, then the physics."""

    @pytest.mark.parametrize("name, stacks, cards_a_push", [("two-slot", 1, 3), ("twin", 2, 6), ("wheel", 3, 9)])
    def test_at_every_stop_all_stacks_load_while_as_many_slots_empty(self, name, stacks, cards_a_push):
        import concepts as c
        plan = next(p for p in c.CANDIDATES if p.name == name)
        for stop in plan.ends if not plan.round else (0, 60, -60, 120):
            load, drop = plan.loaded_and_dropped(stop)
            assert len(load) == len(drop) == stacks                       # so no push is wasted
            assert 3 * len(drop) == cards_a_push

    def test_todays_shuttle_wastes_every_return(self):
        import concepts as c
        assert c.NOW.loaded_and_dropped(0) == ([0], {})
        assert c.NOW.loaded_and_dropped(c.PITCH) == ([], {0: 1})

    def test_the_twins_middle_tray_is_fed_from_both_sides(self):
        import concepts as c
        slot_from = {stop: [k for k, tray in c.TWIN.loaded_and_dropped(stop)[1].items() if tray == 1] for stop in c.TWIN.ends}
        assert slot_from[c.TWIN.ends[0]] == [2] and slot_from[c.TWIN.ends[1]] == [1]     # slot 2 loads on the right, 1 on the left

    def test_every_card_is_dealt_once_and_in_threes(self):
        import random
        import concepts as c
        for plan in (c.NOW, *c.CANDIDATES):
            piles, _ = c.deal(plan, list(range(100)), random.Random(3))
            assert sorted(k for p in piles for k in p) == list(range(100))
        piles, _ = c.deal(c.TWO_SLOT, list(range(12)), random.Random(3))
        assert sorted(piles) == [[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]]

    def test_pushes_a_pass(self):
        import concepts as c
        pushes = {p.name: c.mix(p, 1, trials=60)[1] for p in (c.NOW, *c.CANDIDATES)}
        assert pushes["today"] == 67 and pushes["two-slot"] == 34
        assert 17 <= pushes["twin"] <= 18.5 and 12 <= pushes["wheel"] <= 13.5

    def test_passes_to_mix_as_the_drawing_says(self):
        import concepts as c
        for plan, says in ((c.NOW, 8), (c.TWO_SLOT, 6), (c.TWIN, 6), (c.WHEEL, 8)):
            assert abs(c.passes_to(plan, 0.105, limit=12, choose=0.2, trials=100) - says) <= 1

    def test_why_the_deck_should_be_cut_between_passes(self):
        """99 cards in exact threes: without a cut the same threes stay together for ever."""
        import concepts as c
        never, _ = c.mix(c.TWO_SLOT, 8, n=99, cut=False, trials=30)
        cut, _ = c.mix(c.TWO_SLOT, 8, n=99, cut=True, trials=30)
        assert never[-1] >= 0.6 and cut[-1] < 0.2

    @pytest.mark.parametrize("name", ["two-slot", "twin", "wheel"])
    def test_a_small_deck_comes_out_clean_in_the_physics_engine(self, name):
        import concepts as c
        plan = next(p for p in c.CANDIDATES if p.name == name)
        r = c.Rig(plan, n=24, seed=1).run()
        assert r.clean and sum(map(len, r.piles)) == 24
        assert r.peak < 10                                                # N: an easy push


# ----------------------------------------- 13. the comb dealer
from dealer import Dealer, Rig, deal, lift_comb, riffle, runs, together  # noqa: E402


class TestTheCombDealerMixes:
    """dealer.py.  Neighbours go to different slots, so one pass does what several riffles do."""

    @staticmethod
    def _passes(n, seed):
        rng, deck = random.Random(seed), list(range(100))
        for _ in range(n):
            deck = deal(deck, Dealer(), rng.random() * 2)
        return deck

    def test_every_card_comes_out_once(self):
        assert sorted(self._passes(1, 0)) == list(range(100))

    def test_how_mixing_is_measured(self):
        new = list(range(100))
        assert together(new) == 1 and runs(new) == 1                         # untouched
        assert runs(list(range(0, 100, 2)) + list(range(1, 100, 2))) == 50    # evens, then odds: many runs ...
        assert runs([x for k in range(50) for x in (k, 50 + k)]) == 2         # ... but one perfect riffle leaves only two

    def test_one_pass_parts_more_than_nine_neighbours_in_ten(self):
        assert np.mean([together(self._passes(1, s)) for s in range(100)]) < 0.07

    def test_two_passes_look_like_a_random_order(self):
        """By both measures.  Seven hand riffles do not get there."""
        random_decks = [random.Random(s).sample(range(100), 100) for s in range(200)]
        two = [self._passes(2, s) for s in range(200)]
        assert np.mean([runs(d) for d in two]) == pytest.approx(np.mean([runs(d) for d in random_decks]), abs=1)
        assert np.mean([together(d) for d in two]) == pytest.approx(np.mean([together(d) for d in random_decks]), abs=0.01)
        seven = []
        for s in range(200):
            rng, deck = random.Random(s), list(range(100))
            for _ in range(7):
                deck = riffle(deck, rng)
            seven.append(runs(deck))
        assert np.mean(seven) < 47

    def test_the_result_depends_on_where_the_comb_starts(self):
        """There is no dice in it: the same start gives the same deal.  So leave the comb where it stops, or spin it."""
        deck = list(range(100))
        assert deal(deck, Dealer(), 0.3) == deal(deck, Dealer(), 0.3)
        assert len({tuple(deal(deck, Dealer(), k / 50)) for k in range(100)}) >= 90


class TestTheCombDealersDrive:
    """One crank turns everything, so nothing can fall out of step."""

    def test_the_comb_stands_still_while_a_card_drops_in(self):
        d = Dealer()
        for card in range(3, 12):
            still = [d.comb_at(card + u) for u in np.linspace(d.comb_starts - 0.374, d.comb_starts, 9)]
            assert max(still) - min(still) < 0.01

    def test_and_moves_nearly_two_slots_before_the_next(self):
        d = Dealer()
        steps = [abs(d.comb_at(k + 1) - d.comb_at(k)) for k in range(2, 60)]
        assert max(steps) == pytest.approx(d.strokes_per_card * d.stroke, abs=0.1)
        assert d.pitch < max(steps) < 2 * d.pitch

    def test_the_comb_never_jumps(self):
        d = Dealer()
        at = [d.comb_at(t) for t in np.arange(0, 20, 0.002)]
        assert max(abs(b - a) for a, b in zip(at, at[1:])) < 0.2

    def test_every_card_meets_a_slot_and_never_an_end_wall(self):
        d = Dealer()
        at = [d.comb_at(t) for t in np.arange(0, 100, 0.01)]
        assert min(at) > d.fin and max(at) < d.width - 4

    def test_no_slot_gets_more_cards_than_it_has_room_for(self):
        """A card that comes to a full slot stays on top.  16 lie beside the mouth."""
        d = Dealer()
        room = int((d.pitch - d.mouth - d.fin / 2) / 0.58)
        fullest = []
        for k in range(40):
            order = deal(list(range(100)), d, k / 20)
            slots = [min(d.slots - 1, int((d.comb_at(c + d.lands, k / 20) + d.mouth / 2 + d.fin) // d.pitch)) for c in order]
            fullest.append(max(slots.count(s) for s in range(d.slots)))
        assert room == 16 and max(fullest) <= room

    def test_a_deck_takes_33_turns_of_the_crank(self):
        assert Dealer().crank_turns(100) == pytest.approx(33.3, abs=0.1)

    def test_the_gears_fit_between_their_shafts(self):
        from dealer_film import Train
        t = Train()
        for a, b, teeth in ((t.pick, t.idle, t.pick_teeth + t.between), (t.idle, t.exit, t.between + t.exit_teeth),
                            (t.pick, t.crank, t.crank_small + t.crank_teeth)):
            assert math.dist(a, b) == pytest.approx(t.fine * teeth / 2)
        assert math.dist(t.wheel, t.pinion) == pytest.approx(t.coarse * (t.d.gear_a + t.d.gear_b) / 2)

    def test_the_gears_turn_the_rollers_as_fast_as_the_physics_assumes(self):
        from dealer_film import Train
        t = Train()
        surface = t.pick_teeth / t.exit_teeth * t.d.exit_r / t.d.pick_r
        assert surface == pytest.approx(t.d.exit_fast, rel=0.01)

    def test_the_pin_sits_in_a_slot_of_the_wheel_while_it_turns_it(self):
        from dealer_film import Train
        t = Train()
        for u in np.linspace(t.d.comb_starts + 0.01, t.d.comb_starts + 0.6, 9):
            a = t.angles(u, 0.0)
            pin = math.radians(a["pick"] + t.pin_at)
            x, z = t.pin * math.sin(pin), t.reach + t.pin * math.cos(pin)     # seen from the wheel's shaft
            slot = (math.degrees(math.atan2(x, z)) - a["wheel"]) % (360 / t.d.geneva)
            assert slot == pytest.approx(180 / t.d.geneva, abs=0.01)

    def test_half_a_turn_of_the_pinion_is_one_stroke(self):
        from dealer_film import Train
        t = Train()
        a, b = t.angles(5.0, 0.2), t.angles(9.0, 0.2)
        half_turns = -(b["pinion"] - a["pinion"]) / 180
        assert half_turns == pytest.approx(4 * t.d.strokes_per_card)
        assert math.pi * t.pinion_r == pytest.approx(t.d.stroke)


class TestTheCombDealersShapes:
    """The display model.  Not print files: it has no bearings, screws or snap fits."""

    @pytest.fixture(scope="class")
    def built(self):
        from dealer_film import shapes
        return shapes()

    def test_every_piece_is_one_solid(self, built):
        assert all(solid.solids().size() == 1 for solid, _, _ in built.values())

    def test_the_comb_and_tray_pass_the_rest_all_along_the_stroke(self, built):
        d = Dealer()
        for left in (2.5, 60, 2.5 + d.stroke):
            for part in ("comb", "tray"):
                moved = built[part][0].translate((-left, 0, 0))
                for other in ("hopper", "base", "back"):
                    both = moved.intersect(built[other][0])
                    assert sum(v.Volume() for v in both.vals()) < 0.01, (left, part, other)

    def test_the_comb_lifts_out_of_the_tray(self, built):
        for up in (0, 30, 90):
            both = built["comb"][0].translate((0, 0, up)).intersect(built["tray"][0])
            assert sum(v.Volume() for v in both.vals()) < 0.01


class TestTheCombDealerInThePhysicsEngine:
    """Real cut-away roller, real stop-and-go.  Short decks here; full decks are in the README."""
    QUICK = dict(n=16, timestep=2e-4)

    @pytest.mark.parametrize("seed", [10, 11, 12])
    def test_cards_come_out_one_by_one_and_each_lands_in_a_slot(self, seed):
        r = Rig(seed=seed, **self.QUICK).run()
        assert r.dealt == 16 and r.singly and r.clean
        assert together(r.order) <= 0.3                                      # two cards a slot: a full deck does far better

    @pytest.mark.parametrize("change", [dict(card_t=0.63), dict(card_t=0.50), dict(mu=0.35), dict(mu=0.12), dict(rubber=0.6)],
                             ids=["thick sleeves", "thin sleeves", "grippy sleeves", "slick sleeves", "worn rubber"])
    def test_other_sleeves_and_worn_rollers(self, change):
        assert Rig(seed=5, **self.QUICK, **change).run().clean

    def test_lifting_the_comb_leaves_the_order_as_it_was(self):
        rig = Rig(seed=10, watch_every=0.01, **self.QUICK)
        r = rig.run()
        _, comb, _, cards = r.record[-1]
        _, order = lift_comb(rig, r.thick, cards, comb)
        assert order == r.order

    def test_why_there_is_a_second_pair_of_rollers(self):
        """Without it the deck pins the first card's tail, and nothing ever comes out."""
        assert Rig(seed=1, exit_roller=False, **self.QUICK).run().dealt == 0

    def test_why_the_gate_is_so_tight(self):
        """At 0.88 mm the next card creeps in behind the one being fed, and the feed falls behind."""
        late = {}
        for gate in (0.80, 0.88):
            r = Rig(Dealer(gate=gate), seed=6, mu=0.35, **self.QUICK).run()
            late[gate] = r.turns
        assert late[0.88] > late[0.80] + 3


class TestCardsThatBend:
    """A card can be cut into stiff strips joined by springs, so that it can droop, curl, or have a bent edge."""
    BENDY = dict(n=8, strips=5, timestep=1.25e-4)

    @staticmethod
    def alone(gravity=0.0, seconds=1.0, **card):
        """One card in empty space, held by its first strip.  Returns the strips' places in mm, first to last."""
        import mujoco
        rig = Rig(n=1, **card)
        xml = rig._card(0, 0.58).replace("<freejoint/>", "")
        m = mujoco.MjModel.from_xml_string(
            f'''<mujoco><compiler angle="radian"/><option timestep="1e-4" gravity="{-gravity} 0 0"/>
            <default><geom contype="0" conaffinity="0"/><default class="card"><geom/></default></default>
            <worldbody>{xml}</worldbody></mujoco>''')
        m.dof_damping[:] *= 30                                              # so that it stops swinging
        sim = mujoco.MjData(m)
        while sim.time < seconds:
            mujoco.mj_step(m, sim)
        return sim.xpos[1:] * 1000

    @pytest.mark.parametrize("across, long, wide", [(False, 67, 92), (True, 92, 67)], ids=["along the feed", "across it"])
    def test_it_droops_as_far_as_beam_theory_says(self, across, long, wide):
        n = 11
        drop = -self.alone(9.81, 1.5, strips=n, across=across)[-1][0]
        free = (long - long / n) * 1e-3 + long / n / 2 * 1e-3               # the first strip is held, its hinge gives a little
        middle_of_last = free - long / n / 2 * 1e-3
        ei, w = 8.3e-4 * wide / 92, 0.0023 * 9.81 / (long * 1e-3)
        x = middle_of_last
        theory = w * x * x * (6 * free**2 - 4 * free * x + x * x) / (24 * ei) * 1000
        assert drop == pytest.approx(theory, rel=0.05)

    @pytest.mark.parametrize("curl", [2.0, -2.0])
    def test_a_curled_cards_middle_stands_off_the_table(self, curl):
        p = self.alone(strips=11, curl=curl)
        ends, middle = (p[0] + p[-1]) / 2, p[5]
        assert abs(middle[0] - ends[0]) == pytest.approx(2.0, rel=0.2)
        assert np.sign(ends[0] - middle[0]) == np.sign(curl)                 # more than 0: the middle bows to the roller

    @pytest.mark.parametrize("bend", [dict(), dict(curl=2), dict(curl=-2), dict(curl=2, across=True), dict(bent_edge=10)],
                             ids=["flat", "bowed to the roller", "bowed away", "a gutter", "bent edges"])
    def test_bending_cards_still_come_out_one_by_one(self, bend):
        assert Rig(seed=1, **self.BENDY, **bend).run().clean

    def test_why_the_weight_is_heavier_and_presses_low(self):
        """With the first feeder a deck curled by 2 mm stood off the roller, or was held off it, and nothing came out."""
        first = dict(d=Dealer(proud=0.3, push_from=3, push_to=64, guide_to=-6), weight=0.15, nip=1)
        for curl in (2, -2):
            assert Rig(seed=1, curl=curl, **self.BENDY, **first).run().dealt == 0

    def test_why_the_exit_rollers_squeeze_with_two_newtons(self):
        """Softer, they slip on the card and the feed falls behind; harder, a nose bent back cannot push in between them."""
        turns = {nip: Rig(seed=2, bent_edge=-10, nip=nip, **self.BENDY).run().turns for nip in (1, 2, 5)}
        assert turns[2] < min(turns[1], turns[5])


WAS_NOW = {6: ("7th", "1st"), 7: ("8th", "2nd"), 8: ("9th", "3rd")}


class TestTheDealersFilm:
    """dealer_film.py: which moments it shows, and that the drawing keeps step with the physics."""

    def test_it_reads_the_combs_starting_place_from_the_run(self):
        from dealer_film import phase_of
        d, t = Dealer(), np.arange(0.01, 6, 0.01)
        run = {"t": t, "comb": np.array([d.comb_at(max(x - 0.05, 0) * 4, 1.234) for x in t])}
        assert phase_of(run) == pytest.approx(1.234, abs=0.002)

    def test_time_never_runs_backwards_within_a_part(self):
        from dealer_film import frames, storyboard
        fs = frames(storyboard(25.5, 1.8, 100, WAS_NOW))
        for kind in ("deal", "lift"):
            t = [f["t"] for f in fs if f["kind"] == kind]
            assert t == sorted(t)
        assert 45 <= len(fs) / 30 <= 70

    def test_the_story_follows_three_neighbours_and_says_where_they_went(self):
        from dealer_film import THREE, places, storyboard
        order = [k for k in range(100) if k not in THREE]
        for at, card in zip((10, 50, 90), THREE):
            order.insert(at, card)
        assert places(order) == {6: ("7th", "11th"), 7: ("8th", "51st"), 8: ("9th", "91st")}
        last = storyboard(25.5, 1.8, 100, places(order))[-1]
        assert [tag.says for tag in last.tags] == ["7th is now 11th", "8th is now 51st", "9th is now 91st"]

    def test_a_name_tag_stays_on_what_it_names(self):
        """The comb slides and the cards move, so their tags must too."""
        from dealer_film import Tag, tag_places
        card = np.array([[5.0, 0, -100, 1, 0, 0, 0]])
        tags = (Tag("gate", (1, 0, -3), 10, 20), Tag("comb", (72, 0, -90), 0, 0, "comb"), Tag("card", (0, 0, 33.5), 0, 0, 0))
        at = [p["at"] for p in tag_places(tags, card, comb=30, lift=4)]
        assert at == [[1, 0, -3], [42, 0, -86], [5, 0, -66.5]]

    def test_between_two_records_a_card_is_between_its_two_places(self):
        from dealer_film import pose_at
        cards = np.array([[[0, 0, 0, 1, 0, 0, 0]], [[10, 0, -4, -1, 0, 0, 0]]], dtype=float)     # -1: the same turn as +1
        q = pose_at(np.array([0.0, 1.0]), cards, 0.25)[0]
        assert q[:3] == pytest.approx([2.5, 0, -1]) and abs(q[3]) == pytest.approx(1)


# ----------------------------------------- 14. the ring
import ring as four                                                          # noqa: E402  (four feeders over one ring of slots)
from ring import Ring, RingRig                                               # noqa: E402


class TestTheRingMixes:
    """On paper: every card lands in the slot below it."""
    DECK = list(range(100))

    @staticmethod
    def many(passes, r=Ring(), n=400):
        return [four.shuffle(TestTheRingMixes.DECK, r, random.Random(s), passes) for s in range(n)]

    def test_nothing_is_lost(self):
        assert sorted(four.shuffle(self.DECK, Ring(), random.Random(1))) == self.DECK

    def test_every_feeder_reaches_every_slot(self):
        """Four feeders each over its own comb would leave each quarter of the deck where it was."""
        r = Ring()
        piles = [[(j, i) for i in range(25)] for j in range(4)]
        slots = four.deal(piles, r, 0, 0)
        for quarter in range(4):
            cards = [c for s in slots[quarter * 5:quarter * 5 + 5] for c in s]
            assert all(sum(c[0] == j for c in cards) >= 4 for j in range(4))

    def test_one_pass_parts_nearly_all_neighbours_but_follows_a_pattern(self):
        orders = self.many(1)
        assert np.mean([together(o) for o in orders]) < 0.01
        assert np.mean([runs(o) for o in orders]) > 80                       # nearly back to front; a random order has about 50

    def test_two_passes_look_like_chance(self):
        orders = self.many(2)
        assert np.mean([runs(o) for o in orders]) == pytest.approx(50.5, abs=1.0)
        assert np.std([runs(o) for o in orders]) == pytest.approx(2.9, abs=0.6)
        assert np.mean([together(o) for o in orders]) < 0.021                # random: 2 %

    def test_why_the_steps_are_uneven(self):
        """With even steps two passes still show the rule they follow."""
        assert abs(np.mean([runs(o) for o in self.many(2, Ring(steps=(1,)))]) - 50.5) > 10

    def test_no_slot_gets_more_cards_than_it_has_room_for(self):
        r, fullest = Ring(), 0
        for s in range(300):
            rng = random.Random(s)
            fullest = max(fullest, max(map(len, four.deal(four.cut(self.DECK, 4, rng), r, rng.randrange(20), rng.randrange(29)))))
        assert fullest * 0.58 <= r.room(r.inner)                             # it is narrowest at the hub


class TestTheRingsMotion:
    def test_it_stands_still_while_the_cards_drop_in(self):
        r = Ring()
        for turn in range(2, 12):
            at = [r.stands(turn + u) for u in np.linspace(r.starts + r.moving - 1, r.starts, 8)]
            assert max(at) - min(at) < 1e-9 and at[0] == round(at[0])        # and with a slot right under each feeder

    def test_then_moves_one_slot_or_two(self):
        r = Ring()
        steps = [round(r.stands(t + 1) - r.stands(t)) for t in range(2, 60)]
        assert set(steps) == {1, 2} and steps[:29] == steps[29:58]           # the cam comes round after 29

    def test_all_four_feeders_are_alike(self):
        """Seen from any of them, down is the same way: the ring looks the same after a quarter turn."""
        rig = RingRig()
        for j in range(4):
            P, F = rig.station(j)
            assert F.T @ np.array([0, 0, -1]) == pytest.approx([-0.5, 0, -math.cos(math.radians(30))])
            assert np.linalg.det(F) == pytest.approx(1)

    def test_a_card_falls_into_the_middle_of_a_mouth(self):
        rig = RingRig()
        r = rig.r
        P, F = rig.station(1)
        nose = P + F @ np.array([0.3, 0, -r.drop])
        x, _, z = rig.frame(math.pi / 2).T @ (nose - rig.foot(math.pi / 2))  # seen from the fin on the mouth's uphill side
        assert x == pytest.approx(-(r.fin + r.mouth) / 2) and z == pytest.approx(r.foot)


class TestTheRingInThePhysicsEngine:
    """Short decks here; full decks are in the README."""

    @pytest.mark.parametrize("seed", [0, 2])
    def test_four_at_a_time_and_every_card_lands_in_a_slot(self, seed):
        res = RingRig(n=24, seed=seed, lift=False).run()
        assert res.clean and res.seconds < 2.5

    def test_the_cards_land_where_the_paper_model_says(self):
        """So its numbers for the mixing hold for the machine.  (A card that is caught one turn late lands elsewhere.)"""
        res, rng = RingRig(n=24, seed=0, lift=False).run(), random.Random(0)
        [rng.uniform(-1, 1) for _ in range(24)]                              # the same dice as in run(): thicknesses, cuts, cam
        assert four.cut(list(range(24)), 4, rng, 0.5) == res.piles
        paper = four.deal(res.piles, Ring(), 19, rng.randrange(29))          # the mouth beside fin 0 belongs to slot 19
        assert [c for s in paper for c in s] == res.order


class TestTheRingsFilm:
    def test_its_full_speed_part_is_really_at_full_speed(self):
        from ring_film import storyboard
        shot = next(s for s in storyboard(7.6, 8.8) if "full speed" in s.says)
        assert shot.stop - shot.start == shot.lasts == 7.6

    def test_the_drawn_comb_is_the_simulated_one(self):
        from ring_film import comb
        rig = RingRig()
        tri = np.array(comb(rig))
        assert len(tri) == 20 * 2 * 12 * 3                                   # twenty fins and roofs, blocks of twelve triangles
        assert tri[:, 2].min() > 0 and tri[:, 2].max() == pytest.approx(88 * math.cos(math.radians(30)), abs=0.5)


# ----------------------------------------- 15. the row
import row as line                                                           # noqa: E402  (one deck in, one deck out)
from row import Row, RowRig                                                  # noqa: E402


class TestTheRowMixes:
    """On paper: every packet lands in its hopper and every card in the slot below it."""
    DECK = list(range(100))

    @staticmethod
    def many(passes, r=Row(), n=400):
        return [line.shuffle(TestTheRowMixes.DECK, r, random.Random(s), passes) for s in range(n)]

    def test_nothing_is_lost(self):
        assert sorted(line.shuffle(self.DECK, Row(), random.Random(1))) == self.DECK

    def test_the_slide_deals_the_deck_out_by_eighths_not_by_quarters(self):
        piles = line.split(self.DECK, Row(), random.Random(0))
        assert sorted(c for p in piles for c in p) == self.DECK
        for p in piles:                                                      # two packets from different parts of the deck, the first one in front
            assert sum(b != a + 1 for a, b in zip(p, p[1:])) == 1

    def test_why_the_slide_scrambles_them(self):
        """Loaded straight on, the top of the deck stays near the top: a row does not mix from end to end by itself."""
        def follows(r): return np.mean([np.corrcoef(o, self.DECK)[0, 1] for o in self.many(2, r, 200)])
        assert follows(Row(order=(3, 3, 2, 2, 1, 1, 0, 0))) > 0.4
        assert abs(follows(Row())) < 0.05

    def test_two_passes_look_much_like_chance(self):
        orders = self.many(2)
        assert np.mean([runs(o) for o in orders]) == pytest.approx(50.5, abs=1.0)
        assert np.mean([together(o) for o in orders]) < 0.035                # random: 2 %

    def test_the_comb_never_stands_twice_in_the_same_place(self):
        w = Row().walk()
        assert all(1 <= abs(a - b) <= 2 for a, b in zip(w, w[1:] + w[:1])) and set(w) == set(range(8))


class TestTheSlide:
    def test_it_stops_once_for_each_packet_the_uphill_one_first(self):
        assert [k for _, k in Row().stops] == [7, 6, 5, 4, 3, 2, 1, 0]

    def test_each_packet_hangs_over_its_own_hopper(self):
        r, seen = Row(), set()
        for (x, k), h in zip(r.stops, r.order):
            in_front = x + k * r.packet - h * r.apart                        # of the packet, from its hopper's gate
            assert in_front == pytest.approx(r.second if h in seen else r.enter)
            assert in_front + r.packet < r.parked                            # and clear of the weight that waits there
            seen.add(h)

    def test_it_waits_longer_before_going_back_uphill(self):
        """There the plate sweeps over the hopper it has just filled."""
        rig = RowRig()
        plan, opens, _, _ = rig.slide_plan()
        stands = [(b[0] - a[0], a[1], c[1]) for a, b, c in zip(plan[::2], plan[1::2], plan[2::2])]
        assert all(t == pytest.approx(rig.r.calm + (rig.r.clear if to > x else rig.r.dwell)) for t, x, to in stands)

    def test_the_gentlest_push_that_tips_the_deck_is_never_reached(self):
        assert Row().pull < 9.81 * math.sin(math.radians(Row().d.lean))


@pytest.fixture(scope="module")
def one_deck():
    """40 cards through the whole machine: drop, slide, deal, lift the comb, squeeze."""
    return RowRig(n=40, seed=2, watch_every=0.02).run()


class TestTheRowInThePhysicsEngine:
    """A short deck; full decks are in the README."""

    def test_one_deck_goes_in_and_splits_itself(self, one_deck):
        assert one_deck.split and [len(p) > 0 for p in one_deck.piles].count(True) == 3      # 40 cards make three packets

    def test_every_card_lands_in_a_slot(self, one_deck):
        assert one_deck.clean

    def test_with_the_comb_out_the_cards_slide_together_by_themselves(self, one_deck):
        """The tray leans, so the end wall has only the last bit to do."""
        lift, wall, comb = (np.array([rec[i] for rec in one_deck.record]) for i in (6, 7, 5))
        before, after = np.argmax(lift > 0) - 1, np.argmax(wall - comb < -0.01) - 1
        wide = [np.ptp(one_deck.record[i][8][:, 0]) for i in (before, after)]
        assert wide[0] > 150 and wide[1] < 60

    def test_one_squared_deck_comes_out(self, one_deck):
        assert one_deck.squared and one_deck.final[1] == pytest.approx(39 * 0.58, abs=1.5)

    def test_each_card_lands_where_the_paper_model_says(self, one_deck):
        """Now and then a roller slips and lets a card go a turn late.  It still lands in the slot that stands below it then."""
        res, w = one_deck, Row().walk()
        for j, pile in enumerate(res.piles):
            for k in pile:
                turn = round(res.out[k] - 0.8)
                assert res.slot[k] == w[(res.start + turn) % len(w)] + Row().gap * j


class TestTheRowsFilm:
    def test_its_full_speed_part_is_really_at_full_speed(self):
        from row_film import storyboard
        shot = next(s for s in storyboard(6.0, 13.3, 14.2, 15.4) if "full speed" in s.says)
        assert shot.stop - shot.start == pytest.approx(shot.lasts) and shot.lasts == pytest.approx(7.3)

    def test_the_drawn_comb_has_the_simulated_slots(self):
        from row_film import shapes
        r, tri = Row(), np.array(shapes()["comb"][0])
        assert np.ptp(tri[:, 0]) == pytest.approx(r.slots * r.d.pitch + r.d.fin, abs=0.1)
        assert tri[:, 2].max() == pytest.approx(r.d.comb_top)

    def test_leaning_it_makes_gravity_point_down(self):
        from row_film import upright
        a = math.radians(30)
        assert upright(30) @ np.array([-math.sin(a), 0, -math.cos(a)]) == pytest.approx([0, 0, -1])


# ------------------------------------------------------- 16. the car
from car import Car, CarRig                       # noqa: E402
from car import Hand as CarHand                   # noqa: E402
from car import roll as roll_car                  # noqa: E402
from car import shuffle as car_shuffle            # noqa: E402
from car import slots_of                          # noqa: E402


class TestTheCarOnPaper:
    """Roll it over the slots: one card for every slot it passes, on the way there and on the way back."""
    DECK = list(range(100))

    def test_it_puts_one_card_into_every_slot_it_passes_both_ways(self):
        assert slots_of(7, [0, 4, 1]) == [0, 1, 2, 3, 3, 2, 1]

    def test_a_hand_rolls_until_every_card_is_dealt(self):
        for s in range(50):
            fins = CarHand().turns(100, 10, random.Random(s))
            assert len(slots_of(100, fins)) == 100 and all(0 <= f <= 10 for f in fins)

    def test_the_wheels_count_slots_whichever_way_they_roll(self):
        g = Car()
        x, turned = roll_car(g, CarHand(), [2, 9, 1], 0.001)
        assert x[0] == pytest.approx((2 - g.home) * g.pitch, abs=0.1) and x[-1] == pytest.approx(g.pitch)
        assert turned[-1] == pytest.approx(7 + 8)
        assert turned[np.argmax(x)] == pytest.approx(7, abs=0.01)                # it turns round between two cards

    def test_a_hundred_cards_take_thirteen_seconds(self):
        x, _ = roll_car(Car(), CarHand(), CarHand().turns(100, 10, random.Random(0)), 0.001)
        assert 12 < len(x) / 1000 < 14.5

    def test_no_card_is_lost(self):
        assert sorted(car_shuffle(self.DECK, Car(), random.Random(1), 3)) == self.DECK

    def test_rolling_from_end_to_end_every_time_is_no_shuffle(self):
        """The machine has no dice of its own.  They are where you start and turn round."""
        exact = CarHand(near=0)
        assert car_shuffle(self.DECK, Car(), random.Random(1), 1, exact) == car_shuffle(self.DECK, Car(), random.Random(2), 1, exact)

    def test_two_passes_come_close_to_chance(self):
        decks = [car_shuffle(self.DECK, Car(), random.Random(s), 2) for s in range(1500)]
        assert np.mean([together(d) for d in decks]) < 0.07                # chance: 0.02
        tenth = np.zeros((10, 10))
        for d in decks:
            np.add.at(tenth, (np.array(d) // 10, np.arange(100) // 10), 1 / 1500 / 10)
        assert 0.08 < tenth.min() and tenth.max() < 0.12                          # from any tenth of the deck to any other: chance is 0.10

    def test_no_slot_gets_more_than_twenty_cards(self):
        decks = [slots_of(100, CarHand().turns(100, 10, random.Random(s))) for s in range(1000)]
        assert max(d.count(i) for d in decks for i in range(10)) <= 20

    def test_slots_and_tray_fit_a_256_mm_printer(self):
        assert Car().width + 12 < 256


@pytest.fixture(scope="module")
def rolled():
    return CarRig(n=30, seed=4).run()


class TestTheCarInThePhysicsEngine:
    """The deck is dropped in, the car rolls, the top comes off."""
    def test_every_card_comes_out_singly_and_stands_in_a_slot(self, rolled):
        assert rolled.clean

    def test_each_card_lands_in_the_slot_the_paper_model_says(self, rolled):
        assert rolled.slot == rolled.plan

    def test_with_the_top_off_they_slide_together_into_one_deck(self, rolled):
        assert rolled.one_deck
        order, aside, along, turned = rolled.final
        assert order == rolled.order

    def test_no_card_is_turned_over(self, rolled):
        assert rolled.final[3] < 45                                                # degrees, the most any card differs from the rest

    @pytest.mark.parametrize("speed", [0.1, 0.3])
    def test_it_does_not_matter_how_fast_you_roll(self, speed):
        """5 or 15 cards a second: wheels and rollers are one gear train."""
        res = CarRig(n=20, seed=1, hand=CarHand(speed=speed), upto="slots").run()
        assert res.clean and res.slot == res.plan

    def test_a_slot_can_hold_twenty_one_cards(self):
        """`filled` starts with that many in every slot: the end of a long deck, without the wait."""
        res = CarRig(n=20, seed=1, filled=21, upto="slots").run()
        assert res.clean and res.slot == res.plan

    @pytest.mark.parametrize("home", [0.0, 0.8])
    def test_it_can_be_loaded_wherever_it_stands(self, home):
        assert CarRig(n=20, seed=1, g=Car(home=home), upto="slots").run().clean

    @pytest.mark.parametrize("off", [-2, 2])
    def test_gears_and_ratchet_may_have_two_millimetres_of_play(self, off):
        assert CarRig(n=20, seed=1, g=Car(ahead=Car().ahead + off), filled=14, upto="slots").run().clean

    @pytest.mark.parametrize("sleeves", [dict(card_t=0.52), dict(card_t=0.63), dict(mu=0.35), dict(rubber=0.6)],
                             ids=["thin", "thick", "grippy", "worn rollers"])
    def test_other_sleeves(self, sleeves):
        assert CarRig(n=20, seed=2, feeder=sleeves, upto="slots").run().clean

    def test_cards_curled_by_a_millimetre_either_way(self):
        assert CarRig(n=16, seed=3, feeder=dict(strips=5, curl=1, curl_mixed=True), upto="slots").run().clean


class TestWhatTheCarTaught:
    """Each of these was wrong once."""
    @staticmethod
    def clean(**how):
        return CarRig(**{"n": 16, "seed": 1, "upto": "slots", **how}).run().clean

    def test_the_same_deck_goes_through_as_designed(self):
        assert self.clean()

    def test_without_tape_the_first_card_clings_to_the_wall_and_blocks_the_rest(self):
        assert not self.clean(g=Car(slick=0.30))

    def test_a_card_let_go_over_a_fin_is_lost(self):
        assert not self.clean(g=Car(ahead=12.0))

    def test_narrower_slots_were_too_full_at_the_end_of_a_long_deck(self):
        """Short decks went through them.  Of eight decks of a hundred, two stuck, at the 75th and the 88th card."""
        narrow = Car(pitch=20, mouth=15, ahead=0)
        assert self.clean(g=narrow, n=20) and not self.clean(g=narrow, n=20, filled=14)
        assert self.clean(n=20, filled=14)                                         # as designed

    def test_a_wide_gate_lets_two_cards_in_at_once(self):
        """At 0.8 mm the second card stands on an edge a tenth of a millimetre deep, and quick rolling shakes it off."""
        fast = dict(n=24, seed=3, hand=CarHand(speed=0.3))
        assert not self.clean(g=Car(gate=0.8), **fast)
        assert self.clean(**fast)


class TestTheCarsFilm:
    def test_its_full_speed_part_is_really_at_full_speed(self):
        from car_film import storyboard
        shot = next(s for s in storyboard(0.5, 12.3, 14.4) if "full speed" in s.says)
        assert shot.stop - shot.start == pytest.approx(shot.lasts) and "12 seconds" in shot.says

    def test_the_drawn_slots_are_the_simulated_ones(self):
        from car_film import shapes
        g, tri = Car(), np.array(shapes()["tray"][0])
        assert np.ptp(tri[:, 0]) == pytest.approx(g.width + 12)
        assert tri[:, 2].min() == pytest.approx(g.floor - 3)

    def test_its_wheels_roll_without_slipping(self):
        from car_film import WHEEL, placed
        now = dict(turned=0, weight=0, top=0)
        turn = lambda x: math.atan2(placed(Car(), {**now, "car": x}, 0)["wheel0"][1][0, 2], placed(Car(), {**now, "car": x}, 0)["wheel0"][1][0, 0])
        assert (turn(5.0) - turn(0.0)) * WHEEL == pytest.approx(5.0)


# ------------------------------------------------------- 17. the car, version 2
from car2 import Car2, CarRig2, Drive, Hand2      # noqa: E402
from car2 import dealt as dealt2                  # noqa: E402
from car2 import shuffle as car2_shuffle          # noqa: E402


class TestTheSecondCarOnPaper:
    """Two pinions on one shaft.  Each pushes the roller forwards only, and catches it at one place in each turn."""
    G, DECK = Car2(), list(range(100))

    def test_a_pinion_makes_one_turn_for_each_slot(self):
        assert 2 * math.pi * self.G.pinion == pytest.approx(self.G.pitch)

    def test_it_puts_one_card_into_every_slot_it_passes_both_ways(self):
        lo, hi = self.G.ends
        assert dealt2(self.G, iter([hi, lo, hi]), 23)[0] == [*range(10), *range(8, -1, -1), 1, 2, 3, 4]

    def test_turning_round_in_the_middle_of_a_card_loses_nothing(self):
        """The card half way out is finished by the other pinion, in the same slot or in the next one."""
        lo, hi = self.G.ends
        for x in range(90, 114, 2):
            slots, _ = dealt2(self.G, iter([x, lo, hi]), 12)
            assert all(abs(a - b) <= 1 for a, b in zip(slots, slots[1:]))

    def test_a_card_that_has_to_wait_keeps_its_foot_above_the_slots(self):
        """That is what sets the room between the car and the slots."""
        g = self.G
        assert g.fast * g.back / 2 == pytest.approx(-g.top - g.spare) and g.spare > 0

    def test_roller_and_slots_cannot_fall_out_of_step(self):
        """After a thousand wild strokes the roller still starts on a card exactly where it should."""
        g, rng = self.G, random.Random(1)
        d = Drive(g, g.rack, g.parked)
        for _ in range(1000):
            d.roll(rng.uniform(*g.ends))
        for x in g.ends:
            d.roll(x)
        late = (d.turned - (g.ends[1] - g.ahead) / g.pitch) % 1.0
        assert min(late, 1 - late) < 1e-6

    def test_parked_the_roller_is_at_rest_between_two_cards(self):
        """Wherever the last deck ended: or the first card of the next one would get only half a push."""
        g, rng = self.G, random.Random(4)
        for _ in range(50):
            d = Drive(g, g.rack, g.parked)
            for _ in range(5):
                d.roll(rng.uniform(*g.ends))
            d.roll(g.ends[1])
            d.roll(g.home)
            assert d.turned % 1.0 == pytest.approx(g.parked)
        assert g.trip[1] < g.parked < 1.0

    def test_the_roller_never_stops_while_it_lets_go_of_a_card(self):
        """The cam throws it on, wherever the car turns round."""
        g, rng = self.G, random.Random(3)
        d = Drive(g, g.rack, g.parked)
        for _ in range(500):
            d.roll(rng.uniform(*g.ends))
            assert not g.trip[0] + 1e-6 < d.turned % 1.0 < g.trip[1] - 1e-6

    def test_the_cam_throws_the_rubber_clear_of_the_card(self):
        """Its edge has to be a thick card farther from the deck than the wall is."""
        g = self.G
        edge = g.roller * (1 - math.cos(2 * math.pi * g.snap[1]))
        assert edge > g.proud + 0.66 + 1.0

    def test_the_roller_never_goes_backwards(self):
        g, rng, was = self.G, random.Random(2), 0.0
        d = Drive(g, g.rack, g.parked)
        for _ in range(200):
            d.roll(rng.uniform(*g.ends))
            assert d.turned >= was
            was = d.turned

    def test_no_card_is_lost(self):
        assert sorted(car2_shuffle(self.DECK, self.G, random.Random(1), 3)) == self.DECK

    def test_pushing_it_from_end_to_end_every_time_is_no_shuffle(self):
        exact = Hand2(near=0)
        assert car2_shuffle(self.DECK, self.G, random.Random(1), 1, exact) == car2_shuffle(self.DECK, self.G, random.Random(2), 1, exact)

    def test_the_front_card_stays_in_front_unless_the_deck_is_turned_round_between_two_passes(self):
        """The car always starts at the low end, so that card always goes into the first slot."""
        front = lambda turn: [car2_shuffle(self.DECK, self.G, random.Random(s), 2, turn=turn)[0] for s in range(1000)]
        assert set(front(False)) == {0}
        kept = front(True)
        assert max(kept.count(c) for c in set(kept)) < 90                          # of 1000: chance would be about 20

    def test_two_passes_come_close_to_chance(self):
        decks = [car2_shuffle(self.DECK, self.G, random.Random(s), 2) for s in range(1500)]
        assert np.mean([together(d) for d in decks]) < 0.04                        # chance: 0.02
        tenth = np.zeros((10, 10))
        for d in decks:
            np.add.at(tenth, (np.array(d) // 10, np.arange(100) // 10), 1 / 1500 / 10)
        assert 0.07 < tenth.min() and tenth.max() < 0.14                           # chance: 0.10

    def test_a_slot_seldom_gets_more_than_eighteen_cards(self):
        decks = [dealt2(self.G, Hand2().turns(self.G, random.Random(s)), 100)[0] for s in range(1000)]
        most = [max(d.count(i) for i in range(10)) for d in decks]
        assert np.mean(np.array(most) > 18) < 0.03 and max(most) <= 21


@pytest.fixture(scope="module")
def parts2():
    from car2_film import solids
    return {k: v[0] for k, v in solids().items()}


def collisions(g, parts, car, placed=None) -> list:
    """The pairs of parts that share some room when the car is there (a place in mm, or a word)."""
    import car2_film
    placed = placed or car2_film.placed
    x = {"parked": g.home, "at the first tooth": g.rack + 0.7}.get(car, car)
    now = dict(car=x, turned=max(g.parked, 1 + (x - g.ahead) / g.pitch), top=0, weight=max(20.0, g.home + g.bay - x), marble_x=0, marble_y=0, marble_z=0)
    at = {}
    for name, (move, turn) in placed(g, now, 0).items():
        s = parts[name]
        if turn is not None and name != "band":
            s = s.rotate((0, 0, 0), (0, 1, 0), math.degrees(math.atan2(turn[0, 2], turn[0, 0])))
        at[name] = s.translate(tuple(map(float, move)))
    one_piece, moving = {"car", "bar", "soft"}, {"car", "pick", "up", "down", "plate", "bar", "soft"}
    touching = []
    for a, b in itertools.combinations(at, 2):
        if {a, b} & moving and not {a, b} & {"band", "marble"} and not {a, b} <= one_piece:
            shared = at[a].intersect(at[b])
            if shared.vals() and shared.val().Volume() >= 0.05:
                touching.append((a, b))
    return touching


class TestTheSecondCarsParts:
    """The physics engine lets driven parts pass through each other.  So their shapes are checked here."""
    G = Car2()

    def where(self, car, turned=0.0, away=0.0):
        from car2_film import placed
        return placed(self.G, dict(car=car, turned=turned, top=0, weight=max(20.0, self.G.home + self.G.bay - car)), away)

    def test_five_parts_move(self):
        """And a rubber band.  Version 1 needs ten, and gears."""
        a, b = self.where(20.0), self.where(50.0, 1.0)
        assert {k for k in a if not np.allclose(a[k][0], b[k][0])} == {"car", "pick", "up", "down", "plate", "band"}

    def test_the_pinions_roll_opposite_ways_so_one_of_them_always_pushes(self):
        angle = lambda name, x: math.atan2(self.where(x)[name][1][0, 2], self.where(x)[name][1][0, 0])
        for name, way in (("up", 1), ("down", -1)):
            here = (angle(name, 51.0) - angle(name, 50.0) + math.pi) % (2 * math.pi) - math.pi
            assert here == pytest.approx(way / self.G.pinion)

    @pytest.mark.parametrize("car", ["parked", "at the first tooth", 13.0, 20.0, 27.0, 33.0, 111.5, 240.0])
    def test_no_part_runs_into_another(self, parts2, car):
        """It did: the roller swept through the shelf that holds a dropped deck, and it scraped the wall in front of the deck."""
        assert collisions(self.G, parts2, car) == []

    def test_the_car_is_drawn_wide_enough_for_the_cards(self, parts2):
        """Once it was drawn 26 mm too narrow, for cards standing on their short edges.  The physics had it right."""
        g, hy = self.G, self.G.d.card_y / 2
        room = {"car": _box(1, 65, -hy, hy, 0.5, 72), "tray": _box(1, g.width - 1, -hy, hy, g.floor + 0.5, g.floor + 60)}
        for name, cards in room.items():
            assert sum(v.Volume() for v in parts2[name].intersect(cards).vals()) < 0.05, name

    def test_the_shelf_fits_beside_the_roller_and_still_holds_the_cards_by_their_corners(self):
        inner = self.G.grip / 2 + 1.5
        assert self.G.d.card_y / 2 - inner > 4

    def test_it_does_not_tip_over_when_the_deck_is_dropped_in(self):
        """The deck comes down at the low end, in front of the slots.  The stand reaches out below it."""
        from car2_film import toe
        a = math.radians(self.G.lean)
        deck = (self.G.home + 30) * math.cos(a) - 33 * math.sin(a)
        assert toe(self.G) < deck - 40

    def test_the_parked_car_needs_a_catch(self):
        """The post holds the plate back, so the rubber band pushes the car uphill, harder than its weight of about 1 N pulls it down."""
        assert self.G.catch > 1.5 * CarRig2().band > 1.0

    def test_the_tray_fits_a_256_mm_printer(self):
        assert self.G.width + 12 < 256


@pytest.fixture(scope="module")
def pushed():
    return CarRig2(n=24, seed=4).run()


class TestTheSecondCarInThePhysicsEngine:
    """The deck is dropped in, the car is pushed to and fro, the top comes off."""
    @staticmethod
    def run(**how):
        return CarRig2(**{"n": 16, "seed": 1, "upto": "slots", **how}).run()

    def test_every_card_comes_out_singly_and_stands_in_the_slot_the_paper_model_says(self, pushed):
        assert pushed.clean and pushed.slot == pushed.plan

    def test_with_the_top_off_they_slide_together_into_one_deck(self, pushed):
        assert pushed.one_deck and pushed.final[0] == pushed.order

    @pytest.mark.parametrize("speed", [0.1, 0.3])
    def test_it_does_not_matter_how_fast_you_push(self, speed):
        assert self.run(hand=Hand2(speed=speed)).clean

    def test_you_may_scribble(self):
        """Twelve short strokes, turning round wherever they end: in the middle of a card, too."""
        assert self.run(turns=[60, 40, 75, 30, 90, 70, 100, 85, 140, 120, 150, 60]).clean

    @pytest.mark.parametrize("sleeves", [dict(card_t=0.52), dict(card_t=0.63), dict(mu=0.35), dict(rubber=0.6)],
                             ids=["thin", "thick", "grippy", "worn roller"])
    def test_other_sleeves_over_slots_that_are_nearly_full(self, sleeves):
        assert self.run(n=12, filled=14, feeder=sleeves).clean

    @pytest.mark.parametrize("curl, mixed", [(1, False), (-1, False), (1, True)], ids=["towards the roller", "away from it", "mixed"])
    def test_cards_curled_by_a_millimetre_usually_go_through(self, curl, mixed):
        """Not always: this is the weak point of version 2, see the README."""
        assert self.run(seed=3, filled=14, feeder=dict(strips=5, curl=curl, curl_mixed=mixed)).clean

    def test_a_stack_bowed_by_two_millimetres_does_not_feed(self):
        """A known limit.  The feet of the cards stay behind the wall, where the roller does not reach them.  Version 1 can do it."""
        assert not self.run(feeder=dict(strips=5, curl=2)).out

    @pytest.mark.parametrize("coast", [0.0, 0.2])
    def test_turning_round_anywhere_at_all(self, coast):
        """At random places, with a perfect roller and with one that runs on by a fifth of a turn each time."""
        rng, (lo, hi) = random.Random(4), Car2().ends
        turns = [x for _ in range(5) for x in (rng.uniform(90, hi), rng.uniform(lo, 80))]
        assert self.run(n=22, seed=4, filled=7, turns=turns, roller=dict(coast=coast)).clean


class TestWhatTheSecondCarTaught:
    """Each of these was wrong once."""
    clean = staticmethod(lambda **how: TestTheSecondCarInThePhysicsEngine.run(**how).clean)

    @staticmethod
    def just_let_go(g, late):
        """Turn round at the top again and again, always when the roller has turned `late` mm (of the car's way) past the end of the rubber."""
        top, low = g.ahead + g.part * g.pitch + late, g.ahead + 2.2
        return [x for a, b in zip((5, 7, 4, 8, 6, 7), (1, 2, 0, 3, 1, 2)) for x in (a * g.pitch + top, b * g.pitch + low)]

    def test_turning_round_just_as_a_card_is_let_go_laid_it_across_a_fin(self):
        """It fell from rest while the car was off already.  One millimetre earlier or later nothing happened: only decks of
        a hundred with a lot of luck showed it.  Now the cam never lets the roller stop there."""
        without = Car2(snap=(0.0, 0.0))
        trap = dict(n=20, filled=7)
        assert not all(self.clean(g=without, turns=self.just_let_go(without, late), **trap) for late in (0.7, 1.0))
        assert all(self.clean(turns=self.just_let_go(Car2(), late), **trap) for late in (-0.6, 0.0, 0.7, 1.0))

    def test_the_plate_has_to_press_until_the_last_card_is_out(self):
        """It stopped 0.3 mm too early.  Turn round when the last card has just begun, and that card has to wait: nothing held it."""
        class TooEarly(CarRig2):
            STOP = 0.3
        g = Car2()
        for late in (1.0, 5.0):
            last = dict(n=5, seed=1, upto="slots", turns=[g.ahead + 4 * g.pitch + late, 20.0])
            assert not TooEarly(**last).run().clean and CarRig2(**last).run().clean

    def test_the_roller_must_not_be_dragged_back(self):
        """The tongue of the pinion that goes backwards drags on it: the finger on the cam has to hold it."""
        scribble = [60, 40, 75, 30, 90, 70, 100, 85, 140, 120, 150, 60]
        assert not self.clean(turns=scribble, roller=dict(sticks=True))

    def test_the_plate_has_to_be_as_tall_as_the_deck(self):
        """The roller pushes at the foot of the deck.  Held only at its middle, the deck tips over."""
        curled = dict(n=7, feeder=dict(strips=5, curl=1))
        assert not self.clean(press=(20.0, 46.0), **curled) and self.clean(**curled)

    def test_in_the_middle_of_the_mouth_cards_caught_on_the_stack_in_a_full_slot(self):
        full = dict(n=12, filled=18)
        assert not all(self.clean(seed=s, g=Car2(clear=0.0), **full) for s in (3, 4))
        assert all(self.clean(seed=s, **full) for s in (3, 4))


class TestTheSecondCarsFilm:
    def run(self):
        t = np.linspace(0, 16, 1601)
        return dict(t=t, car=np.interp(t, [0, 0.5, 2, 3.5, 14], [-66, -66, 200, 20, 230]))

    def test_its_full_speed_part_is_really_at_full_speed(self):
        from car2_film import storyboard
        shot = next(s for s in storyboard(self.run()) if "full speed" in s.says)
        assert shot.stop - shot.start == pytest.approx(shot.lasts, abs=0.05)

    def test_the_way_back_is_shown_from_the_moment_the_car_turns_round(self):
        from car2_film import storyboard
        shot = next(s for s in storyboard(self.run()) if "Downhill" in s.says)
        assert shot.start < 2.0 < shot.stop

    def test_the_captions_fit_the_picture(self):
        from car2_film import storyboard
        assert all(len(s.says) < 78 for s in storyboard(self.run()))


# ------------------------------------------------------- 18. the car, version 3
from car3 import Car3, CarRig3, Hand3             # noqa: E402


def seconds(g, hand, cards=100) -> float:
    """How long the car is pushed until the last card is out, on average."""
    from car2 import roll as roll2
    ways = [dealt2(g, hand.turns(g, random.Random(s)), cards)[1] for s in range(20)]
    return float(np.mean([len(roll2(g, hand, at, 1e-3)[0]) / 1000 for at in ways]))


class TestTheThirdCarOnPaper:
    """Version 2 was too slow.  Same parts, but two cards for each round of the roller, and a slot every 16 mm."""
    G, DECK = Car3(), list(range(100))

    def test_a_deck_takes_less_than_five_seconds(self):
        assert seconds(self.G, Hand3()) < 5.0
        assert seconds(Car2(), Hand2()) > 3 * seconds(self.G, Hand3())

    def test_only_part_of_that_is_the_quicker_hand(self):
        """With the same hand, too, it is much faster than version 2."""
        hand = Hand2(speed=0.4, pull=6.0)
        assert seconds(self.G, replace(hand, near=4.5)) < 0.75 * seconds(Car2(), hand)

    def test_a_pinion_makes_half_a_turn_for_each_slot(self):
        """So it is bigger than that of version 2, though the slots are closer together."""
        assert math.pi * self.G.pinion == pytest.approx(self.G.pitch)
        assert self.G.pinion > 1.3 * Car2().pinion

    def test_the_roller_no_longer_idles_for_most_of_its_round(self):
        assert Car2().part < 0.41 and self.G.part > 0.49

    def test_the_roller_rests_between_two_cards_when_the_car_is_parked(self):
        g, rng = self.G, random.Random(4)
        for _ in range(50):
            d = Drive(g, g.rack, g.parked)
            for x in [*(rng.uniform(*g.ends) for _ in range(5)), g.ends[1], g.home]:
                d.roll(x)
            assert d.turned % 1.0 == pytest.approx(g.parked)
        assert g.trip[1] < g.parked < 1.0

    def test_a_card_that_has_to_wait_keeps_its_foot_above_the_slots(self):
        assert self.G.fast * self.G.back / 2 < -self.G.top

    def test_the_lowest_slot_gets_no_cards_of_its_own(self):
        """It is there for a bowed card that lands a slot too low."""
        g = self.G
        used = {s for seed in range(200) for s in dealt2(g, Hand3().turns(g, random.Random(seed)), 100)[0]}
        assert used == set(range(1, g.slots))

    def test_the_roofs_cover_the_whole_stack_in_all_but_one_or_two_decks_of_a_hundred(self):
        g = self.G
        most = [max(np.bincount(dealt2(g, Hand3().turns(g, random.Random(s)), 100)[0])) for s in range(1000)]
        assert np.mean(np.array(most) > g.full()) < 0.02 and max(most) <= g.full() + 3

    def test_two_passes_come_near_to_chance(self):
        """By chance 2 % of the cards keep their neighbour.  After one pass 5 %, but those are easy to guess."""
        decks = [car2_shuffle(self.DECK, self.G, random.Random(s), 2, Hand3()) for s in range(1500)]
        assert np.mean([together(d) for d in decks]) < 0.06
        tenth, after = np.zeros((10, 10)), np.zeros((100, 100))
        for d in decks:
            np.add.at(tenth, (np.array(d) // 10, np.arange(100) // 10), 1 / 1500 / 10)
            np.add.at(after, (d[:-1], d[1:]), 1 / 1500)
        assert 0.07 < tenth.min() and tenth.max() < 0.14                           # chance: 0.10
        assert after.max(1).mean() < 0.045                                         # the likeliest card after another: chance 0.018


@pytest.fixture(scope="module")
def parts3():
    from car3_film import solids
    return {k: v[0] for k, v in solids().items()}


class TestTheThirdCarsParts:
    """Their shapes are those of version 2, with other sizes."""
    G = Car3()

    def test_there_are_still_five_moving_parts(self):
        from car3_film import placed
        a, b = (placed(self.G, dict(car=x, turned=x / 16, top=0, weight=20.0 + x / 10), 0) for x in (30.0, 50.0))
        assert {k for k in a if not np.allclose(a[k][0], b[k][0])} == {"car", "pick", "up", "down", "plate", "band"}

    @pytest.mark.parametrize("car", ["parked", "at the first tooth", 30.0, 37.0, 43.0, 49.0, 111.5, 240.0])
    def test_no_part_runs_into_another(self, parts3, car):
        """The bigger roller scraped the foot of the wall in front of the deck, which now ends higher.  The physics did not notice."""
        assert collisions(self.G, parts3, car) == []

    def test_the_tray_still_fits_a_256_mm_printer(self):
        assert self.G.width + 12 < 256


@pytest.fixture(scope="module")
def scrubbed():
    return CarRig3(n=30, seed=4).run()


class TestTheThirdCarInThePhysicsEngine:
    @staticmethod
    def run(n=24, **how):
        """A small deck, in a bay that is no bigger than it needs."""
        g = replace(how.pop("g", Car3()), bay=0.63 * n + 4)
        return CarRig3(**{"g": g, "n": n, "seed": 1, "upto": "slots", **how}).run()

    def test_every_card_comes_out_singly_and_stands_in_the_slot_the_paper_model_says(self, scrubbed):
        assert scrubbed.clean and scrubbed.slot == scrubbed.plan

    def test_with_the_top_off_they_slide_together_into_one_deck(self, scrubbed):
        assert scrubbed.one_deck and scrubbed.final[0] == scrubbed.order

    @pytest.mark.parametrize("speed", [0.15, 0.3, 0.65])
    def test_from_a_gentle_push_to_a_hasty_one(self, speed):
        assert self.run(filled=6, hand=Hand3(speed=speed)).clean

    @pytest.mark.parametrize("sleeves", [{}, dict(card_t=0.52), dict(card_t=0.63), dict(mu=0.35), dict(mu=0.15), dict(rubber=0.6)],
                             ids=["normal", "thin", "thick", "grippy", "slick", "worn roller"])
    def test_other_sleeves_over_slots_that_are_nearly_full(self, sleeves):
        """In smaller steps of time than usual: with the usual ones the calculation for the grippy sleeves broke down."""
        assert self.run(filled=11, feeder=sleeves, timestep=6.25e-5).clean

    @pytest.mark.parametrize("late", [0.0, 4.0, 8.0, 12.0])
    def test_you_may_turn_round_anywhere(self, late):
        """Eight times at each end, always at the same place of a slot, with thick cards."""
        assert self.run(filled=5, feeder=dict(card_t=0.63), turns=[128 + late, 48 + late] * 8).clean

    @pytest.mark.parametrize("curl, mixed", [(1, False), (-1, False), (1, True)], ids=["towards the roller", "away from it", "mixed"])
    def test_bowed_cards_are_the_weak_spot_that_is_left(self, curl, mixed):
        """Bowed by a millimetre, and pushed gently, at 0.3 m/s.  Of 252 such cards 7 came late, got stuck or went into a wrong slot; at full speed 15."""
        decks = [self.run(n=14, seed=s, filled=6, hand=Hand3(speed=0.3), feeder=dict(strips=5, curl=curl, curl_mixed=mixed)) for s in (1, 2, 3, 4)]
        assert sum(len(d.missed) for d in decks) <= 5                              # of 56

    def test_with_a_worn_roller_only_the_last_card_may_need_another_stroke(self):
        """It has only the light plate behind it, not a deck.  With a good roller it needs none."""
        tiny = [dict(n=3 + s % 5, seed=s, filled=5) for s in range(45, 60)]
        assert all(self.run(**deck).clean for deck in tiny)
        worn = [self.run(**deck, feeder=dict(rubber=0.6)) for deck in tiny]
        assert all(d.missed in ([], [d.n - 1]) and len(d.out) == d.n for d in worn)
        assert 0 < sum(bool(d.missed) for d in worn) < 5


class TestWhatTheThirdCarTaught:
    """Each of these was wrong once."""
    run = staticmethod(TestTheThirdCarInThePhysicsEngine.run)

    def test_the_motion_of_the_roller_must_not_jump(self):
        """A mistake in the model, not in the machine: when the car turned round before the cam was done, the roller jerked back
        for a ten-thousandth of a second, and the whole deck flew off the wall."""
        for seed in range(10):
            _, _, turned = CarRig3(n=100, seed=seed).drive(random.Random(seed), 1.25e-4)
            step = np.diff(turned)
            assert step.min() > -1e-9 and step.max() < 0.02

    def test_a_short_roof_let_cards_come_down_on_the_stack(self):
        """With the mouth and roof of version 2, made smaller in proportion."""
        short = Car3(mouth=9.5, roof=18.0)
        assert not all(self.run(g=short, filled=11, seed=s).clean for s in (1, 2, 3))

    @pytest.mark.parametrize("sleeve", [0.52, 0.58, 0.63], ids=["thin", "normal", "thick"])
    def test_when_the_deck_is_dropped_only_one_card_fits_into_the_gate(self, sleeve):
        """While the roller rests, the gate is wider by as much as the wall stands behind the rubber.  With 0.4 mm, as in version 2, the second
        card had next to no floor under its foot.  Sometimes the foot slipped in beside the first card, and the roller threw the whole deck
        over: 6 small decks of 96.  With 0.3 mm none of 96."""
        def floor_under_the_second_card(g):
            return 2 * sleeve - (g.gate + g.proud)
        assert floor_under_the_second_card(Car3()) > 0.12
        assert floor_under_the_second_card(Car3(proud=0.4)) < floor_under_the_second_card(Car3()) - 0.09
        for seed in range(4):
            assert self.run(n=16, seed=seed, filled=4, feeder=dict(card_t=sleeve)).clean

    @staticmethod
    def drift(rubber):
        """How much earlier (in turns of the roller) the 15th to 19th card leave than the first four.  Pushed slowly, as nothing slips then."""
        res = CarRig3(g=Car3(rubber=rubber, bay=27.0), n=36, seed=1, upto="slots", hand=Hand3(speed=0.15)).run()
        left = [res.out[k][0] - k for k in range(19)]
        return np.mean(left[:4]) - np.mean(left[14:])

    def test_with_a_long_rubber_each_card_left_a_little_earlier_until_two_came_at_once(self):
        """What is left of the rubber when a card is out begins to push the next card.  That one leaves earlier, and even more is left for the
        one after it.  70 mm seemed fine in 20 decks, and in the next 20 it ruined three."""
        g = Car3()
        way_out = g.d.card_z - g.axle                                              # then the card has left the roller
        assert g.rubber < way_out + 4 < 70
        assert abs(self.drift(g.rubber)) < 0.05
        assert self.drift(70.0) > 0.5

    def test_a_card_that_comes_down_askew_must_find_its_slot(self):
        """Thin sleeves, pushed slowly: now and then a card goes down two degrees askew, and its corner stood on the side wall of the slots.
        Half of such decks jammed.  Now those walls lean outward at the top.  This is the start of a deck whose third card did it."""
        class FirstTurns(CarRig3):
            def drive(self, rng, dt):
                plan, path, turned = super().drive(rng, dt)
                end = int(np.argmax(turned > 4.9))
                return plan, path[:end], turned[:end]

        def on_time(g):
            out = FirstTurns(g=g, n=100, seed=24, upto="slots", feeder=dict(card_t=0.52), hand=Hand3(speed=0.15)).run().out
            return [k for k in range(4) if k in out and out[k][0] < k + 2]
        assert on_time(Car3()) == [0, 1, 2, 3]
        assert 2 not in on_time(Car3(flare=(0, 0)))


class TestTheThirdCarsFilm:
    def run(self):
        t = np.linspace(0, 7.5, 1601)
        return dict(t=t, car=np.interp(t, [0, 0.5, 1.2, 1.8, 5.4], [-75, -75, 200, 40, 230]))

    def test_everything_from_the_first_push_to_the_finished_deck_is_at_full_speed_without_a_cut(self):
        from car3_film import storyboard
        a, b = [s for s in storyboard(self.run()) if "full speed" in s.says.lower()]
        assert a.stop == b.start and all(s.stop - s.start == pytest.approx(s.lasts) for s in (a, b))

    def test_the_way_back_is_shown_from_the_moment_the_car_turns_round(self):
        from car3_film import storyboard
        shot = next(s for s in storyboard(self.run()) if "Pull back" in s.says)
        assert shot.start < 1.2 < shot.stop

    def test_the_captions_fit_the_picture(self):
        from car3_film import storyboard
        assert all(len(s.says) < 80 for s in storyboard(self.run()))


# ------------------------------------------------------- 19. the same starting order again and again
import randomness                                                                   # noqa: E402
from randomness import BY_CHANCE, Habit, alike, chance, front_guess, of_a_kind, session, shared   # noqa: E402


class TestHowAlikeTwoShufflesAre:
    """The yardstick: of the 99 pairs of neighbours in one deck, how many are neighbours in the other?"""

    def test_the_same_deck_shares_all_of_them(self):
        assert shared(list(range(100)), list(range(100))) == 99

    def test_neither_a_cut_nor_turning_the_deck_round_can_hide_that_two_decks_are_alike(self):
        deck = chance(1)
        assert shared(deck, deck[::-1]) == 99
        assert shared(deck, deck[30:] + deck[:30]) == 98

    def test_two_random_decks_share_two(self):
        assert alike([chance(s) for s in range(4000)]) == pytest.approx(BY_CHANCE, abs=0.15)


class TestTheSameStartAgainAndAgain:
    """"It looks like it will come up with a very similar shuffle each time."  Every shuffle here starts from the same order."""

    @staticmethod
    def decks(passes, wobble, cuts, many=600):
        return [session(s, passes, wobble, cuts) for s in range(many)]

    def test_true_for_a_hand_that_always_turns_round_at_the_same_place(self):
        """The machine itself adds no chance at all.  However many passes, it is the very same deck."""
        for passes in (1, 2, 3):
            assert len({tuple(d) for d in self.decks(passes, 0.0, cuts=False, many=20)}) == 1

    def test_true_for_a_single_pass(self):
        """The front card always stays in front, and the decks share four times as many neighbours as by chance, though the hand varies by 1 cm."""
        decks = self.decks(1, 10.0, cuts=False)
        assert front_guess(decks) == 1.0
        assert alike(decks) > 4 * BY_CHANCE

    def test_wrong_for_two_passes_with_a_hand_that_varies_by_a_centimetre(self):
        assert alike(self.decks(2, 10.0, cuts=False)) < 3.0

    def test_a_cut_before_each_pass_helps_even_a_hand_like_clockwork(self):
        """Two passes come near to chance, and three can not be told from it."""
        assert alike(self.decks(2, 0.0, cuts=True)) < 6.0
        assert alike(self.decks(3, 0.0, cuts=True, many=2000)) == pytest.approx(BY_CHANCE, abs=0.6)

    def test_then_nobody_can_guess_the_front_card(self):
        by_chance = front_guess([chance(s) for s in range(600)])
        for wobble in (0.0, 10.0):
            assert front_guess(self.decks(3, wobble, cuts=True)) < by_chance + 0.02

    def test_and_cards_of_a_kind_that_lay_together_are_spread_like_by_chance(self):
        """40 of 100: four in the first ten, give or take one and a half."""
        for wobble in (0.0, 10.0):
            mean, sd = of_a_kind(self.decks(3, wobble, cuts=True))
            assert mean == pytest.approx(4.0, abs=0.35) and sd == pytest.approx(1.5, abs=0.4)

    def test_without_a_cut_two_passes_still_favour_some_cards(self):
        mean, _ = of_a_kind(self.decks(2, 10.0, cuts=False))
        assert mean < 3.5

    def test_the_physics_engine_deals_the_order_that_this_study_reckons_with(self):
        """On paper a deck follows from the slots alone: slot by slot, and in each slot in the order in which the cards came."""
        run = CarRig3(g=replace(Car3(), bay=20.0), n=24, seed=5, upto="slots", hand=Habit(wobble=10.0)).run()
        assert run.clean and run.order == sorted(range(24), key=lambda card: run.plan[card])


class TestTheStudy:
    def test_it_covers_every_way_and_every_hand_and_makes_a_table_and_a_picture(self, tmp_path):
        found = randomness.study(many=4)
        assert set(found) == {(None, 0.0)} | {(way, w) for way in randomness.WAYS for w in randomness.WOBBLES}
        assert "| 0 mm | 2 x, no cut | 99.0 | 100% |" in randomness.table(found)
        randomness.picture(found, str(tmp_path / "out.png"))
        assert (tmp_path / "out.png").stat().st_size > 50_000


# ------------------------------------------------------- 20. the car, version 4
from car4 import Car4, CarRig4, split                                               # noqa: E402
from marble import MarbleBox, MarbleRig, Push                                       # noqa: E402
from randomness import CARDS, PLACES, marble_study, recorded, with_marble           # noqa: E402


class TestTheMarbleBoxOnPaper:
    """A flat box at the upper end of the rails.  The car pushes a marble uphill in it until the marble is caught, and there the car stops.
    When the car leaves, the marble tumbles down through nails, and starts the next stroke from another place."""
    B = MarbleBox()

    def test_the_marble_fits_through_every_gap(self):
        assert min(self.B.gaps) > 2 * self.B.r + 0.6

    def test_pins_hold_it_at_its_waist_and_the_bumper_pushes_it_from_above_the_waist(self):
        """So the bumper passes over the pins, and presses the marble on to the floor instead of climbing it."""
        b = self.B
        assert b.r < b.pin_top < b.pin_top + b.under < b.lid - 0.5

    def test_it_can_neither_leave_the_box_nor_get_over_a_pin(self):
        b = self.B
        assert 0.5 < b.lid - 2 * b.r < b.r / 2 and b.lid - b.pin_top < b.r

    def test_it_can_stop_the_car_at_eight_places(self):
        places = sorted(self.B.short)
        assert len(places) == 8 and min(b - a for a, b in zip(places, places[1:])) >= 5

    def test_wherever_it_falls_it_meets_a_nail(self):
        """A free fall along the side wall always ended at the same spot."""
        b = self.B
        for y in np.arange(-b.half + b.r, b.half - b.r + 0.1, 0.25):
            assert any(abs(y - n) < b.r + b.pin for _, n in b.nails)

    def test_no_nail_stands_right_below_a_cup(self):
        """The marble came down on it the same way each time, bounced the same way, and one print of three repeated itself for ever."""
        b = self.B
        upper = [n for n in b.nails if n[0] > 20]
        assert min(abs(n[1] - c[1]) for n in upper for c in b.cups) > 4.5

    def test_no_slot_gets_more_cards_than_its_roof_can_cover(self):
        """Even if the marble were caught as early as it can be, on every stroke."""
        g = Car4()
        lo, hi = g.ends
        assert self.B.shortest == pytest.approx(80, abs=0.1)
        slots = dealt2(g, itertools.cycle([hi - self.B.shortest, lo]), 100)[0]
        assert max(np.bincount(slots)) <= g.full()


@pytest.fixture(scope="module")
def tumbles():
    """Four prints of the box, eight strokes with each, and a picture every 5 ms."""
    return [MarbleRig(seed=s, made=s).run(8, watch_every=0.005) for s in range(4)]


class TestTheMarbleInThePhysicsEngine:
    def test_it_is_always_caught_and_always_comes_down_again(self, tumbles):
        for run in tumbles:
            assert len(run.at) == len(run.rest) == 8

    def test_it_never_leaves_its_box(self, tumbles):
        b = MarbleBox()
        x, y, z = np.array([row[3:6] for run in tumbles for row in run.film]).T
        assert x.min() > b.r - 0.5 and x.max() < b.long - b.r + 0.5 and np.abs(y).max() < b.half - b.r + 0.5 and z.max() < b.lid - b.r + 0.3

    def test_it_stops_the_car_at_many_places(self, tumbles):
        places = {round(at / 5) for run in tumbles for at in run.at}
        assert len(places) >= 6

    def test_a_hair_makes_all_the_difference(self):
        """The same machine, the same start to a tenth of a millimetre, the same hand to a few thousandths.  After a few strokes nothing is alike."""
        runs = [MarbleRig(seed=s, made=1, first=PLACES[1]).run(8) for s in range(4)]
        late = [tuple(round(at / 5) for at in run.at[2:]) for run in runs]
        assert len(set(late)) == 4

    @pytest.mark.parametrize("other", [dict(hand=Push(speed=0.3, pull=3.0)), dict(hand=Push(speed=0.65, pull=8.0)), dict(hand=Push(force=15.0)),
                                       dict(bounce=0.4), dict(bounce=0.85), dict(level=2.0), dict(off=0.3), dict(box=MarbleBox(r=7.2)), dict(box=MarbleBox(r=6.8))],
                             ids=["slow hand", "fast hand", "weak hand", "dull marble", "lively marble", "table askew", "untidy print", "big marble", "small marble"])
    def test_other_hands_tables_prints_and_marbles(self, other):
        run = MarbleRig(seed=5, made=5, **other).run(6)
        assert len(run.at) == 6 and run.hop < 3 and len({round(at / 5) for at in run.at}) > 1

    def test_the_recorded_runs_are_what_the_engine_gives(self):
        """The study below lives on marble_stops.json.  (Another release of the engine may differ from the second or third stroke on.)"""
        machine, run = 3, 7
        again = MarbleRig(made=machine, seed=1000 * machine + run, first=PLACES[machine]).run(2).at
        assert [round(-at, 1) for at in again] == pytest.approx(recorded()[machine][run][:2], abs=0.5)


class TestTheMarbleAgainstTheSameStart:
    """"Yes, make the machine supply the randomness itself."  A hand like clockwork, no cut, the same machine, the same starting order, and even
    the marble always starts from the same place.  40 runs with each of 8 machines, from the physics engine; the cards follow on paper."""
    STOPS = recorded()

    def test_with_version_3_this_gives_the_very_same_deck(self):
        assert shared(session(1, 2, 0.0, False), session(2, 2, 0.0, False)) == 99

    def test_now_two_passes_come_near_to_chance_with_every_machine(self):
        found = marble_study(self.STOPS, 2)
        assert found["same"] < 3.2 and max(found["each"]) < 4.5                     # of 99.  By chance 1.98

    def test_and_three_can_not_be_told_from_it(self):
        found = marble_study(self.STOPS, 3)
        assert found["same"] == pytest.approx(BY_CHANCE, abs=0.15) and found["identical"] == 0
        mean, sd = found["kind"]
        assert mean == pytest.approx(4.0, abs=0.35) and sd == pytest.approx(1.5, abs=0.25)

    def test_one_pass_is_still_not_enough(self):
        """The front card stays in front, and a fifth of the neighbours come back."""
        found = marble_study(self.STOPS, 1)
        assert found["front"] == 1.0 and found["same"] > 10

    def test_after_two_passes_somebody_who_knows_the_machine_still_guesses_the_front_card_too_often(self):
        lucky = np.mean([front_guess([chance(40 * k + s) for s in range(40)]) for k in range(50)])
        assert marble_study(self.STOPS, 2)["front"] > 1.5 * lucky
        assert marble_study(self.STOPS, 3)["front"] < 1.4 * lucky

    def test_every_deck_is_whole_and_every_stack_fits_under_its_roof(self):
        for runs in self.STOPS:
            for run in runs[:10]:
                deck, most = with_marble(run, 2)
                assert sorted(deck) == list(range(CARDS)) and most <= Car4().full()

    def test_the_picture(self, tmp_path):
        randomness.marble_picture({p: marble_study([runs[:4] for runs in self.STOPS], p) for p in (1, 2, 3)}, str(tmp_path / "out.png"))
        assert (tmp_path / "out.png").stat().st_size > 50_000


class TestTheFourthCarOnPaper:
    def test_it_is_version_3_with_longer_rails(self):
        a, b = Car3(), Car4()
        assert (a.ends, a.home, a.pitch, a.slots, a.full()) == (b.ends, b.home, b.pitch, b.slots, b.full())
        assert b.far == pytest.approx(b.box_at + b.box.long + 5)

    def test_a_path_is_split_where_the_car_turns_round(self):
        path = np.array([0, 5, 10, 9.9, 10, 20, 15, 5, 5.1, 5, 12])
        strokes = split(path)
        assert [(a, b) for a, b, _ in strokes] == [(0, 20), (20, 5), (5, 12)]      # it trembles by 0.1 mm here and there
        assert len(np.concatenate([s for _, _, s in strokes])) == len(path) - 1

    def test_when_the_marble_is_against_the_end_wall_the_car_is_at_the_last_slot(self):
        g = Car4()
        assert g.ends[1] + g.face - g.box.travel == pytest.approx(g.box_at + g.box.long - 2 * g.box.r)


@pytest.fixture(scope="module")
def parts4():
    from car4_film import solids
    return {k: v[0] for k, v in solids().items()}


class TestTheFourthCarsParts:
    G = Car4()

    def test_one_part_more_moves_the_marble(self):
        """The bumper is one piece with the car."""
        from car4_film import placed
        a, b = (placed(self.G, dict(car=x, turned=x / 16, top=0, weight=20.0 + x / 10, marble_x=x, marble_y=0, marble_z=0), 0) for x in (30.0, 50.0))
        assert {k for k in a if not np.allclose(a[k][0], b[k][0])} == {"car", "bar", "soft", "pick", "up", "down", "plate", "band", "marble"}

    @pytest.mark.parametrize("car", ["parked", "at the first tooth", 30.0, 111.5, 160.0, 200.0, 220.0, Car4().ends[1]])
    def test_no_part_runs_into_another(self, parts4, car):
        """At its highest place the car ran into the front of the box, which now stands 15 mm farther uphill.  The physics did not notice."""
        from car4_film import placed
        assert collisions(self.G, parts4, car, placed) == []

    def test_the_parked_car_needs_a_stiffer_catch(self):
        """The band is twice as strong as in version 3, and pushes the parked car uphill."""
        assert Car4().catch >= 1.5 * CarRig4().band > Car3().catch

    def test_the_bumper_is_one_piece_with_the_car(self, parts4):
        assert parts4["car"].intersect(parts4["bar"]).val().Volume() > 50


@pytest.fixture(scope="module")
def marbled():
    return CarRig4(n=30, seed=4).run()


class TestTheFourthCarInThePhysicsEngine:
    """The marble's part is played first.  Then the cards ride along the path that the car took there, knocks and all."""

    @staticmethod
    def run(n=18, **how):
        return CarRig4(**{"n": n, "seed": 1, "upto": "slots", "strokes": 5, **how}).run()

    def test_every_card_comes_out_singly_and_stands_in_the_slot_the_paper_model_says(self, marbled):
        assert marbled.clean and marbled.slot == marbled.plan

    def test_with_the_top_off_they_slide_together_into_one_deck(self, marbled):
        assert marbled.one_deck and marbled.final[0] == marbled.order

    @pytest.mark.parametrize("hand", [Push(speed=0.3, pull=3.0), Push(speed=0.65, pull=8.0), Push(force=60.0)], ids=["slow", "fast", "strong"])
    def test_other_hands(self, hand):
        assert all(self.run(push=hand, seed=s).missed == [] for s in (1, 2))

    @pytest.mark.parametrize("sleeves", [dict(card_t=0.52), dict(card_t=0.63), dict(mu=0.35), dict(rubber=0.6)], ids=["thin", "thick", "grippy", "worn roller"])
    def test_other_sleeves(self, sleeves):
        assert all(self.run(feeder=sleeves, seed=s).missed == [] for s in (1, 2))

    def test_a_card_only_bends_when_it_is_cut_in_strips(self):
        """This class once had a test of bowed cards that forgot the strips.  It passed, with stiff cards."""
        assert Rig(curl=1.0)._card(0, 0.6) == Rig()._card(0, 0.6)
        assert Rig(curl=1.0, strips=5)._card(0, 0.6) != Rig(strips=5)._card(0, 0.6)


class TestWhatTheMarbleTaught:
    """Each of these was wrong once."""
    run = staticmethod(TestTheFourthCarInThePhysicsEngine.run)

    def test_the_marble_may_not_start_inside_a_nail(self):
        """A mistake in the model, not in the machine: the engine shot such a marble out, and that looked like chance.
        A single pass seemed to repeat 11 of 99 neighbours.  In truth it is 23."""
        with pytest.raises(ValueError, match="nail"):
            MarbleRig(first=8.0).run(1)
        assert all(MarbleBox().room(y) for y in PLACES)

    @pytest.mark.parametrize("seed", [0, 146, 204, 251, 1413])
    def test_the_roller_must_not_jump_when_the_car_is_stopped_during_a_throw(self, seed):
        """Another one: the marble stops the car at any moment, even while the cam throws the roller on.  Then the simulated roller
        jumped by a fifth of a turn at once, and threw the rest of the deck out."""
        _, _, turned = CarRig4(n=18, seed=seed).drive(random.Random(seed), 1.25e-4)
        assert np.diff(turned).min() > -1e-9 and np.diff(turned).max() < 0.013

    def test_a_stronger_band_holds_the_last_card_when_the_hand_is_hasty(self):
        """The last card has only the plate behind it.  With the band of version 3 it was sometimes pushed half-way and thrown out."""
        hasty = dict(push=Push(speed=0.65, pull=8.0))
        assert any(self.run(seed=s, band=4.0, **hasty).missed for s in (201, 206, 220))
        assert not any(self.run(seed=s, **hasty).missed for s in (201, 206, 220))


class TestTheFourthCarsFilm:
    """The film shows the whole machine first, then one shuffle from the drop to the finished deck."""

    def run(self):
        """With two cards that slide until 7.5 s."""
        t = np.linspace(0, 8.5, 1601)
        cards = np.repeat(np.minimum(t, 7.5)[:, None, None] * 100, 2, 1) * np.ones(7)
        return dict(t=t, car=np.interp(t, [0, 0.5, 1.2, 1.8, 6.4], [-75, -75, 200, 40, 230]), cards=cards)

    def shots(self):
        from car4_film import storyboard
        return storyboard(self.run())

    def on_screen(self, f, points):
        """Where the camera of picture `f` sees points of the machine: right and up, from -1 to 1.  The same sums as in ring_film.PAGE."""
        from car4 import Car4
        from row_film import upright
        U, a, e = upright(Car4().lean), math.radians(f["turn"]), math.radians(f["tip"])
        out = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        right = np.array([-math.sin(a), math.cos(a), 0])
        wide, tall = f["span"] / 2, f["span"] / 2 * 636 / 1280
        off = (np.array(points, float) - f["look"]) @ U.T
        nearer = 1 - off @ out / (tall / math.tan(math.radians(10)))
        return np.column_stack([off @ right / wide / nearer, off @ np.cross(out, right) / tall / nearer])

    @pytest.fixture
    def corners(self):
        """The corners of the boxes round the parked car, its rails, the marble's box, the tray and the stand."""
        from car4 import Car4
        from car4_film import placed, solids
        g, out = Car4(), []
        now = dict(car=g.home, turned=0.85, weight=66.0, top=0.0, marble_x=271.5, marble_y=-26.9, marble_z=-17.2)
        where = placed(g, now, 0.0)
        for name, (solid, _, _) in solids(g).items():
            if name in ("car", "rails", "box", "tray"):
                b = solid.combine().val().BoundingBox()
                out += [np.add(where[name][0], c) for c in itertools.product((b.xmin, b.xmax), (b.ymin, b.ymax), (b.zmin, b.zmax))]
            if name == "base":                                              # a wedge: its box would be much too big
                out += [v.toTuple() for v in solid.vertices().vals()]
        return out

    # what is shown, and in which order
    def test_it_begins_with_a_walk_round_the_empty_machine(self):
        from car_film import frames
        first = self.shots()[0]
        seen = [f for f in frames([first])]
        assert seen[-1]["turn"] - seen[0]["turn"] == pytest.approx(360, abs=1)
        assert all(f["above"] > 1000 for f in seen)                         # the deck is not there yet

    def test_the_whole_machine_fits_into_the_picture_while_the_camera_walks_round_it(self, corners):
        from car_film import frames
        for f in frames(self.shots()[:2])[::15]:
            assert np.abs(self.on_screen(f, corners)).max() < 0.99, f["turn"]

    def test_every_part_that_does_something_gets_its_name(self):
        said = " ".join(tag.says for tag in self.shots()[1].tags)
        assert all(word in said for word in ("Car", "Roller", "slots", "Marble", "Tray", "lifts off"))

    def test_the_names_come_one_by_one_and_stay_long_enough_to_be_read(self):
        shot = self.shots()[1]
        came = [tag.after for tag in shot.tags]
        assert came == sorted(came) and min(np.diff(came)) >= 0.5
        assert shot.lasts - came[-1] >= 2.0

    def test_a_name_travels_with_its_part(self):
        from car4_film import placed
        from car4 import Car4
        now = dict(car=0.0, turned=0.0, weight=60.0, top=0.0, marble_x=271.5, marble_y=-26.9, marble_z=-17.2)
        assert {tag.on for shot in self.shots() for tag in shot.tags} <= set(placed(Car4(), now, 0.0))

    def test_then_it_follows_the_steps_of_one_shuffle(self):
        steps = [shot.says[0] for shot in self.shots() if shot.says[0].isdigit()]
        assert steps == ["1", "2", "3", "4", "5"]

    # is it true?
    def test_the_marble_is_shown_in_slow_motion_from_the_push_until_it_lies_still_again(self):
        shot = next(s for s in self.shots() if "marble" in s.says and "slow" in s.says)
        assert shot.start < 0.9 and shot.stop > 1.5 and shot.lasts > 5 * (shot.stop - shot.start)

    def test_whatever_is_slowed_down_says_so(self):
        for s in self.shots():
            if s.stop - s.start > 0.1 and not s.above:
                slowed = s.lasts > 1.05 * (s.stop - s.start)
                assert slowed == ("slow" in s.says), s.says

    def test_one_shot_is_at_real_speed_and_says_so(self):
        shot = next(s for s in self.shots() if "real speed" in s.says)
        assert shot.stop - shot.start == pytest.approx(shot.lasts)

    # can one read it on a phone?
    def test_the_captions_are_short_enough_for_big_letters(self):
        assert all(len(s.says) <= 56 for s in self.shots())


# ------------------------------------------------------- 21. the car, version 5
import rival                                                                # noqa: E402
from car5 import DOUBLE, Car5, CarRig5                                      # noqa: E402


class TestTheFifthCarOnPaper:
    """Better than the crank machine in what one can count: the deck it takes, the sleeves it takes, how few passes it needs."""

    # the crank machine: a riffle, a few cards from each half at a time
    def test_a_riffle_keeps_the_order_within_each_half(self):
        deck = rival.cranked(1, seed=3)
        halves = [c for c in deck if c < 44], [c for c in deck if c >= 56]      # the split is at most 6 cards from the middle
        assert sorted(deck) == list(range(100)) and all(half == sorted(half) for half in halves)

    def test_and_the_more_cards_fall_at_once_the_more_of_the_old_order_is_left(self):
        left = [rival.kept([rival.cranked(3, seed=s, most=most) for s in range(60)]) for most in (1, 3, 5)]
        assert left == sorted(left) and left[2] > 2 * left[1] > 20

    # against ours
    def test_two_passes_of_ours_do_what_the_crank_does_in_four_or_more(self):
        """Counted in old neighbours that are still together.  The crank throws 1 to 3 cards at a time when it runs well, up to 5 when it does not."""
        ours = rival.kept([rival.ours(run, 2)[0] for run in rival.runs()])
        crank = {(most, p): rival.kept([rival.cranked(p, seed=s, most=most) for s in range(200)]) for most in (3, 5) for p in (4, 7)}
        assert ours < 5 and all(left > ours for left in (crank[3, 4], crank[5, 4], crank[5, 7]))

    def test_nor_do_two_shuffles_of_the_same_deck_look_alike(self):
        decks = [[rival.ours(run, 2)[0] for run in machine[:20]] for machine in recorded()]
        assert np.mean([shared(a, b) for some in decks for a, b in itertools.combinations(some, 2)]) < 4            # of 99.  By chance 2

    # the deck it takes
    @pytest.mark.parametrize("cards, machine, thick", [(100, Car5(), 0.63), (120, Car5(), 0.63), (140, Car5(), 0.63), (100, DOUBLE, 0.8)],
                             ids=["100", "120", "140", "100 double-sleeved"])
    def test_no_slot_ever_gets_more_cards_than_it_holds(self, cards, machine, thick):
        assert max(rival.ours(run, 1, cards, machine)[1] for run in rival.runs()) <= machine.full(thick)

    def test_version_4_was_too_small_for_that(self):
        assert max(rival.ours(run, 1, 140, Car4())[1] for run in rival.runs()) > Car4().full(0.63)
        assert Car5().bay >= 140 * 0.58 > Car4().bay and DOUBLE.bay >= 100 * 0.8

    @staticmethod
    def after_the_low_turn(g, below: float) -> list:
        """The slots of the cards round it, when the hand turns round so many mm below the lower end."""
        slots = dealt2(g, iter([g.ends[1], g.ends[0] - below] + [g.ends[1], g.ends[0]] * 9), 40)[0]
        lowest = min(range(12, 38), key=slots.__getitem__)
        return slots[lowest - 1:lowest + 2]

    @pytest.mark.parametrize("below", [-3.0, 0.0, 3.0, 8.0, 15.0, 40.0])
    def test_at_the_low_end_no_slot_gets_two_cards_in_a_row(self, below):
        """However far down the hand goes: the rack for the way up begins a slot later."""
        assert self.after_the_low_turn(Car5(), below) == [2, 1, 2]

    def test_in_version_4_it_did(self):
        """The second came so soon that it could land on the edge of the first, stand there, and be caught by the roller."""
        assert self.after_the_low_turn(Car4(), 5.0) == [2, 1, 1]

    def test_only_a_strip_is_swapped_for_double_sleeves(self):
        """The gap over which one card goes and two do not."""
        assert replace(DOUBLE, gate=Car5().gate) == Car5()
        assert 0.8 < DOUBLE.gate < 2 * 0.63


@pytest.fixture(scope="module")
def printed():
    from car5_print import pieces
    return pieces()


class TestTheFifthCarsParts:
    """Reshaped so that they lie flat on the bed: that saves supports and thick walls, and a third of the printing time."""
    G = Car5()

    def test_every_piece_fits_the_bed_of_a_common_printer(self, printed):
        assert {name: round(p.room) for name, p in printed.items() if p.room > 255} == {}

    def test_every_piece_is_in_one_piece_and_lies_on_the_bed(self, printed):
        for name, p in printed.items():
            low = min(v.BoundingBox().zmin for v in p.lying.vals())
            assert len(p.solid.solids().vals()) == 1 and low == pytest.approx(0, abs=1e-3), name

    @pytest.mark.parametrize("name", ["rail_near_1", "rail_far_1", "slots", "tray", "car_near", "car_floor", "stand_2"])
    def test_it_stands_on_a_broad_face(self, printed, name):
        """Not on an edge: that would need support."""
        w = printed[name].lying
        foot = sum(f.Area() for f in w.faces("<Z").vals())
        assert foot > (300 if name == "slots" else 1500)

    @pytest.mark.parametrize("car", ["parked", "at the first tooth", 30.0, 120.0, 200.0, Car5().ends[1]])
    def test_put_together_no_part_runs_into_another(self, printed, car):
        """The pinions had no hole for the shaft."""
        from car4_film import placed
        from car5_print import together
        parts = together(printed)
        assert collisions(self.G, parts, car, lambda *now: {k: v for k, v in placed(*now).items() if k in parts}) == []


def dropped(speed: float, foam: float, dull: float):
    """One card falls on the pad.  (the speed it jumps up with, how deep it sank in in mm)."""
    import mujoco
    rig = CarRig5(foam=foam, dull=dull)
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="0.00005"/><worldbody>
        <geom type="box" size=".1 .1 .015" pos="0 0 -.015" {rig.pad()}/>
        <body pos="0 0 .0461"><joint type="slide" axis="0 0 1"/><geom type="box" size=".0003 .0325 .0455" mass="0.0023"/></body></worldbody></mujoco>''')
    d = mujoco.MjData(m)
    d.qvel[0] = -speed
    up = low = 0.0
    for _ in range(1000):
        mujoco.mj_step(m, d)
        up, low = max(up, d.qvel[0]), min(low, d.qpos[0] + 0.0006)
    return up, -1000 * low


class TestThePadUnderTheSlots:
    """A card shoots down into its slot at about 3 m/s, like one dropped from half a metre."""

    def test_it_hardly_springs_back(self):
        assert dropped(3.2, CarRig5.foam, CarRig5.dull)[0] < 0.25 * 3.2

    def test_lively_foam_would(self):
        assert dropped(3.2, CarRig5.foam, 0.3)[0] > 0.4 * 3.2

    def test_the_card_sinks_in_by_about_a_millimetre_so_the_blow_is_soft(self):
        """The pad is 3 mm thick."""
        from car5_print import PAD
        assert 0.5 < dropped(3.2, CarRig5.foam, CarRig5.dull)[1] < 0.6 * PAD

    def test_the_older_versions_stay_as_they_were(self):
        assert CarRig4().pad() == "" and (CarRig4.DEEP, CarRig4.GAP, CarRig4.SIDES) == (3.0, 0.5, None)


class TestTheFifthCarInThePhysicsEngine:
    run = staticmethod(lambda n=18, **how: CarRig5(**{"n": n, "seed": 1, "upto": "slots", "strokes": 4, **how}).run())

    @pytest.mark.parametrize("sleeves", [dict(), dict(card_t=0.63), dict(mu=0.35), dict(rubber=0.6)], ids=["normal", "thick", "grippy", "worn roller"])
    def test_single_sleeves(self, sleeves):
        assert all(self.run(feeder=sleeves, seed=s).missed == [] for s in (1, 2, 3))

    @pytest.mark.parametrize("hand", [Push(speed=0.3, pull=3.0), Push(), Push(speed=0.65, pull=8.0)], ids=["gentle", "normal", "hasty"])
    def test_double_sleeves(self, hand):
        decks = [self.run(g=DOUBLE, feeder=dict(card_t=0.8), push=hand, seed=s) for s in (1, 2, 3)]
        assert all(d.missed == [] and d.singly for d in decks)

    def test_turning_round_again_and_again(self):
        """Small decks hardly ever reach the low end.  So here the racks begin eight slots higher: 40 cards, and nine turns."""
        g, up = Car5(), 8 * Car5().pitch

        class Short(Car5):
            ends = property(lambda self: (g.ends[0] + up, g.ends[1]))
            rack, rack_down = property(lambda self: g.rack + up), property(lambda self: g.rack_down + up)
            post, shelf = property(lambda self: g.post), property(lambda self: g.shelf)
        assert all(self.run(n=40, g=Short(), strokes=16, seed=s).missed == [] for s in (1, 2, 3))

    def test_bowed_cards_are_still_the_weak_spot(self):
        """Bowed by a millimetre.  They come out late, so that they go one slot further, and one in twenty is stuck or lost."""
        decks = [self.run(feeder=dict(strips=5, curl=1.0), seed=s) for s in range(7000, 7006)]
        assert sum(len(d.missed) for d in decks) <= 16                             # of 108.  These six decks are worse than most

    def test_bowed_by_half_a_millimetre_they_all_get_there(self):
        assert all(self.run(feeder=dict(strips=5, curl=0.5), seed=s).missed == [] for s in (7100, 7101, 7102))

    def test_the_slots_have_side_walls_of_their_own(self):
        """The tray's walls are low, so that one can get at the deck.  With nothing else at their sides the cards got out over them."""
        class Open(CarRig5):
            def more(self):
                return super(CarRig5, self).more()
        assert sum(len(Open(n=18, seed=s, upto="slots", strokes=4).run().missed) for s in range(7000, 7003)) > 3

    def test_on_a_floor_that_springs_back_a_hasty_hand_loses_cards(self):
        """Why the pad has to be dead.  They jump out of their slots, up into the way of the car."""
        lost = lambda dull: sum(len(self.run(push=Push(speed=0.65, pull=8.0), dull=dull, seed=s).missed) for s in range(1, 7))
        assert lost(0.3) > 0 == lost(CarRig5.dull)


class TestAFullDeckInTheFifthCar:
    """Two minutes each."""

    @pytest.mark.parametrize("how", [dict(n=120, seed=1), dict(n=100, seed=2, g=DOUBLE, feeder=dict(card_t=0.8))], ids=["120 cards", "100 double-sleeved"])
    def test_it_comes_out_as_one_deck(self, how):
        run = CarRig5(**how).run()
        assert run.clean and run.slot == run.plan
        assert run.one_deck and run.final[0] == run.order

    def test_on_a_slippery_cover_the_cards_feet_slide_away(self):
        """The slots are full already; only the lifting is played.  Too slippery and some cards end up flat, too rough and they stay an open fan."""
        from car2 import CarRig2

        class Full(CarRig5):
            drive = CarRig2.drive
        flat = lambda cover: Full(n=100, ready=True, seed=1, cover=cover).run().final[3]
        assert flat(0.22) > 45 > 25 > flat(CarRig5.cover)


# ------------------------------------------------------- 22. the wheel, version 6
import pindrum                                                              # noqa: E402
from wheel import TAU, Crank, Wheel, WheelRig, room                               # noqa: E402

BENT = dict(strips=5, curl=2.0)                                             # cards of five strips on springs, with 2 mm of bow
MIXED = dict(strips=5, curl=1.0, curl_mixed=True)                           # some one way, some the other
SLOTS = dict(upto="slots")                                                  # only until the cards are in the wheel
HIGH = dict(n=72, already=66, spare=6, pins=[j % 2 == 1 for j in range(144)] + [False] * 6)     # every second slot holds 11 cards, and each of those gets one more


class TestTheWheelOnPaper:
    """Turn the crank: the slots go by under the feeder, one card at a time falls in.  Turn it back: a flap opens below and they fall into the tray."""
    G = Wheel()

    # one card at a time
    @pytest.mark.parametrize("sleeve, gate", [(0.58, Wheel().gate), (0.63, Wheel().gate), (0.8, 1.14)], ids=["normal", "thick", "double"])
    def test_one_card_goes_through_the_gate_and_two_do_not(self, sleeve, gate):
        assert sleeve < gate < 2 * sleeve

    # no card can leave its slot
    def test_the_fins_reach_past_the_cards_edges(self):
        """The cards ride on rails that stand still, and the teeth of the fins turn beyond them: no card gets under a fin."""
        g = self.G
        assert g.rim - g.tip - g.rail > 3

    def test_no_slot_gets_more_cards_than_it_holds(self):
        """120 cards.  A slot is narrowest at the hub."""
        room, runs = TAU * self.G.hub / self.G.slots - self.G.fin, pindrum.recorded()
        most = 0
        for seed in range(100):
            rng = random.Random(seed)
            no, piles, s, left = pindrum.says_no(rng.choice(runs), rng), [0] * 12, 0, 120
            while left:
                piles[s % 12] += not no(s)
                left -= not no(s)
                s += 1
            most = max(most, *piles)
        assert most * 0.63 < room

    # the flap
    @staticmethod
    def flap(**how):
        rig = WheelRig(n=20, seed=1, **how)
        path = rig.turned(rig.plan(random.Random(1))[1])
        return path, rig.shuts(path * 360 + 11)

    def test_the_flap_is_shut_before_the_first_card_comes_to_the_bottom(self):
        """The first one falls in at 70 degrees at the earliest when the wheel begins to turn, and the flap begins at 182."""
        path, flap = self.flap()
        assert path[np.argmax(flap == 0)] * 360 < 182 - 70

    def test_it_stays_shut_as_long_as_one_turns_forward(self):
        path, flap = self.flap()
        shut = int(np.argmax(flap == 0))
        assert (flap[shut:int(np.argmax(path))] == 0).all()

    def test_turned_back_it_opens_and_falls_a_little_towards_shut_from_fin_to_fin(self):
        path, flap = self.flap()
        pouring = flap[int(np.argmax(path)) + 9000:]
        assert pouring.min() == pytest.approx(-self.G.opens) and pouring.max() < -30

    # the gate
    def test_the_gate_opens_only_for_a_slot_that_gets_a_card(self):
        u = np.arange(0, 3, 0.01)
        out = WheelRig().lifted(u, [False, True, False, False])                 # 1: the strips stand out, the gate is shut.  0: they are back
        assert out[(u > 0.6) & (u < 1.6)].max() == 0 and out[u < 0.4].min() == 1 == out[u > 1.78].min()

    def test_between_two_cards_in_a_row_the_strips_stay_back(self):
        u = np.arange(0.6, 2.6, 0.01)
        assert WheelRig().lifted(u, [False, True, True, False, False]).max() == 0


@pytest.fixture(scope="module")
def two():
    """The pins that came up when the same hand turned the drum twice.  Only the pins lay in another order."""
    path = pindrum.turned(4, seed=1)
    return [[pin for _, _, pin in pindrum.run(path, seed)[0]] for seed in (1, 2)]


class TestThePinsMakeTheChance:
    """A drum with 12 notches and 20 loose pins turns with the wheel, like a tombola.  14 pins are full and open the gate, 6 have a waist and do not."""

    # in the physics engine
    def test_every_notch_comes_up_with_a_pin(self, two):
        assert all(sum(pin < 0 for pin in pins[4:]) <= 2 for pins in two)

    def test_the_same_hand_does_not_get_the_same_pins_again(self, two):
        a, b = two
        assert sum(x == y for x, y in zip(a[4:], b[4:])) < 0.3 * len(a)

    def test_after_turning_back_the_gate_is_shut(self):
        """No pin is at the lever then.  So the next deck can be dropped in, and nothing falls through."""
        for seed in range(3):
            path = pindrum.turned(2 + seed / 3, seed, back=1.6)
            x, z = pindrum.run(path, seed, watch_every=0.02)[1][-1].T
            assert pindrum.at_lever(x, z, reach=15.0) == -1

    # the runs that were kept
    def test_seldom_a_notch_stays_empty_and_that_only_means_no_card(self):
        runs = pindrum.recorded()
        assert max(sum(p < 0 for p in run) / len(run) for run in runs) < 0.02
        assert pindrum.says_no([-1] * 300, random.Random(0))(5)

    def test_every_pin_comes_up_about_as_often_as_the_others(self):
        often = [sum(run.count(p) for run in pindrum.recorded()) for p in range(20)]
        assert max(often) < 1.5 * min(often)


@pytest.fixture(scope="module")
def ours():
    return {p: pindrum.measures([pindrum.wheeled(p, seed) for seed in range(300)]) for p in (1, 2)}


@pytest.fixture(scope="module")
def riffled():
    return {p: pindrum.measures([rival.cranked(p, seed) for seed in range(300)]) for p in (3, 5)}


class TestHowWellTheWheelMixes:
    """Three measures: neighbours that two shuffles of the same deck have in common, old neighbours that are still together, how often the next card can be guessed."""

    def test_one_turn_through_it_is_better_than_three_through_a_riffle_machine(self, ours, riffled):
        assert all(a < b for a, b in zip(ours[1], riffled[3]))

    def test_two_are_better_than_five(self, ours, riffled):
        assert all(a < b for a, b in zip(ours[2], riffled[5]))

    def test_after_two_two_shuffles_have_hardly_more_in_common_than_by_chance(self, ours):
        assert ours[2][0] < 3.5                                              # by chance 2.0

    def test_after_one_the_order_is_not_yet_chance(self, ours):
        assert ours[1][0] > 3 * 2.0


@pytest.fixture(scope="module")
def wheel_solids():
    from wheel_film import solids
    return solids()


@pytest.fixture(scope="module")
def wheel_pieces():
    import wheel_print
    return wheel_print.pieces()


class TestTheWheelsParts:
    """Read together with wheel_print.py.  The physics does not see it when two parts of the machine are in the same place; this does."""
    G = Wheel()

    # each piece
    def test_every_piece_fits_the_bed_of_a_common_printer(self, wheel_pieces):
        assert {name: round(p.room) for name, p in wheel_pieces.items() if p.room > 255} == {}

    def test_every_piece_is_in_one_piece(self, wheel_pieces):
        assert [name for name, p in wheel_pieces.items() if len(p.solid.solids().vals()) != 1] == []

    def test_every_screw_has_something_to_hold_on_to(self, wheel_pieces):
        """At least 2.5 mm of material around it, in each piece that it joins."""
        import wheel_print as W
        found = {name: p.solid for name, p in wheel_pieces.items()}
        found["crossbar"] = found["crossbar"].union(W.crossbar(self.G, 1))
        loose = [(what, part) for s in W.screws(self.G) for what, (part, mm) in itertools.product(s[:1], W.held(found, s).items()) if mm < 2.3]
        assert loose == []

    # put together
    @pytest.mark.parametrize("now", [dict(pin=True), dict(wheel=11, pin=True, plate=3), dict(wheel=19, pin=True, plate=3), dict(wheel=28.1, pin=True, plate=3), dict(plate=1.45), dict(plate=98.0, drop=3.0), dict(shutter=30, wheel=14, plate=3, pin=True),
                                     dict(shutter=83.8, wheel=5, pin=True), dict(rolled=88, pin=True), dict(back=2, pin=True)],
                             ids=["at rest", "dealing", "dealing, later", "and later", "no card may go", "plate drawn back", "flap half open", "flap open", "tray rolled away", "lip pushed back"])
    def test_no_part_runs_into_another(self, wheel_solids, now):
        import wheel_print as W
        found = W.moved(wheel_solids, self.G, **now)
        meant = ("drive_gear", "latch"), ("lever", "pin_full")                                    # the latch clicks over the teeth, and the lever bends: see below
        assert [c for c in W.clashes(found) if c[:2] not in meant] == []

    # the drive
    def test_the_roller_turns_once_for_every_slot(self):
        import wheel_print as W
        assert W.WHEEL_TEETH == self.G.slots * W.PINION_TEETH

    # pin, lever, strips
    def test_a_full_pin_moves_the_strips_as_the_physics_model_has_it(self):
        """They stand 1.4 mm out, and go behind the guard for one slot: further than they have to, because the lever will bend."""
        import wheel_print as W
        g = self.G
        out = lambda u, pins: W.chain(g, (u - W.slots_by(g)) * g.step, pins)[2]                  # noqa: E731
        us = np.arange(0, 12, 0.1)
        there = np.array([out(u, (0,)) for u in us])
        back = us[there < 0]
        assert there.max() == pytest.approx(g.lift, abs=0.05) and there.min() == pytest.approx(-g.behind, abs=0.05)
        assert back.max() - back.min() == pytest.approx(1.0, abs=0.25)
        assert all(out(u, ()) == pytest.approx(g.lift, abs=0.05) for u in (0, 0.5, 1))           # no pin: the gate stays shut

    def test_the_lever_bends_as_much_as_the_physics_model_has_it(self):
        """A strong spring draws the strips out, and the lever that holds them back is plastic: a beam, wide enough but for its neck beside the pinion."""
        import wheel_print as W
        rig = WheelRig()
        assert W.gives(self.G, rig.brace) == pytest.approx(rig.bends, abs=0.1)
        assert self.G.behind > rig.bends + 0.1                                                    # and it still draws the strips all the way back to their ledge

    def test_a_ledge_stops_the_strips_in_line_with_the_guard(self, wheel_solids):
        """0.1 mm further back they run into it."""
        import wheel_print as W
        x, z = W.places(self.G)["strips"]

        def deep(mm):
            strips = wheel_solids["strips"].rotate((x, 0, z), (x, 1, z), math.degrees(mm / (self.G.pivot[1] - self.G.axle)))
            return sum(v.Volume() for end in ("near", "far") for v in wheel_solids[f"cheek_{end}"].intersect(strips).vals())
        assert deep(-0.5) == deep(0.0) == pytest.approx(0, abs=0.01)
        assert deep(0.12) > 0.5

    def test_the_lever_does_not_touch_a_slim_pin(self):
        import wheel_print as W
        back, out = W._ends(self.G)
        assert math.radians(out - back) * math.dist(W._lever_line(self.G)[0], W._lever_line(self.G)[2]) < (W.PIN - W.WAIST) / 2 - 0.2

    # what draws the plate
    def test_the_rubber_bands_pull_where_the_physics_model_has_them(self):
        import wheel_print as W
        assert W.GRIP == self.G.rocks

    def test_they_are_so_long_that_they_pull_almost_evenly(self):
        """From the front to the back they get longer by less than half."""
        import wheel_print as W
        (x, z), (end, _) = W.PULL, W._tabs(self.G)[2]
        long = lambda plate: math.dist((x, z), (9 + plate, W.GRIP)) + math.pi * 3.2 + end - x      # noqa: E731
        assert long(self.G.bay + 2) < 1.5 * long(0)

    def test_the_guides_have_no_more_play_than_bent_cards_allow(self):
        import wheel_print as W
        assert 2 * 0.2 / W.LONG <= self.G.tilts

    # the latch
    @staticmethod
    def bites(pieces, plate: float) -> float:
        """How deep the latch can get into the teeth of the drive gear: mm3 in the same place, at the worst angle of the gear."""
        import wheel_print as W
        g, found = Wheel(), {name: pieces[name].solid for name in ("latch", "drive_gear")}
        return max(sum(c[2] for c in W.clashes(W.moved(found, g, wheel=k * 0.0732, plate=plate), least=0.02)) for k in range(0, 10, 2))

    def test_the_latch_lets_go_when_the_hopper_is_empty(self, wheel_pieces):
        """Even when the strips are out and hold the plate off: it is 0.36 mm from its end then."""
        assert self.bites(wheel_pieces, 0.0) == self.bites(wheel_pieces, 0.36) == 0

    def test_and_holds_while_there_are_two_cards_or_more(self, wheel_pieces):
        assert 0 < self.bites(wheel_pieces, 2 * 0.58) < self.bites(wheel_pieces, 3 * 0.58)

    def test_turned_back_the_gear_pushes_it_deeper_in_and_forward_out(self):
        import wheel_print as W
        g, a = self.G, math.radians(W.BITES)
        r = W.ROLLER_TEETH / 2
        at_ = np.array([g.poke - g.roller + r * math.cos(a), g.axle + r * math.sin(a)]) - W.LATCH
        away, along, slope = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]), math.radians(20)

        def turns(way):
            """More than 0: away from the gear."""
            x, z = way * math.cos(slope) * along + math.sin(slope) * away
            return at_[0] * z - at_[1] * x
        assert turns(1) < 0 < turns(-1)


class TestTheWheelInThePhysicsEngine:
    run = staticmethod(lambda **how: WheelRig(**{"n": 12, "seed": 1, **how}).run())

    # dealing
    @pytest.mark.parametrize("sleeves", [dict(), dict(card_t=0.5), dict(card_t=0.63), dict(mu=0.35), dict(mu=0.15), dict(rubber=0.6)], ids=["normal", "thin", "thick", "grippy", "slippery", "worn roller"])
    def test_every_card_goes_singly_into_the_slot_it_should(self, sleeves):
        for seed in (1, 2, 3):
            deck = self.run(feeder=sleeves, seed=seed, **SLOTS)
            assert deck.slot == deck.plan and deck.singly

    @pytest.mark.parametrize("cards", [BENT, {**BENT, "curl": -2.0}, MIXED], ids=["bowed 2 mm", "bowed 2 mm the other way", "mixed"])
    def test_bent_cards_too(self, cards):
        """The weak spot of version 5: it lost one in twenty at 1 mm."""
        for seed in (1, 2, 3):
            deck = self.run(feeder=cards, seed=seed, **SLOTS)
            assert deck.slot == deck.plan and deck.singly

    @pytest.mark.parametrize("cards", [dict(), BENT], ids=["straight", "bowed 2 mm"])
    def test_every_card_has_room_in_front_of_it_and_behind_it(self, cards):
        """The wheel does not wait while a card falls in.  Its foot must clear the fin in front, and its tail must be out of the gate before the pile in the slot comes by."""
        rig = WheelRig(n=24, seed=1, spare=4, feeder=cards, watch_every=0.001, **SLOTS)
        front, behind = zip(*room(rig, rig.run()))
        assert min(front) > 10
        assert min(behind) > 11 * 0.58                                                            # 11 cards

    def test_a_slot_that_holds_eleven_cards_takes_one_more(self):
        assert all(WheelRig(seed=s, **HIGH, **SLOTS).run().missed == [] for s in (1, 2))

    def test_double_sleeves_with_a_wider_gate(self):
        assert all(self.run(feeder=dict(card_t=0.8), g=Wheel(gate=1.14), seed=s, **SLOTS).missed == [] for s in (1, 2, 3))

    @pytest.mark.parametrize("bends", [0.4, 1.0])
    def test_the_lever_may_bend_more_or_less_than_reckoned(self, bends):
        """There is a ledge behind the strips, and it is drawn to pull them further."""
        assert all(self.run(bends=bends, feeder=BENT, seed=s, **SLOTS).missed == [] for s in (1, 2))

    # pouring
    def test_the_cards_fall_out_slot_by_slot_as_one_deck(self):
        deck = self.run(n=20, seed=3)
        assert deck.tray["tray"] == deck.tray["neat"] == 20
        slots = [deck.plan[k] for k in deck.tray["order"]]
        assert sum(a != b for a, b in zip(slots, slots[1:])) == len(set(slots)) - 1         # each slot's cards stay together

    @pytest.mark.parametrize("stopped", [0.0, 0.25, 0.5, 0.75])
    def test_wherever_the_wheel_stood_when_it_turned_back(self, stopped):
        deck = self.run(n=16, already=14, ahead=1 + stopped)
        assert deck.tray["out"] == []

    # the hand
    def test_a_fast_hand(self):
        assert all(self.run(hand=Crank(deal=2.2), seed=s).tray["tray"] == 12 for s in (1, 2, 3))

    def test_a_fast_hand_on_the_way_back(self):
        """Every packet still gets out before the opening has gone by.  The deck is not tidy then, but it is all there."""
        assert all(self.run(n=36, hand=Crank(pour=1.0), seed=s).tray["tray"] == 36 for s in (1, 2, 3))

    def test_a_wild_hand_that_stops_and_wants_to_go_back_again_and_again(self):
        """The latch does not let it."""
        wild = Crank(deal=2.0, halts=((4.45, 60), (5.3, 20), (7.5, 90), (8.7, 35), (10.4, 45), (12.1, 10), (13.6, 120)))
        for seed in (1, 2, 3, 4):
            deck = self.run(hand=wild, seed=seed)
            assert deck.missed == [] and deck.tray["tray"] == 12

    def test_a_hasty_hand_that_turns_back_as_soon_as_the_latch_lets_go(self):
        assert all(self.run(n=9, spare=2, seed=s).tray["tray"] == 9 for s in range(1, 7))


class TestWhatTheWheelTaught:
    """Mistakes that the physics engine found, made again on purpose."""
    lost = staticmethod(lambda seeds, **how: sum(len(WheelRig(**{"n": 12, "seed": s, **SLOTS, **how}).run().missed) for s in seeds))

    def test_drawn_near_its_top_the_plate_leaves_the_decks_foot_off_the_roller(self):
        """So it was drawn at first: the rubber bands were hooked to the upper guides."""
        assert self.lost((1, 2), g=Wheel(rocks=61.0)) > 0 == self.lost((1, 2))

    def test_a_guard_that_the_strips_do_not_quite_come_back_to_is_too_narrow(self):
        """The lever bends.  0.5 mm in front of the guard is too much.  So they are drawn to go behind it."""
        assert self.lost((1, 2, 3), g=Wheel(behind=0.25)) > 0 == self.lost((1, 2, 3))

    def test_strips_that_go_behind_the_guard_let_the_next_card_through(self):
        """0.2 mm are enough: a bent card moves back with them, and beside it there is room for the foot of the one behind.  That is what their ledge is for."""
        assert self.lost((2, 3), n=24, g=Wheel(ledge=0.2), feeder=BENT) > 0 == self.lost((2, 3), n=24, feeder=BENT)

    def test_with_weak_springs_a_bent_card_pushes_the_lip_open(self):
        """And the next one slips in beside it."""
        assert self.lost((8,), n=24, press=8.0, feeder=BENT) > 0 == self.lost((8,), n=24, feeder=BENT)

    def test_when_the_wheel_comes_too_late_the_pile_in_the_slot_throws_the_card_across(self):
        """The gate still holds its tail when the pile pushes there, and so its foot swings over to the other fin.  It happened to the very last card, in the first run for the film."""
        lost = lambda **how: sum(len(WheelRig(seed=s, **HIGH, **SLOTS, **how).run().missed) for s in (1, 2))                     # noqa: E731
        assert lost(g=Wheel(aim=-10.0)) > 0 == lost()

    def test_when_the_comb_comes_too_late_a_bent_card_jumps_up_before_it(self):
        late = Wheel(aim=-13.0, calm_by=(8.0, 16.0, 24.0))
        assert self.lost((2, 8), n=24, g=late, feeder=BENT) > 0 == self.lost((2, 8), n=24, feeder=BENT)

    def test_without_the_latch_turning_back_jams_it(self):
        """A fin clamps the card that is on its way in, and the roller goes out of step."""
        hand = Crank(deal=2.0, halts=((4.45, 60), (7.5, 90), (10.4, 45)))
        assert self.lost((1, 2, 5), hand=hand, latched=360.0) > 0 == self.lost((1, 2, 5), hand=hand)

    def test_when_the_flap_opens_less_a_hand_that_turns_back_fast_catches_the_packets(self):
        """A packet needs 0.15 s to fall out of its slot."""
        caught = lambda **how: sum(36 - WheelRig(n=36, seed=s, hand=Crank(pour=0.9), **how).run().tray["tray"] for s in (1, 2, 3))              # noqa: E731
        assert caught(g=Wheel(opens=60.0)) > 0 == caught()

    def test_with_too_much_play_in_the_guides_bent_cards_are_missed(self):
        assert self.lost((2,), n=24, g=Wheel(tilts=0.03), feeder=BENT) > 0 == self.lost((2,), n=24, feeder=BENT)


@pytest.fixture(scope="module")
def drawn():
    from wheel_film import solids
    return solids()


class TestTheWheelsFilm:
    """First the whole machine and the names of its parts, then one shuffle from the drop to the finished deck."""
    G = Wheel()

    @pytest.fixture
    def run(self):
        """A stand-in for a run: the crank turns from 1 s on, back from 10 s on, stands still from 11 s on, and the last card leaves the hopper at 9 s."""
        t = np.linspace(0, 13, 1301)
        return dict(t=t, wheel=np.interp(t, [0, 1, 10, 11, 13], [0, 0, 3000, 2800, 2800]), plate=np.interp(t, [0, 1, 9, 13], [60, 60, 0, 0]))

    @pytest.fixture
    def shots(self, run):
        from wheel_film import storyboard
        return storyboard(run)

    # the story
    def test_it_finds_when_the_hand_turns_forward_and_back(self, run):
        from wheel_film import times
        assert times(run) == pytest.approx((1, 10, 11, 13), abs=0.03)

    def test_it_begins_with_a_walk_round_the_empty_machine(self, shots):
        from car_film import frames
        seen = list(frames(shots[:1]))
        assert seen[-1]["turn"] - seen[0]["turn"] == pytest.approx(360, abs=1)
        assert all(f["above"] > 1000 for f in seen)                         # the deck is not there yet

    def test_the_shuffle_itself_is_shown_at_real_speed(self, shots):
        real = [s for s in shots if "real speed" in s.says]
        assert [s.lasts for s in real] == pytest.approx([s.stop - s.start for s in real])
        assert "9 seconds" in real[0].says

    def test_what_is_slowed_down_says_so(self, shots):
        assert [s.says for s in shots if s.stop > s.start and s.lasts > 1.1 * (s.stop - s.start) and not ("(slow)" in s.says or "Drop in" in s.says)] == []

    def test_every_part_that_does_something_gets_its_name(self, shots):
        said = " ".join(tag.says for s in shots for tag in s.tags)
        assert all(word in said for word in ("Hopper", "Crank", "Feeder", "Wheel", "Flap", "Tray", "Roller", "pin", "lets go"))

    @pytest.mark.parametrize("pictures, rows", [(1, 1), (2, 1), (3, 2), (12, 6)])
    def test_a_sheet_of_stills_ends_below_its_last_picture(self, pictures, rows):
        from PIL import Image
        from wheel_film import cropped
        assert cropped(Image.new("RGB", (1920, 6 * 450)), pictures).size == (1920, rows * 450 - 54)

    # the parts in it
    def test_labels_point_at_parts_that_are_there(self, shots, drawn):
        assert {tag.on for s in shots for tag in s.tags} <= set(drawn)
        assert {name for s in shots for name in s.hide} <= set(drawn)

    def test_every_part_has_a_colour(self, drawn):
        from wheel_film import COLOUR
        assert [n for n in drawn if n.rstrip("0123") not in COLOUR] == []

    def where(self, **now):
        from wheel_film import placed
        return {n: np.reshape(m, (4, 4)).T for n, m in placed(self.G, dict(wheel=0.0, shutter=0.0, strips=0.0, plate=0.0, tray=0.0) | now).items()}

    def test_the_wheel_turns_about_its_axle_and_the_roller_twelve_times_as_fast_the_other_way(self):
        turned = lambda m: math.degrees(math.atan2(m[0, 2], m[0, 0]))                                                          # noqa: E731
        now = self.where(wheel=2.0)
        assert turned(now["roller"]) == pytest.approx(-12 * turned(now["wheel"]), abs=0.01)
        assert np.allclose(now["wheel"] @ [0, 0, 0, 1], [0, 0, 0, 1])

    def test_the_rubber_band_stretches_from_its_post_to_the_plate(self):
        import wheel_print as W
        fixed, end = (np.array([*W.spot(self.G, *q)]) for q in W.strand())
        for plate in (0.0, 40.0, 90.0):
            m = self.where(plate=plate)["strand0"]
            assert (m @ [fixed[0], 0, fixed[1], 1])[[0, 2]] == pytest.approx(fixed, abs=0.01)
            assert (m @ [end[0], 0, end[1], 1])[[0, 2]] == pytest.approx(np.array(W.spot(self.G, *W.strand(plate)[1])), abs=0.01)


class TestAFullDeckInTheWheel:
    """Some minutes each."""

    @pytest.mark.parametrize("how", [dict(n=120, seed=3), dict(n=60, seed=8, feeder=BENT)], ids=["120 cards", "60 bent cards"])
    def test_it_comes_out_as_one_deck(self, how):
        deck = WheelRig(**how).run()
        assert deck.slot == deck.plan and deck.singly
        assert deck.tray["tray"] == deck.tray["neat"] == how["n"]
        assert deck.time < 16


# ------------------------------------------------------- 23. the glider, version 7
import functools                                                            # noqa: E402

import glider                                                               # noqa: E402
from glider import Glider, GliderRig, Turn, as_printed as with_errors                      # noqa: E402

TWO_SLEEVES = dict(g=Glider(gate=1.14), feeder=dict(card_t=0.8))                 # double-sleeved cards, and the lip that is made for them
NEARLY_FULL = dict(n=140, already=126)                                      # 126 cards stand in the tray, and the last 14 come


def glided(**how):
    """A small deck, until the cards stand in the tray."""
    return GliderRig(**{"n": 16, "seed": 1, **SLOTS, **how}).run()


class TestTheGliderOnPaper:
    """Turn the crank: the hopper glides to and fro over a tray, and drops four cards in each turn, on four piles.  Draw the tray out: one deck."""
    G = Glider()

    # where it goes
    def test_in_one_turn_it_stops_by_at_each_of_the_four_piles_once(self):
        assert sorted(GliderRig().pile(j) for j in range(4)) == [(0, -1), (0, 1), (1, -1), (1, 1)]

    def test_when_a_card_falls_the_hopper_is_over_the_right_pile(self):
        """A pile stands between a wall and a low wall.  22 degrees of the crank after the roller has taken hold of a card, its foot is as low as the edge of the low wall."""
        g = self.G
        for j in range(4):
            slot, side = GliderRig().pile(j)
            low, wall = g.halves[slot], g.walls[slot + (side > 0)]          # the upper edges of both
            assert min(low, wall) < g.place(math.radians(g.angle(j) + 22)) < max(low, wall)

    def test_the_slot_for_the_crank_pin_is_an_s_so_that_the_hopper_is_further_out_over_the_outer_piles(self):
        """With a straight slot the hopper swings like a pendulum: over all four piles it is at the same distance from the middle."""
        there = lambda g: [round(abs(g.place(math.radians(a))), 1) for a in (45, 135)]             # noqa: E731
        inner, outer = there(self.G)
        straight = there(Glider(wave=()))
        assert inner < straight[0] == straight[1] < outer

    # room
    def test_a_pile_has_room_for_more_than_its_share_of_140_cards(self):
        """Chance decides which pile gets how many.  In 300 shuffles the fullest one had to go between its rail and the low wall."""
        g, runs, most = self.G, glider.recorded(), 0
        for seed in range(300):
            rng = random.Random(seed)
            run, piles, j, left = rng.choice(runs), [0] * 4, 0, 140
            start = rng.randrange(80)
            while left:
                gets = run[(start + j) % len(run)] < 9
                piles[j % 4] += gets
                left -= gets
                j += 1
            most = max(most, *piles)
        foot = g.half_foot - (g.fin + g.half) / 2 - g.rib[0] - g.rib[1]
        assert 35 < most and most * 0.58 < foot

    def test_the_foot_of_a_low_wall_keeps_the_feet_of_a_pile_together(self):
        """They creep away from their wall until the foot of the low wall stops them.  There must be room for 35 cards, but not for much more: else a full pile leans, and the next card comes down on it."""
        g = self.G
        room = g.half_foot - g.half / 2 - g.toe[1] - g.fin / 2 - g.rib[0] - g.rib[1]
        assert 35 * 0.58 < room < 35 * 0.58 + 5

    def test_a_full_outer_pile_ends_before_the_place_where_the_hopper_turns(self):
        """35 cards, loose: 0.6 mm each.  With the walls at 71 mm there was only 1 mm between the last one and the next card."""
        g = self.G
        free = lambda wall: wall - g.fin / 2 - 35 * 0.6 - np.abs(g.place(np.linspace(0, TAU, 720))).max()                   # noqa: E731
        assert free(71.0) < 1.5 < 2.5 < free(g.outer)

    # one card at a time
    @pytest.mark.parametrize("sleeve, gate", [(0.58, Glider().gate), (0.63, Glider().gate), (0.8, TWO_SLEEVES["g"].gate)], ids=["normal", "thick", "double"])
    def test_one_card_goes_through_the_gate_and_two_do_not(self, sleeve, gate):
        assert sleeve < gate < 2 * sleeve

    def test_a_thick_pin_shuts_the_gate_for_one_place_and_only_for_that(self):
        u = np.arange(0, 3, 0.01)
        shut = GliderRig(shut_first=False).lifted(u, [True, False, True, True])
        assert shut[u < 0.7].max() == 0 == shut[u > 1.61].max() and shut[(u > 0.93) & (u < 1.49)].min() == 1


class TestTheHandAtItsCrank:
    """A hand is no motor.  It weighs something, it pushes with a few newtons, and it wants to go round evenly.  So the hopper's weight makes the crank run ahead and fall back, and that moves the places where the cards drop."""

    @staticmethod
    @functools.lru_cache
    def turned(turns=10, g=None, rails=GliderRig.rails, **how):
        rig = GliderRig(hand=Turn(**how), rails=rails, **({"g": g} if g else {}))
        way = rig.turned(turns, 40.0)
        return way, rig.pushed, rig.timestep

    @pytest.mark.parametrize("deal", [1.0, 2.1, 2.6])
    def test_on_average_it_is_as_fast_as_it_wants_to_be(self, deal):
        way, _, dt = self.turned(20, deal=deal)
        assert 18 / ((np.searchsorted(way, 19) - np.searchsorted(way, 1)) * dt) == pytest.approx(deal, rel=0.03)

    def test_it_has_to_push_a_little_and_at_no_time_very_hard(self):
        """The weight of a full mug is 5 N.  Hardest is the moment when the hopper turns round."""
        _, push, _ = self.turned()
        assert push.mean() < 11.5 and np.abs(push).max() < 35

    def test_smooth_tape_on_the_rails_makes_it_easier(self):
        assert np.abs(self.turned(rails=0.1)[1]).max() < 0.8 * np.abs(self.turned()[1]).max()

    def test_the_slot_is_never_steep_or_the_hopper_would_lock_on_rough_rails(self):
        """Where the slot of the post slopes, it presses the hopper up or down on its rails.  With a slope of 2 and a friction of 0.4 that holds the hopper fast, and the hand pushes in vain.
        The physics engine did not show it: there the hopper is moved, whatever force it takes."""
        ours, steep = Glider(), Glider(sway=43.0, wave=(19.0, -35.0), aim=11.3, knob=(44.0, 45.0))
        slope = lambda g: max(abs(g.leans(c)) for c in np.linspace(-1, 1, 201))                   # noqa: E731
        assert slope(ours) < 1.45 < 1.95 < slope(steep)
        needs = lambda g: len(self.turned(g=g, rails=0.4)[0]) * self.turned(g=g, rails=0.4)[2]    # noqa: E731
        assert needs(ours) < 5.5 < 10 < needs(steep)                        # seconds for ten turns

    def test_with_the_knob_opposite_the_pin_the_hand_would_have_to_go_twice_as_far(self):
        """The knob rides on the gliding hopper: ahead of the pin, its circle and the gliding cancel out in part."""
        a = np.radians(np.arange(0, 361, 3))

        def way(g):
            r, ahead = g.knob
            x, z = g.place(a) + r * np.cos(a + math.radians(ahead)), r * np.sin(a + math.radians(ahead))
            return np.ptp(x), np.ptp(z)
        ours, other = way(Glider()), way(Glider(knob=(Glider().knob[0], Glider().knob[1] + 180)))
        assert max(ours) < 105 < 150 < max(other)

    def test_it_can_stop_and_turn_back_a_little(self):
        way, _, _ = self.turned(6, halts=((2.3, 0.15), (4.6, 0.1)))
        assert way[-1] == pytest.approx(6, abs=1e-3)
        assert (np.maximum.accumulate(way) - way).max() == pytest.approx(0.15, abs=0.01)


class TestTheGlidersPins:
    """11 pins tumble in a drum with 5 notches: 9 slim ones, which give a card, and 2 thick ones, which do not.  They were recorded in the physics engine, with the shaking of the hopper."""
    runs = staticmethod(glider.recorded)

    def test_about_every_sixth_place_gets_no_card(self):
        pins = [p for run in self.runs() for p in run]
        assert sum(p >= 9 for p in pins) / len(pins) == pytest.approx(2 / 11, abs=0.04)

    def test_a_notch_is_hardly_ever_empty(self):
        """And if it is, that only means a card."""
        pins = [p for run in self.runs() for p in run]
        assert sum(p < 0 for p in pins) / len(pins) < 0.01

    def test_no_run_is_like_another(self):
        a, b = self.runs()[:2]
        assert sum(x == y for x, y in zip(a, b)) < 0.25 * len(a)

    def test_the_same_hand_does_not_get_the_same_pins_again(self):
        import glider_print as P
        g = P.tombola()
        path = pindrum.turned(8, 1, g)
        a, b = ([pin for _, _, pin in pindrum.run(path, seed, g)[0]] for seed in (1, 2))
        assert sum(x == y for x, y in zip(a[4:], b[4:])) < 0.4 * len(a)


@pytest.fixture(scope="module")
def gliding():
    return {p: pindrum.measures([glider.shuffled(p, seed) for seed in range(400)]) for p in (1, 2, 3)}


class TestHowWellTheGliderMixes:
    """The same three measures as for the wheel: neighbours that two shuffles have in common, old neighbours that are still together, how often the next card can be guessed."""

    def test_a_pass_loses_no_card(self):
        assert all(sorted(glider.shuffled(2, seed, cards)) == list(range(cards)) for seed in range(20) for cards in (60, 100, 140))

    @pytest.mark.parametrize("passes", [1, 2, 3])
    def test_pass_for_pass_it_is_better_than_a_riffle_machine(self, gliding, passes):
        theirs = pindrum.measures([rival.cranked(passes, seed) for seed in range(400)])
        assert all(a < 0.7 * b for a, b in zip(gliding[passes], theirs))

    def test_three_passes_are_better_than_five_through_a_riffle_machine(self, gliding, riffled):
        assert all(a < b for a, b in zip(gliding[3], riffled[5]))

    def test_after_three_two_shuffles_have_hardly_more_in_common_than_by_chance(self, gliding):
        assert gliding[3][0] < 3.2                                           # by chance 2.0

    def test_with_four_piles_one_pass_is_not_enough(self, gliding):
        """The wheel has twelve, and needs one pass less."""
        assert gliding[1][0] > 10 * 2.0


@pytest.fixture(scope="module")
def glider_solids():
    import glider_print
    return glider_print.built()


@pytest.fixture(scope="module")
def glider_pieces():
    import glider_print
    return {**glider_print.pieces(), **glider_print.spare()}


class TestTheGlidersParts:
    """Read together with glider_print.py."""
    G = Glider()

    # smaller than the crank machine that it is measured against: 24 x 13 x 16.5 cm
    def test_nothing_ever_reaches_out_of_24_by_13_by_16_5_cm(self, glider_solids):
        """All the way round with the crank, and with the hopper at both ends of its way."""
        import glider_print as P
        ends = [P.size(P.moved(glider_solids, crank=a)) for a in range(0, 360, 15)]
        low, high = np.min(ends, axis=0)[::2], np.max(ends, axis=0)[1::2]
        assert (high - low <= (240.0, 130.0, 165.0)).all()

    # each piece
    def test_every_piece_fits_the_bed_of_a_common_printer(self, glider_pieces):
        assert {name: round(p.room) for name, p in glider_pieces.items() if p.room > 255} == {}

    def test_every_piece_is_in_one_piece(self, glider_pieces):
        assert [name for name, p in glider_pieces.items() if len(p.solid.solids().vals()) != 1] == []

    def test_all_of_them_together_are_light(self, glider_pieces):
        """So they are printed fast.  How long a slicer reckons for it is in the README; that is too slow for a test."""
        assert sum(p.many * p.solid.val().Volume() for name, p in glider_pieces.items() if name != "lip_double") / 1000 < 350            # cm3

    # the screws
    def test_it_needs_no_more_screws_than_the_crank_machine(self):
        import glider_print as P
        assert len(P.screws()) == 36

    def test_every_screw_bites_deep_enough(self, glider_solids):
        """Three threads of a screw of 3 mm at least, four for those that carry something."""
        import glider_print as P
        for one in P.screws():
            y = P.span(one.side, one.head, one.head - one.long) if one.what != "post" else (one.head, one.head + one.long)
            thread = P.rod(1.7, *y, *one.at).cut(P.rod(1.3, -200, 200, *one.at))
            deep = sum(v.Volume() for v in glider_solids[one.parts[1]].intersect(thread).vals()) / (math.pi * (1.7 ** 2 - 1.3 ** 2))
            assert (one.what, deep > (2.0 if one.what == "idler" else 4.0)) == (one.what, True)

    @pytest.mark.parametrize("crank", [0, 120, 240])
    def test_no_screw_is_too_long(self, glider_solids, crank):
        """Its point neither reaches another part nor the bottom of its own hole.  Three did, before this test was there: one stopped the shoe, one the puller, one the pins."""
        import glider_print as P
        at_rest = P.moved(glider_solids | P.driven(), plate_=30.0)
        now = P.moved(glider_solids | P.driven(), crank=crank, plate_=30.0)
        for i, one in enumerate(P.screws()):
            others = {n: s for n, s in now.items() if n not in one.parts and not n.startswith(("pin", "screw", "band"))}
            assert (one.what, P.clashes(others | {"it": now[f"screw{i}"]}, of=("it",))) == (one.what, [])
            if crank == 0:
                core = at_rest[f"screw{i}"].intersect(P.rod(1.0, *((-200, -one.head + 1.5) if one.side < 0 else (one.head + 1.5, 200) if one.what == "post" else (-200, one.head - 1.5)),
                                                            one.at[0] + (0 if one.parts[0] in ("frame", "far_side") else float(self.G.place(math.pi / 2))), one.at[1]))
                assert (one.what, P.clashes({n: at_rest[n] for n in one.parts} | {"it": core}, of=("it",))) == (one.what, [])

    def test_no_screw_comes_out_where_the_cards_are(self):
        import glider_print as P
        room = P._box(0, self.G.bay, -P.CHEEK, P.CHEEK, 0, 70)
        assert P.clashes(P.driven() | {"room": room}, least=0.0, of=("room",)) == []

    # put together
    @pytest.mark.parametrize("now", [dict(), *[dict(crank=a, plate_=30.0) for a in (60, 120, 180, 240, 300)], dict(plate_=Glider().bay, drop=2.0), dict(out=60.0, plate_=30.0), dict(shut=2.5, plate_=30.0)],
                             ids=["at rest", "60 degrees", "120", "180", "240", "300", "plate drawn back", "tray half out", "no card may go"])
    def test_no_part_runs_into_another(self, glider_solids, now):
        import glider_print as P
        met = {frozenset(c[:2]) for c in P.clashes(P.moved(glider_solids, **now))}
        assert {tuple(sorted(m)) for m in met if not self.meant(m)} == set()

    @staticmethod
    def meant(pair) -> bool:
        """The foot of the strips lies on a thick pin, and rubber gives way."""
        a, b = sorted(pair, key=lambda n: not n.startswith("pin"))
        return a.startswith("pin") and b == "strips" or "tread" in pair or pair == {"band_strips", "strips"}

    # by hand: a machine whose parts all fit can still be impossible to put together
    def test_every_piece_can_be_brought_to_its_place(self, glider_solids):
        """Step by step, each straight from one side, past everything that is there by then."""
        import glider_print as P
        found = P.moved(glider_solids, plate_=P.ARMS)
        assert {step.pieces: P.way_in(found, step) for step in P.assembly() if P.way_in(found, step)} == {}

    def test_no_piece_is_forgotten_in_the_instructions(self, glider_solids):
        import glider_print as P
        steps, there = P.assembly(), set()
        for step in steps:
            there |= set(step.to) | set(step.pieces)
        assert there == set(glider_solids)
        assert [n for step in steps[-2:] for n in step.pieces] == ["band_strips", "band_near", "band_far"]                # they come last

    def test_each_rubber_band_has_two_ends_to_hang_on(self, glider_solids):
        """The strips' band had none in the first drawing: nobody misses that in a simulation, where a force needs no hook."""
        import glider_print as P
        parts = {n: glider_solids[n] for n in ("strips", "front", "plate", "cheek_near", "cheek_far", "spool_near", "spool_far")}
        for band, ends in (("band_strips", ("strips", "front")), ("band_near", ("plate", "cheek_near", "spool_near")), ("band_far", ("plate", "cheek_far", "spool_far"))):
            tight = [glider_solids[band].translate((dx, 0, dz)) for dx, dz in ((1.5, 0), (-1.5, 0), (0, 1.5), (0, -1.5))]           # a little to any side, and it touches what holds it
            held = {n for t in tight for a, b, _ in P.clashes(parts | {"it": t}, least=0.05, of=("it",)) for n in (a, b)}
            assert set(ends) <= held, band
        assert P.OPEN * P.LEVER == pytest.approx(1000 * GliderRig().brace)

    @pytest.mark.parametrize("what, on, back", [("lip", -0.1, 1.3), ("shoe", 0.3, -2.0), ("plate", -0.2, 30.0)])
    def test_what_a_spring_presses_forward_comes_to_a_stop(self, glider_solids, what, on, back):
        """In the simulation a number says how far.  In the machine some plastic has to: the lip had none in the first drawing, and its springs would have pressed it across the gate."""
        import glider_print as P
        hard = {n: s for n, s in glider_solids.items() if not n.startswith(("pin", "band", "tread"))}
        meets = lambda x: P.clashes(hard | {what: hard[what].translate((x, 0, 0))}, least=0.05, of=(what,)) != []                          # noqa: E731
        assert (meets(0.0), meets(back), meets(on)) == (False, False, True)

    def test_the_strips_come_to_a_stop_in_line_with_the_guard(self, glider_solids):
        """Their band draws them back, until their ears lie in two pockets of the guard.  A quarter of a millimetre further, and a card gets through beside the first one."""
        import glider_print as P
        x, z = P.STRIPS
        hard = {n: s for n, s in glider_solids.items() if not n.startswith(("pin", "band", "tread"))}
        meets = lambda deg: P.clashes(hard | {"strips": hard["strips"].rotate((x, 0, z), (x, 1, z), deg)}, least=0.05, of=("strips",)) != []          # noqa: E731
        assert (meets(0.0), meets(-1.0), meets(0.2)) == (False, False, True)

    def test_the_lip_cannot_fall(self, glider_solids):
        """It slides on a shelf."""
        import glider_print as P
        assert ("lip", "sole_right") in {tuple(sorted(c[:2])) for c in P.clashes({"lip": glider_solids["lip"].translate((0, 0, -0.3)), "sole_right": glider_solids["sole_right"]}, least=0.05)}

    def test_a_screwdriver_reaches_every_screw(self, glider_solids):
        """As soon as the parts are there that it holds together."""
        import glider_print as P
        found, steps = P.moved(glider_solids, plate_=P.ARMS), P.assembly()
        for one, way in P.drivers():
            step = next(s for s in steps if set(one.parts) <= {*s.to, *s.pieces})
            here = {n: found[n] for n in (*step.to, *step.pieces) if not n.startswith("pin")}
            here["driver"] = way.translate((float(self.G.place(math.pi / 2)) if one.parts[0] in P.HOPPER else 0, 0, 0))
            assert (one.what, P.clashes(here, of=("driver",))) == (one.what, [])

    def test_a_foot_that_is_wider_than_its_window_comes_in_through_a_slot(self, glider_pieces):
        """The strips feel the pins with the foot of an arm.  Its stem is in a window of the guard; without the slot the two could never be put together."""
        import glider_print as P
        guard, strips = glider_pieces["guard"].solid, glider_pieces["strips"].solid
        half_way = strips.translate((12 * P.IN[0], 0, 12 * P.IN[1]))
        assert P.clashes({"guard": guard, "strips": half_way}) == []
        assert P.clashes({"guard": guard, "strips": strips.translate((-6, 0, 0))}) != []

    @pytest.mark.parametrize("on, what, step", [("roller", "big_gear", 60), ("drum", "drum_gear", 60), ("disc", "crank_arm", 90)])
    def test_what_turns_goes_on_its_shaft_in_one_way_only(self, glider_solids, on, what, step):
        """Six ways would be five wrong ones: the cards would come too soon or too late."""
        import glider_print as P
        x, z = {"roller": P.ROLLER, "drum": P.DRUM, "disc": (P.DISC[0], P.DISC[1] + self.G.sway)}[on]
        fits = [a for a in range(0, 360, step) if P.clashes({"shaft": glider_solids[on], "it": glider_solids[what].rotate((x, 0, z), (x, 1, z), a)}, least=0.2) == []]
        assert fits == [0]

    # the drive
    def test_the_roller_turns_once_for_every_card_and_the_drum_goes_on_by_one_notch(self):
        import glider_print as P
        assert P.DISC_TEETH == self.G.slots * P.PINION
        assert P.DRUM_TEETH == P.TOMBOLA.notches * P.DRIVE

    def test_the_puller_is_as_fast_as_the_physics_model_has_it(self):
        import glider_print as P
        assert P.BIG / P.SMALL * self.G.puller / self.G.roller == pytest.approx(self.G.faster)

    def test_the_curved_slot_in_the_post_moves_the_hopper_as_the_physics_model_has_it(self):
        """The hopper's place, reckoned from the pin on the disc and the slot, against Glider.place."""
        import glider_print as P
        for a in np.radians(range(0, 360, 10)):
            pin = P.G.sway * np.array([math.cos(a), math.sin(a)])
            assert P.guide(pin[1]) - (P.DISC[0] + pin[0]) == pytest.approx(self.G.place(a), abs=0.01)

    def test_the_knob_is_where_the_physics_model_has_it(self):
        import glider_print as P
        for turn in (0.0, 90.0, 200.0):
            b = P.knob(turn).val().BoundingBox()
            r, ahead = self.G.knob
            assert ((b.xmin + b.xmax) / 2, (b.zmin + b.zmax) / 2) == pytest.approx((P.DISC[0] + r * math.cos(math.radians(turn + ahead)), P.DISC[1] + r * math.sin(math.radians(turn + ahead))), abs=0.1)

    def test_the_post_is_stiff_enough_for_the_hopper(self):
        """To turn round, the hopper and a deck push the top of the post to the side."""
        import glider_print as P
        rig = GliderRig()
        way = rig.g.place(np.radians(40) + rig.turned(4, 40.0) * 2 * math.pi) / 1000
        push = np.abs(np.gradient(np.gradient(way, rig.timestep), rig.timestep))[2000:-2000]
        assert P.gives(np.percentile(push, 99.9) * (rig.g.heavy + 0.23)) < 1.0                            # mm


class TestTheGliderInThePhysicsEngine:
    # small decks
    @pytest.mark.parametrize("cards", [dict(), dict(card_t=0.5), dict(card_t=0.63), dict(mu=0.3), dict(mu=0.15), dict(rubber=0.6)], ids=["normal", "thin", "thick", "grippy", "slippery", "worn roller"])
    def test_every_card_goes_singly_on_to_one_of_the_piles(self, cards):
        for seed in (1, 2, 3):
            deck = glided(feeder=cards, seed=seed)
            assert len(deck.out) == deck.n and deck.wrong == deck.high == []

    @pytest.mark.parametrize("cards", [BENT, {**BENT, "curl": -2.0}, MIXED], ids=["bowed 2 mm", "bowed 2 mm the other way", "mixed"])
    def test_bent_cards_too(self, cards):
        for seed in (1, 2):
            deck = glided(feeder=cards, seed=seed)
            assert len(deck.out) == deck.n and deck.wrong == deck.high == []

    def test_double_sleeves_with_the_other_lip(self):
        for seed in (1, 2, 3):
            deck = glided(seed=seed, **TWO_SLEEVES)
            assert len(deck.out) == deck.n and deck.wrong == deck.high == []

    @pytest.mark.parametrize("turns", [1.0, 2.7], ids=["slow", "frantic"])
    def test_a_slow_hand_and_a_frantic_one(self, turns):
        """2.1 turns a second is what the tables are made with."""
        for seed in (1, 2, 3):
            deck = glided(seed=seed, hand=Turn(deal=turns))
            assert len(deck.out) == deck.n and deck.wrong == deck.high == []

    # a hand that stops
    STOPS = (1.3, 2.25, 3.2, 4.15)                     # turns of the crank

    def stopped(self, back: float) -> list:
        return [glided(seed=seed, hand=Turn(halts=tuple((t + seed / 24, back) for t in self.STOPS))) for seed in (1, 2, 3)]

    def test_it_may_stop_and_turn_back_as_far_as_the_pawl_lets_it(self):
        import glider_print as P
        for deck in self.stopped(1 / P.CLICKS):
            assert len(deck.out) == deck.n and deck.wrong == deck.high == []
            assert all(0 < late < 1 for late in deck.late)                     # each in its own place

    def test_without_the_pawl_a_place_goes_by_twice_and_gives_a_second_card(self):
        """The same stops, but it turns back 0.15 of a turn.  Then all the later cards come too early by one, and go to other piles than the pins had in mind.  Two of 36 such decks even jammed: do not leave the pawl out."""
        early = [sum(late is not None and late < 0 for late in deck.late) for deck in self.stopped(0.15)]
        assert sum(early) > 10

    # a full tray
    def test_the_last_cards_still_find_room_when_the_tray_is_nearly_full(self):
        for seed in (1, 2):
            deck = GliderRig(seed=seed, **NEARLY_FULL, **SLOTS).run()
            assert len(deck.out) == 14 and deck.wrong == deck.high == []


class TestWhatTheGliderTaught:
    """Each of these makes a mistake again, on purpose."""

    @staticmethod
    def furthest_foot(**cards) -> float:
        """mm from the middle wall: the furthest foot of the two inner piles, after 60 double-sleeved cards"""
        g = Glider(gate=TWO_SLEEVES["g"].gate, **cards)
        deck = GliderRig(n=60, seed=1, g=g, feeder=TWO_SLEEVES["feeder"], **SLOTS, watch_every=0.05).run()
        q, car = deck.last, deck.record[-1][1]
        up, over = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2), 2 * (q[:, 4] * q[:, 6] + q[:, 3] * q[:, 5])
        feet = q[:, 0] + car - np.sign(up) * over * GliderRig().rig().d.card_z / 2
        return max(abs(feet[k]) for k, (slot, side) in enumerate(deck.plan) if g.walls[slot + (side > 0)] == 0)

    def test_a_leaning_card_pushes_its_own_foot_away_so_the_low_wall_has_to_push_back(self):
        """Tests with neatly stacked piles were all fine.  But of whole decks of 140 cards two out of three jammed: the feet had crept to the low wall, the next card had to stand on them, and the hopper folded it over the wall.
        Now the foot of the low wall is like a steep roof."""
        assert self.furthest_foot() < 30 < 32.5 < self.furthest_foot(toe=(10.0, 0.0))

    @staticmethod
    def thrown_back(**band) -> float:
        """mm: so far a full hopper of 140 cards throws the deck back, away from the guard, while a very fast hand deals 14 of them"""
        deck = GliderRig(n=140, seed=26, hand=Turn(deal=2.6), only=14, watch_every=0.01, **SLOTS, **band).run()
        plate = np.array([row[5] for row in deck.record if row[0] > GliderRig.WAIT])
        return max(plate - np.minimum.accumulate(plate))

    def test_a_heavy_deck_in_a_fast_hand_needs_a_firm_band(self):
        """The hopper turns round five times a second.  With a soft band the deck left the guard for so long that a card fell in front of it, and all four tries with 140 cards jammed."""
        assert self.thrown_back() < 12 < 24 < self.thrown_back(stretch=0.03, band=5.0, tyre=10.0)

    @staticmethod
    def on_time(seed, **how) -> bool:
        """do all cards of a small bowed deck leave the gate in the quarter of a turn that is theirs?"""
        deck = GliderRig(**{"n": 16, "seed": seed, **SLOTS, **how}).run()
        return all(late is not None and 0.2 < late < 0.7 for late in deck.late)

    @pytest.mark.parametrize("deck", [dict(seed=2, feeder=dict(strips=5, curl=2)), dict(seed=23, feeder=dict(strips=5, curl=-2), band=9.9)], ids=["bowed forward", "bowed back, 100 cards behind them"])
    def test_the_springs_of_the_lip_must_be_weak(self, deck):
        """Once in a hundred bowed cards the foot of the next one slips into the gate beside the first.  The lip gives way, squeezes both, and brakes the first card.  With strong springs it stopped, the hopper went on, and folded it over the middle wall."""
        assert self.on_time(**deck)

    def test_what_the_lip_brakes_is_far_less_than_what_the_puller_pulls(self):
        """That is why: a card between the lip and its neighbour is held back by 0.4 of the springs' force.  The first remedy for the slipping feet was a stronger spring, 40 N.  It happened less often, and then it was worse."""
        brakes, pulls = (lambda press: 0.4 * press), GliderRig().pinch * GliderRig().rig().rubber
        assert brakes(GliderRig().press) < pulls / 2 and brakes(40.0) > 0.9 * pulls

    def test_the_lip_must_be_light_or_it_comes_back_too_late(self):
        """A card that rushes out snatches the next one along, as fast as itself.  Its foot knocks the lip aside.  Until the springs have pushed it back nothing holds that card, and the strip of rubber is only so high.
        With a lip of 10 g a second and a third card of a bent deck slipped through, and the middle wall caught all three."""
        rig, faster = GliderRig(), 1.35                                     # m/s, measured
        slips = lambda kg: 1000 * faster * math.sqrt(2 * 0.3e-3 * kg / rig.press)   # noqa: E731    mm, while it comes back 0.3 mm
        assert slips(rig.lips) < 0.5 * rig.g.lip < slips(0.010)

    def test_the_printed_lip_is_no_heavier_than_that(self, glider_solids):
        assert glider_solids["lip"].val().Volume() * 1.24e-6 < GliderRig().lips             # solid PLA, 1.24 g/cm3

    def test_the_foam_of_the_roller_and_the_rubber_bands_must_match(self):
        """The roller reaches 0.8 mm through the guard, so its foam decides how hard it can press.  Where the bands push much harder, the guard gets the rest, and that clamps the card: with cards bent forward a full hopper hardly moved.
        Where they push much less, the roller throws the deck back at each turn, and its rubber slips."""
        def shares(**rig):
            rig = GliderRig(**rig)
            return [rig.tyre * rig.g.poke / (rig.band + rig.stretch * deck) for deck in (0.0, 88.0)]                # with the last card, and with 140
        good = lambda both: max(both) < 1.2 and min(both) > 0.65            # noqa: E731
        assert good(shares())
        assert not good(shares(band=5.0, stretch=0.08, tyre=10.0)) and not good(shares(band=8.0, stretch=0.08, tyre=10.0)) and not good(shares(band=8.0, stretch=0.08, tyre=15.0))

    def test_the_puller_is_much_stronger_than_what_holds_the_card_back(self):
        """A card on its way out is clamped between the guard and the next card, and rubs on the shoe.  When the bands got firmer, nobody looked at the puller.
        One machine of 24 with random errors had a weak puller, a worn rubber and strong bands: there a card stayed halfway out, and the hopper struck it against a wall."""
        def spare(**rig):
            rig = GliderRig(**rig)
            cards, tape = rig.rig(), rig.g.slick
            return rig.pinch * (cards.rubber - tape) / ((tape + cards.mu) * (rig.band + rig.stretch * 88))            # with 140 cards
        assert spare() > 2.5 > 2 > spare(pinch=12.0)

    def test_a_worn_roller_needs_a_firm_band_for_the_last_cards(self):
        """The bands press least when the hopper is nearly empty.  A roller that has lost a third of its grip slipped there, the cards came late, and some decks jammed."""
        late = lambda **band: sum(x is None or x > 0.7 for seed in (1, 2, 5) for x in GliderRig(n=24, seed=seed, hand=Turn(deal=2.6), feeder=dict(rubber=0.6), **SLOTS, **band).run().late)      # noqa: E731
        assert late() <= 4 < 12 <= late(band=5.0, stretch=0.08, tyre=10.0)

    @staticmethod
    def lost(seed=1, **more) -> int:
        """so many cards did not get into their slot"""
        return len(GliderRig(seed=seed, **SLOTS, **more).run().wrong)

    @staticmethod
    def jump(**cards) -> float:
        """mm: so high the foot of a bent card comes off the floor again after it has landed.  The middle one of 32"""
        g, high = Glider(**cards), []
        for seed in (1, 2):
            deck = GliderRig(n=16, seed=seed, g=g, feeder=dict(strips=5, curl=-2), hand=Turn(deal=2.6), watch_every=0.002, **SLOTS).run()
            for k in range(16):
                foot = np.array([min(row[8][k][0][1], row[8][k][-1][1]) for row in deck.record]) - GliderRig().rig().d.card_z / 10 - g.floor_
                down = np.flatnonzero(foot < 1.5)
                if len(down):
                    high.append(foot[down[0]:down[0] + 40].max())           # in the next 0.08 s
        return float(np.median(high))

    def test_a_fast_puller_makes_bent_cards_jump(self):
        """Its rubber ran 2.5 times as fast as the roller's.  A bent card landed, bent further, sprang up like a bow, and the passing hopper folded it over the middle wall: with a fast hand in four of 32 small decks."""
        assert self.jump() < 3.8 < 4.4 < self.jump(faster=2.5)

    @staticmethod
    def leaning_wrong(**how) -> float:
        """of the cards in the two outer piles so many, as a part of 1, lean on the low wall and not on the outer one"""
        decks = [GliderRig(n=24, seed=seed, **SLOTS, **how).run() for seed in (1, 2, 3)]
        outer = [tilt * side for deck in decks for tilt, (slot, side) in zip(deck.tilts, deck.where) if Glider().walls[slot + (side > 0)]]
        return sum(tilt < 0 for tilt in outer) / len(outer)

    def test_the_hopper_must_still_glide_outwards_when_it_lets_go_of_an_outer_card(self):
        """Then the card tips outwards, on to its wall.  When the puller was made slower, the timing was left as it was, and the cards came too late: most of them leaned on the low wall.  Their tops stood where the next card comes down.
        Of whole decks of bent cards in a fast hand one in four jammed."""
        late = Glider(aim=15.0, faster=57 / 13 * 6.6 / 18, ridge=66.0)
        assert self.leaning_wrong() < 0.5 < 0.65 < self.leaning_wrong(g=late)

    def test_but_a_card_that_comes_too_early_stands_on_the_low_wall(self):
        """Then it is a lever, and with a fast hand it throws the whole deck out of the hopper."""
        assert self.lost(seed=1, n=24, hand=Turn(deal=2.6)) == 0
        assert max(self.lost(seed=seed, n=24, hand=Turn(deal=2.6), g=Glider(aim=27.0)) for seed in (1, 2)) >= 4

    def test_two_thin_bent_cards_must_not_fit_through_the_gate_together(self):
        thin = dict(seed=7, feeder=dict(card_t=0.5, strips=5, curl=-2))
        assert self.on_time(**thin)
        assert not self.on_time(**thin, g=Glider(gate=1.05))

    def test_cards_find_their_way_between_bent_ones_that_stand_askew(self):
        """Bent cards lean on the low wall about every second time, whatever the timing.  Here 70 of them stand in the tray like that, and the next ones dive in between."""
        assert self.lost(seed=1, n=76, already=70, askew=0.5, feeder=dict(strips=5, curl=-2)) == 0

    def test_without_a_low_wall_between_two_piles_a_bent_card_lies_across_both(self):
        bent = dict(n=8, feeder=dict(strips=5, curl=2))
        assert self.lost(**bent) == 0
        assert self.lost(**bent, g=Glider(ridge=0.0)) >= 4

    BEFORE = dict(half_at=31.9, half_foot=35.3, wave=(21.0, -23.1, -33.5, 22.5), aim=20.5)        # the low walls stood 1.5 mm further in

    @staticmethod
    def beside_the_edge(g: Glider, inner: bool, above=0.0, **how) -> float:
        """mm: how near the foot of a card passes the upper edge of the low wall, or a place so much above it.  Below 0 it is on the wrong side."""
        deck = GliderRig(n=16, only=12, g=g, hand=Turn(deal=2.6), watch_every=0.0005, **SLOTS, **how).run()
        edge, near = g.floor_ + g.ridge + above, []

        def foot(now, k):
            """(z, x) of the lower edge of card k"""
            if len(now) > 8:                                                # a bent one: the middles of its strips
                return min((p[1] - 67 / 5 / 2, p[0]) for p in now[8][k])
            x, _, z, w, a, b, c = now[7][k]
            return z - 33.5 * abs(1 - 2 * (a * a + b * b)), x - 33.5 * 2 * (a * c + w * b) * np.sign(1 - 2 * (a * a + b * b))
        for k, (slot, side) in enumerate(deck.plan[:12]):
            if ((slot, side) in ((0, 1), (1, -1))) == inner:
                now = next(x for x in deck.record if foot(x, k)[0] < edge)
                near.append((foot(now, k)[1] + now[1] - g.halves[slot]) * side)
        return min(near)

    @pytest.mark.parametrize("bow", [2, -2], ids=["bulging to the front", "to the back"])
    def test_a_bent_card_springs_up_beside_the_low_wall_and_the_next_one_needs_room(self, bow):
        """A whole deck of bent cards jammed.  A card for an outer pile had landed, sprung up again like a bow and leaned over the low wall.  The next one, for the inner pile, came down 3 mm beside the edge, met the top of the other one,
        and went to the wrong side.  It hung across the wall, and the one after it ran into it.  Now the low walls stand 1.5 mm further out, and the slot of the post brings the hopper half a millimetre further in."""
        room = lambda g: self.beside_the_edge(g, inner=True, seed=11, timestep=5e-5, feeder=dict(strips=5, curl=bow))          # noqa: E731
        assert room(Glider(**self.BEFORE)) < 0.5 < 3.5 < room(Glider())

    @pytest.mark.parametrize("room, clean", [(dict(outer=71.0, half_foot=36.8), False), ({}, True)], ids=["as it was", "now"])
    def test_a_tray_that_is_more_than_full_still_takes_the_last_cards(self, room, clean):
        """One of three whole decks of 140 cards jammed.  The last cards start a little later, because they rub on the plate, and a full pile stood so far out that they slid down its face.  The hopper did not wait, and dragged them over the pile.
        That is rare with 140 cards, so here it is 148.  Now the outer walls stand 2 mm further out, and the feet of the low walls 2.5 mm further in.  Each of the two alone was not enough."""
        deck = GliderRig(n=148, already=136, seed=10, upto="slots", hand=Turn(deal=2.6), g=replace(Glider(), **room)).run()
        assert (deck.wrong == []) is clean

    def test_what_the_inner_piles_get_the_outer_ones_must_not_lose(self):
        """At first only the walls were moved.  Then a flat card for an outer pile met the tops of the cards that lean there, and a deck jammed.  So now the roller lets go of a card 1.2 degrees later, when the hopper is further out.
        Much later would not do: then most of the outer cards lean the wrong way."""
        room = lambda g: self.beside_the_edge(g, inner=False, above=8.0, seed=1)                   # noqa: E731
        assert room(replace(Glider(), aim=20.5)) < room(Glider(**self.BEFORE)) < room(Glider())

    @staticmethod
    def torn_along(timestep: float, bow: float) -> list:
        """mm, smallest first.  A bent card slides by at 1.7 m/s.  The round foot of the next card swings against it and is held back from above, like in the hopper.  So far it gets torn along; in 40 tries, with the hinge a little further on each time."""
        import mujoco
        rig, MM, far = Rig(strips=5, curl=bow, seam=True, timestep=timestep), 1e-3, []
        card = rig._card(0, 0.6).replace("<freejoint/>", '<joint type="slide" axis="0 0 1"/>')
        for i in range(40):
            foot = (f'<body pos="{1.6*MM} 0 {(-55 + 6*i/40)*MM}"><joint name="side" type="slide" axis="1 0 0"/><joint name="along" type="slide" axis="0 0 1" frictionloss="2"/>'
                    f'<geom class="card" type="capsule" size="0.0003 0.0457" euler="{math.pi/2} 0 0" mass="0.0023"/></body>')
            m = mujoco.MjModel.from_xml_string(rig.world("0 0 0", card + foot))
            d = mujoco.MjData(m)
            side, along = (m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, x)] for x in ("side", "along"))
            d.qvel[side] = -0.3
            d.qfrc_applied[side] = -5
            for _ in range(round(7e-3 / timestep)):
                d.qvel[0] = -1.7
                mujoco.mj_step(m, d)
            far.append(-d.qpos[along] / MM)
        return sorted(far)

    @pytest.mark.parametrize("bow", [2, -2])
    def test_the_hinges_of_a_bent_card_can_tear_the_next_one_along_and_no_real_card_has_any(self, bow):
        """One of ten whole decks of bent cards jammed: a hinge came by just at the foot of the next card, hooked it and tore it through the gate, and two more after it.  That is arithmetic, not mechanics: everywhere else on the card
        the foot goes along for half a millimetre, and with half the time step at the hinges too.  So whole decks of bent cards are counted with half the step."""
        usual, fine = self.torn_along(1e-4, bow), self.torn_along(5e-5, bow)
        assert usual[20] < 0.7 and usual[-1] > 2
        assert fine[-1] < 0.8

    def test_a_stiff_plate_can_jam_where_no_card_would(self):
        """Most runs have cards like stiff plates, because those are quick to compute.  In one of 36 machines with errors such a plate stood between the lip and the pile, 0.4 mm away from the puller, and nothing pulled it.
        Then the hopper used it as a post and broke the pile with 16,000 N.  A real card is a soft beam: see what it takes to bend it to the puller, and what it can carry as a post.
        With cards that bend, the same machine dealt the same deck without a fault."""
        soft, long = Rig().stiff, 0.067                                     # N m2, and m from the lip to the foot
        from_lip = 0.008                                                    # m.  There the shoe pushes the card towards the puller
        newtons_to_bend = 0.4e-3 * 3 * soft * long / (from_lip * (long - from_lip)) ** 2
        newtons_as_a_post = math.pi ** 2 * soft / long ** 2
        assert newtons_to_bend < GliderRig().pinch / 20
        assert newtons_as_a_post < 2

    def test_a_straight_slot_for_the_crank_pin_is_wrong_for_the_inner_piles(self):
        """Then the hopper is as fast over the inner piles as over the outer ones, and as far out.  That is no trouble in an empty tray.  In a nearly full one there is no room for a card that comes down askew."""
        nearly_full = dict(n=128, already=120)
        assert self.lost(**nearly_full) == 0
        assert self.lost(**nearly_full, g=Glider(wave=(), knob=(22.5, 0.0))) >= 2


class TestAGliderAsItComesFromThePrinter:
    """Nobody has built one.  A machine that works only if everything is as it is drawn would be worth nothing, and so these have a gate that is 0.1 mm too narrow, a band that is a quarter too weak, a hand that turns too fast ...
    The README says how whole decks went in many of them."""

    def test_without_errors_it_is_the_machine_that_was_drawn(self):
        drawn = with_errors(3, much=0.0)
        assert drawn["g"] == Glider() and drawn["hand"] == Turn()
        assert GliderRig(**drawn).rig() == GliderRig(seed=3).rig()

    def test_each_machine_has_errors_of_its_own_and_always_the_same_ones(self):
        assert with_errors(1) == with_errors(1) != with_errors(2)

    def test_the_errors_are_as_large_as_those_of_a_home_printer_and_of_a_bag_of_springs(self):
        many = [with_errors(s) for s in range(200)]
        gates, bands = [m["g"].gate for m in many], [m["band"] for m in many]
        assert min(gates) < 0.75 and max(gates) > 0.97                      # mm.  It is drawn with 0.86
        assert min(bands) < 7.8 and max(bands) > 12.2                       # N.  10

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_it_deals_all_the_same(self, seed):
        deck = GliderRig(n=24, **SLOTS, **with_errors(seed)).run()
        assert len(deck.out) == 24 and deck.wrong == [] and deck.high == []


class TestHowTheGliderIsPutTogether:
    """The film and the sheet of glider_build.py.  That each piece can really go that way is tested with the parts, above."""

    @pytest.fixture
    def stages(self):
        import glider_build
        return glider_build.stages()

    def test_every_screw_comes_once_and_as_soon_as_its_two_parts_are_there(self, stages):
        import glider_print as P
        assert sorted(i for s in stages for i in s.screws) == list(range(len(P.screws())))
        for s in stages:
            assert all(set(P.screws()[i].parts) & set(s.step.pieces) for i in s.screws)

    def test_a_step_shows_only_what_is_there_by_then(self, stages):
        import glider_build as B
        for s in stages:
            seen = {n for n in B.shown(s, 0.0) if not n.startswith("screw")}
            assert seen == {*s.step.to, *s.step.pieces}

    def test_a_piece_comes_from_outside_and_ends_in_its_place(self, stages):
        import glider_build as B
        from glider_film import placed
        for s in stages:
            if not s.step.pieces:
                continue
            rest = placed({"crank": 0.0, "plate": 0.0 if "band_near" in s.step.pieces else B.P.ARMS, "strips": 0.0})
            first, last = B.shown(s, 0.0), B.shown(s, s.lasts)
            piece = s.step.pieces[0]
            assert np.linalg.norm(np.subtract(first[piece][12:15], last[piece][12:15])) > 50
            assert all(m[12:15] == pytest.approx(rest[n][12:15], abs=0.01) for n, m in last.items() if n in rest)

    def test_there_is_time_to_read_what_it_says_and_to_see_it_happen(self, stages):
        assert all(s.lasts >= max(s.moves if s.step.pieces else 0, 0.06 * len(" ".join(s.says))) for s in stages)
        assert sum(s.lasts for s in stages) < 120

    def test_the_two_places_where_a_tooth_matters_are_shown_from_near_by(self, stages):
        """The roller has to keep step with the hopper, and with the pins."""
        near_by = [s for s in stages if s.tags]
        assert len(near_by) == 2 and all(s.view[2] < 200 for s in near_by)


class TestTheGlidersFilm:
    """First the whole machine and the names of its parts, then one shuffle from the drop to the finished deck."""
    G = Glider()

    @pytest.fixture
    def run(self):
        """A stand-in for a run: the crank turns from 1 s to 13 s, and then the tray comes out for 1 s."""
        t = np.linspace(0, 16, 1601)
        return dict(t=t, crank=np.interp(t, [0, 1, 13], [30, 30, 9000]), strips=0 * t, plate=np.interp(t, [0, 1, 13], [60, 60, 0]), down=np.interp(t, [13.5, 14.5], [0, 80]), push=np.interp(t, [14.7, 15.5], [0, 30]),
                    cards=np.zeros((1601, 3, 7)) + [0, 0, 30, 1, 0, 0, 0], pins=np.zeros((1601, 11, 2)))

    @pytest.fixture
    def shots(self, run):
        from glider_film import storyboard
        return storyboard(run)

    # the story
    def test_it_finds_when_the_hand_turns_and_when_the_tray_comes_out(self, run):
        from glider_film import times
        assert times(run) == pytest.approx((1, 13, 13.5, 14.5, 16), abs=0.03)

    def test_it_begins_with_a_walk_round_the_empty_machine(self, shots):
        from car_film import frames
        seen = list(frames(shots[:1]))
        assert seen[-1]["turn"] - seen[0]["turn"] == pytest.approx(360, abs=1)
        assert all(f["above"] > 1000 for f in seen)                         # the deck is not there yet

    def test_the_shuffle_itself_is_shown_at_real_speed(self, shots):
        real = [s for s in shots if "real speed" in s.says]
        assert [s.lasts for s in real] == pytest.approx([s.stop - s.start for s in real])
        assert "12 seconds" in real[0].says

    def test_what_is_slowed_down_says_so(self, shots):
        turning = [s for s in shots if 1 <= s.start < s.stop <= 13]
        assert [s.says for s in turning if s.lasts > 1.1 * (s.stop - s.start) and "(slow)" not in s.says] == []

    def test_the_size_it_tells_is_the_size_of_the_machine(self, shots, glider_solids):
        import glider_print as P
        told = [float(v) for v in re.search(r"([\d.]+) x ([\d.]+) x ([\d.]+) cm", shots[0].says).groups()]
        x0, x1, y0, y1, z0, z1 = P.size(P.moved(glider_solids, crank=0.0))
        assert [(x1 - x0) / 10, (y1 - y0) / 10, (z1 - z0) / 10] == pytest.approx(told, abs=0.3)

    def test_the_hands_come_when_the_tray_is_out_and_go_inwards(self, run):
        """They used to stand in the tray all the time, and then to go apart: the sign was wrong."""
        from glider_film import scene
        x = lambda t: np.reshape(scene(run, t)[0]["hand1"], (4, 4)).T[0, 3]                       # noqa: E731
        assert x(10.0) == x(14.0) == 0                                      # that is where they wait, far below the table
        assert Glider().walls[-1] > x(15.0) > x(15.4) > 0

    # the parts in it
    def test_labels_point_at_parts_that_are_there(self, shots, glider_solids):
        assert {tag.on for s in shots for tag in s.tags} <= set(glider_solids)
        assert {name for s in shots for name in s.hide} <= set(glider_solids)

    def test_every_part_has_a_colour(self, glider_solids):
        from glider_film import COLOUR
        assert [n for n in glider_solids if n.rstrip("0123456789") not in COLOUR] == []

    def test_the_pin_of_the_crank_disc_stays_in_the_slot_of_the_post(self):
        """The post stands still; the hopper glides just so far that the pin fits."""
        import glider_print as P
        from glider_film import placed
        for crank in range(0, 360, 30):
            m = np.reshape(placed(dict(crank=float(crank)))["disc"], (4, 4)).T
            pin = m @ [P.DISC[0], 0, P.DISC[1] + self.G.sway, 1]            # it is drawn with the pin on top
            assert pin[0] == pytest.approx(P.guide(pin[2] - P.DISC[1]), abs=0.05)

    # what is drawn
    def test_the_browser_knows_every_part_that_is_put_somewhere(self, glider_solids):
        """The film stopped when the screws had a place and no shape."""
        import glider_print as P
        from glider_film import COLOUR, placed
        drawn = set(glider_solids) | set(P.driven())
        assert set(placed({"crank": 0.0})) <= drawn
        assert {n.rstrip("0123456789") for n in drawn} <= set(COLOUR)

    def test_no_screw_hangs_in_the_air_where_a_part_is_left_out(self):
        import glider_print as P
        from glider_film import loose
        assert {P.screws()[int(n[5:])].what for n in loose(("post",))} == {"post"}


class TestAFullDeckInTheGlider:
    """Some minutes each.  Drawn out of the walls and pushed together, the four piles are one deck."""

    @pytest.mark.parametrize("how, cards", [(dict(seed=1), 100), (dict(seed=2), 140), (dict(seed=3, **TWO_SLEEVES), 100)], ids=["100 cards", "140 cards", "100 in double sleeves"])
    def test_it_comes_out_as_one_deck(self, how, cards):
        deck = GliderRig(n=cards, **how).run()
        assert len(deck.out) == cards and deck.wrong == deck.high == []
        assert deck.deck["lean"] < 10
        assert deck.time < 16 * cards / 100
        assert deck.misplaced < 0.3 * cards                                 # the oldest card of a pile lies at its wall.  So the deck is nearly what the pins say: `Dealt.ideal`, and glider.passed counts like that

    def test_a_thin_deck_of_bent_cards_comes_out_too_but_it_may_stand_askew(self):
        """Its piles are so thin that they tip over when the walls are gone.  The push sets them up again, and a tap on the table does the rest."""
        deck = GliderRig(n=60, seed=4, feeder=BENT).run()
        assert len(deck.out) == 60 and deck.wrong == deck.high == []
        assert deck.deck["lean"] < 45 and deck.misplaced < 20
