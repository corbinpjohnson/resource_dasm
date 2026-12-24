"""What the Odyssey launcher does, told as tests.

    python3 -m unittest -v test_play_odyssey

Read top to bottom:
    1. How big is the window?
    2. Which copy of the game is played?
    3. How are saves kept safe?
    4. What happens when you launch?
"""

import contextlib
import io
import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import play_odyssey as launcher
from play_odyssey import Display, LaunchError, back_up_saves, find_game, plan_window

BIG_RETINA = Display(width=2560, height=1415, pixels_per_point=2)  # 27-inch 5K
BIG_ORDINARY = Display(width=2560, height=1415, pixels_per_point=1)  # 27-inch 1440p
LAPTOP_14_INCH = Display(width=1512, height=944, pixels_per_point=2)
LAPTOP_13_INCH = Display(width=1440, height=875, pixels_per_point=2)


class TemporaryFolderTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, relative_path, text=""):
        path = self.folder / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path


class Test1_HowBigIsTheWindow(unittest.TestCase):
    def test_double_size_on_a_retina_display_is_four_pixels_per_game_pixel(self):
        # The normal window already uses two, so asking for two changes nothing.
        plan = plan_window(BIG_RETINA)
        self.assertEqual((plan.scale, plan.enlargement), (4, 2.0))

    def test_double_size_on_an_ordinary_display_is_two_pixels_per_game_pixel(self):
        plan = plan_window(BIG_ORDINARY)
        self.assertEqual((plan.scale, plan.enlargement), (2, 2.0))

    def test_a_laptop_gets_the_largest_size_that_fits(self):
        plan = plan_window(LAPTOP_14_INCH)
        self.assertEqual((plan.scale, plan.enlargement), (3, 1.5))
        self.assertFalse(plan.fits_as_wanted)

    def test_the_window_and_its_title_bar_never_overflow_the_display(self):
        for density in (1, 2):
            for width in range(900, 3000, 50):
                for height in range(700, 1700, 25):
                    plan = plan_window(Display(width, height, density))
                    with self.subTest(width=width, height=height, density=density):
                        self.assertLessEqual(800 * plan.scale / density, width)
                        self.assertLessEqual(580 * plan.scale / density + 32, height)

    def test_a_tiny_display_still_gets_a_window(self):
        self.assertEqual(plan_window(Display(640, 400, 1)).scale, 1)

    def test_the_player_is_told_when_double_does_not_fit(self):
        self.assertEqual(launcher.describe("double", plan_window(BIG_RETINA)), "Double size.")
        self.assertIn("1.5x", launcher.describe("double", plan_window(LAPTOP_14_INCH)))


class Test2_WhichCopyOfTheGameIsPlayed(TemporaryFolderTest):
    def played(self, archive, at, record):
        """Record that Systemless ran `archive`, last saving at time `at`."""
        manifest = self.write(f"saves/{record}/manifest.json",
                              json.dumps({"source_paths": [str(archive)]}))
        os.utime(manifest, (at, at))

    def find(self):
        return find_game(self.folder / "saves")

    def test_it_is_the_copy_systemless_has_already_played(self):
        game = self.write("anywhere/OdysseyFreeware.sit.hqx")
        self.played(game, at=100, record="a")
        self.assertEqual(self.find(), game)

    def test_the_most_recently_played_copy_wins(self):
        old, new = self.write("old/Odyssey.sit"), self.write("new/Odyssey.sit")
        self.played(new, at=200, record="a")
        self.played(old, at=100, record="b")
        self.assertEqual(self.find(), new)

    def test_other_games_are_ignored_even_in_a_folder_named_odyssey(self):
        self.played(self.write("odyssey-port/Marathon.sit"), at=300, record="a")
        with self.assertRaises(LaunchError):
            self.find()

    def test_a_copy_that_has_been_moved_away_is_ignored(self):
        self.played(self.folder / "gone/Odyssey.sit", at=300, record="a")
        with self.assertRaises(LaunchError):
            self.find()

    def test_an_unreadable_record_does_not_hide_the_others(self):
        self.write("saves/broken/manifest.json", "not json")
        game = self.write("Odyssey.sit")
        self.played(game, at=100, record="a")
        self.assertEqual(self.find(), game)

    def test_with_no_record_the_player_is_told_how_to_name_the_file(self):
        with self.assertRaisesRegex(LaunchError, "Give its location once"):
            self.find()


class Test3_HowSavesAreKeptSafe(TemporaryFolderTest):
    def setUp(self):
        super().setUp()
        self.saves = self.folder / "saves/abc"
        self.backups = self.folder / "backups"

    def back_up(self, day):
        return back_up_saves(self.saves, self.backups,
                             time.struct_time((2026, 1, day, 12, 0, 0, 0, day, 0)))

    def test_every_save_file_is_copied(self):
        self.write("saves/abc/Wally/data.fork", "level 1")
        backup = self.back_up(day=1)
        self.assertEqual((backup / "Wally/data.fork").read_text(), "level 1")

    def test_nothing_is_copied_when_nothing_changed(self):
        self.write("saves/abc/Wally", "level 1")
        self.back_up(day=1)
        self.assertIsNone(self.back_up(day=2))

    def test_a_changed_save_leaves_the_earlier_backup_alone(self):
        self.write("saves/abc/Wally", "level 1")
        first = self.back_up(day=1)
        self.write("saves/abc/Wally", "level 2")
        second = self.back_up(day=2)
        self.assertEqual((first / "Wally").read_text(), "level 1")
        self.assertEqual((second / "Wally").read_text(), "level 2")

    def test_only_the_oldest_backups_are_cleared_out(self):
        for day in range(1, 23):
            self.write("saves/abc/Wally", f"day {day}")
            self.back_up(day)
        kept = sorted((self.backups / "abc").iterdir())
        self.assertEqual(len(kept), 20)
        self.assertEqual((kept[0] / "Wally").read_text(), "day 3")

    def test_a_first_time_player_has_nothing_to_back_up(self):
        self.assertIsNone(self.back_up(day=1))
        self.assertFalse(self.backups.exists())


class Test4_WhatHappensWhenYouLaunch(TemporaryFolderTest):
    """Runs the launcher against a stand-in Systemless that logs its arguments."""

    def setUp(self):
        super().setUp()
        self.log = self.folder / "log"
        self.game = self.write("Odyssey.sit")
        self.write("saves/abc/manifest.json", json.dumps({"source_paths": [str(self.game)]}))
        self.install_systemless("--display-scale --fullscreen --arrows-as-numpad --save-dir")

    def install_systemless(self, supported_options):
        program = self.write("bin/systemless", f"""#!/bin/sh
case "$*" in
  --help) echo "{supported_options}";;
  *--save-dir) echo "{self.folder}/saves/abc";;
  *) echo "$@" >> "{self.log}";;
esac
""")
        program.chmod(program.stat().st_mode | stat.S_IXUSR)

    def launch(self, *arguments, display=BIG_RETINA):
        output = io.StringIO()
        with mock.patch.object(launcher, "find_systemless", lambda: f"{self.folder}/bin/systemless"), \
             mock.patch.object(launcher, "SYSTEMLESS_SAVES", self.folder / "saves"), \
             mock.patch.object(launcher, "BACKUPS", self.folder / "backups"), \
             mock.patch.object(launcher, "read_display", lambda: display), \
             contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            self.exit_status = launcher.main(list(arguments))
        return output.getvalue()

    def launched_with(self):
        return self.log.read_text().strip() if self.log.exists() else None

    def test_by_default_the_game_opens_at_double_size(self):
        self.launch()
        self.assertEqual(self.launched_with(), f"{self.game} --display-scale 4")

    def test_a_display_with_no_room_for_a_bigger_window_gets_full_screen(self):
        self.launch(display=LAPTOP_13_INCH)
        self.assertEqual(self.launched_with(), f"{self.game} --fullscreen")

    def test_the_games_own_screen_size_is_never_changed(self):
        # Saved characters remember window positions; another size hides the map.
        for size in ("double", "original", "full"):
            self.launch("--size", size)
        self.assertNotIn("--screen-size", self.launched_with())

    def test_the_arrow_keys_walk_only_when_asked(self):
        self.launch("--size", "original", "--walk-with-arrows")
        self.assertEqual(self.launched_with(), f"{self.game} --arrows-as-numpad")

    def test_original_size_adds_no_options_at_all(self):
        self.launch("--size", "original")
        self.assertEqual(self.launched_with(), str(self.game))

    def test_full_screen(self):
        self.launch("--size", "full")
        self.assertEqual(self.launched_with(), f"{self.game} --fullscreen")

    def test_saves_are_backed_up_before_playing(self):
        self.assertIn("Saves backed up to", self.launch())
        self.assertEqual(len(list((self.folder / "backups/abc").iterdir())), 1)

    def test_a_dry_run_changes_nothing(self):
        self.assertIn("Would run", self.launch("--dry-run"))
        self.assertIsNone(self.launched_with())
        self.assertFalse((self.folder / "backups").exists())

    def test_an_old_systemless_is_explained_instead_of_launched(self):
        self.install_systemless("--save-dir")
        self.assertIn("brew upgrade systemless", self.launch())
        self.assertEqual(self.exit_status, 1)
        self.assertIsNone(self.launched_with())

    def test_a_mistyped_location_is_explained(self):
        self.assertIn("There is no file at", self.launch("/no/such/Odyssey.sit"))
        self.assertIsNone(self.launched_with())


if __name__ == "__main__":
    unittest.main()
