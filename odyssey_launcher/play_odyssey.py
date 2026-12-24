#!/usr/bin/env python3
"""Play Odyssey: The Legend of Nemesis in Systemless, at double size.

    python3 play_odyssey.py                  # twice the size, if it fits
    python3 play_odyssey.py --size original  # the size you had before
    python3 play_odyssey.py --size full      # fill the whole display
    python3 play_odyssey.py --walk-with-arrows
    python3 play_odyssey.py --dry-run        # say what it would do, do nothing

The game itself is never modified. The launcher only picks Systemless options:

* It finds the copy of the game you already play from Systemless's own save
  records, so your existing characters are there.
* It copies your saves aside before each launch, if they changed, to
  ~/Library/Application Support/Odyssey Launcher/backups (the newest 20).
* It enlarges by a whole number, so every pixel of the original art becomes an
  equal square block: no smoothing and no uneven edges.

It magnifies the picture and leaves the game's own 800x600 screen alone:

* On a 1600x1200 screen Odyssey does not start (Systemless 0.148: AddressOverflow).
* On a 640x480 screen it starts, but each saved character remembers its window
  positions, so characters saved at 800x600 open with the map partly off screen.

Odyssey walks with the numeric keypad and uses the arrow keys for the inventory.
--walk-with-arrows makes the arrow keys walk, for keyboards with no keypad; the
inventory then needs the mouse. The game can also change its own keys, under
Preferences > Configure Game Keys.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HOME = Path.home()
SYSTEMLESS_SAVES = HOME / "Library/Application Support/Systemless/saves"
BACKUPS = HOME / "Library/Application Support/Odyssey Launcher/backups"
BACKUPS_TO_KEEP = 20

GUEST_WIDTH, GUEST_HEIGHT = 800, 600  # Systemless's normal screen
# Systemless moves the game's menus to the Mac's own menu bar and hides this
# strip of the game's screen.
GUEST_MENU_HEIGHT = 20
TITLE_BAR_POINTS = 32
MAX_DISPLAY_SCALE = 8  # Systemless's own limit


class LaunchError(Exception):
    """A problem the player can fix; shown without a traceback."""


# --- How big should the window be? -----------------------------------------


@dataclass(frozen=True)
class Display:
    """The part of the screen free of the menu bar and Dock, in Mac points."""

    width: float
    height: float
    pixels_per_point: float  # 2 on Retina, 1 otherwise


@dataclass(frozen=True)
class WindowPlan:
    scale: int  # screen pixels per game pixel
    enlargement: float  # compared with Systemless's normal window
    wanted: float

    @property
    def fits_as_wanted(self):
        return self.enlargement >= self.wanted


def plan_window(display, wanted=2.0):
    """The largest whole-number scale, up to `wanted` times normal, that fits.

    Systemless's normal window uses one point per game pixel, and its
    --display-scale counts physical pixels. So on a Retina display "normal" is
    already 2, and double is 4.
    """
    density = display.pixels_per_point
    room_across = display.width * density / GUEST_WIDTH
    room_down = (display.height - TITLE_BAR_POINTS) * density / (GUEST_HEIGHT - GUEST_MENU_HEIGHT)
    scale = max(1, int(min(wanted * density, room_across, room_down, MAX_DISPLAY_SCALE)))
    return WindowPlan(scale, scale / density, wanted)


def read_display():
    """Ask macOS about the main display."""
    script = (
        "ObjC.import('AppKit'); const s = $.NSScreen.mainScreen, v = s.visibleFrame;"
        "JSON.stringify([v.size.width, v.size.height, s.backingScaleFactor])"
    )
    try:
        out = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", script],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout
        return Display(*json.loads(out))
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as error:
        raise LaunchError(f"Could not read the display size from macOS: {error}")


# --- Which copy of the game? -----------------------------------------------


def looks_like_odyssey(path):
    name = Path(path).name.lower()
    return "odyssey" in name or "legend of nemesis" in name


def newest_change(folder):
    return max((p.stat().st_mtime for p in folder.rglob("*") if p.is_file()), default=0)


def find_game(saves_root):
    """The Odyssey archive played most recently, from Systemless's records.

    Systemless keeps one save folder per distinct archive, and its
    manifest.json lists where that archive has been launched from.
    """
    candidates = []
    for manifest in saves_root.glob("*/manifest.json"):
        try:
            paths = json.loads(manifest.read_text())["source_paths"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        existing = [Path(p) for p in paths if looks_like_odyssey(p) and Path(p).exists()]
        if existing:
            candidates.append((newest_change(manifest.parent), existing[-1]))
    if not candidates:
        raise LaunchError(
            "Systemless has no record of an Odyssey game that is still where it was.\n"
            "Give its location once: play_odyssey.py /path/to/OdysseyFreeware.sit.hqx"
        )
    return max(candidates)[1]


# --- Keeping the saves safe -------------------------------------------------


def fingerprint(folder):
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        for part in (str(path.relative_to(folder)).encode(), path.read_bytes()):
            digest.update(len(part).to_bytes(8, "big") + part)
    return digest.hexdigest()


def back_up_saves(save_dir, backups, now=None):
    """Copy the saves aside; returns the new backup, or None if none is needed."""
    if not save_dir.is_dir() or not any(p.is_file() for p in save_dir.rglob("*")):
        return None
    group = backups / save_dir.name
    group.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in group.iterdir() if p.is_dir() and not p.name.startswith("."))
    if existing and fingerprint(existing[-1]) == fingerprint(save_dir):
        return None
    stamp = time.strftime("%Y-%m-%d %H.%M.%S", now or time.localtime())
    # Copy under a temporary name, so an interrupted copy never looks complete.
    partial = group / f".{stamp}.partial"
    shutil.copytree(save_dir, partial, dirs_exist_ok=True)
    backup = group / stamp
    partial.rename(backup)
    for old in (existing + [backup])[:-BACKUPS_TO_KEEP]:
        shutil.rmtree(old)
    return backup


# --- Running Systemless ------------------------------------------------------


def find_systemless():
    found = shutil.which("systemless")
    if found:
        return found
    for folder in ("/opt/homebrew/bin", "/usr/local/bin", str(HOME / ".cargo/bin")):
        if os.access(f"{folder}/systemless", os.X_OK):
            return f"{folder}/systemless"
    raise LaunchError("Systemless is not installed: brew install benletchford/tap/systemless")


def systemless_text(systemless, *arguments):
    result = subprocess.run([systemless, *arguments], capture_output=True, text=True)
    if result.returncode:
        raise LaunchError(f"systemless {' '.join(arguments)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def build_command(systemless, game, size, plan=None, walk_with_arrows=False):
    command = [systemless, str(game)]
    if size == "double":
        command += ["--display-scale", str(plan.scale)]
    elif size == "full":
        command += ["--fullscreen"]
    if walk_with_arrows:
        command += ["--arrows-as-numpad"]
    return command


def describe(size, plan=None):
    if size == "original":
        return "Original size."
    if size == "full":
        return "Full screen. This may not be an exact multiple, so some edges can look uneven."
    if plan.fits_as_wanted:
        return "Double size."
    return (
        f"Double size does not fit this display, so using {plan.enlargement:g}x, the largest "
        "size that fits and stays sharp. For bigger, use --size full or a larger display."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Play Odyssey: The Legend of Nemesis.")
    parser.add_argument("game", nargs="?", type=Path, help="only needed if it can't be found")
    parser.add_argument("--size", choices=["double", "original", "full"], default="double")
    parser.add_argument("--walk-with-arrows", action="store_true",
                        help="arrow keys walk instead of moving through the inventory")
    parser.add_argument("--dry-run", action="store_true", help="explain, but change nothing")
    options = parser.parse_args(argv)
    try:
        systemless = find_systemless()
        game = options.game or find_game(SYSTEMLESS_SAVES)
        if not game.exists():
            raise LaunchError(f"There is no file at {game}")
        plan = None
        if options.size == "double":
            plan = plan_window(read_display())
            if plan.enlargement <= 1:
                print("A bigger window does not fit this display.")
                options.size = "full"
        command = build_command(systemless, game, options.size, plan, options.walk_with_arrows)
        needed = [word for word in command if word.startswith("--")]
        help_text = systemless_text(systemless, "--help")
        if any(option not in help_text for option in needed):
            raise LaunchError("This Systemless is too old: brew upgrade systemless")
        print(f"Game: {game}\n{describe(options.size, plan)}")
        if options.dry_run:
            print("Would run:", " ".join(command))
            return 0
        backup = back_up_saves(Path(systemless_text(systemless, str(game), "--save-dir")), BACKUPS)
        if backup:
            print(f"Saves backed up to: {backup}")
        return subprocess.run(command).returncode
    except LaunchError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
