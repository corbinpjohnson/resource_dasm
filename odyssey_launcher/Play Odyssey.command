#!/bin/sh
# Double-click in Finder to play. Options for play_odyssey.py can go at the end.
cd "$(dirname "$0")" && exec python3 play_odyssey.py "$@"
