"""Compatibility entry point for the MacMimic S49 walking package."""
import argparse
from pathlib import Path

from stage_walk import stage as stage_walk


def stage(base, mac, out):
    stage_walk(base, mac, out, actor="mac-mimic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "mac", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    stage(args.base, args.mac, args.out)
