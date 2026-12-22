"""The `chipquake` command."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from chipquake.privacy import scan, top_folder


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chipquake")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("check-privacy", help="look for personal details")
    command.add_argument("--blocklist", type=Path, help="a private file, one word or name a line")
    command.set_defaults(run=check_privacy)

    args = parser.parse_args(argv)
    return args.run(args)


def check_privacy(args: argparse.Namespace) -> int:
    blocklist = []
    if args.blocklist:
        lines = args.blocklist.read_text(encoding="utf-8").splitlines()
        blocklist = [x for x in lines if any(map(str.isalnum, x)) and not x.startswith("#")]
    found = scan(top_folder(Path.cwd()), blocklist)
    print(*found, f"{len(found)} personal details found", sep="\n")
    return 1 if found else 0
