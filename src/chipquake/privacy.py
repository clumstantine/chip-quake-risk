"""Find personal details before they reach the public repository."""

import re
import subprocess
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path

EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@"
    r"(?!users\.noreply\.github\.com)(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"
)
PHONE = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ ().-]*\d){7,12}(?!\d)")
DATE = re.compile(r"\d{4}[-./]\d{1,2}[-./]\d{1,2}")


def find_leaks(text: str, blocklist: Sequence[str] = ()) -> list[str]:
    """Say what kinds of personal detail the text holds, in the order they appear."""
    return [kind for _, kind in _find(text, blocklist)]


def leaks_by_line(name: str, content: bytes, blocklist: Sequence[str] = ()) -> list[str]:
    text = unicodedata.normalize("NFKC", content.decode("utf-8", errors="replace"))
    return [f"{name}:{text.count('\n', 0, at) + 1}: {kind}" for at, kind in _find(text, blocklist)]


def scan(root: Path, blocklist: Sequence[str] = ()) -> list[str]:
    """Check every file git tracks, and every earlier version that hasn't been pushed yet.

    Each line gives the file, the line number and the kind of detail. It never repeats the detail,
    because anyone can read the public repository's test logs.
    """
    found = []
    for name in _git(root, "ls-files", "-z").decode().split("\0"):
        if not (root / name).is_file():
            continue
        found += [f"{name}: {kind} in the file name" for kind in find_leaks(name, blocklist)]
        found += leaks_by_line(name, (root / name).read_bytes(), blocklist)
    for name, content in _unpushed_versions(root):
        if not (root / name).is_file() or (root / name).read_bytes() != content:
            earlier = leaks_by_line(name, content, blocklist)
            found += [f"{line} in an earlier version" for line in earlier]
    return found


def top_folder(inside: Path) -> Path:
    return Path(_git(inside, "rev-parse", "--show-toplevel").decode().strip())


def _find(text: str, blocklist: Sequence[str]) -> list[tuple[int, str]]:
    text = unicodedata.normalize("NFKC", text)
    without_dates = DATE.sub(lambda date: " " * len(date[0]), text)
    found = [(match.start(), "email address") for match in EMAIL.finditer(text)]
    found += [(match.start(), "phone number") for match in PHONE.finditer(without_dates)]
    for entry in blocklist:
        found += [(match.start(), "blocklisted text") for match in _pattern(entry).finditer(text)]
    return sorted(found)


def _pattern(entry: str) -> re.Pattern[str]:
    """Match a blocklist entry whatever its capitals, and whatever separates its words."""
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", entry))
    if all(word.isdigit() for word in words):
        words = list("".join(words))
    return re.compile(
        r"(?<![^\W_])" + r"[\W_]*".join(map(re.escape, words)) + r"(?![^\W_])", re.IGNORECASE
    )


def _unpushed_versions(root: Path) -> Iterator[tuple[str, bytes]]:
    """Every version of every file in the saved changes that no other copy of the project has."""
    if not _git(root, "for-each-ref", "refs/heads"):
        return
    listed = _git(root, "rev-list", "--objects", "--branches", "--not", "--remotes").decode()
    for line in listed.splitlines():
        object_id, _, name = line.partition(" ")
        if name and _git(root, "cat-file", "-t", object_id).strip() == b"blob":
            yield name, _git(root, "cat-file", "blob", object_id)


def _git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", root, *args], check=True, capture_output=True).stdout
