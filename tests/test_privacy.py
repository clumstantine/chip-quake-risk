"""What must never reach the public repository."""

import subprocess

import pytest

from chipquake.cli import main
from chipquake.privacy import find_leaks, scan

# Made up, and written in two pieces so that the check doesn't report its own tests.
EMAIL = "ann" + "@example.com"
WIDE_EMAIL = "ａｎｎ" + "＠ｅｘａｍｐｌｅ．ｃｏｍ"
PHONE = "+65" + " 9123 4567"


def test_finds_personal_details():
    assert find_leaks(f"write to {EMAIL}") == ["email address"]
    assert find_leaks(f"call {PHONE}") == ["phone number"]
    assert find_leaks("I went to Sample High School", ["sample high school"]) == [
        "blocklisted text"
    ]


def test_ignores_links_dates_and_noreply_addresses():
    assert find_leaks("https://example.jp/article.aspx?ID=1885 on 2026-12-18 21:54") == []
    assert find_leaks("https://example.org/@someone 1+student@users.noreply.github.com") == []


def test_a_time_zone_before_a_date_is_not_a_phone_number():
    assert find_leaks("at 21:54 GMT +8 2026-12-18, then +8 2026.12.19") == []


def test_finds_details_in_the_wide_letters_used_on_japanese_pages():
    assert find_leaks(WIDE_EMAIL) == ["email address"]


@pytest.mark.parametrize(
    "text",
    ["Sample High\nSchool", "SAMPLE-HIGH-SCHOOL", "sample_high_school.pdf", "samplehighschool"],
)
def test_a_blocklisted_name_is_found_however_it_is_written(text):
    assert find_leaks(text, ["Sample High School"]) == ["blocklisted text"]


def test_a_blocklisted_name_inside_a_longer_word_is_not_a_leak():
    assert find_leaks("Joann Tanaka reported it", ["Ann Tan"]) == []


def test_a_blocklisted_number_is_found_with_or_without_spaces():
    assert find_leaks("91234567", ["9123 4567"]) == ["blocklisted text"]
    assert find_leaks("9123-4567", ["91234567"]) == ["blocklisted text"]


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / "repo"
    git(folder.parent, "init", "-q", "repo")
    git(folder, "config", "user.name", "student")
    git(folder, "config", "user.email", "student@localhost")
    git(folder, "config", "commit.gpgsign", "false")
    return folder


def git(folder, *args):
    subprocess.run(["git", "-C", folder, *args], check=True)


def track(repo, name, text):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(repo, "add", name)


def test_scan_gives_the_file_and_line_but_never_the_detail_itself(repo):
    track(repo, "notes/工場.md", f"one\ntwo\nwrite to {EMAIL}\n")
    assert scan(repo) == ["notes/工場.md:3: email address"]


def test_scan_reads_only_files_git_tracks(repo):
    (repo / "draft.txt").write_text(EMAIL)
    assert scan(repo) == []


def test_scan_reads_file_names_too(repo):
    track(repo, "Sample_High_School.md", "nothing here")
    assert scan(repo, ["Sample High School"]) == [
        "Sample_High_School.md: blocklisted text in the file name"
    ]


def test_scan_finds_a_detail_that_was_saved_and_then_deleted(repo):
    # A push publishes every earlier version of a file, not only the latest one.
    track(repo, "contacts.md", f"write to {EMAIL}\n")
    git(repo, "commit", "-q", "-m", "Add contacts by mistake")
    git(repo, "rm", "-q", "contacts.md")
    git(repo, "commit", "-q", "-m", "Remove them")
    assert scan(repo) == ["contacts.md:1: email address in an earlier version"]


def test_the_command_fails_only_when_it_finds_something(repo, monkeypatch, capsys):
    monkeypatch.chdir(repo)
    track(repo, "a.md", "all good\n")
    assert main(["check-privacy"]) == 0
    track(repo, "a.md", f"write to {EMAIL}\n")
    assert main(["check-privacy"]) == 1
    assert "a.md:1: email address" in capsys.readouterr().out


def test_the_command_checks_the_whole_project_from_any_folder(repo, monkeypatch):
    track(repo, "a.md", f"write to {EMAIL}\n")
    track(repo, "tests/b.md", "all good\n")
    monkeypatch.chdir(repo / "tests")
    assert main(["check-privacy"]) == 1


def test_the_command_reads_a_private_blocklist(repo, tmp_path, monkeypatch):
    monkeypatch.chdir(repo)
    blocklist = tmp_path / "blocklist.txt"
    blocklist.write_text("# one entry per line\n\n---\nSample High School\n", encoding="utf-8")
    track(repo, "a.md", "# one entry per line\n")
    assert main(["check-privacy", "--blocklist", str(blocklist)]) == 0
    track(repo, "a.md", "I went to Sample High School\n")
    assert main(["check-privacy", "--blocklist", str(blocklist)]) == 1
