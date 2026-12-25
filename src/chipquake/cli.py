"""The `chipquake` command."""

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from chipquake import fetch
from chipquake.privacy import scan, top_folder
from chipquake.record import (
    forecasts_table,
    load_kept_running,
    load_shutdowns,
    outcomes_table,
)
from chipquake.search import collect, plain_queries, read_rows, read_words, targeted_queries
from chipquake.store import Article, ArticleStore


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chipquake")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("check-privacy", help="look for personal details")
    command.add_argument("--blocklist", type=Path, help="a private file, one word or name a line")
    command.set_defaults(run=check_privacy)

    command = commands.add_parser("tables", help="rebuild the two CSV tables from the records")
    command.set_defaults(run=build_tables)

    command = commands.add_parser("check-quotes", help="look for each quote in its saved article")
    command.add_argument("--private", type=Path, required=True, help="the private folder")
    command.set_defaults(run=check_quotes)

    command = commands.add_parser("save-links", help="save the page behind each link in a list")
    command.add_argument("file", type=Path, help="a CSV file with a `url` column")
    command.add_argument("--private", type=Path, required=True, help="the private folder")
    command.set_defaults(run=save_links)

    command = commands.add_parser("collect", help="run every search in data/search_windows.csv")
    command.add_argument("--private", type=Path, required=True, help="the private folder")
    command.add_argument("--max-credits", type=float, default=200, help="stop before spending more")
    command.set_defaults(run=run_searches)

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


def build_tables(args: argparse.Namespace) -> int:
    records = load_shutdowns(Path("data/shutdowns"))
    Path("data/shutdowns.csv").write_text(outcomes_table(records), encoding="utf-8")
    Path("data/forecasts.csv").write_text(forecasts_table(records), encoding="utf-8")
    print(f"{len(records)} shutdowns in the tables")
    return 0


def check_quotes(args: argparse.Namespace) -> int:
    store = ArticleStore(args.private / "articles")
    records = load_shutdowns(Path("data/shutdowns"))
    kept_running = load_kept_running(Path("data/kept_running.csv"))
    missing = [
        f"{record.id}: {quote.text} ({quote.url})"
        for record in [*records, *kept_running]
        for quote in store.missing_quotes(record)
    ]
    print(*missing, f"{len(missing)} quotes missing", sep="\n")
    return 1 if missing else 0


def save_links(args: argparse.Namespace) -> int:
    """The list can also have a `published` column, for a date read from the page itself."""
    store = ArticleStore(args.private / "articles")
    saved = problems = 0
    with fetch.connect() as client:
        for row in read_rows(args.file):
            url = row["url"].strip()
            if not url:
                continue
            now = datetime.now(UTC)
            try:
                page = fetch.fetch_page(url, client)
            except fetch.NoAnswer as error:
                print(f"not saved: {url} ({error})")
                problems += 1
                continue
            found = {"engine": "by hand", "kind": "by hand", "query": "", "rank": None}
            article = Article(
                url=url,
                title=page.title,
                text=page.text,
                published=row.get("published") or None,
                published_from="page",
                fetched_at=now,
                found_by=[found | {"found_at": now}],
            )
            store.save(article, page.raw)
            if article.status == "unreadable":
                print(f"unreadable: {url}")
                problems += 1
            else:
                saved += 1
    print(f"{saved} saved, {problems} not saved")
    return 1 if problems else 0


def run_searches(args: argparse.Namespace) -> int:
    terms, windows = (read_rows(Path(f"data/search_{name}.csv")) for name in ("terms", "windows"))
    words = read_words(Path("data/shutdown_words.csv"))
    queries = plain_queries(terms, windows) + targeted_queries(terms, words, windows)
    with fetch.connect() as client:
        store = ArticleStore(args.private / "articles")
        report = collect(queries, store, client, args.max_credits)
    print(*report.problems, sep="\n", end="\n" if report.problems else "")
    print(
        f"{report.saved} saved, {report.copies} copies, {report.cut_short} cut short,"
        f" {report.unreadable} unreadable, {report.failed} failed, about {report.credits:g} credits"
    )
    if report.not_run:
        print(f"{report.not_run} searches not run: the credit limit was reached")
    return 1 if report.problems or report.not_run else 0
