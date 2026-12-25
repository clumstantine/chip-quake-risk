"""Read web pages through Tavily, a search service that can open most news and company sites."""

import os
from dataclasses import dataclass

import httpx


class NoAnswer(Exception):
    """The service couldn't do what we asked. The message says why."""


@dataclass(frozen=True)
class Page:
    title: str
    text: str
    raw: bytes  # exactly what the service sent


def connect() -> httpx.Client:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise SystemExit("Set TAVILY_API_KEY to your own key. A free one from tavily.com will do.")
    return httpx.Client(
        base_url="https://api.tavily.com", headers={"Authorization": f"Bearer {key}"}, timeout=90
    )


def fetch_page(url: str, client: httpx.Client) -> Page:
    response, answer = ask(client, "extract", urls=[url], format="text")
    [page, *_] = answer.get("results") or [{}]
    if not page.get("raw_content"):
        failed = answer.get("failed_results")
        raise NoAnswer(_reason(failed) if failed else "nothing came back")
    return Page(page.get("title") or "", page["raw_content"], response.content)


def ask(client: httpx.Client, service: str, **question) -> tuple[httpx.Response, dict]:
    """Send one question to Tavily, and turn every kind of failure into NoAnswer."""
    try:
        response = client.post(f"/{service}", json=question)
    except httpx.HTTPError as error:
        raise NoAnswer(str(error)) from error
    try:
        answer = response.json()
    except ValueError as error:
        reason = "" if response.is_success else f"{response.status_code}: "
        raise NoAnswer(f"{reason}the answer isn't JSON") from error
    if response.is_error:
        raise NoAnswer(f"{response.status_code}: {_reason(answer)}")
    if not isinstance(answer, dict):
        raise NoAnswer("the answer isn't what we expected")
    return response, answer


def _reason(answer: object) -> str:
    """The service's own words, which can be a sentence, or inside a list or a dictionary."""
    if isinstance(answer, list) and answer:
        return _reason(answer[0])
    if isinstance(answer, dict | list):
        inside = [answer[key] for key in ("detail", "error", "msg") if key in answer]
        return _reason(inside) if inside else "no reason given"
    return str(answer)
