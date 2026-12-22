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
    response, answer = ask(client, "extract", urls=[url], format="markdown")
    if not answer.get("results"):
        failed = answer.get("failed_results")
        raise NoAnswer(failed[0]["error"] if failed else "nothing came back")
    page = answer["results"][0]
    return Page(page.get("title") or "", page["raw_content"] or "", response.content)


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
        detail = answer.get("detail")
        raise NoAnswer(f"{response.status_code}: {(detail or {}).get('error', detail)}")
    return response, answer
