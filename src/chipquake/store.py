"""Keep full articles in the private folder, and check that quotes are really in them.

Each article has its own folder, holding what we know about it (`meta.json`), its text, and exactly
what the search engine or website sent. A page that changes keeps every version.
"""

import hashlib
import json
import re
import tomllib
import unicodedata
from collections.abc import Iterator
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import AwareDatetime, Field

from chipquake.record import MONTHS, NUMBER, KeptRunning, Model, Quote, Shutdown

TRACKING = re.compile(r"(?:utm_\w+|fbclid|gclid|msclkid|igshid|mc_[ce]id)(?:=|$)")
# A number, or a whole date or time, such as "7", "9月3日", "9월 3일", "July 28, 2026" or "09:00"
_part = rf"(?:\d+|{'|'.join(MONTHS)})"
NUMBER_OR_DATE = re.compile(rf"{_part}(?:[-/.:,年月日년월일\s]+{_part})*[日일]?|{NUMBER.pattern}")
# A length of time or a share of output in figures: "26 days", "day 26", 26日後, 26天, "90%"
RECOVERY = re.compile(
    r"(?i:day\s\d+|\d+[-\s](?:\w+\s)?(?:hour|day|week|month)s?\b|\d+(?:\.\d+)?\s?(?:%|per\s?cent))"
    r"|\d+(?:日(?:間|後|后|內|内|ぶり)|天|週|周|星期|[個个ヶケかカヵ箇]月|時間|小時|小时)"
    r"|\d+(?:일\s?(?:만|간|뒤|후|동안)|주|개월|시간)"
)
# Words that say something is running again
RESTART = re.compile(
    r"(?i:restor|resum|restart|recover|normal|full|\b(?:back|running)\b)"
    r"|再開|復旧|回復|稼働|再开|恢復|恢复|復工|复工|復機|재개|복구|정상|가동"
)
# A plant or its output. Without one of these, "full" or "back" is usually part of a website's menu.
PLANT = re.compile(
    r"(?i:produc|output|operation|plant|factor|wafer|\b(?:fab|line)s?\b)"
    r"|生産|稼働|操業|工場|ライン|復旧|生產|生产|產能|产能|產線|产线|廠|厂|復工|复工|復機"
    r"|생산|가동|공장|라인"
)
# What a site says where it stops for people who don't pay. Add the words of each new site we meet.
PAYWALL = re.compile(
    r"残り\W{0,4}[\d,]+\W{0,4}文字|この記事は(?:有料)?会員限定"
    r"|(?i:this article is for\W*subscribers only|subscribe to continue reading)"
)
KANA = "\u3041-\u3096\u30a1-\u30fa\u30fc"
HANGUL = "\u1100-\u11ff\u3130-\u318f\uac00-\ud7af"
HAN = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
OUR_LETTERS = re.compile(f"[A-Za-z{KANA}{HANGUL}{HAN}]")
WEB_ADDRESS = re.compile(r"\]\([^)]*\)|https?://\S+")
COMMON_ENGLISH = re.compile(r"(?i:\b(?:the|and|of|to|for|with|that|from|by)\b)")
WORD = re.compile(r"[^\W\d_]+")
CUT_AT = 10_240  # bytes: where the search service stops when a page is long
STATUSES = ("unreadable", "cut short", "ok")  # from worst to best


def clean_url(url: str) -> str:
    """One address for one page, without tracking codes or a position on the page."""
    parts = urlsplit(url.strip())
    query = "&".join(part for part in parts.query.split("&") if not TRACKING.match(part))
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, query, ""))


def detect_language(text: str) -> str:
    """Tell en, zh, ja and ko apart by their letters. Japanese is the one that uses kana."""
    text = WEB_ADDRESS.sub(" ", unicodedata.normalize("NFKC", text))
    letters = max(1, sum(map(str.isalpha, text)))
    for language, script, share in (("ja", KANA, 0.05), ("ko", HANGUL, 0.2), ("zh", HAN, 0.2)):
        if len(re.findall(f"[{script}]", text)) >= share * letters:
            return language
    return "en"


def is_cut_short(text: str) -> bool:
    """Whether the search service stopped partway. It never splits a letter of up to four bytes."""
    return CUT_AT - 4 < len(text.encode()) <= CUT_AT


def _status(text: str, language: str) -> str:
    """A page is unreadable if it's too short to be an article, its letters came out wrong, or it's
    in none of our four languages. It's cut short if the search service or a paywall stopped it."""
    cut = is_cut_short(text)
    text = " ".join(WEB_ADDRESS.sub(" ", unicodedata.normalize("NFKC", text)).split())
    if len(text) < (200 if language == "en" else 80) or text.count("\ufffd") > len(text) / 100:
        return "unreadable"
    # A garbled page is full of letters that none of our four languages uses. On the first five
    # garbled pages we met they made up 28% to 47%. On 183 readable pages they never passed 1.7%.
    ours = len(OUR_LETTERS.findall(text))
    others = map(unicodedata.category, OUR_LETTERS.sub("", text))
    strange = sum(kind[0] in "LM" or kind in ("Cc", "Cn", "Co") for kind in others)
    if strange > 0.05 * (ours + strange):
        return "unreadable"
    # These nine words were at least 5.7% of every English page we tried, even datasheets, and at
    # most 0.8% of the Spanish, Portuguese, German, Polish and Slovak ones.
    if language == "en" and len(COMMON_ENGLISH.findall(text)) < 0.03 * len(WORD.findall(text)):
        return "unreadable"
    return "cut short" if cut or PAYWALL.search(text) else "ok"


class Finding(Model):
    """One way an article was found."""

    engine: Literal["tavily", "exa", "official register", "by hand"]
    kind: Literal["plain", "targeted", "official", "by hand"]
    query: str
    rank: int | None
    found_at: AwareDatetime


class Article(Model):
    url: str
    title: str
    text: str
    language: Literal["en", "zh", "ja", "ko"] = Field(
        default_factory=lambda known: detect_language(known["text"])
    )
    published: AwareDatetime | date | None
    published_from: Literal["page", "search engine", "person"]
    fetched_at: AwareDatetime
    found_by: list[Finding] = Field(min_length=1)
    status: Literal["ok", "cut short", "unreadable"] = Field(
        default_factory=lambda known: _status(known["text"], known["language"])
    )
    duplicate_of: str | None = None

    @property
    def id(self) -> str:
        return _id(self.url)


class ArticleStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        for folder in (self.root, *self.root.parents):
            project = folder / "pyproject.toml"
            if project.is_file() and _project_name(project) == "chipquake":
                raise ValueError(
                    f"{root} is inside the public repository, and articles are private"
                )

    def save(self, article: Article, raw: bytes) -> str:
        """Keep an article, or add what's new to one that's already here. Returns its id."""
        folder = self.root / article.id
        versions = []
        if (folder / "meta.json").is_file():
            versions = self._meta(article.id)["versions"]
            article = _merge(self.get(article.id), article)
        article = article.model_copy(update={"duplicate_of": self._first_copy(article)})

        text = article.text.encode()
        name = f"text-{_hash(text)}.txt"
        folder.mkdir(parents=True, exist_ok=True)
        if not versions or versions[-1]["text"] != name:
            original = f"raw-{_hash(raw)}.json"
            (folder / name).write_bytes(text)
            (folder / original).write_bytes(raw)
            fetched = article.fetched_at.isoformat()
            versions = [*versions, {"text": name, "raw": original, "fetched_at": fetched}]
        meta = article.model_dump(mode="json", exclude={"text"}) | {"versions": versions}
        (folder / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return article.id

    def get(self, id: str) -> Article:
        meta = self._meta(id)
        latest = meta.pop("versions")[-1]
        text = (self.root / id / latest["text"]).read_bytes().decode()
        return Article(**meta, text=text)

    def all(self) -> Iterator[Article]:
        for path in sorted(self.root.glob("*/meta.json")):
            yield self.get(path.parent.name)

    def missing_quotes(self, record: Shutdown | KeptRunning) -> list[Quote]:
        """The quotes that aren't in any saved version of their article, word for word."""
        return [quote for quote in record.quotes if not self._holds(quote)]

    def _holds(self, quote: Quote) -> bool:
        versions = (self.root / _id(quote.url)).glob("text-*.txt")
        return any(_is_in(quote.text, path.read_bytes().decode()) for path in versions)

    def _meta(self, id: str) -> dict:
        return json.loads((self.root / id / "meta.json").read_text(encoding="utf-8"))

    def _first_copy(self, article: Article) -> str | None:
        if article.status == "ok":
            for path in sorted(self.root.glob("*/meta.json")):
                other = json.loads(path.read_text(encoding="utf-8"))
                is_original = other["status"] == "ok" and other["duplicate_of"] is None
                same_language = other["language"] == article.language  # only to save time
                if path.parent.name != article.id and is_original and same_language:
                    if _is_copy(article, self.get(path.parent.name)):
                        return path.parent.name
        return None


def _merge(old: Article, new: Article) -> Article:
    """The newer page, unless the older one is better, with every way it was found."""
    page = old if STATUSES.index(old.status) > STATUSES.index(new.status) else new
    dated = old if _trust_in_date(old) > _trust_in_date(new) else new
    known = {(finding.engine, finding.kind, finding.query) for finding in old.found_by}
    found_by = old.found_by + [
        finding
        for finding in new.found_by
        if (finding.engine, finding.kind, finding.query) not in known
    ]
    return page.model_copy(
        update={
            "found_by": found_by,
            "published": dated.published,
            "published_from": dated.published_from,
        }
    )


def _trust_in_date(article: Article) -> int:
    if article.published is None:
        return 0
    return 1 + ["search engine", "page", "person"].index(article.published_from)


def _is_copy(a: Article, b: Article) -> bool:
    """The same words, the same news and numbers about recovery, and no other number changed."""
    if _site(a.url) == _site(b.url):  # a company's updates repeat most of the earlier ones
        return a.text == b.text
    shorter, longer = sorted((_squash(a.text), _squash(b.text)), key=len)
    runs = [shorter[i : i + 5] for i in range(len(shorter) - 4)]
    return (
        _share_found(runs[:: len(runs) // 20 + 1], longer) >= 0.5  # a quick look first
        and _share_found(runs, longer) >= 0.8
        and _recovery_numbers(a.text) == _recovery_numbers(b.text)
        and not _a_number_changed(a.text, b.text)
        and all(news in _letters(b.text) for news in _restart_news(a.text))
        and all(news in _letters(a.text) for news in _restart_news(b.text))
    )


def _share_found(runs: list[str], text: str) -> float:
    return sum(run in text for run in runs) / max(1, len(runs))


def _recovery_numbers(text: str) -> set[str]:
    """Lengths of time, shares of output, and every number in a sentence about restarting."""
    text = unicodedata.normalize("NFKC", text)
    found = {word for word in NUMBER.findall(text) if len(word) > 1 and word not in MONTHS}
    found.update(RECOVERY.findall(text))
    for sentence in re.split(r"[。!?\n]|\.\s", text):
        if RESTART.search(sentence):
            found.update(map(_squash, NUMBER_OR_DATE.findall(sentence)))
    return found


def _restart_news(text: str) -> set[str]:
    """What each sentence that says a plant is running again consists of."""
    sentences = re.split(
        r"[。!?\n]|\.\s", WEB_ADDRESS.sub(" ", unicodedata.normalize("NFKC", text))
    )
    return {_letters(one) for one in sentences if RESTART.search(one) and PLANT.search(one)}


@lru_cache(maxsize=4096)
def _letters(text: str) -> str:
    """Only the letters and digits, so that links, bold text and line breaks make no difference."""
    text = WEB_ADDRESS.sub(" ", unicodedata.normalize("NFKC", text))
    return re.sub(r"[\W_]+", "", text).casefold()


def _a_number_changed(a: str, b: str) -> bool:
    """Whether two different numbers or dates sit between the same words."""
    a, b = _numbers_by_context(a), _numbers_by_context(b)
    return any(not a[words] & b[words] for words in a.keys() & b.keys())


def _numbers_by_context(text: str) -> dict[tuple[str, str], set[str]]:
    text = unicodedata.normalize("NFKC", text)
    pieces = [_squash(piece) for piece in NUMBER_OR_DATE.sub("\0", text).split("\0")]
    found = {}
    for number, before, after in zip(
        NUMBER_OR_DATE.findall(text), pieces, pieces[1:], strict=False
    ):
        if len(before) >= 3 and len(after) >= 3:
            found.setdefault((before[-10:], after[:10]), set()).add(_squash(number))
    return found


def _is_in(words: str, text: str) -> bool:
    """Word for word, and not starting or ending inside a number, as "6 days" does in "16 days"."""
    words = _squash(words)
    if words not in _squash(text):  # a quick look first
        return False
    letters = r"\s*".join(map(re.escape, words))
    start = r"(?<!\d)(?<!\d[.,])" if words[0].isdecimal() else ""
    end = r"(?![.,]?\d)" if words[-1].isdecimal() else ""
    return re.search(start + letters + end, unicodedata.normalize("NFKC", text)) is not None


def _site(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


@lru_cache(maxsize=4096)  # each article is compared with many others
def _squash(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def _id(url: str) -> str:
    return _hash(clean_url(url).encode())


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:12]


def _project_name(file: Path) -> str | None:
    return tomllib.loads(file.read_text(encoding="utf-8")).get("project", {}).get("name")
