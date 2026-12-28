"""A small model that answers: does this article say a chip plant stopped without planning to?

Most articles are longer than the model can read, so it reads them in overlapping pieces, and an
article's score is its highest piece. Training needs the `spotter` group: `uv sync --group spotter`.
"""

import json
import random
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from chipquake.marking import spotting
from chipquake.store import Article

SIZE = 500  # tokens in a piece. The models read 512.
SPARE = 12  # room for the start and end marks, and a token or two more when a piece is read alone
OVERLAP = 100  # a guess: enough to hold most quotes whole
MAX_NO = 3  # a guess: pieces taken from one "no" article, so that long ones don't crowd out others
SETTINGS = "spotter.json"


@dataclass(frozen=True)
class Piece:
    start: int  # where it begins and ends in the text, counted in characters
    end: int
    text: str


@dataclass(frozen=True)
class Example:
    id: str
    same_as: str | None  # the article this one is a copy of
    text: str
    label: bool


@dataclass(frozen=True)
class Examples:
    rows: list[Example]
    left_out: int  # "yes" articles whose quote isn't in them
    size: int
    overlap: int
    max_no: int
    seed: int


def pieces(text: str, size: int, overlap: int, tokenizer) -> list[Piece]:
    """Cut a text into pieces of up to `size` tokens that together cover all of it.

    The tokenizer has to say where each token is, as the "fast" ones of `transformers` do.
    """
    if not 0 <= overlap < size:
        raise ValueError(f"the overlap must be at least 0 and less than {size}")
    found = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    starts = [start for start, _ in found["offset_mapping"]]
    cut = []
    for first in range(0, max(1, len(starts)), size - overlap):
        start = starts[first] if first else 0
        last = first + size >= len(starts)
        end = len(text) if last else starts[first + size]
        cut.append(Piece(start, end, text[start:end]))
        if last:
            return cut


def examples(
    marked: Iterable[tuple[Article, bool, str | None]],
    tokenizer,
    seed: int,
    size: int = SIZE,
    overlap: int = OVERLAP,
    max_no: int = MAX_NO,
) -> Examples:
    """Turn (article, yes or no, word-for-word quote of the shutdown) into pieces to train on.

    In a "yes" article the pieces with any of the quote are "yes". Nobody knows what its other
    pieces say, so they're not used. A "no" article gives up to `max_no` pieces.
    """
    rows, left_out = [], 0
    for article, label, quote in marked:
        text = _full(article)
        cut = pieces(text, size, overlap, tokenizer)
        if label:
            spans = _find(quote or "", text)
            left_out += not spans
            cut = [p for p in cut if any(p.start < end and start < p.end for start, end in spans)]
        elif len(cut) > max_no:
            cut = random.Random(f"{seed} {article.id}").sample(cut, max_no)
        rows += [Example(article.id, article.duplicate_of, piece.text, label) for piece in cut]
    return Examples(rows, left_out, size, overlap, max_no, seed)


def train(
    examples: Examples,
    model_name: str,
    folder: Path,
    seed: int,
    never: Collection[str],
    epochs: int = 3,
    batch: int = 8,
    learning_rate: float = 2e-5,
) -> None:
    """Fine-tune `model_name` on the examples and save it in `folder`, which should be private.

    `never` has the ids of the articles kept for the test. The same seed gives the same model on
    the same machine with the same number of threads.
    """
    banned = sorted({row.id for row in examples.rows if {row.id, row.same_as} & set(never)})
    if banned:
        raise ValueError(f"kept for the test, or copies of those: {', '.join(banned)}")
    yes = sum(row.label for row in examples.rows)
    no = len(examples.rows) - yes
    if not yes or not no:
        raise ValueError(f"training needs both yes and no pieces, not {yes} and {no}")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)  # before loading: the new last layer starts from random numbers
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    # The rarer answer counts for more, so that both count the same in all.
    weights = torch.tensor([len(examples.rows) / (2 * no), len(examples.rows) / (2 * yes)])
    rows = sorted(examples.rows, key=lambda row: (row.id, row.text))
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(rows)
        for first in range(0, len(rows), batch):
            some = rows[first : first + batch]
            wanted = torch.tensor([int(row.label) for row in some])
            said = model(**_encode(tokenizer, [row.text for row in some], examples.size)).logits
            loss = torch.nn.functional.cross_entropy(said, wanted, reduction="none")
            (loss * weights[wanted]).mean().backward()
            optimizer.step()
            optimizer.zero_grad()

    model.save_pretrained(folder)  # as safetensors
    tokenizer.save_pretrained(folder)
    settings = {
        "model_name": model_name,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "learning_rate": learning_rate,
        "size": examples.size,
        "overlap": examples.overlap,
        "max_no": examples.max_no,
        "examples_seed": examples.seed,
        "yes_pieces": yes,
        "no_pieces": no,
        "left_out": examples.left_out,
        "threads": torch.get_num_threads(),
    }
    (Path(folder) / SETTINGS).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def score(articles: Iterable[Article], folder: Path, batch: int = 8) -> dict[str, float]:
    """For each article, how sure the saved model is, from 0 to 1. The highest piece counts."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    settings = json.loads((Path(folder) / SETTINGS).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder)
    model.eval()
    scores = {}
    with torch.inference_mode():
        for article in articles:
            cut = pieces(_full(article), settings["size"], settings["overlap"], tokenizer)
            said = []
            for first in range(0, len(cut), batch):
                texts = [piece.text for piece in cut[first : first + batch]]
                logits = model(**_encode(tokenizer, texts, settings["size"])).logits
                said += logits.softmax(-1)[:, 1].tolist()
            scores[article.id] = max(said)
    return scores


def choose_cutoff(scores: Mapping[str, float], labels: Mapping[str, bool]) -> float:
    """The score from which to say yes, for the best F1 (the highest such score if several tie).

    Use it only on articles from the training side, never on the 200 kept for the test.
    """
    if scores.keys() != labels.keys():
        raise ValueError("the scores and the labels must be for the same articles")
    if not any(labels.values()):
        raise ValueError("no article is a yes, so there's nothing to choose by")

    def f1(cutoff: float) -> float:
        return spotting(labels, {id: score >= cutoff for id, score in scores.items()}).f1

    return max(sorted(set(scores.values()), reverse=True), key=f1)


def _full(article: Article) -> str:
    return f"{article.title}\n{article.text}"


def _encode(tokenizer, texts: list[str], size: int):
    return tokenizer(
        texts, truncation=True, max_length=size + SPARE, padding=True, return_tensors="pt"
    )


def _find(quote: str, text: str) -> list[tuple[int, int]]:
    """Where the quote is in the text. It matches as `ArticleStore.missing_quotes` does: word for
    word, spaces and full-width letters aside, and not starting or ending inside a number."""
    words = re.sub(r"\s+", "", unicodedata.normalize("NFKC", quote))
    if not words:
        return []
    # Some letters join into one when normalised, so keep each such group together.
    groups: list[list] = []  # [start, end, normalised]
    for i, letter in enumerate(text):
        plain = unicodedata.normalize("NFKC", letter)
        if groups:
            start, _, before = groups[-1]
            joined = unicodedata.normalize("NFKC", text[start : i + 1])
            if joined != before + plain:
                groups[-1] = [start, i + 1, joined]
                continue
        groups.append([i, i + 1, plain])
    where = [(start, end) for start, end, plain in groups for _ in plain]
    start = r"(?<!\d)(?<!\d[.,])" if words[0].isdecimal() else ""
    end = r"(?![.,]?\d)" if words[-1].isdecimal() else ""
    pattern = start + r"\s*".join(map(re.escape, words)) + end
    plain = "".join(group[2] for group in groups)
    return [
        (where[found.start()][0], where[found.end() - 1][1])
        for found in re.finditer(pattern, plain)
    ]
