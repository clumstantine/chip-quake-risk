"""The classifier that looks for articles about a chip plant that stopped unplanned."""

import json
import re

import pytest
from examples import article

from chipquake.spotting import Example, Examples, choose_cutoff, examples, pieces, score, train

QUOTE = "the fab stopped"


def words(text, **_):
    """Stands in for a real tokenizer: one token for each word."""
    return {"offset_mapping": [found.span() for found in re.finditer(r"\S+", text)]}


def filler(count, start=0):
    return " ".join(f"w{i}" for i in range(start, start + count))


def marked(label, quote=None, text=None, name="1", **changes):
    one = article(url=f"https://example.com/{name}", title="News", text=text or filler(40))
    return one.model_copy(update=changes), label, quote


def cut(rows, seed=1, **changes):
    return examples(rows, words, seed, **{"size": 10, "overlap": 2} | changes)


def test_pieces_overlap_and_cover_the_whole_text():
    text = f"  {filler(25)}\n\n"
    found = pieces(text, 10, 3, words)

    assert found[0].start == 0 and found[-1].end == len(text)
    assert all(text[piece.start : piece.end] == piece.text for piece in found)
    assert all(b.start < a.end for a, b in zip(found, found[1:], strict=False))
    assert [len(piece.text.split()) for piece in found] == [10, 10, 10, 4]


def test_pieces_without_overlap_leave_no_gap():
    found = pieces(filler(25), 10, 0, words)

    assert "".join(piece.text for piece in found) == filler(25)


def test_a_short_text_is_one_piece():
    assert [p.text for p in pieces("one two", 10, 3, words)] == ["one two"]
    assert [p.text for p in pieces("  ", 10, 3, words)] == ["  "]


def test_an_overlap_as_long_as_the_piece_is_refused():
    with pytest.raises(ValueError, match="overlap"):
        pieces("one", 10, 10, words)


def test_only_pieces_holding_the_quote_are_yes_and_the_rest_are_left_out():
    text = f"{filler(20)} {QUOTE} {filler(20, 20)}"
    got = cut([marked(True, QUOTE, text)])

    assert got.left_out == 0
    assert got.rows and all(row.label for row in got.rows)
    assert all(set(QUOTE.split()) & set(row.text.split()) for row in got.rows)
    assert len(got.rows) < len(pieces(f"News\n{text}", 10, 2, words))


def test_a_quote_across_two_pieces_makes_both_yes():
    text = f"{filler(8)} {QUOTE} {filler(20, 8)}"  # with the title, words 10 to 12

    assert len(cut([marked(True, QUOTE, text)], overlap=0).rows) == 2


@pytest.mark.parametrize(
    "text, quote",
    [
        ("地震の影響で　ﾗｲﾝが停止した。", "ラインが停止"),  # half-width kana
        ("생산 라인이\n멈췄다고 밝혔다", "라인이 멈췄다"),
        ("output fell for 16 days, then for 6 days", "for 6 days"),
    ],
)
def test_the_quote_is_matched_as_saved_quotes_are(text, quote):
    padded = f"{filler(30)} {text} {filler(30, 30)}"
    got = cut([marked(True, quote, padded)], size=3, overlap=0)

    assert got.left_out == 0
    assert got.rows
    assert not any(row.text.startswith("output fell") for row in got.rows)


@pytest.mark.parametrize("quote", ["nowhere in it", "", None])
def test_an_article_whose_quote_is_not_there_is_left_out_and_counted(quote):
    got = cut([marked(True, quote)])

    assert got.rows == [] and got.left_out == 1


def test_a_no_article_gives_a_few_pieces_chosen_by_the_seed():
    rows = [marked(False, text=filler(200))]
    got = cut(rows, max_no=3)

    assert len(got.rows) == 3 and not any(row.label for row in got.rows)
    assert cut(rows, max_no=3).rows == got.rows
    assert cut(rows, seed=2, max_no=3).rows != got.rows


def test_the_choice_does_not_depend_on_the_other_articles():
    one, two = marked(False, text=filler(200)), marked(False, text=filler(200), name="2")

    def of_one(got):
        return [row for row in got.rows if row.id == one[0].id]

    assert of_one(cut([one, two])) == of_one(cut([two, one]))


def test_an_article_kept_for_the_test_can_never_be_trained_on(tmp_path):
    got = cut([marked(False), marked(True, "w3", name="2")])
    for never in ({got.rows[0].id}, {got.rows[-1].id}):
        with pytest.raises(ValueError, match="kept for the test"):
            train(got, "no-such-model", tmp_path, seed=1, never=never)


def test_nor_can_a_copy_of_one(tmp_path):
    got = cut([marked(False, duplicate_of="abc123")])

    with pytest.raises(ValueError, match="kept for the test"):
        train(got, "no-such-model", tmp_path, seed=1, never={"abc123"})


def test_training_needs_both_answers(tmp_path):
    with pytest.raises(ValueError, match="yes and no"):
        train(cut([marked(False)]), "no-such-model", tmp_path, seed=1, never=set())


def test_the_cut_off_with_the_best_f1():
    scores = {"a": 0.9, "b": 0.6, "c": 0.4, "d": 0.2}

    assert choose_cutoff(scores, {"a": True, "b": False, "c": True, "d": False}) == 0.4


def test_a_cut_off_needs_a_score_for_every_label():
    with pytest.raises(ValueError, match="same articles"):
        choose_cutoff({"a": 0.5}, {"a": True, "b": False})
    with pytest.raises(ValueError, match="yes"):
        choose_cutoff({"a": 0.5}, {"a": False})


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A very small untrained model, made here so that nothing is downloaded."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    folder = tmp_path_factory.mktemp("tiny")
    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *letters]
    vocabulary += [f"##{letter}" for letter in letters]
    transformers.BertTokenizerFast(
        vocab={word: i for i, word in enumerate(vocabulary)}
    ).save_pretrained(folder)
    config = transformers.BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    transformers.BertModel(config).save_pretrained(folder)
    return str(folder)


def small():
    rows = [
        Example(id=str(i), same_as=None, text=f"fab {'stop' if i < 2 else 'fine'} {i}", label=i < 2)
        for i in range(6)
    ]
    return Examples(rows=rows, left_out=0, size=20, overlap=4, max_no=3, seed=1)


def test_the_same_seed_gives_the_same_model(tiny, tmp_path):
    for name, seed in (("one", 1), ("again", 1), ("other", 2)):
        train(small(), tiny, tmp_path / name, seed=seed, never=set(), batch=4)
    weights = {p.parent.name: p.read_bytes() for p in tmp_path.glob("*/model.safetensors")}

    assert weights["one"] == weights["again"] != weights["other"]
    settings = json.loads((tmp_path / "one/spotter.json").read_text(encoding="utf-8"))
    assert settings["seed"] == 1 and settings["size"] == 20 and settings["yes_pieces"] == 2


def test_an_article_scores_as_high_as_its_highest_piece(tiny, tmp_path):
    train(small(), tiny, tmp_path, seed=1, never=set())
    long = article(title="fab", text="stop fine " * 60)
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path)
    parts = pieces(f"fab\n{long.text}", 20, 4, tokenizer)
    alone = [
        article(url=f"https://example.com/{i}", title="", text=part.text)
        for i, part in enumerate(parts)
    ]

    assert len(parts) > 3
    of_parts = score(alone, tmp_path)
    assert score([long], tmp_path)[long.id] == pytest.approx(max(of_parts.values()), abs=1e-4)
