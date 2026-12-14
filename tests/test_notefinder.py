"""
Unit tests for NoteFinder's core logic.

These tests don't load any AI model or call Ollama: embedding and LLM calls
are replaced with small fakes, so the whole suite runs in about a second.

Run from the project root:
    python -m pytest
"""

import json
import math
import os
import time

import pytest

import notefinder as nf


# ---------- tokenize ----------

def test_tokenize_lowercases_and_splits_on_punctuation():
    assert nf.tokenize("random.choice(seq)!") == ["random", "choice", "seq"]


def test_tokenize_removes_stopwords():
    assert nf.tokenize("What happens if I divide by zero?") == ["happens", "divide", "zero"]


def test_tokenize_handles_tabs_and_newlines():
    assert nf.tokenize("hello\tworld\nagain") == ["hello", "world", "again"]


def test_tokenize_empty_string():
    assert nf.tokenize("") == []


# ---------- count_words ----------

def test_count_words():
    assert nf.count_words(["the", "cat", "sat", "the", "cat"]) == {"the": 2, "cat": 2, "sat": 1}


def test_count_words_empty():
    assert nf.count_words([]) == {}


# ---------- chunk_text ----------

SAMPLE = """Lists are ordered collections
You can append items to a list
Dicts map keys to values
Use get to avoid KeyError"""


def test_chunk_text_packs_whole_lines():
    # Lines have 4, 7, 5 and 5 words; with max 10 the last two share a chunk.
    assert nf.chunk_text(SAMPLE, max_words=10) == [
        "Lists are ordered collections",
        "You can append items to a list",
        "Dicts map keys to values Use get to avoid KeyError",
    ]


def test_chunk_text_keeps_the_last_box():
    chunks = nf.chunk_text(SAMPLE, max_words=10)
    assert "KeyError" in chunks[-1]


def test_chunk_text_skips_blank_lines_and_empty_text():
    assert nf.chunk_text("") == []
    assert nf.chunk_text("\n\n   \n") == []


def test_chunk_text_long_single_line_is_not_split_or_dropped():
    line = " ".join(["word"] * 60)
    assert nf.chunk_text(line, max_words=40) == [line]


# ---------- cosine_similarity ----------

@pytest.mark.parametrize(
    "a, b, expected",
    [
        ([1, 0], [1, 0], 1.0),    # same direction
        ([1, 0], [0, 1], 0.0),    # unrelated
        ([1, 0], [-1, 0], -1.0),  # opposite
        ([3, 4], [4, 3], 0.96),   # 24 / (5 * 5)
    ],
)
def test_cosine_similarity(a, b, expected):
    assert nf.cosine_similarity(a, b) == pytest.approx(expected)


def test_cosine_similarity_is_symmetric():
    a, b = [0.2, 0.5, 0.1], [0.4, 0.1, 0.9]
    assert nf.cosine_similarity(a, b) == pytest.approx(nf.cosine_similarity(b, a))


def test_cosine_similarity_zero_vector_does_not_crash():
    assert nf.cosine_similarity([0, 0], [1, 2]) == 0.0


# ---------- TF-IDF ----------

def test_idf_word_in_every_note_is_zero():
    index = {"a.txt": {"python": 3}, "b.txt": {"python": 1}}
    assert nf.compute_idf(index)["python"] == 0.0


def test_idf_counts_notes_not_occurrences():
    index = {"a": {"x": 5}, "b": {"x": 1, "y": 1}, "c": {"z": 2}}
    idf = nf.compute_idf(index)
    assert idf["x"] == pytest.approx(math.log(3 / 2))
    assert idf["z"] == pytest.approx(math.log(3))


def test_search_prefers_the_focused_note():
    # A: 10 words, 'python' x2 (TF 0.2). B: 100 words, 'python' x10 (TF 0.1).
    index = {
        "a.txt": {"python": 2, "other": 8},
        "b.txt": {"python": 10, "filler": 90},
        "c.txt": {"java": 5},
    }
    idf = nf.compute_idf(index)
    scores = nf.search("python", index, idf)
    assert max(scores, key=scores.get) == "a.txt"
    assert "c.txt" not in scores


def test_search_skips_empty_notes_without_crashing():
    index = {"empty.txt": {}, "a.txt": {"keyerror": 1}, "b.txt": {"loops": 1}}
    idf = nf.compute_idf(index)
    assert nf.search("keyerror", index, idf) == {"a.txt": pytest.approx(math.log(3))}


def test_search_unknown_word_gives_no_results():
    index = {"a.txt": {"loops": 1}, "b.txt": {"dict": 1}}
    assert nf.search("pizza", index, nf.compute_idf(index)) == {}


# ---------- chunks & context ----------

def test_build_chunks_labels_each_chunk_with_its_note():
    chunks = nf.build_chunks({"a.txt": "one line", "b.txt": "another line"})
    assert chunks == [
        {"note": "a.txt", "text": "one line"},
        {"note": "b.txt", "text": "another line"},
    ]


def test_build_context_numbers_sources_and_respects_top_k():
    chunks = [{"note": f"n{i}.txt", "text": f"text {i}"} for i in range(5)]
    results = [(0.9, 3), (0.8, 1), (0.7, 0), (0.6, 2)]
    context = nf.build_context(results, chunks, top_k=2)
    assert context == "[1] (n3.txt)\ntext 3\n\n[2] (n1.txt)\ntext 1"


# ---------- semantic search & the RAG guard (with a fake model) ----------

class FakeModel:
    """Stands in for SentenceTransformer: maps known texts to fixed vectors."""

    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, text):
        return self.vectors[text]


def test_search_chunks_ranks_by_similarity_and_applies_threshold():
    chunks = [
        {"note": "a.txt", "text": "a", "embedding": [1.0, 0.0]},
        {"note": "b.txt", "text": "b", "embedding": [0.6, 0.8]},
        {"note": "c.txt", "text": "c", "embedding": [0.0, 1.0]},  # similarity 0 -> filtered out
    ]
    model = FakeModel({"query": [1.0, 0.0]})
    results = nf.search_chunks("query", chunks, model)
    assert [i for _, i in results] == [0, 1]


def test_answer_question_never_calls_llm_when_nothing_is_found(monkeypatch):
    chunks = [{"note": "a.txt", "text": "python notes", "embedding": [0.0, 1.0]}]
    model = FakeModel({"Who won the 2011 Cricket World Cup?": [1.0, 0.0]})

    def llm_must_not_be_called(question, context):
        raise AssertionError("LLM was called with empty context")

    monkeypatch.setattr(nf, "ask_llm", llm_must_not_be_called)
    answer = nf.answer_question("Who won the 2011 Cricket World Cup?", chunks, model)
    assert answer == "I couldn't find that in your notes."


def test_answer_question_sends_context_to_llm(monkeypatch):
    chunks = [{"note": "week_3.txt", "text": "ZeroDivisionError: Raised when dividing by 0.",
               "embedding": [1.0, 0.0]}]
    model = FakeModel({"divide by zero?": [1.0, 0.0]})
    seen = {}

    def fake_llm(question, context):
        seen["context"] = context
        return "Python raises ZeroDivisionError (week_3.txt)."

    monkeypatch.setattr(nf, "ask_llm", fake_llm)
    answer = nf.answer_question("divide by zero?", chunks, model)
    assert "ZeroDivisionError" in answer
    assert seen["context"].startswith("[1] (week_3.txt)")


# ---------- caching ----------

def test_save_and_load_index_round_trip(tmp_path):
    path = tmp_path / "index.json"
    index, idf = {"a.txt": {"x": 1}}, {"x": 0.0}
    chunks = [{"note": "a.txt", "text": "x", "embedding": [0.1, 0.2]}]
    nf.save_index(index, idf, chunks, path)
    assert nf.load_index(path) == (index, idf, chunks)


def test_load_index_old_format_returns_none_for_missing_parts(tmp_path):
    path = tmp_path / "index.json"
    path.write_text(json.dumps({"index": {}, "idf": {}}), encoding="utf-8")
    assert nf.load_index(path)[2] is None


def test_index_is_stale(tmp_path):
    notes = tmp_path / "notes"
    notes.mkdir()
    note = notes / "a.txt"
    note.write_text("hello", encoding="utf-8")
    index_path = tmp_path / "index.json"

    assert nf.index_is_stale(notes, index_path)            # no index yet

    index_path.write_text("{}", encoding="utf-8")
    old = time.time() - 100
    os.utime(note, (old, old))                             # note older than the index
    assert not nf.index_is_stale(notes, index_path)

    new = time.time() + 100
    os.utime(note, (new, new))                             # note edited after the index
    assert nf.index_is_stale(notes, index_path)
