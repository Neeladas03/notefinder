"""
NoteFinder: a local RAG (Retrieval-Augmented Generation) assistant for your notes.

Ask a question in plain English. NoteFinder:
  1. searches your notes two ways (keyword TF-IDF + semantic embeddings),
  2. sends the most relevant chunks to a local LLM (via Ollama),
  3. prints an answer that cites the note it came from.

Everything runs on your own computer. No API keys, and your notes never leave your machine.

Usage:
    python notefinder.py                      # interactive mode
    python notefinder.py "what is a KeyError"  # one-shot mode
"""

import sys
import math
import json
from pathlib import Path

import ollama
from sentence_transformers import SentenceTransformer

# ---------- settings ----------

NOTES_FOLDER = "notes"
INDEX_PATH = "index.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama3.1:8b"

STOPWORDS = {
    "and", "the", "a", "an", "is", "in", "of", "to", "with", "when", "it", "or",
    "i", "if", "what", "how", "do", "does", "by", "my", "can", "why", "are", "on",
}
MIN_SIMILARITY = 0.25   # chunks scoring below this are treated as "not relevant"
CHUNK_WORDS = 40        # roughly how many words go in each chunk
TOP_K = 3               # how many chunks the LLM gets to read

SYSTEM_PROMPT = """You are NoteFinder, a study assistant.
Answer the question using ONLY the notes provided.
If the answer is not in the notes, say "I couldn't find that in your notes."
Cite the filename of the note you used in brackets, like (week_3.txt).
Only cite a note if the information actually appears in it."""


def main():
    notes = load_notes(NOTES_FOLDER)
    if not notes:
        sys.exit(f"No .txt files found in {NOTES_FOLDER}/")

    # Load the embedding model only once we know there are notes to search.
    model = SentenceTransformer(EMBEDDING_MODEL)

    if index_is_stale(NOTES_FOLDER, INDEX_PATH):
        index, idf, chunks = rebuild_index(notes, model, INDEX_PATH)
    else:
        index, idf, chunks = load_index(INDEX_PATH)
        # Rebuild if the cache is from an older format, or a note was deleted/renamed.
        if index is None or idf is None or chunks is None or set(index) != set(notes):
            index, idf, chunks = rebuild_index(notes, model, INDEX_PATH)
        else:
            print(f"Loaded index from {INDEX_PATH}")

    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        show_results(query, notes, index, idf, chunks, model)
    else:
        while True:
            try:
                query = input("Search: ")
            except EOFError:
                break
            if not query.strip():
                break
            show_results(query, notes, index, idf, chunks, model)


# ---------- loading & caching ----------

def load_notes(folder):
    """Read every .txt file in `folder` -> {filename: text}."""
    notes = {}
    for path in Path(folder).glob("*.txt"):
        with open(path, encoding="utf-8", errors="replace") as f:
            notes[path.name] = f.read()
    return notes


def rebuild_index(notes, model, path):
    """Build the keyword index, IDF weights and embedded chunks, then save them."""
    index = build_index(notes)
    idf = compute_idf(index)
    chunks = embed_chunks(build_chunks(notes), model)
    save_index(index, idf, chunks, path)
    print(f"Built new index and saved to {path}")
    return index, idf, chunks


def save_index(index, idf, chunks, path):
    data = {"index": index, "idf": idf, "chunks": chunks}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_index(path):
    """Return (index, idf, chunks). Missing parts come back as None."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("index"), data.get("idf"), data.get("chunks")


def index_is_stale(folder, index_path):
    """True if there's no saved index, or any note is newer than it."""
    if not Path(index_path).exists():
        return True
    index_time = Path(index_path).stat().st_mtime
    for path in Path(folder).glob("*.txt"):
        if path.stat().st_mtime > index_time:
            return True
    return False


# ---------- keyword search (TF-IDF) ----------

def tokenize(text):
    """'random.choice(seq)!' -> ['random', 'choice', 'seq']"""
    text = text.lower()
    cleaned = ""
    for ch in text:
        if ch.isalnum() or ch.isspace():
            cleaned += ch
        else:
            cleaned += " "   # replace punctuation, so 'random.choice' stays two words

    words = []
    for word in cleaned.split():
        if word not in STOPWORDS:
            words.append(word)
    return words


def count_words(words):
    """['a', 'b', 'a'] -> {'a': 2, 'b': 1}  (bag of words)"""
    words_count = {}
    for word in words:
        words_count[word] = words_count.get(word, 0) + 1
    return words_count


def build_index(notes):
    """{filename: text} -> {filename: {word: count}}"""
    index = {}
    for name, text in notes.items():
        index[name] = count_words(tokenize(text))
    return index


def compute_idf(index):
    """IDF(word) = log(total notes / notes containing the word)."""
    doc_freq = {}
    for counts in index.values():
        for word in counts:              # each word counts once per note
            doc_freq[word] = doc_freq.get(word, 0) + 1

    total_notes = len(index)
    idf = {}
    for word, df in doc_freq.items():
        idf[word] = math.log(total_notes / df)
    return idf


def search(query, index, idf):
    """Score each note: sum over query words of TF x IDF."""
    query_words = tokenize(query)
    scores = {}
    for name, counts in index.items():
        score = 0
        total_words = sum(counts.values())
        if total_words == 0:             # empty note: skip it, never divide by zero
            continue
        for word in query_words:
            tf = counts.get(word, 0) / total_words
            score += tf * idf.get(word, 0)
        if score > 0:
            scores[name] = score
    return scores


# ---------- semantic search (chunks + embeddings) ----------

def chunk_text(text, max_words=CHUNK_WORDS):
    """Pack whole lines into chunks of about `max_words` words."""
    chunks = []          # finished, sealed boxes
    current = []         # lines in the box being filled
    current_words = 0

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        n = len(line.split())
        # Would this line overflow the current box? Seal it first.
        if current and current_words + n > max_words:
            chunks.append(" ".join(current))
            current = []
            current_words = 0
        current.append(line)
        current_words += n

    if current:          # don't forget the last box
        chunks.append(" ".join(current))
    return chunks


def build_chunks(notes):
    """{filename: text} -> [{'note': filename, 'text': chunk}, ...]"""
    chunks = []
    for name, text in notes.items():
        for piece in chunk_text(text):
            chunks.append({"note": name, "text": piece})
    return chunks


def embed_chunks(chunks, model):
    """Add a 384-number 'embedding' to every chunk (encoded in one batch)."""
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(texts)
    for chunk, vector in zip(chunks, vectors):
        chunk["embedding"] = vector.tolist()   # .tolist() so JSON can save it
    return chunks


def cosine_similarity(a, b):
    """(a . b) / (|a| x |b|): ~1 = same meaning, ~0 = unrelated."""
    dot = 0.0
    for x, y in zip(a, b):
        dot += x * y
    len_a = math.sqrt(sum(x * x for x in a))
    len_b = math.sqrt(sum(y * y for y in b))
    if len_a == 0 or len_b == 0:
        return 0.0
    return dot / (len_a * len_b)


def search_chunks(query, chunks, model):
    """Return [(score, chunk_position), ...] above MIN_SIMILARITY, best first."""
    query_vector = model.encode(query)
    results = []
    for i, chunk in enumerate(chunks):
        score = cosine_similarity(chunk["embedding"], query_vector)
        if score >= MIN_SIMILARITY:
            results.append((score, i))   # position, not the dict: dicts can't be compared on a tie
    return sorted(results, reverse=True)


# ---------- RAG: retrieval-augmented generation ----------

def build_context(results, chunks, top_k=TOP_K):
    """Turn the top results into numbered notes for the LLM to read."""
    parts = []
    for number, (score, i) in enumerate(results[:top_k], start=1):
        chunk = chunks[i]
        parts.append(f"[{number}] ({chunk['note']})\n{chunk['text']}")
    return "\n\n".join(parts)


def ask_llm(question, context):
    user_message = f"Notes:\n{context}\n\nQuestion: {question}"
    try:
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
    except ConnectionError:
        return "Couldn't reach Ollama. Is it running? Start the Ollama app and try again."
    except ollama.ResponseError as e:
        return f"Ollama error: {e.error}"   # e.g. the model isn't downloaded
    return response["message"]["content"]


def answer_question(question, chunks, model):
    results = search_chunks(question, chunks, model)    # 1. retrieve
    if not results:                                      # 2. guard: never send empty context
        return "I couldn't find that in your notes."
    context = build_context(results, chunks)             # 3. build the numbered notes
    return ask_llm(question, context)                    # 4. generate


# ---------- display ----------

def get_snippet(text, query_words):
    """First line of `text` containing any query word (for keyword results)."""
    for line in text.splitlines():
        tokens = tokenize(line)
        for word in query_words:
            if word in tokens:
                line = line.strip()
                if len(line) > 80:
                    line = line[:80] + "..."
                return line
    return ""


def print_ranked(title, scores, notes, query_words):
    print(title)
    if not scores:
        print("  No results")
        return
    ranked = sorted(scores, key=scores.get, reverse=True)
    for i, name in enumerate(ranked[:3], start=1):
        print(f"{i}. {name} ({scores[name]:.3f})")
        snippet = get_snippet(notes[name], query_words)
        if snippet:
            print(f"   -> {snippet}")


def print_chunks(title, results, chunks):
    print(title)
    if not results:
        print("  No results")
        return
    for rank, (score, i) in enumerate(results[:3], start=1):
        chunk = chunks[i]
        text = chunk["text"]
        if len(text) > 120:
            text = text[:120] + "..."
        print(f"{rank}. {chunk['note']} ({score:.3f})")
        print(f"   -> {text}")


def show_results(query, notes, index, idf, chunks, model):
    query_words = tokenize(query)
    keyword_scores = search(query, index, idf)
    chunk_results = search_chunks(query, chunks, model)

    print_ranked("Keyword (TF-IDF):", keyword_scores, notes, query_words)
    print()
    print_chunks("Chunk search:", chunk_results, chunks)
    print()
    print("Answer:")
    print(answer_question(query, chunks, model))
    print()


if __name__ == "__main__":
    main()
