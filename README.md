# NoteFinder 🔎

**A local RAG (Retrieval-Augmented Generation) assistant for my study notes, built from scratch in Python.**

Ask a question in plain English. NoteFinder searches your notes by keyword *and* by meaning, hands the most relevant passages to a local LLM, and answers with a citation to the note it came from. Everything runs on your own computer: no API keys, and your notes never leave your machine.

Example session (the LLM's wording varies from run to run):

```
Search: How do I install a package?

Keyword (TF-IDF):
1. week_4.txt (0.027)
   -> Install third-party packages from PyPI in PowerShell using python -m pip install...

Chunk search:
1. week_4.txt (0.306)
   -> Install third-party packages from PyPI in PowerShell using python -m pip install <package> (emoji, pyfiglet, inflect, re...

Answer:
To install a package, use: python -m pip install <package> (week_4.txt)
```

```
Search: Who won the 2011 Cricket World Cup?

Keyword (TF-IDF):
  No results

Chunk search:
  No results

Answer:
I couldn't find that in your notes.
```

I built this while learning Python and AI engineering. Instead of calling a framework that hides the details, I wrote the core pieces myself (tokenizer, TF-IDF, cosine similarity, chunking, caching) and tested where each one works and where it breaks. **The full step-by-step story is in [docs/BUILD_JOURNEY.md](docs/BUILD_JOURNEY.md).**

---

## How it works

```
notes/*.txt
   │  load ─► chunk (~40 words) ─► embed (384 numbers per chunk)  ─┐
   │  load ─► tokenize ─► word counts ─► IDF weights               ├─► cached in index.json
   │                                                               ┘   (rebuilt when notes change)
   ▼
question ─┬─► keyword search (TF-IDF)          ─► shown as results
          └─► semantic search (cosine ≥ 0.25)  ─► top chunks
                     │
                     ├── nothing relevant? ─► "I couldn't find that in your notes."   (code guard, no LLM call)
                     │
                     └── numbered context ─► local LLM (Ollama) ─► answer + source citation
```

| Piece | What it does | Written by hand? |
|---|---|---|
| `tokenize` | Lowercases, turns punctuation into spaces, removes stopwords | ✅ |
| `build_index` / `compute_idf` / `search` | TF-IDF keyword search | ✅ |
| `chunk_text` / `build_chunks` | Splits notes into ~40-word chunks of whole lines | ✅ |
| `cosine_similarity` | Compares two embeddings (checked against the library's version) | ✅ |
| `embed_chunks` | Turns each chunk into a 384-number embedding | uses `sentence-transformers` |
| `index_is_stale` / `save_index` / `load_index` | Caches everything as JSON; rebuilds when notes are added, edited, deleted or renamed | ✅ |
| `answer_question` / `ask_llm` | Retrieve → guard → build context → generate | uses `ollama` |

## Setup

**Requirements:** Python 3.10+, and [Ollama](https://ollama.com) for the answer step.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate         # macOS / Linux

# 2. Install the Python packages (into the venv)
python -m pip install -r requirements.txt

# 3. Install Ollama from https://ollama.com, then download a model
ollama pull llama3.1:8b
```

The embedding model (`all-MiniLM-L6-v2`, about 90 MB) downloads automatically on the first run.

**Smaller computer?** Set `LLM_MODEL = "llama3.2:3b"` at the top of `notefinder.py` (run `ollama pull llama3.2:3b` first). It's faster and still works well for RAG, because the answer comes from your notes in the prompt.

## Usage

Put `.txt` files in the `notes/` folder (my own Python study notes are included as examples), then:

```bash
python notefinder.py                              # interactive: type questions, empty line to quit
python notefinder.py "what raises a KeyError"     # one question, then exit
```

The first run builds `index.json`. Later runs load it instantly, and it rebuilds itself whenever a note is added, edited, deleted or renamed.

## Tests

```bash
python -m pytest
```

29 unit tests cover the tokenizer, TF-IDF maths, chunking, cosine similarity, cache staleness and the RAG guard. The embedding model and the LLM are replaced with small fakes, so the tests run in under a second without downloading anything.

## What I found by testing it

Some of the most useful parts of this project were the experiments ([`experiments/embedding_experiments.py`](experiments/embedding_experiments.py)):

**Keyword search vs embeddings: neither wins everywhere.**

| Search | Winner | Why |
|---|---|---|
| `KeyError` | Embeddings | Found the note *about* KeyError; TF-IDF preferred a short note that just mentions it |
| `pizza` (not in notes) | TF-IDF | Embeddings always rank *something*, which is why a similarity threshold is needed |
| `neeladhasan` (a rare name) | TF-IDF | The embedding model doesn't know the word, so only exact matching finds it |

So NoteFinder keeps both, which is the idea behind **hybrid search**.

**Chunking roughly doubled the relevance scores.** Embedding whole notes averaged every topic together and buried single facts. With ~40-word chunks:

| Query | Whole-note score | Chunk score |
|---|---|---|
| `KeyError` | 0.395 | **0.556** |
| `mistakes when converting text to a number` | 0.212 | **0.489** |

**Embeddings capture topic, not logic.** "The car is fast" and "the car is slow" score as very similar; so do "dog bites man" and "man bites dog". Embeddings are good at *finding* relevant text, and the LLM does the careful *reading*.

**A prompt is a request, not a guarantee.** With empty context, the LLM still answered the cricket question from its own memory and cited a source that didn't exist. The fix was a check in code: if search finds nothing, the LLM is never called.

## Known limitations

- **Citations can still be wrong.** Citing filenames instead of `[1]`/`[2]` made them much more reliable, but the LLM can occasionally attribute a fact to the wrong note.
- **No stemming in keyword search.** "divide" doesn't match "dividing", so TF-IDF can miss notes that semantic search finds.
- **Chunk boundaries** can split a code example across two chunks (no overlap yet).
- **Changing the tokenizer or stopwords** doesn't trigger a rebuild automatically. Delete `index.json` after changing them.
- **The similarity threshold (0.25)** was chosen from my own notes and model. Other data may need a different value.
- **Speed:** the 8B model is slow on a CPU-only laptop. The 3B model is a good alternative.

## Ideas for next steps

- Combine keyword and semantic scores into one ranking (true hybrid search)
- Chunk overlap and smarter splitting (at headings and code blocks)
- Stream the LLM's answer word by word
- A simple web interface (e.g. Streamlit)

## Project structure

```
notefinder/
├── notefinder.py                 # the whole app
├── notes/                        # my Python study notes (CS50P weeks 0–4)
├── experiments/
│   ├── embedding_experiments.py  # the 8 embedding experiments
│   └── llm_hello.py              # first contact with a local LLM
├── tests/
│   └── test_notefinder.py        # 29 unit tests
├── docs/
│   └── BUILD_JOURNEY.md          # how it was built, step by step
├── requirements.txt
└── pytest.ini
```

## Built with

Python · [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) · [Ollama](https://ollama.com) (`llama3.1:8b`) · pytest
