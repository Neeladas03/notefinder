# How I built NoteFinder, step by step

I built NoteFinder right after learning Python basics (CS50P weeks 0–4), as a guided learning project. The rule was: **no copy-pasting finished code.** Each step introduced one idea, I wrote the code, broke it, and fixed it. This document follows that path from a 10-line tokenizer to a working RAG assistant.

| Step | What I built | Main idea |
|---|---|---|
| 1 | Tokenizer | Turning text into clean words |
| 2 | Word counter | Bag of words, return vs print, scope |
| 3 | Reading files | File I/O, encodings |
| 4 | Keyword search | Indexing, nested loops, ranking |
| 5 | TF-IDF | Rare words matter more; long notes shouldn't win |
| 6 | A proper CLI | Snippets, command-line args, refactoring |
| 7 | Caching the index | JSON, cache invalidation |
| 8a | Embeddings | Meaning as numbers, cosine similarity |
| 8b | Semantic search | Keyword vs meaning, similarity thresholds |
| 8c | Chunking | Dilution, chunk size, lists of dicts |
| 8d | RAG with a local LLM | Prompting, hallucination, code guards |
| — | Repairs & tests | Error handling, unit tests |

---

## Step 1: Tokenizer

**Goal:** turn raw text into clean, lowercase words. `"Hello, World!"` → `['hello', 'world']`

Computers don't understand text, so every AI system starts by breaking it into standard pieces (LLMs do this too, with sub-word tokens).

**What went wrong:**
- `text.split().lower()` crashed with `AttributeError`, because `.split()` returns a **list** and lists have no `.lower()`. Methods run left to right on whatever the previous one *returned*.
- Looping over the list of words when I meant to loop over **characters**.
- Deleting punctuation glued words together: `random.choice(seq)` became `randomchoiceseq`, so a search for "random" missed it. **Fix:** replace punctuation with a space; `.split()` ignores the extra spaces.
- Tabs and newlines were dropped too. **Fix:** `ch.isspace()` instead of `ch == " "`.

**Learned:** method chaining, string vs list iteration, `isalnum()` / `isspace()`, and that every tokenizer choice is a trade-off (`don't` → `don`, `t`).

## Step 2: Word counter

**Goal:** a list of words → `{word: count}`. This is the "bag of words" idea behind classic search.

```python
words_count[word] = words_count.get(word, 0) + 1
```

**What went wrong:**
- `count_words` printed its result instead of **returning** it, so nothing else could use it. Rule adopted: *helpers return, `main` prints.*
- `main` tried to use `words_count`, a variable that only exists inside `count_words`. That's **scope**: the caller must catch the returned value (`counts = count_words(words)`).
- `sorted(...)` returns a **new** list, and I threw it away.

**Learned:** return vs print, local scope, `sorted(d, key=d.get, reverse=True)`.

## Step 3: Reading files

**Goal:** read every `.txt` in `notes/` → `{filename: text}`.

```python
for path in Path(folder).glob("*.txt"):
    with open(path, encoding="utf-8", errors="replace") as f:
        notes[path.name] = f.read()
```

**What went wrong:**
- `open("notes/path.name")` was a literal string, not the variable. Anything in quotes is just text.
- Ignoring the `folder` parameter and hardcoding `"notes"`.
- `UnicodeDecodeError: can't decode byte 0x97`: one note was saved as Windows-1252, where `0x97` is an em dash. **Fix:** re-save it as UTF-8, plus `errors="replace"` as a safety net.
- An old printing loop left after the main loop printed the last note's words again, because **loop variables survive after the loop**.

**Learned:** `with open`, `pathlib`, `.items()` and tuple unpacking, truthiness (`if not notes:`), reading tracebacks from the bottom up.

## Step 4: Keyword search

**Goal:** type a query, get notes ranked by score.

The key idea is an **index**: tokenize and count every note **once**, store it as a dict of dicts (`index["week_3.txt"]["raised"]`), and make each query fast.

```python
for name, counts in index.items():      # outer loop: notes
    score = 0                           # reset for EACH note
    for word in query_words:            # inner loop: query words
        score += counts.get(word, 0)
```

**Learned:** nested loops (and where to reset a running total), `.get(key, 0)` to avoid `KeyError`, `enumerate(start=1)`, that indentation *is* structure in Python, and that the query must be processed exactly like the documents.

## Step 5: TF-IDF

**Problem found:** searching `and exceptions` ranked a note full of "and" above the actual exceptions note.

**The fix:**
- **IDF** = `log(total notes / notes containing the word)`. A word in every note gets 0; rare words get more weight.
- **TF** = `count / total words in the note`, so long notes don't win just for being long.
- **Score** = Σ TF × IDF over the query words.

**What went wrong:** "and" was in only 4 of 5 notes, so its IDF wasn't zero. TF-IDF needs a big collection; a small one also needs a **stopword** list (stored as a `set` for fast lookup). An empty note caused a division by zero. **Fix:** `if total_words == 0: continue`. My first attempt used `try`/`except` around the wrong line, and `break` instead of `continue`.

**Learned:** document frequency (count notes, not occurrences), `if` for problems you can see coming vs `try`/`except` for ones you can't, `continue` vs `break`.

## Step 6: A proper CLI

**Goal:** show *where* each match is, and run from the command line.

- `get_snippet` returns the first line containing a query word.
- `python notefinder.py keyerror` (one-shot, via `sys.argv`) or an interactive `Search:` loop.
- The results code was needed in both modes, so I moved it into `show_results`. **Refactoring / DRY.**

**What went wrong:** `print(f"line[:80]")` printed the literal text (f-strings only evaluate what's inside `{ }`), and I passed the whole dict where one note's text was needed.

## Step 7: Caching the index

**Goal:** don't rebuild everything on every run. Save to `index.json`, reload, and rebuild only when needed.

**The interesting part was cache invalidation:**
1. I added a note and the old index was loaded, giving "No results". **Fix:** rebuild if any note is newer than `index.json` (file modification times).
2. I flipped the `if` branches when the question changed from "does it exist?" to "is it stale?".
3. I **deleted** a note: nothing was newer, so the old index loaded and crashed with `KeyError`. **Fix:** also rebuild when `set(index) != set(notes)`, which catches deletions *and* renames.

**Learned:** `json.dump` / `json.load`, returning two values, `.stat().st_mtime`, and that a cache is a snapshot that goes stale.

---

## Step 8a: Embeddings

TF-IDF only matches exact words: "mistake" never finds "error". An **embedding** turns text into a list of numbers that represents its **meaning**; `all-MiniLM-L6-v2` gives every text exactly 384 numbers.

The analogy that made it click: a **score card**. Rate fruits on *sweet / round / red / crunchy*, and apple and cherry get similar cards while lemon doesn't. The model rates text on 384 "questions" it invented itself during training.

**Cosine similarity** measures whether two score cards point the same way:

```
cosine(a, b) = (a · b) / (|a| × |b|)        ~1 same meaning · ~0 unrelated · -1 opposite
```

I wrote `cosine_similarity` by hand and checked it against the library's `util.cos_sim`, and the results matched.

**Then I ran 8 experiments, predicting each result first:**

| Experiment | Result | Lesson |
|---|---|---|
| "car is fast" vs "car is slow" | High similarity | ❌ weak at opposites |
| "I love dogs" vs "I hate dogs" | High similarity | ❌ weak at negation |
| "river bank" vs "money bank" | Correctly separated | ✅ uses context |
| `int('cat') raises ValueError` vs "mistakes turning text into numbers" | Missed | ⚠️ a small general model doesn't know Python well |
| …same, with "because text can't be converted to a number" added | Matched | ✅ how notes are written matters |
| "dog bites man" vs "man bites dog" | Nearly identical | ❌ weak at who-did-what |
| "Capital of France?" vs "Paris is the capital" | Matched the answer | ✅ question → answer, which RAG relies on |
| English vs Hindi | Low with this model | ⚠️ pick a model that knows your languages |

**Conclusion:** embeddings capture *what text is about*, not whether two texts agree. They're good at finding relevant passages, and an LLM is needed to actually read them.

## Step 8b: Semantic search

Each note got an embedding; a query is embedded and compared with cosine similarity, and both rankings are shown side by side.

| Search | Winner | Why |
|---|---|---|
| `KeyError` | Embeddings | Found the note *about* it |
| `pizza` | TF-IDF | Embeddings always rank *something* → added `MIN_SIMILARITY = 0.25` |
| `neeladhasan` | TF-IDF | Rare names and exact terms need keyword search |

**Bugs:** forgot `.items()` again; stored the query's 384 numbers as a "score" (*know the type!*). I also loaded the old `index.json` safely with `data.get(...)` plus a `None` check, which is backward compatibility.

**Problems found:** one long note becomes one averaged embedding (**dilution**), the model only reads roughly the first 256 word pieces (**truncation**), and snippets still relied on exact words.

## Step 8c: Chunking

**Fix:** split each note into ~40-word chunks of whole lines, each with its own embedding. Like a librarian pointing to the paragraph instead of handing over the whole book.

`chunk_text` works like packing boxes: keep adding lines; when the next line won't fit, seal the box and start a new one. Chunks are stored as a **list of dicts**: `{"note": ..., "text": ..., "embedding": [...]}`.

**What went wrong:**
- `" ".join(line)` produced `Z e r o D i v i s i o n`. Joining a **string** splits it into characters; it needed the list `current`.
- The **"forgot the last batch"** bug: the final box has to be sealed after the loop.
- Passing the whole chunk dict to `cosine_similarity` instead of `chunk["embedding"]`, and a typo'd key (`"embeddings "`).
- Calling `print_chunks` with the wrong arguments. Match the `def` line!

**Results:**

| Query | Whole note | Chunks |
|---|---|---|
| `KeyError` | 0.395 | **0.556** |
| `converting text to a number` | 0.212 | **0.489** |
| `neeladhasan` | missed | still missed |

The last row was a controlled experiment: chunking fixed dilution and it *still* failed, which proved the real cause is that the model doesn't know the word. That's why keyword search stays in NoteFinder.

## Step 8d: RAG with a local LLM

The final piece: send the top chunks plus the question to an LLM running locally through **Ollama** (`llama3.1:8b`).

```
retrieve top chunks ─► nothing found? ─► "I couldn't find that in your notes."
                     └─► numbered context ─► LLM ─► answer + citation
```

The system prompt tells the model to answer **only** from the notes, admit when it can't, and cite its source.

**What went wrong (and what each problem taught me):**
- `ModuleNotFoundError: ollama`: the package was installed into the global Python, not my virtual environment. **Fix:** `python -m pip install` with the venv active.
- `model not found (404)`: the Ollama app was running but the model wasn't downloaded. Each error pointed to a different layer (library → app → model).
- **Citation errors:** the model gave correct facts but cited `[1]` when the fact was in `[2]`. Printing the context sent to the LLM is what made this visible.
- **Hallucination:** with *empty* context, it still answered "India [1]" to a cricket question, citing a source that didn't exist. **Lesson: a prompt is a request, not a guarantee.** The fix is a check in code: if retrieval finds nothing, the LLM is never called.

## Repairs and tests

- Added question words ("i", "if", "what"…) to the stopwords. "I/O" in my notes was matching the "I" in questions.
- Switched citations from `[1]` to filenames like `(week_3.txt)`, which are harder to mix up.
- Friendly messages instead of a crash when Ollama isn't running or the model is missing (`except ConnectionError`, `except ollama.ResponseError as e`).
- **29 unit tests** with `pytest`. The embedding model and LLM are replaced with fakes, so the logic is tested quickly and deterministically, including a test that the LLM is never called with empty context.

---

## Mistakes I kept making (and now check for)

1. **Not knowing a variable's type:** list vs string, a whole dict vs one value inside it. Debug with `print(type(x), x)`.
2. **Printing instead of returning.**
3. **Hardcoding values** instead of using the function's parameter.
4. **Forgetting `.items()`** when unpacking a dict in a loop.
5. **Not handling the empty case:** empty folder, empty note, last batch, empty context.
6. **Stale caches:** anything that changes what a cache was built from can make it out of date.

## What this project taught me about AI engineering

- **Retrieval quality decides answer quality.** Most fixes happened in search and chunking, not in the LLM.
- **Use keyword and semantic search together.** Each covers the other's blind spots.
- **Thresholds and chunk sizes are tuned from real data**, not guessed.
- **Enforce important rules in code**; use prompts for what only the model can judge.
- **Debug by experiment:** form a theory, change one thing, test again.
