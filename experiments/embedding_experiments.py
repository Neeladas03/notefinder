"""
Embedding experiments: how does a sentence-embedding model "see" meaning?

Each experiment is a small set of sentences. The script prints the cosine
similarity of every pair, so you can compare the scores with your predictions.

Run from the project root:
    python experiments/embedding_experiments.py
"""

import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer, util

# Reuse the hand-written cosine_similarity from NoteFinder itself.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from notefinder import cosine_similarity  # noqa: E402

EXPERIMENTS = {
    "1. Different words, same meaning (and an opposite)": [
        "The car is very fast",
        "The automobile is extremely quick",
        "The car is very slow",
    ],
    "2. The negation trap": [
        "I love dogs",
        "I hate dogs",
        "I love cats",
        "The stock market crashed",
    ],
    "3. Same word, different meaning": [
        "I sat on the bank of the river",
        "I deposited money at the bank",
        "We had a picnic by the stream",
        "The ATM gave me cash",
    ],
    "4. Plain English vs Python jargon": [
        "int('cat') raises a ValueError",
        "mistakes when turning text into numbers",
        "accessing a missing dictionary key raises KeyError",
        "how to make butter chicken",
    ],
    "5. Word order (who did what to whom)": [
        "Dog bites man",
        "Man bites dog",
        "A man was bitten by a dog",
    ],
    "6. Question vs answer": [
        "What is the capital of France?",
        "Paris is the capital of France",
        "What is the capital of Germany?",
    ],
    "7. Context, typos and short forms": [
        "python dictionary",
        "pyhton dictionry",
        "py dict",
        "snake encyclopedia",
    ],
    "8. Another language (try the multilingual model too)": [
        "Where is the railway station?",
        "रेलवे स्टेशन कहाँ है?",
        "Where is the bakery?",
    ],
}


def main():
    print("Hand-checkable cosine tests:")
    print("  same direction:", cosine_similarity([1, 0], [1, 0]))    # 1.0
    print("  unrelated:     ", cosine_similarity([1, 0], [0, 1]))    # 0.0
    print("  opposite:      ", cosine_similarity([1, 0], [-1, 0]))   # -1.0
    print()

    # Swap in "paraphrase-multilingual-MiniLM-L12-v2" to see experiment 8 change.
    model = SentenceTransformer("all-MiniLM-L6-v2")

    for title, sentences in EXPERIMENTS.items():
        print(title)
        embeddings = model.encode(sentences)
        for i in range(len(sentences)):
            for j in range(i + 1, len(sentences)):   # every pair once, no self-pairs
                score = cosine_similarity(embeddings[i], embeddings[j])
                print(f"  {score:.3f}  '{sentences[i]}'  vs  '{sentences[j]}'")
        print()

    # Sanity check: my cosine_similarity should match the library's.
    pair = model.encode(["How do I fix a KeyError?", "Missing dictionary key problem"])
    mine = cosine_similarity(pair[0], pair[1])
    library = util.cos_sim(pair[0], pair[1]).item()
    print(f"Check: mine = {mine:.4f}, library = {library:.4f}")


if __name__ == "__main__":
    main()
