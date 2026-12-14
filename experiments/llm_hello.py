"""
First contact with a local LLM through Ollama.

Asks a question the model can't know the answer to (a name that only appears
in my notes). Without retrieval, a model either admits it doesn't know or
makes something up, which is exactly the problem RAG solves.

Run from the project root (Ollama must be running, with the model pulled):
    python experiments/llm_hello.py
"""

import ollama

MODEL = "llama3.1:8b"

response = ollama.chat(
    model=MODEL,
    messages=[
        {"role": "user", "content": "Who is Neeladhasan?"},
    ],
)

print(response["message"]["content"])
