"""Part 1: populate the starter corpus and run 10 queries against it."""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import STARTER_COLLECTION, TOP_K, RESULTS_DIR
from ingest import ingest_starter
from retriever import retrieve
from generator import generate

QUERIES = [
    "What is supervised learning?",
    "Who was Albert Einstein?",
    "What is the capital of France?",
    "How does photosynthesis work?",
    "When did the French Revolution happen?",
    "What is DNA?",
    "Who wrote the play Hamlet?",
    "What is the theory of gravity?",
    "What is the largest ocean on Earth?",
    "What is machine learning?",
]


import re
_CITE = re.compile(r"\[(\d+)\]")


def judge(answer: str, chunks) -> str:
    if not chunks:
        return "no"
    a = answer.lower()
    if "i do not know" in a or "i don't know" in a:
        return "no (refused)"
    if not _CITE.search(answer):
        return "no (no citations)"
    return "yes"


def first_two_sentences(text: str) -> str:
    parts, out, count = text.replace("\n", " ").split(". "), [], 0
    for p in parts:
        out.append(p)
        count += 1
        if count >= 2:
            break
    return ". ".join(out).strip()


def run():
    ingest_starter()
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "part1_results.md"

    header = (
        "| Q# | Query | Top-k sources (title) | Similarities | Answer (first 2 sentences) | Grounded? |\n"
        "|----|-------|-----------------------|--------------|----------------------------|-----------|\n"
    )
    rows = []

    for i, q in enumerate(QUERIES, 1):
        chunks = retrieve(q, STARTER_COLLECTION, k=TOP_K)
        answer = generate(q, chunks)

        titles = "; ".join(c["metadata"].get("title", "?") for c in chunks)
        sims = "; ".join(f"{1 - c['distance']:.3f}" for c in chunks)
        snippet = first_two_sentences(answer).replace("|", "\\|")
        rows.append(
            f"| {i} | {q} | {titles} | {sims} | {snippet} | {judge(answer, chunks)} |"
        )
        print(f"\nQ{i}: {q}")
        for c in chunks:
            print(f"  - {c['metadata'].get('title','?')} (sim={1 - c['distance']:.3f})")
        print(f"  Answer: {answer[:300]}...")

    out_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    run()
