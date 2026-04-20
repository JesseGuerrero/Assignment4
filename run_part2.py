"""Part 2: ingest local .txt items, then run 5 targeted + 5 cross-corpus queries."""
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from config import STARTER_COLLECTION, NEW_ITEMS_COLLECTION, TOP_K, RESULTS_DIR
from ingest import ingest_starter, ingest_new_items
from retriever import retrieve
from generator import generate

TARGETED_QUERIES = [
    "What is GPT-4 and who made it?",
    "What is Claude by Anthropic?",
    "What is Meta's Llama 3 model?",
    "What is Google's Gemini model?",
    "What is a mixture-of-experts architecture in large language models?",
]

CROSS_CORPUS_QUERIES = [
    "How do large language models relate to machine learning?",
    "How are neural networks used in modern AI systems like Claude or GPT?",
    "What is the transformer architecture used by LLMs?",
    "How is artificial intelligence applied today compared to classical computer science?",
    "What role does training data from sources like Wikipedia play for LLMs?",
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


def source_label(chunks) -> str:
    cols = {c["collection"] for c in chunks}
    if cols == {NEW_ITEMS_COLLECTION}:
        return "new only"
    if cols == {STARTER_COLLECTION}:
        return "starter only"
    return "both"


def run_section(name: str, queries, collections, out_rows, start_idx=1):
    print(f"\n=== {name} ===")
    for i, q in enumerate(queries, start_idx):
        chunks = retrieve(q, collections, k=TOP_K)
        answer = generate(q, chunks)

        titles = "; ".join(
            f"{c['metadata'].get('title','?')} ({c['collection']})" for c in chunks
        )
        sims = "; ".join(f"{1 - c['distance']:.3f}" for c in chunks)
        snippet = first_two_sentences(answer).replace("|", "\\|")
        src = source_label(chunks)
        out_rows.append(
            f"| {i} | {q} | {titles} | {sims} | {snippet} | {src} | {judge(answer, chunks)} |"
        )
        print(f"\nQ{i}: {q}  [sources: {src}]")
        for c in chunks:
            print(
                f"  - [{c['collection']}] {c['metadata'].get('title','?')} (sim={1 - c['distance']:.3f})"
            )
        print(f"  Answer: {answer[:300]}...")


def run():
    ingest_starter()
    ingest_new_items()
    RESULTS_DIR.mkdir(exist_ok=True)

    header = (
        "| Q# | Query | Top-k sources (title, collection) | Similarities | "
        "Answer (first 2 sentences) | Source mix | Grounded? |\n"
        "|----|-------|------------------------------------|--------------|"
        "----------------------------|------------|-----------|\n"
    )

    targeted_rows = []
    run_section(
        "Targeted (new items only)",
        TARGETED_QUERIES,
        NEW_ITEMS_COLLECTION,
        targeted_rows,
        start_idx=1,
    )

    cross_rows = []
    run_section(
        "Cross-corpus (starter + new items)",
        CROSS_CORPUS_QUERIES,
        [STARTER_COLLECTION, NEW_ITEMS_COLLECTION],
        cross_rows,
        start_idx=1,
    )

    (RESULTS_DIR / "part2_targeted.md").write_text(
        "## Targeted queries (new-items collection)\n\n" + header + "\n".join(targeted_rows) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / "part2_cross.md").write_text(
        "## Cross-corpus queries (starter + new items)\n\n" + header + "\n".join(cross_rows) + "\n",
        encoding="utf-8",
    )
    print("\nWrote results/part2_targeted.md and results/part2_cross.md")


if __name__ == "__main__":
    run()
