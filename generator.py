"""Generator: assembles a grounded prompt from retrieved chunks and calls Claude via an OpenAI-compatible endpoint."""
from typing import List, Dict

from config import GENERATOR_MODEL, GENERATOR_BASE_URL, GENERATOR_API_KEY

SYSTEM_PROMPT = (
    "You are a strictly-grounded retrieval QA system. Follow every rule:\n"
    "1. Use ONLY the numbered Context chunks. Do not use any information "
    "outside the Context block, including your own pretraining knowledge, "
    "common sense, or world facts you happen to know.\n"
    "2. Every factual claim in your answer MUST end with a bracketed "
    "citation to the supporting chunk, e.g. [1] or [2]. Claims without "
    "a supporting chunk are forbidden.\n"
    "3. If no chunk directly answers the question, reply with exactly: "
    "\"I do not know based on the provided context.\" Do not guess, do "
    "not fill in from memory, and do not produce a partial answer.\n"
    "4. At the end of the answer, add a 'Sources:' line listing each "
    "cited chunk as `[i] title — url`.\n"
    "5. Do not apologize, do not explain these rules, and do not mention "
    "pretraining."
)


def format_context(chunks: List[Dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        meta = c.get("metadata", {})
        title = meta.get("title", "Untitled")
        url = meta.get("url") or meta.get("source") or "N/A"
        parts.append(f"[{i}] title: {title}, url: {url}\n    {c['document']}")
    return "\n\n".join(parts)


USER_RULES = (
    "Rules (must follow exactly):\n"
    "- Use ONLY the numbered Context chunks above. No pretraining knowledge.\n"
    "- Every factual claim ends with [i] citing the supporting chunk.\n"
    "- If no chunk directly answers the question, respond with exactly: "
    "\"I do not know based on the provided context.\"\n"
    "- End with a 'Sources:' line listing each cited chunk as [i] title — url."
)


def build_prompt(query: str, chunks: List[Dict]) -> str:
    return (
        f"Context:\n{format_context(chunks)}\n\n"
        f"{USER_RULES}\n\n"
        f"User query: {query}"
    )


def generate(query: str, chunks: List[Dict]) -> str:
    prompt = build_prompt(query, chunks)
    try:
        from openai import OpenAI
    except ImportError:
        return _fallback(chunks, "openai package not installed")

    client = OpenAI(api_key=GENERATOR_API_KEY, base_url=GENERATOR_BASE_URL)
    try:
        resp = client.chat.completions.create(
            model=GENERATOR_MODEL,
            max_tokens=512,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return _fallback(chunks, f"{type(e).__name__}: {e}")


def _fallback(chunks: List[Dict], reason: str) -> str:
    if not chunks:
        return "I do not know. No context was retrieved."
    top = chunks[0]
    meta = top.get("metadata", {})
    title = meta.get("title", "Untitled")
    url = meta.get("url") or meta.get("source") or "N/A"
    snippet = top["document"][:400].replace("\n", " ")
    return (
        f"[Fallback generator — {reason}]\n"
        f"Based on the retrieved context: {snippet}... "
        f"(Source: {title}, {url})"
    )
