# Assignment 4 — RAG Short (Track A, Text)

A minimal end-to-end Retrieval Augmented Generation system over Simple English Wikipedia, extended with five local articles on modern large language models.

## Setup

```bash
python -m venv .venv
. .venv/Scripts/activate     # Windows bash
pip install -r requirements.txt
cp .env.example .env         # then fill in GENERATOR_API_KEY etc.
```

`.env` holds `GENERATOR_MODEL`, `GENERATOR_BASE_URL`, and `GENERATOR_API_KEY`. It is git-ignored; only `.env.example` is committed.

## Run

```bash
python run_part1.py   # ingests ~5,000 Wikipedia passages, runs 10 queries
python run_part2.py   # ingests data/*.txt, runs 5 targeted + 5 cross-corpus queries
```

Results are written to `results/part1_results.md`, `results/part2_targeted.md`, and `results/part2_cross.md`. The Chroma vector DB is persisted under `chroma_text/`.

## Layout

- `config.py` — embedding model, generator model, top-k, vector DB path
- `retriever.py` — `retrieve(query, collections, k)` single entry point
- `generator.py` — grounded prompt assembly and Claude call
- `ingest.py` — populates the two Chroma collections
- `run_part1.py`, `run_part2.py` — reproducible scripts
- `data/` — five local Wikipedia-style `.txt` files for Part 2
- `REPORT.md` — track declaration, results tables, reflection
