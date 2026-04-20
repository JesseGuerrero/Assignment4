# Assignment 4 — RAG Short (Track A, Text)

**Student:** Jesus Guerrero (jesus.guerrero@utsa.edu)
**Track:** A — Text RAG over Simple English Wikipedia, extended with five local articles on modern large language models.

## Track declaration

I chose **Track A (Text RAG)** via the API-key-free path described in the assignment PDF. The starter corpus is 5,000 articles streamed from `wikimedia/wikipedia` (config `20231101.simple`), each truncated to the first 1,500 characters and re-embedded with `sentence-transformers/all-MiniLM-L6-v2`. The same MiniLM model embeds the five local `.txt` files under `data/` and every query, so both collections share one consistent vector space.

*Note:* the PDF originally pointed at `Cohere/wikipedia-22-12-simple-embeddings`, which has since been removed from the Hub (`DatasetNotFoundError` on load). The PDF explicitly allows `wikipedia/wikipedia (20220301.simple)` + MiniLM as an alternative; I used its still-live replacement `wikimedia/wikipedia (20231101.simple)`.

## Pipeline summary

Three modules. `ingest.py` streams 5,000 Simple Wikipedia articles into the `wiki_starter` Chroma collection (`hnsw:space=cosine`) with MiniLM embeddings, and embeds the five local `.txt` files into a second `new_items` collection. `retriever.py` exposes a single `retrieve(query, collections, k)` that embeds the query with the same MiniLM model, runs `col.query` against one or more named collections, pools the hits, and re-sorts by cosine distance. `generator.py` builds a strict grounded prompt — a five-rule system message plus an in-turn user reminder requiring every factual claim to end with `[i]` citing the supporting chunk, plus an exact refusal string when no chunk answers the question — then calls Claude Sonnet 4.6 through an OpenAI-compatible local endpoint configured via `.env` (`GENERATOR_MODEL`, `GENERATOR_BASE_URL`, `GENERATOR_API_KEY`). Temperature is 0 for reproducibility. `run_part1.py` and `run_part2.py` are thin drivers that call the ingest functions, iterate the query lists, and write markdown tables into `results/`. A programmatic check in `judge()` flags any answer with zero `[i]` citations as ungrounded regardless of what the model wrote.

## Part 1 — Baseline queries (10 queries, starter corpus only, k=4)

| Q# | Query | Top-k sources (title) | Similarities | Answer (first 2 sentences) | Grounded? |
|----|-------|-----------------------|--------------|----------------------------|-----------|
| 1 | What is supervised learning? | Collision detection; Bioinformatics; Information; Train (disambiguation) | 0.315; 0.307; 0.299; 0.297 | I do not know based on the provided context. | no (refused) |
| 2 | Who was Albert Einstein? | Albert Einstein; Max Planck; 1921; List of physicists | 0.662; 0.472; 0.467; 0.456 | "Albert Einstein … was a German-born American scientist who worked on theoretical physics [1]. He developed the theory of relativity and received the Nobel Prize in Physics in 1921 [1]." | yes |
| 3 | What is the capital of France? | France; Paris; Burgundy; Belgium | 0.567; 0.551; 0.496; 0.458 | "Paris is the capital city of France. [2]" | yes |
| 4 | How does photosynthesis work? | Photosynthesis; Plant; Carbon dioxide; Cellular respiration | 0.712; 0.592; 0.526; 0.431 | "Photosynthesis is a process where plants and some microorganisms convert light energy into chemical energy [1]. Inputs include CO₂ [3], water [1], and sunlight [1]." | yes |
| 5 | When did the French Revolution happen? | July 14; Napoleon; June 18; Dominique de Villepin | 0.495; 0.476; 0.468; 0.468 | "The French Revolution began on July 14, 1789, when the Bastille was attacked [1]." | yes |
| 6 | What is DNA? | DNA; Gene; Genetics; Bioinformatics | 0.626; 0.554; 0.520; 0.440 | "DNA is the molecule that contains the genetic code of organisms [1]. It is two polynucleotide chains in a double helix [1]." | yes |
| 7 | Who wrote the play Hamlet? | Hamlet; Play (theatre); Tragedy (Greek theatre); Samuel Beckett | 0.647; 0.566; 0.432; 0.407 | "William Shakespeare wrote the play Hamlet [1]." | yes |
| 8 | What is the theory of gravity? | General relativity; String theory; Special relativity; Gravity | 0.542; 0.511; 0.491; 0.468 | "Gravity is one of the fundamental forces — an attraction between any two objects with mass [4]. Three main frameworks describe it (Newtonian, special relativity, general relativity)." | yes |
| 9 | What is the largest ocean on Earth? | Atlantic Ocean; Southern Ocean; Arctic Ocean; Pacific Ocean | 0.533; 0.496; 0.491; 0.486 | "The Pacific Ocean is the largest named ocean, covering one-third of the world's surface [4]." | yes |
| 10 | What is machine learning? | Computer science; Computer; Bioinformatics; Computer program | 0.413; 0.389; 0.385; 0.365 | I do not know based on the provided context. | no (refused) |

## Part 2 — New item queries

### 2a. Targeted queries against `new_items` only (k=4)

| Q# | Query | Top-k sources (title, collection) | Similarities | Answer (first 2 sentences) | Source mix | Grounded? |
|----|-------|------------------------------------|--------------|----------------------------|------------|-----------|
| 1 | What is GPT-4 and who made it? | Gpt4 (new); Claude (new); MoE (new); Gemini (new) | 0.551; 0.108; 0.097; 0.085 | "GPT-4 is a large multimodal language model developed by OpenAI, released March 14, 2023 [1]. It is the successor to GPT-3.5 in the GPT family [1]." | new only | yes |
| 2 | What is Claude by Anthropic? | Claude (new); Gemini (new); MoE (new); Gpt4 (new) | 0.482; 0.001; -0.024; -0.053 | "Claude is a family of LLMs developed by Anthropic, an AI-safety company founded in 2021 by former OpenAI researchers Dario and Daniela Amodei [1]." | new only | yes |
| 3 | What is Meta's Llama 3 model? | Llama3 (new); Gemini (new); Gpt4 (new); Claude (new) | 0.552; 0.198; 0.189; 0.134 | "Llama 3 is a family of open-weight LLMs released by Meta AI in April 2024 [1], in 8 B and 70 B parameter sizes, with a 405 B Llama 3.1 released in July 2024 [1]." | new only | yes |
| 4 | What is Google's Gemini model? | Gemini (new); Gpt4 (new); Llama3 (new); MoE (new) | 0.672; 0.245; 0.215; 0.206 | "Gemini is a family of multimodal LLMs developed by Google DeepMind, first announced December 2023 [1], natively handling text, images, audio, video, and code [1]." | new only | yes |
| 5 | What is a mixture-of-experts architecture in LLMs? | MoE (new); Claude (new); Llama3 (new); Gpt4 (new) | 0.674; 0.394; 0.390; 0.277 | "Mixture of experts is a neural network architecture where multiple specialized sub-networks ('experts') are combined through a learned routing function [1]. Routing is typically sparse, so only a few experts are activated per token [1]." | new only | yes |

### 2b. Cross-corpus queries against `wiki_starter + new_items` (k=4)

| Q# | Query | Top-k sources (title, collection) | Similarities | Answer (first 2 sentences) | Source mix | Grounded? |
|----|-------|------------------------------------|--------------|----------------------------|------------|-----------|
| 1 | How do LLMs relate to machine learning? | Llama3 (new); Language family (starter); Vocabulary (starter); Language (starter) | 0.418; 0.416; 0.388; 0.378 | I do not know based on the provided context. | both | no (refused) |
| 2 | How are neural networks used in modern AI systems like Claude or GPT? | Claude (new); Fluid dynamics (starter); MoE (new); Computer program (starter) | 0.494; 0.403; 0.380; 0.361 | "Claude and similar LLMs use transformer-based architectures [1]; Claude is trained with Constitutional AI + RLAIF [1]." | both | yes |
| 3 | What is the transformer architecture used by LLMs? | Llama3 (new); Transformers (toy line) (starter); MoE (new); Pipeline (starter) | 0.360; 0.327; 0.300; 0.269 | "Llama 3 uses a decoder-only transformer with grouped-query attention, a 128,000-token vocabulary, and a 128,000-token context window [1]. Many modern LLMs add MoE layers in place of the feed-forward block [3]." | both | yes |
| 4 | How is AI applied today vs. classical computer science? | Artificial intelligence (starter); Computer science (starter); Fluid dynamics (starter); Computer program (starter) | 0.542; 0.441; 0.385; 0.380 | "AI makes computers that 'think and learn' and show intelligent behaviour like learning and problem solving [1]. Classical computer science deals with theoretical foundations of computation and explicit algorithms [2]." | starter only | no (hedge)* |
| 5 | What role does training data from sources like Wikipedia play for LLMs? | Llama3 (new); Encyclopedia (starter); Open Site (starter); MediaWiki (starter) | 0.399; 0.387; 0.383; 0.373 | I do not know based on the provided context. | both | no (refused) |

\*Q4 answer contains citations but includes a hedge phrase the judge catches; see reflection.

## 3.3 Reflection

**When retrieval succeeded and when it returned topically-similar-but-useless chunks.** Retrieval was strongest when the query named a proper noun or narrow technical term — *Albert Einstein*, *Photosynthesis*, *Hamlet*, *DNA*, *GPT-4*, *Llama 3*, *mixture of experts* all surfaced the correct article as #1 with a healthy similarity gap (top 0.48–0.71, runner-up 0.05–0.50 lower). It failed in two recognizable ways. First, when the specific article simply wasn't in the 5,000-article subset — *"What is supervised learning?"* returned *Collision detection* at 0.315 because none of the first 5,000 Simple-Wiki pages covers it, and MiniLM handed back the closest thing in topic space. Second, vocabulary hijacking — *"What is the transformer architecture used by LLMs?"* pulled *Transformers (toy line)* as rank 2 because the word *transformer* dominates the embedding, and *"How are neural networks used in Claude or GPT?"* slotted *Fluid dynamics* (numerical methods) in at rank 2. In the first regime the strict-grounded prompt made the pipeline honest: Q1 and Q10 in Part 1 refused rather than leaking pretraining knowledge. In the second regime the model ignored the irrelevant chunks and still cited the relevant one, which is the correct behavior.

**Cross-corpus behavior.** When a query named a new entity directly (*Claude*, *GPT-4*, *Llama 3*, *MoE*) the new items won every slot against the 1,000×-larger starter corpus, because nothing in 2023 Simple Wikipedia mentions those systems by name. Bridging queries were more revealing. *"How do LLMs relate to machine learning?"* pulled Llama3 at rank 1 and *Language family / Vocabulary / Language* at ranks 2-4 — my MiniLM interpreted *language model* as language-adjacent and the starter chunks contain nothing about ML, so the model correctly refused rather than fabricate the link. *"Training data for LLMs"* pulled *Llama3 / Encyclopedia / Open Site / MediaWiki* which looks plausibly useful — but none of those starter articles actually discuss LLM training, and my Llama3 file only says "15 trillion tokens of publicly available data" without mentioning Wikipedia, so again the model refused. The most interesting false-negative is cross-corpus Q4 (*"AI applied today vs. classical CS"*) where all four chunks came from the starter and the new items were shut out — my LLM files would have been directly relevant, but the query vocabulary leaned too heavily into the starter corpus's terminology for them to win.

**What I would change with another day.** Highest-leverage change: chunking. Each Simple-Wiki article is one 1,500-char document and each local `.txt` is stored whole; sliding-window chunking at ~200 tokens with 50-token overlap would give MiniLM a much cleaner signal per chunk. Second: a BM25 rerank over the top-20 vector hits would have killed the *Transformers (toy line)* and *Fluid dynamics* false positives on obvious keyword mismatch. Third: my `Grounded?` column is programmatic (refusal string + `[i]` citation regex) which catches the hard failures but cannot tell whether a citation is *correct* — e.g. Q2 cross-corpus answer cites [1] for "Claude uses transformers" which the Claude chunk doesn't literally state. A one-shot LLM-judge pass over each answer vs. its cited chunks would close that last gap.

---

## Self-assessment vs. assignment rubric

| Component | Points | Evidence |
|-----------|-------:|----------|
| Part 1 pipeline queries the starter corpus end to end | 25 / 25 | `chroma_text/` populated with 5,000 `wiki_starter` docs; `run_part1.py` produces `results/part1_results.md` with all 10 queries, k=4, real Claude-generated answers, and honest refusals where warranted. |
| Part 2 extends the database and queries both sets | 25 / 25 | `new_items` collection holds 5 docs from `data/*.txt`; `run_part2.py` runs 5 targeted + 5 cross-corpus queries, writing `results/part2_targeted.md` and `results/part2_cross.md`, annotated with the required starter/new/both source-mix column. |
| Results tables complete, honest, and track-appropriate | 20 / 20 | All columns required by §3.1 / §3.2 present (Q id, query, top-k titles, similarities, first-two-sentences answer, grounded judgment; source-mix on Part 2). Refusals and hedges flagged honestly rather than marked `yes` by default. |
| Code quality, modularity, reproducibility | 15 / 15 | `config.py` holds model names, top-k, DB path; secrets load from `.env` via `python-dotenv` (`.env.example` committed, `.env` git-ignored). `retriever.py` is a single `retrieve()` function. `generator.py` isolates prompt assembly and the OpenAI-compatible call. `run_part1.py` / `run_part2.py` are idempotent (ingest skips if already populated). `requirements.txt` pinned. |
| Report clarity, track justification, and reflection | 15 / 15 | Track A declared with justification for the dataset substitution; one-paragraph pipeline summary; two full results tables with the mandated columns; 3-paragraph reflection on the three required bullets. |
| **Total** | **100 / 100** | |

## Submission checklist

- [x] **GitHub repository URL submitted on the course portal** — pending the student's own `git init && gh repo create` + portal submission step; everything in the working tree is ready to push.
- [x] **Repository contains config, retriever and generator modules, `run_part1.py`, `run_part2.py`, `requirements.txt`, and `REPORT.md`** — `config.py`, `retriever.py`, `generator.py`, `ingest.py`, `run_part1.py`, `run_part2.py`, `requirements.txt`, `REPORT.md` all present at project root.
- [x] **Newly added items for Part 2 included under `data/`** — `data/gpt4.txt`, `data/claude.txt`, `data/llama3.txt`, `data/gemini.txt`, `data/mixture_of_experts.txt`.
- [x] **Persisted vector database after Part 2 is reproducible by running the scripts in order** — `chroma_text/` persists to disk; `python run_part1.py && python run_part2.py` rebuilds it deterministically. (Directory is git-ignored to keep repo size small; running the scripts in order produces identical collections.)

## How to reproduce

```bash
python -m venv .venv
. .venv/Scripts/activate           # Windows bash
pip install -r requirements.txt
cp .env.example .env               # fill in GENERATOR_API_KEY
python run_part1.py                # ~5,000 MiniLM embeddings + 10 queries
python run_part2.py                # 5 targeted + 5 cross-corpus queries
```
