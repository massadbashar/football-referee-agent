# Football Referee Laws Assistant

[![Tests](https://github.com/massadbashar/football-referee-agent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/massadbashar/football-referee-agent/actions/workflows/tests.yml)

A domain-grounded **retrieval-augmented generation (RAG)** agent for the **IFAB Laws of the Game 2026/27**. It combines tokenizer-aware document ingestion, metadata-routed dense retrieval, a compiled LangGraph workflow, and structured LLM outputs with page-level citations.

Football is a useful test domain for RAG. A referee’s decision can depend on who intervened, where it happened, and whether the ball was in play. A question about VAR and offside can require two sections of the rulebook, while a match incident may have too little evidence for a ruling.

| Mode | Example | What it exercises |
| --- | --- | --- |
| **Ask the Laws** | Can VAR review an offside offence? | Retrieval across Law 11 and the VAR protocol |
| **Scenario analysis** | While the ball was in play, a defender made a reckless tackle just outside the penalty area. | Scenario fact extraction, restart and sanction reasoning, and citation grounding |

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline indexing"]
        PDF["IFAB PDF"] --> Chunk["Page-aware, tokenizer-aware chunking"]
        Chunk --> Embed["Local MiniLM embeddings"]
        Embed --> DB[("Persistent Chroma index")]
    end
    subgraph online["Online inference"]
        Question["Rules question"] --> Prep["Prepare question"]
        Scenario["Match incident"] --> Hints["Extract scenario hints"]
        Prep --> Retrieve["Dense retrieval + Law and protocol metadata"]
        Hints --> Retrieve
        Retrieve -->|Relevant passages| Model["OpenRouter JSON generation"]
        Model --> Validate["Pydantic schema + citation label checks"]
        Validate --> Output["Cited answer or abstention"]
        Retrieve -->|No passages pass the cutoff| Output
    end
    DB --> Retrieve
```

The application separates the indexing pipeline from request-time inference. The index persists across restarts, and the Streamlit interface exposes the passages that went into an answer.

## Engineering decisions

| Component | What the implementation does |
| --- | --- |
| **Document ingestion and provenance** | Extracts text page by page and attaches the IFAB edition, Law or protocol, inferred section, PDF page, and stable chunk identity. SHA-256 fingerprints and a chunking version let incremental sync skip unchanged sources and remove obsolete vectors. [Ingestion pipeline](src/ingestion/indexer.py) |
| **Tokenization and dense embeddings** | Uses the embedding tokenizer’s subword budget, including special tokens, to keep each passage within MiniLM’s 256-token sequence limit. Adjacent passages target a 32-token overlap, adjusted at word boundaries. Sentence Transformers produces L2-normalized embeddings for local cosine-distance search. [Chunker](src/ingestion/chunker.py) · [Embeddings](src/rag/embeddings.py) |
| **Metadata-aware retrieval** | Combines global semantic search with scoped searches for Laws and protocols matched in the original input. It gives each matched topic a chance to contribute its closest qualifying passage, deduplicates by chunk ID, and fills the remaining top-k slots by cosine distance. The defaults are `k=7` and a maximum distance of `0.80`. [Retriever](src/rag/retriever.py) |
| **Typed graph orchestration** | LangGraph routes rules questions and match scenarios through separate preparation nodes. The scenario node extracts deterministic hints about incident type, severity, and ball state, leaves ambiguous details unknown, and keeps the original scenario available to the model. Both paths share retrieval and generation. [LangGraph workflow](src/graph/referee_graph.py) · [Scenario extractor](src/scenarios/fact_extractor.py) |
| **Context augmentation and structured output** | LangChain composes mode-specific prompts with labeled source passages. OpenRouter returns a JSON object, Pydantic validates the output contract, and the application checks that citation labels resolve to the retrieved context. The scenario result exposes the restart, disciplinary action, reasoning, and missing facts. [Prompts](src/rag/prompts.py) · [Output schema](src/schemas.py) |
| **Evidence gating and abstention** | The distance filter can stop an inference request before an LLM call. Missing or unresolvable citations on an answered response yield **Insufficient evidence**. The model can also abstain when the ruling depends on missing facts. The distance threshold is a retrieval heuristic. Citation validation checks source identity, and assessing whether each claim follows from its passage requires semantic review. [Workflow](src/graph/referee_graph.py) |

## Evaluation and observability

The regression suite checks pipeline behavior in isolation with test doubles for the vector store and chat model. It covers tokenizer constraints, multi-topic retrieval, ambiguous inputs, graph routing, structured outputs, and the Streamlit setup screen. [Tests](tests/)

| Regression case | Expected behavior |
| --- | --- |
| A question mentions both VAR and offside | Retrieval can retain evidence from both topics |
| A scenario says “careless, not reckless” | The heuristic leaves severity unknown |
| Every candidate is beyond the distance cutoff | The agent abstains before model inference |
| A model response cites `[S99]` when only `[S1]` was supplied | The agent returns **Insufficient evidence** |

Optional **LangSmith tracing** captures graph runs with mode and edition metadata and traces nested LLM calls. Embeddings and the vector index stay local. OpenRouter receives the prompt and selected passages for generation. Enabled LangSmith traces can also contain prompts, retrieved context, and outputs.

## Run locally

You’ll need **Python 3.11 or 3.12** and an OpenRouter API key for generation. [OpenRouter API keys](https://openrouter.ai/keys)

1. Clone the repo.

   ```bash
   git clone https://github.com/massadbashar/football-referee-agent.git
   cd football-referee-agent
   ```

2. Create a virtual environment and copy the settings template.

   **Windows PowerShell**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   Copy-Item .env.example .env
   ```

   **macOS or Linux**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   cp .env.example .env
   ```

3. Install dependencies and set `OPENROUTER_API_KEY` in `.env`. Set `OPENROUTER_MODEL` to an available model that supports JSON output if you need to change the default. [Default Gemma 4 model](https://openrouter.ai/google/gemma-4-26b-a4b-it:free)

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Download the **English single-page PDF** for **2026/27** and place it in `data/regulations/`. The parser uses that edition’s page layout. [Official IFAB documents](https://www.theifab.com/laws-of-the-game-documents/?language=all&year=2026%2F27)

5. Build the index and launch the app. The first ingestion downloads the embedding model. Open the local URL shown in the terminal.

   ```bash
   python -m src.cli ingest
   python -m streamlit run app.py
   ```

To enable tracing, set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env`, then restart Streamlit.

## Index maintenance and tests

| Command | Purpose |
| --- | --- |
| `python -m src.cli ingest` | Build the vector index from local PDFs. |
| `python -m src.cli status` | Inspect the index and its sources. |
| `python -m src.cli sync` | Refresh changed sources or chunking versions and remove missing sources. |
| `python -m src.cli ingest --rebuild` | Recreate the collection from the local PDFs. |
| `python -m pytest -q` | Run the suite without a rulebook, model download, or API key. |

GitHub Actions runs the suite on Python 3.11 and 3.12. The rulebook PDF, generated index and manifest, and local credentials stay outside the repository.

## Scope

The app handles English text questions and hypothetical incidents under the 2026/27 IFAB edition. It is an independent training aid. The match referee makes the final decision.
