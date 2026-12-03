# Football Referee Laws Assistant

An independent referee-training app for the **IFAB Laws of the Game 2026/27**. Ask a rules question or describe a hypothetical match incident. The assistant explains the answer, cites the relevant Law and PDF page, and flags missing facts when they affect the decision.

| Mode | Try this |
| --- | --- |
| **Scenario analysis** | While the ball was in play, a defender made a reckless tackle on an attacker just outside the penalty area. |
| **Ask the Laws** | Can VAR review an offside offence? |

## Run locally

You’ll need **Python 3.11 or 3.12** and an [OpenRouter API key](https://openrouter.ai/keys) to generate answers.

1. Create a virtual environment and copy the settings template.

   **Windows PowerShell**

   ~~~powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   Copy-Item .env.example .env
   ~~~

   **macOS or Linux**

   ~~~bash
   python3 -m venv .venv
   source .venv/bin/activate
   cp .env.example .env
   ~~~

2. Install the dependencies.

   ~~~bash
   python -m pip install -r requirements.txt
   ~~~

3. Set `OPENROUTER_API_KEY` in `.env`. The default is [Gemma 4 26B A4B (free)](https://openrouter.ai/google/gemma-4-26b-a4b-it:free). If it is unavailable or rate-limited, set `OPENROUTER_MODEL` to an available model that supports JSON output.

4. Download the **English single-page PDF** for **2026/27** and place it in `data/regulations/`. The parser uses the page layout of this edition. [Official IFAB documents](https://www.theifab.com/laws-of-the-game-documents/?language=all&year=2026%2F27)

5. Build the local index, then start Streamlit. The first ingestion downloads the sentence-transformer model.

   ~~~bash
   python -m src.cli ingest
   python -m streamlit run app.py
   ~~~

   Open the local URL shown in the terminal and load an example in either mode.

## How it works

~~~mermaid
flowchart LR
    PDF["IFAB PDF"] --> Ingest["Page-aware chunks and local embeddings"]
    Ingest --> Chroma[("Chroma")]
    Scenario["Match incident"] --> Hints["Extract scenario hints"]
    Question["Rules question"] --> Retrieve["Retrieve relevant Laws"]
    Hints --> Retrieve
    Chroma --> Retrieve
    Retrieve --> Generate["OpenRouter JSON response"]
    Generate --> Validate["Validate decision and source labels"]
~~~

LangGraph runs separate preparation branches for questions and scenarios. LangChain retrieves page-aware passages from Chroma using local MiniLM embeddings. Topic matching can bring in evidence from several Laws or protocols. Pydantic validates the response, and the app checks that the cited labels resolve to retrieved passages. If the evidence is too weak, the app reports **Insufficient evidence**.

Embeddings and the index stay local. The prompt and relevant passages are sent to OpenRouter when generating an answer. Optional LangSmith tracing also records prompts and outputs when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set.

## Knowledge base commands

| Command | Purpose |
| --- | --- |
| `python -m src.cli ingest` | Build the index from the PDFs in `data/regulations/`. |
| `python -m src.cli status` | Inspect the local index and sources. |
| `python -m src.cli sync` | Refresh changed sources or chunking versions and remove missing sources. |
| `python -m src.cli ingest --rebuild` | Recreate the collection from the local PDFs. |

Ingestion is explicit. The app only uses the existing index on startup. The repository excludes the rulebook PDF, generated index and manifest, and local credentials.

## Tests

~~~bash
python -m pytest -q
~~~

Tests cover PDF metadata parsing, embedding token limits, retrieval, LangGraph routing, citation checks, and the Streamlit setup screen. They run without a rulebook PDF, an index, model downloads, or API keys. GitHub Actions runs the suite on Python 3.11 and 3.12.

## Scope

The app handles English text questions and hypothetical incidents for the 2026/27 edition. It is a training aid. The match referee makes the final decision.
