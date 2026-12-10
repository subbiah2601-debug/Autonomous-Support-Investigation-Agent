# Autonomous Support Investigation Agent

A local support-ticket investigation workflow that searches prior English support cases, gathers relevant customer history, asks for clarification when needed, and drafts an evidence-backed response. It can recommend an escalation when it cannot support a resolution. It does not access or modify a customer's systems.

The project includes a command-line workflow backed by OpenAI-compatible chat models and a browser-based local desk backed by Ollama. Case records and checkpoints use SQLite; searchable case evidence is indexed locally with Chroma and sentence-transformer embeddings.

## Features

- Ticket triage and retrieval from historical support cases.
- Investigation tools and stage-specific instructions in [skills/](skills/).
- Clarification pauses and resumable graph checkpoints.
- Evidence validation before a resolution can be accepted into trusted case memory.
- Per-customer history, a local browser desk, deterministic workflow tests, and optional LangSmith evaluation.

## Requirements

- Windows 10/11 with PowerShell (commands below use Windows paths).
- Python 3.11 and [uv](https://docs.astral.sh/uv/).
- An OpenAI API key for the CLI and hosted evaluation.
- [Ollama](https://ollama.com/) and the `qwen2.5:3b` model for the browser desk.
- Internet access for the initial dataset and embedding-model downloads.

The CLI and browser desk use separate chat-model configurations. The browser desk sets its Ollama connection automatically; the CLI reads `OPENAI_API_KEY` and `OPENAI_MODEL` from `.env`.

## Setup

From the project directory, create the environment and install dependencies:

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env` before using the CLI. Keep this file private; it is excluded from Git. The default local database and Chroma index are under `data/`, which is also excluded from Git.

Import a small sample of English support cases to get started:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.ingest --limit 100
```

Omit `--limit 100` to import the full eligible dataset. Ingestion downloads the dataset and embedding model on first use. A deterministic portion is reserved as held-out evaluation data and is not included in retrieval.

## Use the CLI

Create an investigation. The command prints a thread ID; use it to resume a clarification or inspect the case:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m app.cli new demo-customer "Printing stopped after upgrading macOS."
& $py -m app.cli resume THREAD_ID "Only the MacBook Pro is affected."
& $py -m app.cli accept THREAD_ID
& $py -m app.cli history demo-customer
```

If the investigation asks a question, `resume` continues it. Leave the reply blank at the interactive prompt to pause and resume later. `accept` only adds a case to trusted retrieval after it has passed evidence validation; it is not required to inspect a proposed response.

## Use the browser desk

Start Ollama and download the configured model once:

```powershell
ollama pull qwen2.5:3b
```

Then start the local desk:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m scripts.support_desk
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser. The desk supports ticket submission, clarification replies, investigation timelines, citations, and proposed results. Its case list is held in the running process; graph checkpoints are persisted locally. Stop the server with `Ctrl+C`.

## Demonstrations and tests

Run the deterministic test suite and a dataset-backed demonstration:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest -q
& $py -m scripts.demo --scenario all
```

The demonstration expects an ingested case sample and makes model calls. To run a hosted LangSmith experiment, configure both `OPENAI_API_KEY` and `LANGSMITH_API_KEY`, then run:

```powershell
& $py -m scripts.evaluate --limit 10
```

Hosted evaluation sends evaluation examples and model outputs to the configured services and may incur API charges.

## Workflow

```mermaid
flowchart LR
  A[Ticket] --> B[Triage and retrieve]
  B --> C[Investigate with tools]
  C --> D{More detail needed?}
  D -->|Yes| E[Ask for clarification]
  E --> C
  D -->|No| F[Draft response]
  F --> G[Validate evidence]
  G -->|Pass| H[Proposed resolution]
  G -->|Cannot validate| I[Escalate]
  H -->|Explicit acceptance| J[Add trusted case]
```

The investigation graph and its state transitions are in [app/graph.py](app/graph.py). Model tools are defined in [app/tools.py](app/tools.py); result contracts and evidence checks are in [app/schemas.py](app/schemas.py) and [app/evaluator.py](app/evaluator.py). Data ingestion and local storage are handled by [scripts/ingest.py](scripts/ingest.py) and [app/storage.py](app/storage.py).

## Data and limitations

The default ingestion source is the [Customer Support Tickets dataset](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets), which is licensed CC BY-NC 4.0. Only English rows are imported by default. Local CSV or JSONL input is also supported by `scripts.ingest`.

Retrieved answers describe other cases, not verified actions in the current case. The agent must not treat a historical claim that a refund was issued or an outage fixed as proof that it happened for this customer. Confidence values are heuristics, not calibrated probabilities. Evaluation results measure behavior; they do not authorize adding cases to trusted memory.

## Privacy and security

Use pseudonymous customer IDs and never submit passwords, access tokens, or other secrets. SQLite and Chroma data are stored locally but are not encrypted by this application; protect the `data/` directory with operating-system permissions. The CLI sends ticket text and selected retrieved context to the configured OpenAI-compatible service. Enabling LangSmith tracing or running hosted evaluation can send inputs and outputs to LangSmith. The browser desk binds to `127.0.0.1` and uses local Ollama for chat, but its local dataset and embedding downloads still require network access initially.

This is a single-user local application, not a multi-tenant support service. Model responses can vary, and historical cases may not cover the current product behavior. Review proposed responses before sending them to customers.
