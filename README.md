# Axiom

**Open-source autonomous scientific research, provenance-backed GraphRAG, and reproducible ML experimentation engine.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-1C3C3C.svg)](https://www.langchain.com/langgraph)

---

## Why Axiom?

Most AI research tools generate fluent summaries without verifiable grounding—frequently fabricating citations, conflating abstracts with full-text findings, or proposing "research gaps" that already exist in the literature.

**Axiom** is an open-source backend engine built around **evidence provenance, falsifiability, and reproducible execution**:

- Every synthesized claim must bind to a verified scholarly source and exact passage provenance.
- Every proposed research gap must survive an automated **counter-search refutation gate** before being reported.
- Empirical hypotheses are tested inside an **isolated, network-disabled Docker ML sandbox** with train/eval leakage probes, cross-validation statistics, and deterministic artifact ledgers.

---

## Core Capabilities

### 1. Multi-Source Scholarly Retrieval & Structured Screening
- Queries **OpenAlex**, **Semantic Scholar**, and **arXiv** (with serialized connection pacing, retry backoff, and circuit breaking).
- Cross-provider canonicalization and deduplication across preprints and published versions.
- Stepwise LLM screening judge with metadata-first policies, question-type awareness, and lexical + semantic relevance gates.

### 2. Full-Text Provenance & Hybrid Scientific GraphRAG
- Downloads open-access full-text PDFs, converts them to section-structured Markdown, and persists immutable chunk offsets in PostgreSQL + Qdrant.
- Extracts typed scientific assertions and citation edges (`src/extraction/`, `src/scientific_graph/`).
- Combines graph neighborhood traversal with vector retrieval (`src/retrieval/graph_rag.py`) and enforces bounded citation-repair verification so answers never cite outside the retrieved context pack.

### 3. Refutation-Gated Research Gap Discovery
- Identifies under-explored intersections and contradictions across a sealed project corpus.
- Runs automated **counter-search and premise checks** (`src/research_programs/premise.py`, `src/agents/nodes/axiom.py`) to filter out false gaps before synthesis.

### 4. Autonomous Multi-Dataset Research Programs & ML Sandbox
- Orchestrates end-to-end research campaigns (`src/research_programs/`) with OpenML dataset registration, multi-dataset control, statistical rigor checks (`rigor.py`, `stats.py`), and citation-verified manuscript drafting (`manuscript.py`).
- Runs candidate models and baselines inside an isolated CPU ML Docker container (`docker/ml-sandbox/` with `scikit-learn` and `XGBoost`) with strict resource/timeout limits, `fit`/`predict` split enforcement, and data-leakage protocol probes.

### 5. Multi-Provider LLM Routing & Cost Governance
- Supports failover and key-pool rotation across **Google Gemini**, **OpenAI**, **OpenRouter**, and **Ollama**, with a unified structured-output router (`src/services/structured_output/`).
- Built-in daily/per-run USD budget guards, wall-clock ceilings, and anti-stagnation critic loops.

---

## Architecture

```text
                    +--------------------------------------+
                    |         FastAPI REST API             |
                    |  src/api/routers/ (13 route groups)  |
                    +------------------+-------------------+
                                       |
           +---------------------------+---------------------------+
           v                           v                           v
+---------------------+   +------------------------+   +------------------------+
|  LangGraph Engine   |   |  Scientific GraphRAG   |   |   Research Programs    |
|  src/agents/        |   |  src/extraction/       |   |  src/research_programs/|
|  - Query planning   |   |  src/scientific_graph/ |   |  - Advisor & rigor     |
|  - Screening judge  |   |  src/retrieval/        |   |  - OpenML datasets     |
|  - Claim synthesis  |   |  - Provenance chunks   |   |  - Manuscript checks   |
|  - Gap refutation   |   |  - Hybrid Graph+Vector |   +-----------+------------+
+----------+----------+   +-----------+------------+               |
           |                          |                            v
           +--------------------------+                +------------------------+
                                      |                |  Isolated ML Sandbox   |
                                      v                |  src/experiments/      |
                      +-------------------------------+|  docker/ml-sandbox/    |
                      | PostgreSQL (SQLAlchemy+Alembic)|| - No network access   |
                      | Redis (Streams & Leases)       || - Leakage probes      |
                      | Qdrant (Vector Index)          |+-----------------------+
                      +-------------------------------+
```

---

## Quick Start

### Prerequisites
- Python **3.12+**
- PostgreSQL **16+**, Redis **7+**, and Qdrant **1.16+** (or Docker Compose)
- At least one LLM provider API key (Gemini, OpenAI, OpenRouter, or local Ollama)

### 1. Clone and Configure

```bash
git clone https://github.com/WiiiCuti/Axiom.git
cd Axiom
cp .env.example .env
# Edit .env and set DATABASE_URL and your LLM provider key(s)
```

### 2. Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Apply database migrations
alembic upgrade head

# Start the API server (OpenAPI docs at http://localhost:8000/docs)
make run
```

### 3. Run with Docker Compose

```bash
docker compose up --build
```

To build the optional isolated ML experimentation sandbox image:

```bash
docker build -t axiom-ml-sandbox:latest docker/ml-sandbox
```

---

## Project Layout

```text
alembic/                # PostgreSQL schema migrations (31 revisions)
docker/ml-sandbox/      # Network-isolated ML experiment container
examples/               # Sample experiment specifications
scripts/                # Database backup/restore, embedding rebuild, worker CLIs
src/
  agents/               # LangGraph state graph, nodes, critic, prompts, OpenAlex tool
  api/routers/          # FastAPI routers (projects, reviews, workspace, programs, experiments, graph)
  corpus_curation/      # Corpus sealing and content access policies
  db/                   # SQLAlchemy ORM models and session management
  discovery/            # Citation snowballing and literature discovery
  evaluation/           # Gold-set extraction evaluation utilities
  experiments/          # Preflight validation, Docker runner, and split-runner entrypoints
  extraction/           # Scientific assertion extraction and verification
  models/schemas/       # Strict Pydantic v2 request/response contracts
  research_programs/    # Autonomous multi-dataset research coordinator, rigor & manuscript engine
  retrieval/            # Hybrid GraphRAG query engine
  scientific_graph/     # Knowledge graph ontology and repository
  services/             # Academic search, LLM routing, structured output, memory, worker runtime
  validation/           # Claim grounding and citation integrity guardrails
tests/                  # Unit, integration, and acceptance test suites
```

---

## API Overview

Interactive OpenAPI documentation is served at `/docs` once the server is running:

| Route Group | Purpose |
|---|---|
| `/api/v1/reviews` | Launch, inspect, and submit Human-in-the-Loop decisions for literature review jobs |
| `/api/v1/projects` | Manage workspaces, memberships, versioned reports, and citation-grounded copilot conversations |
| `/api/v1/graph-query` | Query the project's scientific knowledge graph via local or hybrid GraphRAG |
| `/api/v1/programs` | Create and supervise autonomous multi-dataset research programs |
| `/api/v1/experiments` | Register datasets, preflight-check candidate code, and run sandboxed ML trials |
| `/api/v1/admin/models` | Configure encrypted provider keys and model routing policies |

---

## Development & Testing

```bash
# Lint and format checks (Ruff, Python 3.12 target)
make lint
make format

# Run test suite (requires a PostgreSQL test database via TEST_DATABASE_URL)
make test
```

---

## Contributing

Contributions, bug reports, and architecture discussions are welcome!

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Keep changes focused and add unit/integration tests under `tests/`.
3. Ensure `ruff check src/ tests/` and `ruff format --check src/ tests/` pass cleanly.
4. Open a Pull Request describing the motivation, design trade-offs, and test coverage.

See open issues or start a discussion if you want to help with:
- Additional open-access full-text connectors and parser benchmarks
- Expanded statistical testing templates and domain sandboxes
- Evaluation harnesses for claim-level faithfulness and gap novelty

---

## License

Released under the [MIT License](LICENSE).
