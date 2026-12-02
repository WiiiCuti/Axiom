# Axiom — Autonomous Scientific Research & Experimentation Engine

> Multi-agent backend platform for scholarly synthesis, citation-verified knowledge graphs, counter-searched research gap discovery, and isolated ML experimentation.

## Overview

Axiom automates rigorous scientific literature synthesis and empirical validation:

- **Scholarly Discovery & Screening** — multi-source retrieval across OpenAlex, Semantic Scholar, and arXiv with structured relevance judging
- **Provenance-Backed Knowledge Graph** — full-text assertion extraction and hybrid GraphRAG with exact quote grounding
- **Refutation-Gated Gap Analysis** — automated counter-search and premise checks before surfacing research gaps
- **Autonomous Research Programs & ML Sandbox** — multi-dataset experimental workflows, OpenML integration, statistical rigor gates, and isolated Docker execution

## Tech Stack

| Layer | Technology |
|---|---|
| API & Workers | FastAPI, Python 3.12+, Async Workers |
| Agent Orchestration | LangGraph |
| Experiment Sandbox | Docker (`docker/ml-sandbox`), scikit-learn, XGBoost |
| Persistence | PostgreSQL (SQLAlchemy + Alembic), Redis |
| Vector Store | Qdrant |
| LLM Providers | Gemini / OpenAI / Ollama / OpenRouter |

## Quick Start

```bash
git clone https://github.com/WiiiCuti/Axiom.git
cd Axiom
cp .env.example .env
```

**Local Backend:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make run
```

**Docker Stack:**
```bash
docker compose up --build
```

## Project Structure

```text
src/api/routers/        # FastAPI REST endpoints
src/agents/             # LangGraph workflows, nodes, and prompts
src/extraction/         # Full-text scientific assertion extraction
src/retrieval/          # Hybrid GraphRAG retrieval engine
src/scientific_graph/   # Scientific knowledge graph storage & querying
src/experiments/        # Isolated ML experiment runner & preflight gates
src/research_programs/  # Autonomous multi-dataset research coordinator
src/services/           # Core services, LLM routing, scholarly search
alembic/                # PostgreSQL schema migrations
docker/ml-sandbox/      # Reproducible ML execution container
```

## License

**Proprietary — Paid License Required**

This software is not open source. Any use beyond personal evaluation requires a paid license.

- Personal / academic evaluation: allowed
- Commercial use, deployment, or distribution: requires a license

Contact for licensing & pricing: **please open an issue or contact the repository owner**.

© 2026 Axiom. All rights reserved.
