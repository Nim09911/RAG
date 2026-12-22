# Agentic RAG

An Agentic RAG project built in phases. Phase 0 establishes the Python project configuration and CI; agent, retrieval, ingestion, and API functionality are planned for later phases.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Setup

Install the locked dependencies:

```bash
uv sync --locked
```

Copy `.env.example` to `.env` and set credentials for services you configure. Keep `.env` private; it is ignored by Git.

## Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src config
PYTHONPATH=src:. uv run lint-imports
uv run pytest
```

The GitHub Actions workflow runs the locked sync and these checks on pushes and pull requests.

## Project structure

- `config/`: environment-backed settings and RAG configuration placeholders
- `src/schemas/`: shared schema package, reserved for later implementation
- `tests/`: project tests
- `docs/`: low-level design and implementation plan

Modules under `src/` use top-level imports such as `schemas.access`; `config/` remains a top-level package.
