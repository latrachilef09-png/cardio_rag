# Cardio RAG

A French-language RAG assistant based on eight official cardiology guidelines.

## Objectives

- Retrieve relevant guideline passages.
- Generate evidence-grounded answers.
- Provide document and page citations.
- Refuse questions unsupported by the corpus.
- Evaluate retrieval, answers and recommendation extraction.

## Requirements

- Python 3.11

## Setup

Create and activate the virtual environment:

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
```

Install the project and development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Tests

Run the tests:

```bash
python -m pytest
```

Run code quality checks:

```bash
python -m ruff check .
```

## Project status

Phase 1: Development environment and project foundation.
