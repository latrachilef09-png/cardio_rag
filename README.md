# Cardio RAG

A French-language retrieval-augmented generation (RAG) assistant for official
cardiology guidelines. The target behaviour is to retrieve relevant guideline
passages, generate evidence-grounded French answers, cite the source document
and original PDF page, and refuse to answer when the local corpus does not
contain enough evidence.

> **Project status:** this repository currently contains the project foundation
> and a corpus verification utility. The RAG pipeline itself (ingestion,
> chunking, indexing, retrieval, reranking, generation, citation, refusal and
> evaluation) is **not implemented yet**. Do not present this repository as a
> working RAG system.

## Current corpus

The manifest [`data/corpus_manifest.csv`](data/corpus_manifest.csv) lists the
target guideline corpus. It currently contains eight entries. In the audited
local workspace:

- Seven PDFs are present and have been technically verified (readable PDF,
  expected page count, matching SHA-256 checksum).
- `ada_standards_2026` is **pending**: its PDF is not present, and no reuse
  authorization is documented.

The source guidelines are in English; the target assistant output language is
French. PDF files are intentionally **not committed** to Git. They must be
obtained from the publisher and placed locally in `data/raw/`.

### Technical verification is not licensing authorization

The manifest separates two independent concerns:

- `technical_status` / `page_count` / `sha256` describe local file integrity.
- `license_status` / `notes` record copyright and licensing information.

A `verified` technical status means only that the local PDF is readable and
matches the recorded checksum. It does **not** mean that the document may be
redistributed, processed, indexed, or used to generate answers. The project does
not claim any permission that is not documented. Review publisher terms before
any use beyond personal reading.

## Requirements

- Python 3.11 (the project is pinned to `>=3.11,<3.12`)
- A local copy of the guideline PDFs for corpus verification

## Setup

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, run the interpreter directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### Configuration (future)

`.env.example` is a placeholder for future LLM integration. Copy it to `.env`
if needed for local experimentation, but do not commit `.env`. No secret is
stored in the repository, and `.env` files are ignored by Git.

## Corpus verification

1. Obtain the guideline PDFs from their official sources, subject to the
   applicable publisher terms and any required authorization. Do not process
   or index documents whose intended use has not been cleared.
2. Save each locally available PDF in `data/raw/` using the exact `filename`
   recorded in the manifest.
3. Run the verifier:

```bash
python scripts/verify_corpus.py
```

Optional arguments:

```bash
python scripts/verify_corpus.py \
  --manifest data/corpus_manifest.csv \
  --raw-dir data/raw \
  --report data/processed/corpus_verification.csv
```

The verifier checks:

- manifest structure and required fields;
- safe and unique document IDs and PDF filenames;
- presence of every PDF declared as downloaded;
- PDF signature, encryption, page count and readability;
- extracted-text availability;
- SHA-256 checksum against the manifest;
- page count against the manifest.

It writes a CSV report to `data/processed/corpus_verification.csv` (ignored by
Git) and prints a summary. Exit codes:

- `0`: all downloaded documents passed; declared-not-downloaded documents are
  reported as `NOT DOWNLOADED`.
- `1`: at least one genuine issue was found (missing PDF, invalid/unreadable
  PDF, checksum mismatch, page-count mismatch, no extractable text, or an
  undeclared local file).
- `2`: the manifest is missing or invalid.

Example result for the current local corpus:

```text
Readable PDFs:       7
Not downloaded:      1
Missing PDFs:        0
Other issues:        0
Checksum matches:    7
Checksum mismatches: 0
Page mismatches:     0
Issues:              0
```

> These numbers describe only the machine used for this audit and the local
> files present there. They are not a claim about a fresh clone, which will not
> contain the PDFs.

## Re-downloaded ESC PDFs

ESC PDFs carry a per-download stamp (`Downloaded from ... on <date>`), so every download has a
new file `sha256` even when the guideline is unchanged. When `content_sha256` is filled, the
verifier reports such a file as a content-equivalent change to review, and does not fail.
Fill `content_sha256` from the `actual_content_sha256` column of the verification report,
after checking that the file is the intended official edition.

## Manifest schema

| Column | Meaning |
| --- | --- |
| `document_id` | Stable lowercase identifier, used for file names and citations |
| `title` | Official guideline title |
| `organization` | Publishing organisation(s) |
| `year` | Publication year |
| `source_url` | Official source page or DOI |
| `language` | Document language |
| `filename` | Local PDF file name inside `data/raw/` |
| `downloaded` | `Yes` or `No`; describes local availability only |
| `page_count` | Expected PDF page count (required when downloaded) |
| `sha256` | Expected lowercase SHA-256 checksum (required when downloaded) |
| `official_version` | Official guideline edition (e.g. `2023`) |
| `content_sha256` | SHA-256 of the extracted text with ESC download stamps removed (optional); its first 12 characters are `doc_version`, used in `chunk_id` |
| `technical_status` | `verified`, `pending`, `failed`, or `not_downloaded` |
| `license_status` | Copyright/licensing status; **not** an authorization claim |
| `notes` | Verification and licensing context |

## Reproducibility

- **PyMuPDF is pinned (`pymupdf==2.3`).** The extracted text depends on the library version:
  on the ACS 2023 PDF, versions 1.24.14, 1.26.7 and 2.3 give three different `content_sha256`,
  hence different `doc_version` and `chunk_id`. A unit test checks the installed version.
- **One vector index (and embedding cache) per chunking configuration.** `chunk_id` depends on
  the start position, not on the passage length. On ACS 2023, fixed chunks of 800 and 1200
  characters (overlap 150) share 107 `chunk_id` with different texts.

## Project structure

```text
cardio-rag/
├── data/
│   ├── corpus_manifest.csv        # Corpus metadata and checksums
│   ├── raw/                       # Local PDFs (gitignored)
│   ├── processed/                 # Generated reports (gitignored)
│   └── evaluation/                # Evaluation datasets (future work)
├── scripts/
│   └── verify_corpus.py           # PDF integrity and checksum verifier
├── src/cardio_rag/
│   ├── ingestion/                 # Placeholder: PDF text extraction
│   ├── chunking/                  # Placeholder: document-aware chunking
│   ├── indexing/                  # Placeholder: vector indexing
│   ├── retrieval/                 # Placeholder: retrieval and reranking
│   ├── generation/                # Prompt, citations, refusal, Groq client
│   ├── evaluation/                # Retrieval and answer metrics
│   ├── rag_contract/              # Shared Passage schema and Retriever interface
│   └── utils/                     # Download-stamp removal
├── tests/unit/                    # Unit tests
├── .env.example                   # Future configuration template (no secrets)
├── .gitignore
├── pyproject.toml
└── README.md
```

`rag_contract/`, `generation/`, `evaluation/` and `utils/` contain a first implementation,
tested on invented passages. The other packages are still empty placeholders.

## Tests and quality checks

Run the complete test suite:

```bash
python -m pytest
```

Run Ruff:

```bash
python -m ruff check .
python -m ruff format --check .
```

The current tests cover PDF verification (readable, missing, corrupt, encrypted,
unreadable, and text-free PDFs), checksum matching and mismatching, page-count
mismatches, manifest validation, report generation, and command-line exit codes.
They create synthetic PDFs at runtime and do not require the guideline corpus.

## Implemented features

- Python 3.11 package scaffold with a `src/` layout.
- Corpus manifest with separate technical and licensing fields.
- Reproducible PDF verification utility: integrity, readability, page count,
  SHA-256 checksums, manifest validation, CSV report, and exit codes.
- Unit tests for the verification utility and manifest rules.
- Ruff and pytest configuration.
- Git ignore rules that keep PDFs, generated reports, environments, and secrets
  out of version control.
