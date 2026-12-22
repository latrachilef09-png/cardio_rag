"""Verify the local PDF corpus against the corpus manifest.

This utility performs **technical** verification only: file presence, PDF
readability, page count, and SHA-256 checksum comparison. It does not grant,
infer, or confirm any copyright or licensing permission. Licensing status is
reported from the manifest and must be reviewed by a human.

Usage (Windows)::

    python scripts/verify_corpus.py
    python scripts/verify_corpus.py --manifest data/corpus_manifest.csv

The script exits with code 0 when every downloaded document is readable and
matches its checksum/page count. Missing documents that the manifest explicitly
declares as ``downloaded=No`` are reported as ``NOT DOWNLOADED`` and do not
fail the run. Any other issue exits with code 1; an invalid manifest exits with
code 2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path
from typing import Sequence

import pymupdf

from cardio_rag.utils.text import strip_download_stamp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus_manifest.csv"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_verification.csv"

REQUIRED_FIELDS = (
    "document_id",
    "title",
    "organization",
    "year",
    "source_url",
    "language",
    "filename",
    "downloaded",
    "page_count",
    "sha256",
    "technical_status",
    "license_status",
    "notes",
)

# Optional columns: older manifests without them stay valid.
# official_version = official edition of the guideline (e.g. 2023), kept for the record.
# content_sha256 = SHA-256 of the extracted text with ESC download stamps removed.
#                  Its first 12 characters are the internal doc_version used in chunk_id.
#                  A re-downloaded ESC PDF (new date stamp) keeps the same value.
OPTIONAL_FIELDS = ("official_version", "content_sha256")

REPORT_FIELDS = (
    "document_id",
    "filename",
    "status",
    "checksum_match",
    "pages_match",
    "pages",
    "expected_pages",
    "title",
    "author",
    "text_pages",
    "size_mb",
    "expected_sha256",
    "actual_sha256",
    "content_match",
    "expected_content_sha256",
    "actual_content_sha256",
    "technical_status",
    "license_status",
    "note",
    "error",
)

CONTENT_EQUIVALENT_NOTE = (
    "Content-equivalent file change: file checksum differs, canonical text is identical. "
    "Review the difference before updating sha256."
)

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
DOCUMENT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
YEAR_PATTERN = re.compile(r"^\d{4}$")
TECHNICAL_STATUS_VALUES = {"verified", "pending", "failed", "not_downloaded"}
DOWNLOADED_VALUES = {
    "yes": True,
    "true": True,
    "1": True,
    "no": False,
    "false": False,
    "0": False,
}


class ManifestError(ValueError):
    """Raised when the corpus manifest is missing or structurally invalid."""


def calculate_sha256(file_path: Path) -> str:
    """Return the SHA-256 checksum of ``file_path`` as lowercase hexadecimal."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def calculate_content_sha256(page_texts: Sequence[str]) -> str:
    """SHA-256 of the page texts after removing ESC download stamps.

    Pages are joined with a form feed so that page boundaries count.
    """
    joined = "\f".join(strip_download_stamp(text) for text in page_texts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _normalise(value: object) -> str:
    return str(value).strip() if value is not None else ""


def _safe_error(error: BaseException, file_path: Path) -> str:
    """Return an error message without local absolute paths."""
    message = str(error)
    for candidate in {str(file_path), str(file_path.resolve())}:
        message = message.replace(candidate, file_path.name)
    return message


def _parse_downloaded(value: str, location: str) -> bool:
    parsed = DOWNLOADED_VALUES.get(_normalise(value).lower())

    if parsed is None:
        raise ManifestError(f"{location}: 'downloaded' must be Yes or No, got {value!r}")

    return parsed


def _parse_page_count(value: str, location: str) -> int | None:
    text = _normalise(value)

    if not text:
        return None

    try:
        page_count = int(text)
    except ValueError as error:
        raise ManifestError(
            f"{location}: 'page_count' must be a positive integer, got {value!r}"
        ) from error

    if page_count <= 0:
        raise ManifestError(f"{location}: 'page_count' must be a positive integer, got {value!r}")

    return page_count


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Load and validate the corpus manifest.

    Validation covers required columns, required values, unique document IDs
    and filenames, safe PDF filenames, SHA-256 syntax, page counts, and the
    consistency between ``downloaded`` and the checksum/page-count fields.
    """
    manifest_path = Path(manifest_path)

    if not manifest_path.is_file():
        raise ManifestError(f"Manifest not found: {manifest_path}")

    try:
        with manifest_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames or []
            missing_fields = [field for field in REQUIRED_FIELDS if field not in fieldnames]

            if missing_fields:
                raise ManifestError(
                    "Manifest is missing required column(s): " + ", ".join(missing_fields)
                )

            raw_entries = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ManifestError(f"Cannot read manifest: {error}") from error

    if not raw_entries:
        raise ManifestError("The corpus manifest contains no document rows.")

    entries: list[dict[str, str]] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_filenames: set[str] = set()

    for line_number, raw_entry in enumerate(raw_entries, start=2):
        entry = {
            field: _normalise(raw_entry.get(field)) for field in REQUIRED_FIELDS + OPTIONAL_FIELDS
        }
        document_id = entry["document_id"]
        location = f"line {line_number}" + (f" ({document_id})" if document_id else "")

        if not document_id:
            errors.append(f"{location}: 'document_id' is required")
        elif not DOCUMENT_ID_PATTERN.fullmatch(document_id):
            errors.append(
                f"{location}: 'document_id' must contain only lowercase letters, "
                "digits, hyphens, or underscores"
            )
        elif document_id in seen_ids:
            errors.append(f"{location}: duplicate document_id {document_id!r}")
        else:
            seen_ids.add(document_id)

        for field in ("title", "organization", "language", "license_status"):
            if not entry[field]:
                errors.append(f"{location}: '{field}' is required")

        if not YEAR_PATTERN.fullmatch(entry["year"]):
            errors.append(f"{location}: 'year' must be a four-digit year, got {entry['year']!r}")

        source_url = entry["source_url"].lower()
        if not source_url.startswith(("http://", "https://")):
            errors.append(f"{location}: 'source_url' must start with http:// or https://")

        filename = entry["filename"]
        if not filename:
            errors.append(f"{location}: 'filename' is required")
        elif Path(filename).name != filename:
            errors.append(f"{location}: 'filename' must be a plain file name, not a path")
        elif not filename.lower().endswith(".pdf"):
            errors.append(f"{location}: 'filename' must end with .pdf")
        elif filename in seen_filenames:
            errors.append(f"{location}: duplicate filename {filename!r}")
        else:
            seen_filenames.add(filename)

        downloaded: bool | None = None
        try:
            downloaded = _parse_downloaded(entry["downloaded"], location)
            entry["downloaded"] = "Yes" if downloaded else "No"
        except ManifestError as error:
            errors.append(str(error))

        page_count: int | None = None
        try:
            page_count = _parse_page_count(entry["page_count"], location)
        except ManifestError as error:
            errors.append(str(error))

        checksum = entry["sha256"].lower()
        entry["sha256"] = checksum
        if checksum:
            if not SHA256_PATTERN.fullmatch(checksum):
                errors.append(f"{location}: 'sha256' must be 64 hexadecimal characters")
        elif downloaded:
            errors.append(f"{location}: 'sha256' is required when downloaded=Yes")

        content_checksum = entry["content_sha256"].lower()
        entry["content_sha256"] = content_checksum
        if content_checksum and not SHA256_PATTERN.fullmatch(content_checksum):
            errors.append(f"{location}: 'content_sha256' must be 64 hexadecimal characters")

        if downloaded and page_count is None:
            errors.append(f"{location}: 'page_count' is required when downloaded=Yes")

        technical_status = entry["technical_status"].lower()
        entry["technical_status"] = technical_status
        if technical_status not in TECHNICAL_STATUS_VALUES:
            errors.append(
                f"{location}: 'technical_status' must be one of "
                + ", ".join(sorted(TECHNICAL_STATUS_VALUES))
            )
        elif downloaded is False and technical_status == "verified":
            errors.append(f"{location}: 'technical_status' cannot be 'verified' when downloaded=No")
        elif downloaded is True and technical_status == "not_downloaded":
            errors.append(
                f"{location}: 'technical_status' cannot be 'not_downloaded' when downloaded=Yes"
            )

        entries.append(entry)

    if errors:
        raise ManifestError("Invalid corpus manifest:\n- " + "\n- ".join(errors))

    return entries


def verify_pdf(file_path: Path) -> dict[str, object]:
    """Check a PDF's integrity and extract basic metadata.

    The returned ``status`` is one of ``READABLE``, ``NO EXTRACTABLE TEXT``,
    ``MISSING``, ``UNREADABLE``, ``REPAIRED``, or ``ERROR``.
    """
    file_path = Path(file_path)
    result: dict[str, object] = {
        "filename": file_path.name,
        "status": "ERROR",
        "pages": "",
        "title": "",
        "author": "",
        "size_mb": "",
        "sha256": "",
        "text_pages": "",
        "content_sha256": "",
        "error": "",
    }

    if not file_path.exists():
        result["status"] = "MISSING"
        result["error"] = "PDF file not found"
        return result

    try:
        result["size_mb"] = round(file_path.stat().st_size / (1024 * 1024), 2)
    except OSError as error:
        result["status"] = "UNREADABLE"
        result["error"] = f"Cannot read file metadata: {_safe_error(error, file_path)}"
        return result

    try:
        with file_path.open("rb") as file:
            signature = file.read(5)
    except OSError as error:
        result["status"] = "UNREADABLE"
        result["error"] = f"Cannot read file: {_safe_error(error, file_path)}"
        return result

    if signature != b"%PDF-":
        result["error"] = "Invalid PDF: missing PDF file signature"
        return result

    try:
        result["sha256"] = calculate_sha256(file_path)
    except OSError as error:
        result["status"] = "UNREADABLE"
        result["error"] = f"Cannot read file: {_safe_error(error, file_path)}"
        return result

    try:
        with pymupdf.open(file_path) as document:
            if document.is_encrypted:
                raise ValueError("PDF is encrypted")

            if document.page_count == 0:
                raise ValueError("PDF contains no pages")

            metadata = document.metadata or {}

            result["pages"] = document.page_count
            result["title"] = metadata.get("title") or ""
            result["author"] = metadata.get("author") or ""

            page_texts = [page.get_text() for page in document]
            text_pages = sum(bool(text.strip()) for text in page_texts)
            result["text_pages"] = text_pages
            result["content_sha256"] = calculate_content_sha256(page_texts)

            if document.is_repaired:
                result["status"] = "REPAIRED"
                result["error"] = "PDF required structural repair; integrity check failed"
            elif text_pages == 0:
                result["status"] = "NO EXTRACTABLE TEXT"
                result["error"] = "No extractable text found in any page"
            else:
                result["status"] = "READABLE"

    except Exception as error:  # PyMuPDF raises several exception types.
        result["status"] = "ERROR"
        result["error"] = f"Invalid or unreadable PDF: {_safe_error(error, file_path)}"

    return result


def _build_row(
    entry: dict[str, str],
    raw_dir: Path,
) -> dict[str, object]:
    document_id = entry["document_id"]
    filename = entry["filename"]
    pdf_path = raw_dir / filename
    downloaded = _parse_downloaded(entry["downloaded"], document_id)
    expected_pages = _parse_page_count(entry["page_count"], document_id)
    expected_checksum = entry["sha256"]
    expected_content = entry.get("content_sha256", "")

    row: dict[str, object] = {
        "document_id": document_id,
        "filename": filename,
        "status": "",
        "checksum_match": "",
        "pages_match": "",
        "pages": "",
        "expected_pages": expected_pages if expected_pages is not None else "",
        "title": "",
        "author": "",
        "text_pages": "",
        "size_mb": "",
        "expected_sha256": expected_checksum,
        "actual_sha256": "",
        "content_match": "",
        "expected_content_sha256": expected_content,
        "actual_content_sha256": "",
        "technical_status": entry["technical_status"],
        "license_status": entry["license_status"],
        "note": "",
        "error": "",
    }

    if not pdf_path.exists():
        if downloaded:
            row["status"] = "MISSING"
            row["content_match"] = "not_available"
            row["checksum_match"] = "not_available"
            row["pages_match"] = "not_available"
            row["error"] = "PDF file not found"
        else:
            row["status"] = "NOT DOWNLOADED"
            row["content_match"] = "not_applicable"
            row["checksum_match"] = "not_applicable"
            row["pages_match"] = "not_applicable"
            row["error"] = "PDF not present; manifest declares downloaded=No"
        return row

    if not downloaded:
        row["error"] = "PDF present although manifest declares downloaded=No"

    pdf_result = verify_pdf(pdf_path)
    row.update(
        {
            "status": pdf_result["status"],
            "pages": pdf_result["pages"],
            "title": pdf_result["title"],
            "author": pdf_result["author"],
            "text_pages": pdf_result["text_pages"],
            "size_mb": pdf_result["size_mb"],
            "actual_sha256": pdf_result["sha256"],
            "actual_content_sha256": pdf_result["content_sha256"],
        }
    )

    if row["error"] and pdf_result["error"]:
        row["error"] = f"{row['error']}; {pdf_result['error']}"
    elif pdf_result["error"]:
        row["error"] = pdf_result["error"]

    actual_checksum = str(row["actual_sha256"])
    if actual_checksum and expected_checksum:
        row["checksum_match"] = "match" if actual_checksum == expected_checksum else "mismatch"
    elif actual_checksum:
        row["checksum_match"] = "not_declared"
    else:
        row["checksum_match"] = "not_available"

    actual_content = str(row["actual_content_sha256"])
    if actual_content and expected_content:
        row["content_match"] = "match" if actual_content == expected_content else "mismatch"
    elif actual_content:
        row["content_match"] = "not_declared"
    else:
        row["content_match"] = "not_available"

    if row["checksum_match"] == "mismatch" and row["content_match"] == "match":
        row["note"] = CONTENT_EQUIVALENT_NOTE

    actual_pages = row["pages"]
    if expected_pages is not None and isinstance(actual_pages, int):
        row["pages_match"] = "match" if actual_pages == expected_pages else "mismatch"
    elif expected_pages is None:
        row["pages_match"] = "not_declared"
    else:
        row["pages_match"] = "not_available"

    return row


def _issues_for_row(row: dict[str, object]) -> list[str]:
    issues: list[str] = []
    document_id = row["document_id"]
    status = row["status"]
    error = str(row["error"]) if row["error"] else ""
    contradiction_msg = "PDF present although manifest declares downloaded=No"
    contradiction = contradiction_msg in error

    if status == "MISSING":
        issues.append(f"{document_id}: PDF file is missing")
    elif status not in {"READABLE", "NOT DOWNLOADED"}:
        detail_error = error
        if contradiction:
            # Report contradiction explicitly as its own issue; keep PDF-specific detail.
            detail_error = error.replace(f"{contradiction_msg}; ", "", 1)
            if detail_error == contradiction_msg:
                detail_error = ""
        detail = f" ({detail_error})" if detail_error else ""
        issues.append(f"{document_id}: {status}{detail}")

    if row["checksum_match"] == "mismatch":
        if row.get("content_match") == "match":
            # Same canonical content, different file bytes: reported for review through the
            # `note` column, not as a failure. The cause of the difference is not established.
            pass
        else:
            issues.append(f"{document_id}: SHA-256 checksum mismatch")
    if row.get("content_match") == "mismatch":
        issues.append(
            f"{document_id}: extracted content differs from content_sha256 "
            f"(first check that the pinned PyMuPDF version is installed; "
            f"found {pymupdf.VersionBind})"
        )
    elif row["checksum_match"] == "not_declared" and status == "READABLE":
        issues.append(f"{document_id}: PDF checksum is not declared in the manifest")

    if row["pages_match"] == "mismatch":
        issues.append(
            f"{document_id}: page count mismatch "
            f"(expected {row['expected_pages']}, found {row['pages']})"
        )

    if status == "READABLE" and error:
        # Surface manifest/contradiction notes even when checksum or page checks fail.
        if row["checksum_match"] == "match" or contradiction:
            issues.append(f"{document_id}: {error}")
    elif contradiction and status not in {"READABLE", "NOT DOWNLOADED", "MISSING"}:
        issues.append(f"{document_id}: {contradiction_msg}")

    return issues


def verify_corpus(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, object]:
    """Verify all manifest entries, write the CSV report, and return a summary."""
    entries = load_manifest(manifest_path)
    raw_dir = Path(raw_dir)
    report_path = Path(report_path)

    rows: list[dict[str, object]] = []
    issues: list[str] = []
    declared_filenames = {entry["filename"] for entry in entries}

    for entry in entries:
        row = _build_row(entry, raw_dir)
        rows.append(row)
        issues.extend(_issues_for_row(row))

    if raw_dir.exists():
        for pdf_path in sorted(raw_dir.glob("*.pdf")):
            if pdf_path.name in declared_filenames:
                continue
            row = {
                "document_id": "",
                "filename": pdf_path.name,
                "status": "UNDECLARED",
                "checksum_match": "not_applicable",
                "pages_match": "not_applicable",
                "pages": "",
                "expected_pages": "",
                "title": "",
                "author": "",
                "text_pages": "",
                "size_mb": "",
                "expected_sha256": "",
                "actual_sha256": "",
                "content_match": "not_applicable",
                "expected_content_sha256": "",
                "actual_content_sha256": "",
                "technical_status": "",
                "license_status": "",
                "note": "",
                "error": "PDF file is present but not declared in the manifest",
            }
            rows.append(row)
            issues.append(f"{pdf_path.name}: PDF file is present but not declared in the manifest")

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total": len(rows),
        "readable": sum(row["status"] == "READABLE" for row in rows),
        "not_downloaded": sum(row["status"] == "NOT DOWNLOADED" for row in rows),
        "missing": sum(row["status"] == "MISSING" for row in rows),
        "errors": sum(
            row["status"] not in {"READABLE", "NOT DOWNLOADED", "MISSING"} for row in rows
        ),
        "checksum_matches": sum(row["checksum_match"] == "match" for row in rows),
        "checksum_mismatches": sum(row["checksum_match"] == "mismatch" for row in rows),
        "content_equivalent_changes": sum(
            row["checksum_match"] == "mismatch" and row.get("content_match") == "match"
            for row in rows
        ),
        "page_mismatches": sum(row["pages_match"] == "mismatch" for row in rows),
        "issues": len(issues),
    }

    return {
        "rows": rows,
        "issues": issues,
        "summary": summary,
        "report_path": report_path,
    }


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify PDF presence, readability, page count, and SHA-256 checksums "
            "against the corpus manifest. Licensing is not verified."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to the corpus manifest CSV.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing the local PDF files.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Path of the generated verification report CSV.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        result = verify_corpus(args.manifest, args.raw_dir, args.report)
    except ManifestError as error:
        print(f"Manifest error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"Report error: cannot write verification report: {error}", file=sys.stderr)
        return 1

    summary = result["summary"]
    rows = result["rows"]
    issues = result["issues"]
    report_path = result["report_path"]

    print(f"Checking {summary['total']} document(s)...\n")

    for row in rows:
        line = f"{row['filename']}: {row['status']}"
        if row["checksum_match"] not in {"", "not_applicable"}:
            line += f" (checksum: {row['checksum_match']}"
            if row["content_match"] not in {"", "not_applicable", "not_available"}:
                line += f", content: {row['content_match']}"
            line += ")"
        print(line)

    print("\nVerification summary")
    print("--------------------")
    print(f"Total documents:     {summary['total']}")
    print(f"Readable PDFs:       {summary['readable']}")
    print(f"Not downloaded:      {summary['not_downloaded']}")
    print(f"Missing PDFs:        {summary['missing']}")
    print(f"Other issues:        {summary['errors']}")
    print(f"Checksum matches:    {summary['checksum_matches']}")
    print(f"Checksum mismatches: {summary['checksum_mismatches']}")
    print(f"  same content, to review: {summary['content_equivalent_changes']}")
    print(f"Page mismatches:     {summary['page_mismatches']}")
    print(f"Issues:              {summary['issues']}")

    if issues:
        print("\nIssues")
        print("------")
        for issue in issues:
            print(f"- {issue}")

    print(f"\nReport saved to: {_display_path(report_path)}")

    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
