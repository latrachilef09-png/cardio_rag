
"""Verify PDF files listed in the corpus manifest."""

import csv
import hashlib
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus_manifest.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_verification.csv"


def calculate_sha256(file_path: Path) -> str:
    """Calculate a file's SHA-256 checksum."""
    digest = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def verify_pdf(file_path: Path) -> dict:
    """Extract basic information and check whether a PDF is readable."""
    result = {
        "filename": file_path.name,
        "status": "ERROR",
        "pages": "",
        "title": "",
        "author": "",
        "size_mb": round(file_path.stat().st_size / (1024 * 1024), 2),
        "sha256": "",
        "text_pages": "",
        "error": "",
    }

    try:
        with file_path.open("rb") as file:
            signature = file.read(5)

        if signature != b"%PDF-":
            result["error"] = "Invalid PDF: missing PDF file signature"
            return result
        result["sha256"] = calculate_sha256(file_path)

        with pymupdf.open(file_path) as document:
            if document.is_encrypted:
                raise ValueError("PDF is encrypted")

            if document.page_count == 0:
                raise ValueError("PDF contains no pages")

            metadata = document.metadata or {}

            result["pages"] = document.page_count
            result["title"] = metadata.get("title") or ""
            result["author"] = metadata.get("author") or ""

            text_pages = sum(
                bool(page.get_text().strip()) for page in document
            )
            result["text_pages"] = text_pages
            result["status"] = (
                "READABLE" if text_pages > 0 else "NO EXTRACTABLE TEXT"
            )

    except Exception as error:
        result["error"] = str(error)

    return result


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as file:
        documents = list(csv.DictReader(file))

    if not documents:
        raise ValueError("The corpus manifest is empty.")

    results = []

    print(f"Checking {len(documents)} documents...\n")

    for entry in documents:
        document_id = entry["document_id"]
        pdf_path = RAW_DIR / f"{document_id}.pdf"

        if not pdf_path.exists():
            result = {
                "filename": pdf_path.name,
                "status": "MISSING",
                "pages": "",
                "title": "",
                "author": "",
                "size_mb": "",
                "sha256": "",
                "text_pages": "",
                "error": "PDF file not found",
            }
        else:
            result = verify_pdf(pdf_path)

        results.append(result)
        print(f"{result['filename']}: {result['status']}")

    fieldnames = [
        "filename",
        "status",
        "pages",
        "title",
        "author",
        "size_mb",
        "sha256",
        "text_pages",
        "error",
    ]

    with REPORT_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    readable = sum(item["status"] == "READABLE" for item in results)
    missing = sum(item["status"] == "MISSING" for item in results)
    errors = len(results) - readable - missing

    print("\nVerification summary")
    print("--------------------")
    print(f"Total documents: {len(results)}")
    print(f"Readable PDFs:   {readable}")
    print(f"Missing PDFs:    {missing}")
    print(f"Other issues:    {errors}")
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
