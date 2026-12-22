import csv
from pathlib import Path

import pymupdf
import pytest

from scripts.verify_corpus import (
    DEFAULT_MANIFEST_PATH,
    REPORT_FIELDS,
    REQUIRED_FIELDS,
    ManifestError,
    calculate_sha256,
    load_manifest,
    main,
    verify_corpus,
    verify_pdf,
)


def make_pdf(path, text="Cardiology guideline test"):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page()
    if text:
        page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def make_entry(tmp_path, **overrides):
    pdf_path = make_pdf(tmp_path / "raw" / "doc.pdf")
    entry = {
        "document_id": "doc_2026",
        "title": "Test cardiology guideline",
        "organization": "TEST",
        "year": "2026",
        "source_url": "https://example.org/guideline",
        "language": "English",
        "filename": "doc.pdf",
        "downloaded": "Yes",
        "page_count": "1",
        "sha256": calculate_sha256(pdf_path),
        "technical_status": "verified",
        "license_status": "Test terms; licensing not verified",
        "notes": "Synthetic test entry.",
    }
    entry.update(overrides)
    return entry


def write_manifest(path, entries, fieldnames=REQUIRED_FIELDS):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            writer.writerow({field: entry.get(field, "") for field in fieldnames})
    return path


def test_calculate_sha256_is_deterministic(tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("cardiology", encoding="utf-8")

    result = calculate_sha256(test_file)

    assert len(result) == 64
    assert result == calculate_sha256(test_file)


def test_verify_readable_pdf(tmp_path):
    pdf_path = make_pdf(tmp_path / "sample.pdf")

    result = verify_pdf(pdf_path)

    assert result["status"] == "READABLE"
    assert result["pages"] == 1
    assert result["text_pages"] == 1
    assert result["sha256"]


def test_verify_rejects_non_pdf_file(tmp_path):
    pdf_path = tmp_path / "fake.pdf"
    pdf_path.write_text(
        "<html><body>Enable JavaScript and cookies</body></html>",
        encoding="utf-8",
    )

    result = verify_pdf(pdf_path)

    assert result["status"] == "ERROR"
    assert result["error"] == "Invalid PDF: missing PDF file signature"


def test_verify_rejects_corrupt_pdf_with_signature(tmp_path):
    pdf_path = tmp_path / "corrupt.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nnot really a PDF\n")

    result = verify_pdf(pdf_path)

    assert result["status"] == "ERROR"
    assert result["error"]
    assert str(pdf_path) not in result["error"]


def test_verify_rejects_encrypted_pdf(tmp_path):
    pdf_path = tmp_path / "encrypted.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Confidential guideline")
    document.save(
        pdf_path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    document.close()

    result = verify_pdf(pdf_path)

    assert result["status"] == "ERROR"
    assert "encrypted" in result["error"].lower()


def test_verify_reports_pdf_without_extractable_text(tmp_path):
    pdf_path = make_pdf(tmp_path / "blank.pdf", text="")

    result = verify_pdf(pdf_path)

    assert result["status"] == "NO EXTRACTABLE TEXT"
    assert result["text_pages"] == 0
    assert result["error"]


def test_verify_reports_unreadable_path(tmp_path):
    result = verify_pdf(tmp_path)

    assert result["status"] == "UNREADABLE"
    assert result["error"]


def test_verify_reports_missing_file(tmp_path):
    result = verify_pdf(tmp_path / "missing.pdf")

    assert result["status"] == "MISSING"
    assert result["error"] == "PDF file not found"


def test_load_manifest_accepts_valid_entry(tmp_path):
    manifest_path = write_manifest(tmp_path / "manifest.csv", [make_entry(tmp_path)])

    entries = load_manifest(manifest_path)

    assert len(entries) == 1
    assert entries[0]["document_id"] == "doc_2026"
    assert entries[0]["downloaded"] == "Yes"
    assert entries[0]["technical_status"] == "verified"


def test_load_manifest_rejects_missing_required_column(tmp_path):
    entry = make_entry(tmp_path)
    fieldnames = [field for field in REQUIRED_FIELDS if field != "license_status"]
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry], fieldnames=fieldnames)

    with pytest.raises(ManifestError, match="license_status"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_empty_manifest(tmp_path):
    manifest_path = write_manifest(tmp_path / "manifest.csv", [])

    with pytest.raises(ManifestError, match="no document rows"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_missing_manifest(tmp_path):
    with pytest.raises(ManifestError, match="Manifest not found"):
        load_manifest(tmp_path / "missing.csv")


def test_load_manifest_rejects_undecodable_manifest(tmp_path):
    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_bytes(b"\xff\xfe\x00\x00")

    with pytest.raises(ManifestError, match="Cannot read manifest"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_duplicate_document_ids(tmp_path):
    entry = make_entry(tmp_path)
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry, entry])

    with pytest.raises(ManifestError, match="duplicate document_id"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_duplicate_filenames(tmp_path):
    first = make_entry(tmp_path)
    second = make_entry(tmp_path, document_id="other_2026")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [first, second])

    with pytest.raises(ManifestError, match="duplicate filename"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_invalid_checksum(tmp_path):
    entry = make_entry(tmp_path, sha256="not-a-checksum")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="64 hexadecimal"):
        load_manifest(manifest_path)


def test_load_manifest_requires_checksum_for_downloaded_pdf(tmp_path):
    entry = make_entry(tmp_path, sha256="")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="required when downloaded=Yes"):
        load_manifest(manifest_path)


def test_load_manifest_requires_page_count_for_downloaded_pdf(tmp_path):
    entry = make_entry(tmp_path, page_count="")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="page_count"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_unsafe_filename(tmp_path):
    entry = make_entry(tmp_path, filename="../doc.pdf")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="plain file name"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_non_pdf_filename(tmp_path):
    entry = make_entry(tmp_path, filename="doc.txt")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="end with .pdf"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_invalid_downloaded_value(tmp_path):
    entry = make_entry(tmp_path, downloaded="maybe")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="must be Yes or No"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_unknown_technical_status(tmp_path):
    entry = make_entry(tmp_path, technical_status="probably-fine")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="technical_status"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_verified_status_when_downloaded_no(tmp_path):
    entry = make_entry(
        tmp_path,
        downloaded="No",
        page_count="",
        sha256="",
        technical_status="verified",
    )
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="cannot be 'verified'"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_not_downloaded_status_when_downloaded_yes(tmp_path):
    entry = make_entry(tmp_path, technical_status="not_downloaded")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError, match="cannot be 'not_downloaded'"):
        load_manifest(manifest_path)


def test_load_manifest_rejects_invalid_year_and_url(tmp_path):
    entry = make_entry(tmp_path, year="26", source_url="example.org")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    with pytest.raises(ManifestError) as error:
        load_manifest(manifest_path)

    message = str(error.value)
    assert "four-digit year" in message
    assert "source_url" in message


def test_repository_manifest_is_valid():
    entries = load_manifest(DEFAULT_MANIFEST_PATH)
    document_ids = [entry["document_id"] for entry in entries]

    assert len(entries) == 8
    assert len(set(document_ids)) == 8
    assert set(document_ids) == {
        "acs_2023",
        "af_2024",
        "ccs_2024",
        "hypertension_2024",
        "revascularization_2018",
        "dyslipidemia_lpa_2026",
        "diabetes_distress_2026",
        "ada_standards_2026",
    }
    assert all(entry["license_status"] for entry in entries)
    assert sum(entry["downloaded"] == "Yes" for entry in entries) == 7
    assert sum(entry["downloaded"] == "No" for entry in entries) == 1
    assert all(
        entry["technical_status"] in {"verified", "pending", "failed", "not_downloaded"}
        for entry in entries
    )


def test_verify_corpus_matching_pdf_writes_report(tmp_path):
    manifest_path = write_manifest(tmp_path / "manifest.csv", [make_entry(tmp_path)])
    report_path = tmp_path / "reports" / "verification.csv"

    result = verify_corpus(manifest_path, tmp_path / "raw", report_path)

    assert result["summary"]["issues"] == 0
    assert result["summary"]["readable"] == 1
    assert result["rows"][0]["checksum_match"] == "match"
    assert result["rows"][0]["pages_match"] == "match"
    assert report_path.is_file()

    with report_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert reader.fieldnames == list(REPORT_FIELDS)
    assert rows[0]["document_id"] == "doc_2026"
    assert rows[0]["status"] == "READABLE"


def test_verify_corpus_reports_missing_downloaded_pdf(tmp_path):
    entry = make_entry(tmp_path, filename="missing.pdf")
    # make_entry creates doc.pdf; remove it so the test isolates the missing declared file.
    (tmp_path / "raw" / "doc.pdf").unlink()
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["status"] == "MISSING"
    assert result["summary"]["missing"] == 1
    assert result["summary"]["issues"] == 1


def test_verify_corpus_accepts_declared_not_downloaded_pdf(tmp_path):
    entry = make_entry(
        tmp_path,
        filename="missing.pdf",
        downloaded="No",
        page_count="",
        sha256="",
        technical_status="pending",
    )
    # Remove the synthetic PDF created by make_entry; this case must represent a truly missing file.
    (tmp_path / "raw" / "doc.pdf").unlink()
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["status"] == "NOT DOWNLOADED"
    assert result["summary"]["not_downloaded"] == 1
    assert result["summary"]["issues"] == 0


def test_verify_corpus_detects_checksum_mismatch(tmp_path):
    entry = make_entry(tmp_path, sha256="0" * 64)
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["status"] == "READABLE"
    assert result["rows"][0]["checksum_match"] == "mismatch"
    assert result["summary"]["checksum_mismatches"] == 1
    assert result["summary"]["issues"] == 1


def test_verify_corpus_detects_page_count_mismatch(tmp_path):
    entry = make_entry(tmp_path, page_count="2")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["pages_match"] == "mismatch"
    assert result["summary"]["page_mismatches"] == 1
    assert result["summary"]["issues"] == 1


def test_verify_corpus_flags_unexpected_file(tmp_path):
    entry = make_entry(tmp_path, downloaded="No", technical_status="pending")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["status"] == "READABLE"
    assert "although manifest declares downloaded=No" in result["rows"][0]["error"]
    assert result["summary"]["issues"] == 1


def test_verify_corpus_reports_unexpected_file_even_when_checksum_mismatches(tmp_path):
    entry = make_entry(
        tmp_path,
        downloaded="No",
        page_count="1",
        sha256="0" * 64,
        technical_status="pending",
    )
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")
    row = result["rows"][0]

    assert row["status"] == "READABLE"
    assert row["checksum_match"] == "mismatch"
    assert "although manifest declares downloaded=No" in row["error"]
    assert any("downloaded=No" in issue for issue in result["issues"])
    assert any("checksum mismatch" in issue.lower() for issue in result["issues"])
    assert result["summary"]["checksum_mismatches"] == 1
    assert result["summary"]["issues"] == 2


def test_verify_corpus_reports_invalid_pdf(tmp_path):
    entry = make_entry(tmp_path)
    invalid_pdf = tmp_path / "raw" / "doc.pdf"
    invalid_pdf.write_bytes(b"%PDF-1.4\nbroken\n")
    entry["sha256"] = calculate_sha256(invalid_pdf)
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["status"] == "ERROR"
    assert result["summary"]["errors"] == 1
    assert result["summary"]["issues"] == 1


def test_verify_corpus_reports_unreadable_pdf(tmp_path):
    entry = make_entry(tmp_path)
    pdf_path = tmp_path / "raw" / "doc.pdf"
    pdf_path.unlink()
    pdf_path.mkdir()
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    assert result["rows"][0]["status"] == "UNREADABLE"
    assert result["summary"]["issues"] == 1


def test_verify_corpus_reports_undeclared_pdf_file(tmp_path):
    entry = make_entry(tmp_path)
    make_pdf(tmp_path / "raw" / "extra.pdf", text="unexpected")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")

    statuses = [row["status"] for row in result["rows"]]
    assert "READABLE" in statuses
    assert "UNDECLARED" in statuses
    assert any("not declared in the manifest" in issue for issue in result["issues"])
    assert result["summary"]["issues"] == 1


def test_verify_corpus_reports_missing_raw_dir_for_downloaded_pdf(tmp_path):
    entry = make_entry(tmp_path, filename="missing.pdf")
    (tmp_path / "raw" / "doc.pdf").unlink()
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])
    missing_raw_dir = tmp_path / "missing-raw"

    result = verify_corpus(manifest_path, missing_raw_dir, tmp_path / "verification.csv")

    row = result["rows"][0]
    assert missing_raw_dir.exists() is False
    assert row["status"] == "MISSING"
    assert row["checksum_match"] == "not_available"
    assert row["pages_match"] == "not_available"
    assert result["summary"]["missing"] == 1
    assert result["summary"]["issues"] == 1


def test_verify_corpus_reports_unexpected_invalid_pdf_when_manifest_says_not_downloaded(
    tmp_path,
):
    entry = make_entry(
        tmp_path, downloaded="No", page_count="", sha256="", technical_status="pending"
    )
    invalid_pdf = tmp_path / "raw" / "doc.pdf"
    invalid_pdf.write_bytes(b"%PDF-1.4\nbroken\n")
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    result = verify_corpus(manifest_path, tmp_path / "raw", tmp_path / "verification.csv")
    row = result["rows"][0]

    assert row["status"] == "ERROR"
    assert "although manifest declares downloaded=No" in row["error"]
    assert any("downloaded=No" in issue for issue in result["issues"])
    assert any(issue.startswith("doc_2026: ERROR") for issue in result["issues"])
    assert result["summary"]["issues"] == 2


def test_main_returns_zero_when_corpus_is_valid(tmp_path):
    manifest_path = write_manifest(tmp_path / "manifest.csv", [make_entry(tmp_path)])

    exit_code = main(
        [
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--report",
            str(tmp_path / "verification.csv"),
        ]
    )

    assert exit_code == 0


def test_main_returns_one_when_issue_is_found(tmp_path):
    entry = make_entry(tmp_path, sha256="0" * 64)
    manifest_path = write_manifest(tmp_path / "manifest.csv", [entry])

    exit_code = main(
        [
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--report",
            str(tmp_path / "verification.csv"),
        ]
    )

    assert exit_code == 1


def test_main_returns_two_for_invalid_manifest(tmp_path, capsys):
    exit_code = main(
        [
            "--manifest",
            str(tmp_path / "missing.csv"),
            "--report",
            str(tmp_path / "verification.csv"),
        ]
    )

    assert exit_code == 2
    assert "Manifest error" in capsys.readouterr().err


def test_main_returns_one_when_report_cannot_be_written(tmp_path, monkeypatch, capsys):
    manifest_path = write_manifest(tmp_path / "manifest.csv", [make_entry(tmp_path)])
    report_target = tmp_path / "report-dir"
    report_target.mkdir()

    real_open = Path.open

    def fake_open(self, mode="r", *args, **kwargs):
        if self == report_target and "w" in mode:
            raise PermissionError("denied")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fake_open)

    exit_code = main(
        [
            "--manifest",
            str(manifest_path),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--report",
            str(report_target),
        ]
    )

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "Report error" in err
    assert "cannot write verification report" in err


# --- Download stamps: same content, new file checksum -------------------------------------

STAMP = "Downloaded from academic.oup.com/eurheartj/article/1/2/3 by guest on {} 2026"


def _stamped_pdf(path, day):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Cardiology guideline test")
    page.insert_text((72, 120), STAMP.format(day))
    document.save(path)
    document.close()
    return path


def _content_sha(path):
    from scripts.verify_corpus import calculate_content_sha256

    with pymupdf.open(path) as document:
        return calculate_content_sha256([page.get_text() for page in document])


def test_content_equivalent_change_is_reported_for_review(tmp_path):
    from scripts.verify_corpus import OPTIONAL_FIELDS

    original = _stamped_pdf(tmp_path / "orig" / "doc.pdf", "18 December")
    entry = make_entry(tmp_path)
    entry.update(sha256=calculate_sha256(original), content_sha256=_content_sha(original))
    _stamped_pdf(tmp_path / "raw" / "doc.pdf", "19 December")  # re-downloaded copy
    manifest = write_manifest(tmp_path / "manifest.csv", [entry], REQUIRED_FIELDS + OPTIONAL_FIELDS)

    result = verify_corpus(manifest, tmp_path / "raw", tmp_path / "report.csv")

    row = result["rows"][0]
    assert row["checksum_match"] == "mismatch"
    assert row["content_match"] == "match"
    assert "Review" in row["note"]
    assert result["issues"] == []
    assert result["summary"]["content_equivalent_changes"] == 1


def test_content_change_is_an_issue(tmp_path):
    from scripts.verify_corpus import OPTIONAL_FIELDS

    entry = make_entry(tmp_path)
    entry.update(content_sha256="0" * 64)
    manifest = write_manifest(tmp_path / "manifest.csv", [entry], REQUIRED_FIELDS + OPTIONAL_FIELDS)

    result = verify_corpus(manifest, tmp_path / "raw", tmp_path / "report.csv")

    assert any("content differs" in issue for issue in result["issues"])
