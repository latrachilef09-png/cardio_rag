
import pymupdf

from cardio_rag import __name__ as package_name
from scripts.verify_corpus import calculate_sha256, verify_pdf


def test_package_is_available():
    assert package_name == "cardio_rag"


def test_calculate_sha256(tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("cardiology", encoding="utf-8")

    result = calculate_sha256(test_file)

    assert len(result) == 64
    assert result == calculate_sha256(test_file)


def test_verify_readable_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Cardiology guideline test")
    document.save(pdf_path)
    document.close()

    result = verify_pdf(pdf_path)

    assert result["status"] == "READABLE"
    assert result["pages"] == 1
    assert result["text_pages"] == 1
    assert result["sha256"]


def test_verify_empty_pdf(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"not a valid PDF")

    result = verify_pdf(pdf_path)

    assert result["status"] == "ERROR"
    assert result["error"]


def test_reject_html_saved_as_pdf(tmp_path):
    pdf_path = tmp_path / "fake.pdf"
    pdf_path.write_text(
        "<html><body>Enable JavaScript and cookies</body></html>",
        encoding="utf-8",
    )

    result = verify_pdf(pdf_path)

    assert result["status"] == "ERROR"
    assert result["error"] == "Invalid PDF: missing PDF file signature"
