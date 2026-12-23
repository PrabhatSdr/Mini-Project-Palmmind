"""File validation and text extraction tests."""

import pytest

from app.core.exceptions import EmptyDocumentError, InvalidFileError
from app.models.document import FileType
from app.services.extraction_service import ExtractionService, normalize_text
from app.utils.file_utils import detect_file_type, sanitize_file_name, sha256_hex
from tests.conftest import make_pdf


def test_normalize_text_keeps_paragraphs_and_collapses_noise() -> None:
    raw = "Title\r\n\r\n\r\n\r\nLine   one\t\twith  spaces   \nnext line\n\n\n\nPara- \ngraph"
    assert normalize_text(raw) == "Title\n\nLine one with spaces\nnext line\n\nPara-\ngraph"
    assert normalize_text("inter-\nnational") == "international"


def test_detect_file_type_accepts_valid_files() -> None:
    assert detect_file_type("a.pdf", "application/pdf", b"%PDF-1.7 ...") is FileType.PDF
    assert detect_file_type("a.TXT", "text/plain; charset=utf-8", b"hello") is FileType.TXT
    assert detect_file_type("a.txt", "application/octet-stream", b"hello") is FileType.TXT


@pytest.mark.parametrize(
    ("name", "content_type", "content", "message"),
    [
        ("a.docx", "application/msword", b"PK..", "Unsupported file type"),
        ("a.pdf", "application/pdf", b"not a pdf", "not a valid PDF"),
        ("a.pdf", "text/plain", b"%PDF-1.4", "does not match"),
        ("a.txt", "text/plain", b"MZ\x00\x00binary", "binary"),
    ],
)
def test_detect_file_type_rejects_invalid(
    name: str, content_type: str, content: bytes, message: str
) -> None:
    with pytest.raises(InvalidFileError, match=message):
        detect_file_type(name, content_type, content)


def test_sanitize_file_name_strips_paths() -> None:
    assert sanitize_file_name("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_file_name("C:\\docs\\policy.pdf") == "policy.pdf"
    with pytest.raises(InvalidFileError):
        sanitize_file_name("")


def test_sha256_is_stable() -> None:
    assert sha256_hex(b"abc") == sha256_hex(b"abc") != sha256_hex(b"abd")


async def test_pdf_extraction_preserves_page_numbers() -> None:
    pdf = make_pdf(["First page about leave.", "", "Third page about salary."])
    document = await ExtractionService().extract(pdf, FileType.PDF)
    assert document.page_count == 3
    assert [p.page_number for p in document.pages] == [1, 3]  # blank page skipped
    assert "salary" in document.pages[1].text


async def test_corrupted_pdf_rejected() -> None:
    with pytest.raises(InvalidFileError, match="corrupted"):
        await ExtractionService().extract(b"%PDF-1.4 garbage" * 10, FileType.PDF)


async def test_pdf_without_text_rejected() -> None:
    with pytest.raises(EmptyDocumentError):
        await ExtractionService().extract(make_pdf(["", ""]), FileType.PDF)


async def test_txt_extraction_handles_encodings() -> None:
    service = ExtractionService()
    utf8 = await service.extract("Café policy".encode(), FileType.TXT)
    assert utf8.pages[0].text == "Café policy"
    assert utf8.pages[0].page_number is None
    utf16 = await service.extract("Leave policy".encode("utf-16"), FileType.TXT)
    assert utf16.pages[0].text == "Leave policy"
