"""Text extraction from PDF and TXT files."""

import asyncio
import re
from dataclasses import dataclass

import pymupdf

from app.core.exceptions import EmptyDocumentError, InvalidFileError
from app.models.document import FileType

_HORIZONTAL_WS = re.compile(r"[ \t\f\v\u00a0]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")
_HYPHENATED_LINE_BREAK = re.compile(r"(\w)-\n(\w)")


@dataclass(frozen=True, slots=True)
class PageText:
    """Text of one page. ``page_number`` is 1-based, ``None`` for TXT files."""

    page_number: int | None
    text: str


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """All non-empty pages of a document."""

    pages: list[PageText]
    page_count: int | None


def normalize_text(text: str) -> str:
    """Collapse noisy whitespace while keeping paragraph structure.

    * Windows/Mac line endings become ``\\n``.
    * Words hyphenated across a line break are re-joined.
    * Runs of spaces/tabs become one space; trailing spaces are removed.
    * Three or more newlines collapse to a blank line (paragraph break), so
      the recursive chunker can still split on paragraphs.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHENATED_LINE_BREAK.sub(r"\1\2", text)
    lines = [_HORIZONTAL_WS.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return _EXCESS_NEWLINES.sub("\n\n", text).strip()


def _extract_pdf(content: bytes) -> ExtractedDocument:
    try:
        pdf = pymupdf.open(stream=content, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types for corrupt files
        raise InvalidFileError("The PDF file is corrupted or cannot be opened") from exc
    with pdf:
        if pdf.needs_pass:
            raise InvalidFileError("Password-protected PDFs are not supported")
        pages: list[PageText] = []
        for index, page in enumerate(pdf):
            text = normalize_text(page.get_text("text"))
            if text:
                pages.append(PageText(page_number=index + 1, text=text))
        return ExtractedDocument(pages=pages, page_count=pdf.page_count)


def _decode_text(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return content.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise InvalidFileError("The UTF-16 text file is corrupted") from exc
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    # cp1252 maps almost every byte, so it is the last resort for legacy files.
    try:
        return content.decode("cp1252")
    except UnicodeDecodeError as exc:
        raise InvalidFileError("The text file encoding is not supported (use UTF-8)") from exc


def _extract_txt(content: bytes) -> ExtractedDocument:
    text = normalize_text(_decode_text(content))
    pages = [PageText(page_number=None, text=text)] if text else []
    return ExtractedDocument(pages=pages, page_count=None)


class ExtractionService:
    """Extracts normalized text, page by page, from supported files."""

    async def extract(self, content: bytes, file_type: FileType) -> ExtractedDocument:
        """Extract text in a worker thread (PDF parsing is CPU-bound).

        Raises:
            InvalidFileError: If the file cannot be parsed.
            EmptyDocumentError: If no text could be extracted (e.g. a scanned
                PDF without an OCR text layer).
        """
        extractor = _extract_pdf if file_type is FileType.PDF else _extract_txt
        document = await asyncio.to_thread(extractor, content)
        if not document.pages:
            raise EmptyDocumentError(
                "No extractable text found. The file is empty or is a scanned image without "
                "a text layer"
            )
        return document
