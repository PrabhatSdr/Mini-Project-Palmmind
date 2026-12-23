"""Upload validation helpers: size limits, type detection and hashing."""

import hashlib
from pathlib import PurePath

from fastapi import UploadFile

from app.core.exceptions import FileTooLargeError, InvalidFileError
from app.models.document import FileType

_READ_CHUNK_BYTES = 1024 * 1024
_PDF_MAGIC = b"%PDF-"

ALLOWED_CONTENT_TYPES: dict[FileType, frozenset[str]] = {
    FileType.PDF: frozenset({"application/pdf", "application/x-pdf"}),
    FileType.TXT: frozenset({"text/plain"}),
}
# Generic types some clients (e.g. curl without ;type=) send. The file
# content is still verified, so accepting these is safe.
GENERIC_CONTENT_TYPES = frozenset({"application/octet-stream", "binary/octet-stream", ""})


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload into memory, aborting as soon as it exceeds ``max_bytes``.

    Reading in chunks means an oversized upload is rejected without loading
    the whole file.

    Raises:
        FileTooLargeError: If the file is larger than ``max_bytes``.
    """
    buffer = bytearray()
    while chunk := await upload.read(_READ_CHUNK_BYTES):
        buffer.extend(chunk)
        if len(buffer) > max_bytes:
            raise FileTooLargeError(
                f"File exceeds the maximum size of {max_bytes // (1024 * 1024)} MB",
                {"max_bytes": max_bytes},
            )
    return bytes(buffer)


def sanitize_file_name(file_name: str | None) -> str:
    """Strip directory components and control characters from a client file name."""
    if not file_name:
        raise InvalidFileError("Uploaded file has no file name")
    name = PurePath(file_name.replace("\\", "/")).name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if not name:
        raise InvalidFileError("Uploaded file has an invalid file name")
    return name[:255]


def detect_file_type(file_name: str, content_type: str | None, content: bytes) -> FileType:
    """Validate extension, declared content type and actual bytes agree.

    Args:
        file_name: Sanitized original file name.
        content_type: MIME type declared by the client.
        content: Raw file bytes.

    Returns:
        The verified :class:`FileType`.

    Raises:
        InvalidFileError: On unsupported extensions, mismatched content types
            or content that does not match the extension.
    """
    extension = PurePath(file_name).suffix.lower().lstrip(".")
    try:
        file_type = FileType(extension)
    except ValueError as exc:
        raise InvalidFileError(
            f"Unsupported file type '.{extension or '?'}'. Only PDF and TXT files are accepted"
        ) from exc

    declared = (content_type or "").split(";")[0].strip().lower()
    if declared not in ALLOWED_CONTENT_TYPES[file_type] | GENERIC_CONTENT_TYPES:
        raise InvalidFileError(
            f"Content type '{declared}' does not match a .{file_type.value} file"
        )

    if file_type is FileType.PDF:
        if not content.lstrip()[:1024].startswith(_PDF_MAGIC):
            raise InvalidFileError("File content is not a valid PDF")
    elif not content.startswith((b"\xff\xfe", b"\xfe\xff")) and b"\x00" in content[:8192]:
        raise InvalidFileError("File content is binary, not plain text")
    return file_type


def sha256_hex(content: bytes) -> str:
    """Return the SHA-256 hex digest used for duplicate detection."""
    return hashlib.sha256(content).hexdigest()
