"""Security and input validation helpers."""

import os
import re
from pathlib import Path
from typing import Set

from fastapi import HTTPException, status

ALLOWED_EXTENSIONS: Set[str] = {".csv", ".xlsx", ".xls", ".json", ".parquet", ".tsv", ".txt"}
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory parts and unsafe characters to prevent path traversal."""
    base = Path(filename or "dataset").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "dataset"
    return cleaned[:180]


def validate_extension(filename: str) -> str:
    """Validate file extension against allowed structured dataset formats."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file format '{ext or 'unknown'}'. "
                f"Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )
    return ext


def validate_file_content(raw_bytes: bytes, ext: str) -> None:
    """Inspect magic bytes / content rather than trusting filename or MIME alone."""
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if ext == ".parquet":
        # Parquet files start and end with magic bytes PAR1
        if not (raw_bytes[:4] == b"PAR1" or raw_bytes[-4:] == b"PAR1"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File extension is .parquet, but content is not a valid Parquet file.",
            )
    elif ext == ".xlsx":
        # XLSX is a ZIP archive starting with PK\x03\x04
        if not raw_bytes[:4].startswith(b"PK"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File extension is .xlsx, but content is not a valid Excel OpenXML archive.",
            )
    elif ext == ".xls":
        # Legacy XLS OLE2 magic header D0 CF 11 E0 or XML/HTML spreadsheet
        is_ole = raw_bytes[:4] == b"\xd0\xcf\x11\xe0"
        if not is_ole:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File extension is .xls, but content does not match a valid Excel 97-2003 binary.",
            )
    elif ext == ".json":
        stripped = raw_bytes.lstrip()
        if not (stripped.startswith(b"{") or stripped.startswith(b"[")):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File extension is .json, but content does not start with JSON object or array.",
            )
    else:
        # CSV / TSV / TXT: reject obvious binary executables/images
        if b"\x00" in raw_bytes[:4096]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Text/CSV file appears to contain binary null bytes and cannot be parsed safely.",
            )


def ensure_within_directory(target_path: Path, base_dir: Path) -> Path:
    """Prevent path traversal by asserting resolved path stays inside base_dir."""
    resolved_target = target_path.resolve()
    resolved_base = base_dir.resolve()
    if os.path.commonpath([str(resolved_target), str(resolved_base)]) != str(resolved_base):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: invalid storage path.",
        )
    return resolved_target
