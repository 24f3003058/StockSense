"""Safe reading of uploaded spreadsheets.

Security rules enforced here:
* only whitelisted extensions, checked together with the file's magic bytes;
* hard limits on file size, rows and columns;
* every cell is read as text (no type guessing, no formula evaluation);
* no ``pickle``/``eval``; Excel is opened read-only with openpyxl, which never
  executes macros or formulas.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from core.config import IngestLimits

XLSX_MAGIC = b"PK\x03\x04"  # .xlsx is a zip archive


class IngestError(ValueError):
    """Raised with a plain-language message the owner can act on."""


@dataclass
class IngestResult:
    """Raw table plus what we noticed while reading it."""

    frame: pd.DataFrame
    source_name: str
    header_row: int = 0
    warnings: list[str] = field(default_factory=list)


def _check_extension(name: str, allowed: tuple[str, ...]) -> str:
    ext = Path(name).suffix.lower()
    if ext not in allowed:
        raise IngestError(
            f"'{name}' is not a supported file type. Please upload one of: " + ", ".join(allowed)
        )
    return ext


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise IngestError("The file's text encoding could not be read. Please save it as CSV (UTF-8).")


def _read_csv_text(text: str, ext: str) -> pd.DataFrame:
    sample = text[:20_000]
    if ext == ".tsv":
        sep = "\t"
    else:
        try:
            sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            sep = ","
    # csv.reader copes with ragged rows (title lines above the header), which
    # pandas' fast reader would drop as "bad lines".
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=sep) if any(c.strip() for c in r)]
    if not rows:
        return pd.DataFrame()
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    return pd.DataFrame(padded, dtype=str)


def _read_xlsx(data: bytes) -> pd.DataFrame:
    if not data.startswith(XLSX_MAGIC):
        raise IngestError(
            "This does not look like a real .xlsx file. Please re-save it from Excel."
        )
    try:
        return pd.read_excel(io.BytesIO(data), header=None, dtype=object, engine="openpyxl")
    except Exception as exc:  # openpyxl raises many types for corrupt files
        raise IngestError(
            "The Excel file could not be opened. It may be damaged or password protected."
        ) from exc


def detect_header_row(raw: pd.DataFrame, known_words: set[str], scan: int = 15) -> int:
    """Find the header row in exports that start with titles or blank lines.

    The header is the first row (within ``scan``) with the most cells that look
    like known column names. Falls back to row 0.
    """
    best_row, best_hits = 0, 0
    for i in range(min(scan, len(raw))):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist() if str(c).strip()]
        hits = sum(1 for c in cells if any(w in c for w in known_words))
        if hits > best_hits:
            best_row, best_hits = i, hits
    return best_row


def read_table(
    data: bytes,
    name: str,
    limits: IngestLimits | None = None,
    known_words: set[str] | None = None,
) -> IngestResult:
    """Validate and read an uploaded CSV/TSV/XLSX into an all-text DataFrame.

    Raises:
        IngestError: with a non-technical message when the file is rejected.
    """
    limits = limits or IngestLimits()
    ext = _check_extension(name, limits.allowed_table_extensions)
    if not data:
        raise IngestError(f"'{name}' is empty. Please upload a file that contains your sales.")
    if len(data) > limits.max_table_bytes:
        mb = limits.max_table_bytes // (1024 * 1024)
        raise IngestError(f"'{name}' is larger than {mb} MB. Please upload a smaller export.")

    raw = _read_xlsx(data) if ext == ".xlsx" else _read_csv_text(_decode_text(data), ext)
    raw = raw.dropna(how="all")
    if raw.empty:
        raise IngestError(f"'{name}' has no rows.")

    warnings: list[str] = []
    header_row = detect_header_row(raw, known_words or set())
    if header_row:
        warnings.append(f"Skipped {header_row} title line(s) above the column headers.")
    header = [
        str(c).strip() if c is not None and str(c).strip() not in ("", "nan") else f"column_{i + 1}"
        for i, c in enumerate(raw.iloc[header_row].tolist())
    ]
    frame = raw.iloc[header_row + 1 :].copy()
    frame.columns = _dedupe_headers(header)
    frame = frame.reset_index(drop=True)

    if frame.shape[1] > limits.max_columns:
        raise IngestError(
            f"'{name}' has {frame.shape[1]} columns; the limit is {limits.max_columns}."
        )
    if len(frame) > limits.max_rows:
        raise IngestError(
            f"'{name}' has {len(frame):,} rows; the limit is {limits.max_rows:,}. "
            "Please export a shorter period (12 months is enough)."
        )
    if frame.empty:
        raise IngestError(f"'{name}' has column headers but no data rows.")
    return IngestResult(frame=frame, source_name=name, header_row=header_row, warnings=warnings)


def _dedupe_headers(headers: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for h in headers:
        if h in seen:
            seen[h] += 1
            out.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 0
            out.append(h)
    return out


def validate_image(data: bytes, name: str, limits: IngestLimits | None = None) -> str:
    """Validate an uploaded photo by extension, size and magic bytes.

    Returns the MIME type. Raises ``IngestError`` if rejected.
    """
    limits = limits or IngestLimits()
    ext = _check_extension(name, limits.allowed_image_extensions)
    if not data:
        raise IngestError("The photo is empty.")
    if len(data) > limits.max_image_bytes:
        raise IngestError(f"The photo is larger than {limits.max_image_bytes // (1024 * 1024)} MB.")
    if data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise IngestError("The file is not a valid JPG, PNG or WEBP photo.")
    expected = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }
    if expected.get(ext) != mime:
        raise IngestError("The photo's extension does not match its content.")
    return mime
