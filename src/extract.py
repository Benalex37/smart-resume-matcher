"""Step 1 - Text extraction from PDF, DOCX, images and plain text.

* PDF with a text layer  -> pdfplumber
* Scanned PDF / image    -> OCR with pytesseract (pages rendered by pdf2image)
* DOCX                   -> python-docx
* A PDF page with almost no text automatically falls back to OCR.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import BinaryIO, Union

import pdfplumber
import pytesseract
from docx import Document
from PIL import Image

# --- Paths to external programs (Windows) -----------------------------------
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
def _find_poppler() -> str | None:
    """Locate the Poppler bin folder installed by winget (Windows), else None.

    On Mac/Linux Poppler is on the PATH, so None (the default) is correct.
    """
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    hits = sorted(base.glob("oschwartz10612.Poppler*/poppler-*/Library/bin")) if base.exists() else []
    return str(hits[-1]) if hits else None


POPPLER_PATH = _find_poppler()

# Only override the defaults when the Windows paths exist, so the code still
# works on Mac/Linux where Tesseract and Poppler are on the PATH.
if os.path.exists(TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
_POPPLER: str | None = POPPLER_PATH

# A page with fewer characters than this is treated as "scanned".
MIN_CHARS_PER_PAGE = 30
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

FileLike = Union[str, Path, BinaryIO]


class ExtractionError(Exception):
    """Raised when text cannot be extracted from a file."""


def _read_bytes(source: FileLike) -> bytes:
    """Return the raw bytes of a path or an uploaded file-like object."""
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if hasattr(source, "getvalue"):  # Streamlit UploadedFile / BytesIO
        return source.getvalue()
    return source.read()


def ocr_image(image: Image.Image) -> str:
    """Run Tesseract OCR on a PIL image."""
    try:
        return pytesseract.image_to_string(image.convert("RGB"))
    except pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError(
            "Tesseract OCR is not installed or not found. See the README."
        ) from exc


def extract_pdf(data: bytes) -> str:
    """Extract text from a PDF, using OCR for pages with no text layer."""
    pages_text: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for index, page in enumerate(pdf.pages):
                text = (page.extract_text() or "").strip()
                if len(text) < MIN_CHARS_PER_PAGE:
                    text = _ocr_pdf_page(data, index) or text
                pages_text.append(text)
    except ExtractionError:
        raise
    except Exception as exc:  # corrupt / encrypted / not really a PDF
        raise ExtractionError(f"Unreadable PDF: {exc}") from exc
    return "\n".join(pages_text)


def _ocr_pdf_page(data: bytes, page_index: int) -> str:
    """Render one PDF page to an image and OCR it (empty string on failure)."""
    try:
        from pdf2image import convert_from_bytes

        images = convert_from_bytes(
            data,
            dpi=150,
            first_page=page_index + 1,
            last_page=page_index + 1,
            poppler_path=_POPPLER,
        )
        return ocr_image(images[0]) if images else ""
    except ExtractionError:
        raise
    except Exception:
        return ""


def extract_docx(data: bytes) -> str:
    """Extract paragraph and table text from a DOCX file."""
    try:
        doc = Document(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Unreadable DOCX: {exc}") from exc
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.extend(cell.text for cell in row.cells)
    return "\n".join(parts)


def extract_image(data: bytes) -> str:
    """OCR an image file (png / jpg ...)."""
    try:
        image = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise ExtractionError(f"Unreadable image: {exc}") from exc
    return ocr_image(image)


def extract_text(source: FileLike, filename: str | None = None) -> str:
    """Extract text from any supported file.

    Args:
        source: a file path or an uploaded file-like object.
        filename: needed to detect the type when ``source`` is not a path.

    Raises:
        ExtractionError: empty file, unsupported type, unreadable file, or no
            text found.
    """
    name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    ext = Path(name).suffix.lower()
    try:
        data = _read_bytes(source)
    except OSError as exc:
        raise ExtractionError(f"Cannot read file: {exc}") from exc
    if not data:
        raise ExtractionError("The file is empty.")

    if ext == ".pdf":
        text = extract_pdf(data)
    elif ext == ".docx":
        text = extract_docx(data)
    elif ext in IMAGE_EXTS:
        text = extract_image(data)
    elif ext == ".txt":
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ExtractionError(f"Unsupported file type: '{ext or 'unknown'}'")

    if not text.strip():
        raise ExtractionError("No text could be found in the file.")
    return text
