# Document ingestion: PDF, DOCX and text files to normalised text.
from __future__ import annotations

import io
import logging
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pymupdf

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 25 * 1024 * 1024       # 25 MiB
MAX_UNZIPPED_BYTES = 100 * 1024 * 1024  # 100 MiB
MAX_PAGES = 300                         # 300 pages
MAX_CHARS = 560_000                     # matches chunker.MAX_CHUNKS x (size - overlap)
SCAN_TEXT_THRESHOLD = 50                # below this length + page has images = treat as scan
OCR_HELP = (
    "this page is a scan and needs OCR. Install it with:\n"
    "  pip install pytesseract pillow\n"
    "  winget install UB-Mannheim.TesseractOCR"
)

# first bytes a real file of each type must start with
MAGIC = {".pdf": b"%PDF", ".docx": b"PK\x03\x04"}

class IngestError(RuntimeError):
    pass  # a document could not be read or processed

@dataclass(frozen=True)
class Document:
    # text and metadata extracted from one file
    path: Path
    text: str
    pages: int
    ocr_pages: int
    truncated: bool

def read_document(path: str | Path) -> Document:
    # read a PDF, DOCX or txt file; raises IngestError
    p = Path(path)
    if p.is_symlink():
        raise IngestError(f"{p.name} is a symlink; pass the real path")
    if not p.is_file():
        raise IngestError(f"Not a file: {p}")

    size = p.stat().st_size         # check file size before reading it
    if size == 0:                                   # empty file
        raise IngestError(f"{p.name} is empty")
    if size > MAX_FILE_BYTES:                       # too large
        raise IngestError(f"{p.name} is too large")

    ext = p.suffix.lower()
    if ext not in (".pdf", ".docx", ".txt"):
        raise IngestError(f"unsupported file type {ext!r}; use .pdf, .docx or .txt")
    _check_magic(p, ext)

    if ext == ".pdf":
        pages, ocr_pages = _read_pdf(p)
    elif ext == ".docx":
        pages, ocr_pages = [_read_docx(p)], 0
    else:
        pages, ocr_pages = [_decode(p.read_bytes())], 0

    text = _clean("\n\n".join(pages))
    truncated = len(text) > MAX_CHARS
    if truncated:
        log.warning("%s truncated to %d chars", p.name, MAX_CHARS)

    return Document(p, text[:MAX_CHARS], len(pages), ocr_pages, truncated)


def _check_magic(p: Path, ext: str) -> None:
    # reject a file whose contents do not match its extension
    expected = MAGIC.get(ext)
    if expected is None:
        return  # no magic check for this extension
    with p.open("rb") as f:
        head = f.read(8)       # read first 8 bytes
        if not head.startswith(expected):
            raise IngestError(f"{p.name} is not a real {ext} file (bad signature)")


def _decode(raw: bytes) -> str:
    # decode text bytes, honouring BOMs, without mangling UTF-8
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if b"\x00" in raw[:1000]:                   # UTF-16 without a BOM
        try:
            return raw.decode("utf-16-le" if raw[1:2] == b"\x00" else "utf-16-be")
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # fallback for Windows text files


def _read_pdf(p: Path) -> tuple[list[str], int]:
    # two values: the page texts, and how many pages needed OCR
    import pymupdf

    try:
        doc = pymupdf.open(p)
    except Exception as exc:
        raise IngestError(f"cannot open {p.name}: {exc}") from exc

    with doc:
        if doc.needs_pass:
            raise IngestError(f"{p.name} is password-protected; remove the password first")
        if doc.page_count == 0:
            raise IngestError(f"{p.name} has no pages")
        if doc.page_count > MAX_PAGES:
            raise IngestError(f"{p.name} has {doc.page_count} pages; limit is {MAX_PAGES}")

        pages: list[str] = []
        ocr_pages = failed = 0

        for page in doc:
            text = page.get_text("text")
            if len(text.strip()) < SCAN_TEXT_THRESHOLD and page.get_images():
                try:
                    text = _ocr(page)
                    ocr_pages += 1
                except IngestError:
                    raise                           # OCR not installed: stop
                except Exception as exc:            # noqa: BLE001 - pymupdf raises many types
                    failed += 1
                    log.warning("page %d OCR failed: %s", page.number + 1, exc)
                    text = ""                       # skip this page

            pages.append(text)

        if failed and failed == len(pages):
            raise IngestError(f"every page of {p.name} failed to read")
        if failed:
            log.warning("%d of %d pages unreadable is %s", failed, len(pages), p.name)

        return pages, ocr_pages


def _ocr(page: pymupdf.Page) -> str:
    # 200 dpi: below 150 recognition degrades, above 300 only costs time
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise IngestError(OCR_HELP) from exc

    pix = page.get_pixmap(dpi=200)
    try:
        return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
    except pytesseract.TesseractNotFoundError as exc:   # package present, engine missing
        raise IngestError(OCR_HELP) from exc


def _read_docx(p: Path) -> str:
    # tables are a separate collection: paragraphs alone would drop them
    _guard_zip(p)
    import docx

    try:
        d = docx.Document(str(p))           # read the DOCX file
    except Exception as exc:
        raise IngestError(f"cannot open {p.name}: {exc}") from exc  # bad DOCX file

    parts = [para.text for para in d.paragraphs]        # get paragraph text
    for table in d.tables:                              # get table text
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _guard_zip(p: Path) -> None:
    # reject a DOCX whose uncompressed size exceeds the limit (zip bomb)
    try:
        with zipfile.ZipFile(p) as z:
            total = sum(info.file_size for info in z.infolist())
    except zipfile.BadZipFile as exc:
        raise IngestError(f"{p.name} is not a valid DOCX file") from exc

    if total > MAX_UNZIPPED_BYTES:
        raise IngestError(
            f"{p.name} would expand to {total / 2**20:.0f} MiB; limit is "
            f"{MAX_UNZIPPED_BYTES // 2**20} MiB (zip bomb guard)"
        )



def _clean(text: str) -> str:
    # join hyphenated line breaks and collapse whitespace; idempotent
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)  # control chars -> space
    text = text.replace("\u00ad", "")                  # soft hyphens
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)       # "docu-\nment" -> "document"
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
