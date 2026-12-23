"""Document loaders for PDF (PyMuPDF + RapidOCR fallback), HTML, Markdown, and text."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pymupdf
import trafilatura
from bs4 import BeautifulSoup
from rapidocr_onnxruntime import RapidOCR

from advanced_rag.schemas import DocType, DocumentMetadata, LoadedSegment

logger = logging.getLogger(__name__)

_EXTENSION_MAP: dict[str, DocType] = {
    ".pdf": "pdf",
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".txt": "text",
}


def sha256_hex(text: str) -> str:
    """Return a deterministic SHA-256 hex digest for normalized text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_doc_id(source: str, edition: str) -> str:
    """Create a stable document identifier scoped by source and edition."""
    return hashlib.sha256(f"{source}::{edition}".encode("utf-8")).hexdigest()[:24]


class DocumentLoader:
    """Load local documents into normalized `LoadedSegment` objects."""

    def __init__(self, min_pdf_chars_before_ocr: int = 30, ocr_dpi: int = 180) -> None:
        self.min_pdf_chars_before_ocr = min_pdf_chars_before_ocr
        self.ocr_dpi = ocr_dpi
        self._ocr: RapidOCR | None = None

    def _get_ocr(self) -> RapidOCR:
        if self._ocr is None:
            self._ocr = RapidOCR()
        return self._ocr

    def load(
        self,
        path: Path | str,
        *,
        edition: str,
        source_name: str | None = None,
    ) -> list[LoadedSegment]:
        """Load a file into one or more `LoadedSegment` records."""
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Document not found: {file_path}")

        ext = file_path.suffix.lower()
        doc_type = _EXTENSION_MAP.get(ext)
        if doc_type is None:
            supported = ", ".join(sorted(_EXTENSION_MAP))
            raise ValueError(f"Unsupported file extension '{ext}'. Supported: {supported}")

        source = source_name or file_path.name
        doc_id = make_doc_id(source, edition)

        if doc_type == "pdf":
            return self._load_pdf(file_path, source=source, edition=edition, doc_id=doc_id)
        if doc_type == "html":
            return self._load_html(file_path, source=source, edition=edition, doc_id=doc_id)
        return self._load_plain_text(
            file_path, source=source, edition=edition, doc_id=doc_id, doc_type=doc_type
        )

    def _load_pdf(
        self,
        file_path: Path,
        *,
        source: str,
        edition: str,
        doc_id: str,
    ) -> list[LoadedSegment]:
        segments: list[LoadedSegment] = []
        with pymupdf.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf, start=1):
                raw_text = page.get_text("text").strip()
                ocr_used = False

                if len("".join(raw_text.split())) < self.min_pdf_chars_before_ocr:
                    ocr_text = self._ocr_pdf_page(page)
                    if ocr_text:
                        raw_text = ocr_text
                        ocr_used = True

                if not raw_text:
                    logger.warning("Skipping empty PDF page %d in %s", page_idx, source)
                    continue

                segments.append(
                    LoadedSegment(
                        doc_id=doc_id,
                        text=raw_text,
                        metadata=DocumentMetadata(
                            source=source,
                            edition=edition,
                            doc_type="pdf",
                            page_number=page_idx,
                            ocr_used=ocr_used,
                            content_hash=sha256_hex(raw_text),
                        ),
                    )
                )

        if not segments:
            raise ValueError(f"No extractable text found in PDF: {file_path}")
        return segments

    def _ocr_pdf_page(self, page: pymupdf.Page) -> str:
        pixmap = page.get_pixmap(dpi=self.ocr_dpi, alpha=False)
        img_bytes = pixmap.tobytes("png")
        result, _ = self._get_ocr()(img_bytes)
        if not result:
            return ""
        lines = [entry[1].strip() for entry in result if len(entry) >= 2 and entry[1].strip()]
        return "\n".join(lines).strip()

    def _load_html(
        self,
        file_path: Path,
        *,
        source: str,
        edition: str,
        doc_id: str,
    ) -> list[LoadedSegment]:
        raw_html = file_path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw_html, "lxml")
        title = soup.title.string.strip() if soup.title and soup.title.string else None

        extracted = trafilatura.extract(
            raw_html,
            include_tables=True,
            include_links=False,
            favor_precision=True,
        )
        if not extracted:
            for tag in soup(["script", "style", "noscript", "nav", "footer"]):
                tag.decompose()
            extracted = "\n".join(
                line.strip() for line in soup.get_text("\n").splitlines() if line.strip()
            )

        text = (extracted or "").strip()
        if not text:
            raise ValueError(f"No extractable text found in HTML: {file_path}")

        return [
            LoadedSegment(
                doc_id=doc_id,
                text=text,
                metadata=DocumentMetadata(
                    source=source,
                    edition=edition,
                    doc_type="html",
                    section=title,
                    content_hash=sha256_hex(text),
                ),
            )
        ]

    def _load_plain_text(
        self,
        file_path: Path,
        *,
        source: str,
        edition: str,
        doc_id: str,
        doc_type: DocType,
    ) -> list[LoadedSegment]:
        text = file_path.read_text(encoding="utf-8-sig", errors="replace").strip()
        if not text:
            raise ValueError(f"Document is empty: {file_path}")
        return [
            LoadedSegment(
                doc_id=doc_id,
                text=text,
                metadata=DocumentMetadata(
                    source=source,
                    edition=edition,
                    doc_type=doc_type,
                    content_hash=sha256_hex(text),
                ),
            )
        ]
