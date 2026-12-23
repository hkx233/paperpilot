from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

from app.models import PaperChunk

_SECTION_PATTERN = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(abstract|introduction|related work|background|method|methodology|"
    r"approach|architecture|system design|experiments?|evaluation|results?|discussion|limitations?|"
    r"conclusion|references|appendix|摘要|引言|相关工作|方法|实验|结果|讨论|局限|结论|参考文献)\b",
    re.IGNORECASE,
)


def _clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_section(line: str, current_section: str) -> str:
    candidate = line.strip()
    if len(candidate) > 72:
        return current_section
    if _SECTION_PATTERN.match(candidate):
        return candidate.rstrip(":").strip()
    return current_section


def _infer_title(first_page_text: str, fallback: str) -> str:
    for line in first_page_text.splitlines():
        cleaned = line.strip()
        if 8 <= len(cleaned) <= 140 and not cleaned.lower().startswith(("arxiv:", "page ")):
            return cleaned
    return Path(fallback).stem.replace("_", " ").replace("-", " ").strip() or "Untitled Paper"


def parse_pdf_to_chunks(
    pdf_path: Path,
    paper_id: str,
    fallback_filename: str,
    target_chars: int = 850,
    overlap_chars: int = 120,
) -> tuple[str, int, int, list[PaperChunk]]:
    """Extract text page by page from a PDF and build section-aware overlapping chunks."""
    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError("Uploaded PDF has 0 pages.")

    chunks: list[PaperChunk] = []
    current_section = "Header / Abstract"
    word_count = 0
    first_page_text = ""
    chunk_idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        extracted = _clean_text(page.extract_text() or "")
        if page_num == 1:
            first_page_text = extracted
        if not extracted:
            continue

        word_count += len(extracted.split())
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", extracted) if p.strip()]
        buffer = ""
        buffer_section = current_section

        for para in paragraphs:
            first_line = para.splitlines()[0].strip()
            detected = _detect_section(first_line, current_section)
            if detected != current_section:
                if buffer.strip():
                    chunk_idx += 1
                    text = buffer.strip()
                    chunks.append(
                        PaperChunk(
                            chunk_id=f"{paper_id}-c{chunk_idx:03d}",
                            paper_id=paper_id,
                            page=page_num,
                            section=buffer_section,
                            text=text,
                            char_count=len(text),
                        )
                    )
                    buffer = ""
                current_section = detected
                buffer_section = detected

            if len(para) > target_chars:
                # Split oversized paragraphs cleanly on sentence boundaries
                sentences = re.split(r"(?<=[.!?。！？])\s+", para)
                for sent in sentences:
                    if not sent.strip():
                        continue
                    if len(buffer) + len(sent) + 1 <= target_chars:
                        buffer = f"{buffer} {sent}".strip()
                    else:
                        if buffer.strip():
                            chunk_idx += 1
                            text = buffer.strip()
                            chunks.append(
                                PaperChunk(
                                    chunk_id=f"{paper_id}-c{chunk_idx:03d}",
                                    paper_id=paper_id,
                                    page=page_num,
                                    section=buffer_section,
                                    text=text,
                                    char_count=len(text),
                                )
                            )
                            overlap = text[-overlap_chars:].strip()
                            buffer = f"{overlap} {sent}".strip() if overlap else sent
                        else:
                            buffer = sent[:target_chars]
            elif len(buffer) + len(para) + 2 <= target_chars:
                buffer = f"{buffer}\n\n{para}".strip()
            else:
                if buffer.strip():
                    chunk_idx += 1
                    text = buffer.strip()
                    chunks.append(
                        PaperChunk(
                            chunk_id=f"{paper_id}-c{chunk_idx:03d}",
                            paper_id=paper_id,
                            page=page_num,
                            section=buffer_section,
                            text=text,
                            char_count=len(text),
                        )
                    )
                    overlap = text[-overlap_chars:].strip()
                    buffer = f"{overlap}\n\n{para}".strip() if overlap else para
                else:
                    buffer = para
                buffer_section = current_section

        if buffer.strip():
            chunk_idx += 1
            text = buffer.strip()
            chunks.append(
                PaperChunk(
                    chunk_id=f"{paper_id}-c{chunk_idx:03d}",
                    paper_id=paper_id,
                    page=page_num,
                    section=buffer_section,
                    text=text,
                    char_count=len(text),
                )
            )

    if not chunks:
        raise ValueError("No extractable text found in this PDF (it may be a scanned image).")

    title = _infer_title(first_page_text, fallback_filename)
    return title, total_pages, word_count, chunks
