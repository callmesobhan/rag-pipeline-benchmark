"""Layer E — Independent Corpus Ingestion Audit & Page-Level Effective Recall (B10).

Detects silent PDF/document ingestion blind spots:
- `empty_or_scanned`: image-only or empty pages (`char_count < 20`)
- `garbled_encoding`: `(cid:...)` glyphs or low printable ratio
- `low_density`: sparse figure/table pages (`20 <= char_count < 80`)
- `extraction_unavailable`: multi-page PDF pages when `pypdf` is unavailable (excluded from denominator)
"""

from __future__ import annotations

import hashlib
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rageval.schemas import PageDiagnostic

CID_TOKEN_RE = re.compile(r"\(cid:\d+\)")
SUPPORTED_AUDIT_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass
class CorpusAuditReport:
    corpus_dir: str
    total_files: int
    total_pages: int
    healthy_pages: int
    empty_or_scanned_pages: int
    garbled_encoding_pages: int
    low_density_pages: int
    ingestion_coverage_pct: float
    extraction_unavailable_pages: int = 0
    page_diagnostics: list[PageDiagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "corpus_dir": self.corpus_dir,
            "total_files": self.total_files,
            "total_pages": self.total_pages,
            "healthy_pages": self.healthy_pages,
            "empty_or_scanned_pages": self.empty_or_scanned_pages,
            "garbled_encoding_pages": self.garbled_encoding_pages,
            "low_density_pages": self.low_density_pages,
            "extraction_unavailable_pages": self.extraction_unavailable_pages,
            "ingestion_coverage_pct": self.ingestion_coverage_pct,
            "page_diagnostics": [p.to_dict() for p in self.page_diagnostics],
        }


def classify_page_text(
    source: str,
    page: int,
    text: str,
    *,
    empty_threshold: int = 20,
    low_density_threshold: int = 80,
) -> PageDiagnostic:
    """Classify extracted page text into healthy vs. blind-spot categories."""
    stripped = (text or "").strip()
    char_count = len(stripped)
    cid_count = len(CID_TOKEN_RE.findall(stripped))
    if char_count > 0:
        printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\r\t")
        printable_ratio = round(printable / char_count, 4)
    else:
        printable_ratio = 0.0

    if char_count < empty_threshold:
        status = "empty_or_scanned"
        notes = "No selectable text extracted (likely raster/scanned image page)."
    elif (
        cid_count >= 3
        or (cid_count > 0 and cid_count / max(1, len(stripped.split())) > 0.1)
        or printable_ratio < 0.75
    ):
        status = "garbled_encoding"
        notes = f"Garbled font/encoding detected ({cid_count} cid tokens, printable={printable_ratio:.2f})."
    elif char_count < low_density_threshold:
        status = "low_density"
        notes = "Low text density (possible figure-only or table-image page)."
    else:
        status = "ok"
        notes = ""

    return PageDiagnostic(
        source=source,
        page=page,
        char_count=char_count,
        status=status,
        cid_token_count=cid_count,
        printable_ratio=printable_ratio,
        notes=notes,
    )


def _extract_pdf_pages_fallback(pdf_path: Path) -> list[str | None]:
    """Pure-Python fallback when `pypdf` is unavailable.

    B10.2: For multi-page PDFs, returns `[None, ...]` so pages are marked `extraction_unavailable`
    instead of falsely dumping all text on page 1 and marking pages 2..N empty.
    """
    raw = pdf_path.read_bytes()
    page_markers = re.findall(rb"/Type\s*/Page(?!s)\b", raw)
    num_pages = max(1, len(page_markers))
    if num_pages > 1:
        return [None] * num_pages

    extracted_chunks: list[str] = []
    for stream_match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL):
        stream_data = stream_match.group(1)
        try:
            decoded = zlib.decompress(stream_data)
        except Exception:
            decoded = stream_data
        text_ops = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", decoded)
        for op in text_ops:
            extracted_chunks.append(op.decode("latin-1", errors="ignore"))

    return [" ".join(extracted_chunks).strip()]


def extract_pdf_page_texts(pdf_path: Path) -> list[str | None]:
    """Extract per-page text using `pypdf` if available, else pure-Python fallback."""
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]

        reader = PdfReader(str(pdf_path))
        return [(page.extract_text() or "") for page in reader.pages]
    except Exception:
        return _extract_pdf_pages_fallback(pdf_path)


def _corpus_files(corpus_path: Path) -> list[Path]:
    return sorted(p for p in corpus_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIT_EXTENSIONS)


def corpus_sha256(corpus_dir: Path | str) -> str:
    """SHA-256 over the relative path and content of every file that `audit_corpus` reads."""
    root = Path(corpus_dir)
    files = {p.relative_to(root).as_posix(): p for p in _corpus_files(root)}
    lines = [f"{hashlib.sha256(files[name].read_bytes()).hexdigest()}  {name}\n" for name in sorted(files)]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def audit_corpus(
    corpus_dir: Path | str,
    *,
    external_diagnostics: list[PageDiagnostic] | None = None,
) -> CorpusAuditReport:
    """Audit a raw corpus directory for silent ingestion blind spots."""
    corpus_path = Path(corpus_dir)
    if external_diagnostics:
        diagnostics = list(external_diagnostics)
        sources = {d.source for d in diagnostics}
        total_files = len(sources)
    else:
        diagnostics = []
        total_files = 0
        if corpus_path.exists():
            files = _corpus_files(corpus_path)
            total_files = len(files)
            for file_path in files:
                rel = file_path.name
                ext = file_path.suffix.lower()
                if ext == ".pdf":
                    pages = extract_pdf_page_texts(file_path)
                    for idx, page_text in enumerate(pages, start=1):
                        if page_text is None:
                            diagnostics.append(
                                PageDiagnostic(
                                    source=rel,
                                    page=idx,
                                    char_count=0,
                                    status="extraction_unavailable",
                                    printable_ratio=0.0,
                                    notes="pypdf unavailable for multi-page PDF extraction.",
                                )
                            )
                        else:
                            diagnostics.append(classify_page_text(rel, idx, page_text))
                else:
                    text = file_path.read_text(encoding="utf-8", errors="ignore")
                    raw_pages = text.split("\f") if "\f" in text else [text]
                    for idx, page_text in enumerate(raw_pages, start=1):
                        diagnostics.append(classify_page_text(rel, idx, page_text))

    total_pages = len(diagnostics)
    healthy = sum(1 for d in diagnostics if d.status == "ok")
    empty_scanned = sum(1 for d in diagnostics if d.status == "empty_or_scanned")
    garbled = sum(1 for d in diagnostics if d.status == "garbled_encoding")
    low_density = sum(1 for d in diagnostics if d.status == "low_density")
    unavailable = sum(1 for d in diagnostics if d.status == "extraction_unavailable")
    # Exclude extraction_unavailable pages from the coverage denominator (B10.2)
    evaluable_pages = total_pages - unavailable
    coverage_pct = round(healthy / evaluable_pages, 4) if evaluable_pages > 0 else 1.0

    return CorpusAuditReport(
        corpus_dir=str(corpus_path),
        total_files=total_files,
        total_pages=total_pages,
        healthy_pages=healthy,
        empty_or_scanned_pages=empty_scanned,
        garbled_encoding_pages=garbled,
        low_density_pages=low_density,
        extraction_unavailable_pages=unavailable,
        ingestion_coverage_pct=coverage_pct,
        page_diagnostics=diagnostics,
    )


def compute_effective_recall(
    ingestion_coverage_pct: float,
    context_recall: float | None,
) -> float | None:
    """Legacy corpus-wide heuristic: `ingestion_coverage_pct * context_recall`.

    Prefer `compute_per_question_effective_recall()` for page-level accuracy.
    """
    if context_recall is None:
        return None
    return round(max(0.0, min(1.0, ingestion_coverage_pct)) * max(0.0, min(1.0, context_recall)), 4)


def compute_per_question_effective_recall(
    retrieved_chunks: list[Any],
    case: Any,
    corpus_audit: CorpusAuditReport | None,
    *,
    base_recall: float | None = None,
) -> float | None:
    """Compute page-level per-question Effective Recall (B10.1).

    - `gold_pages`: operates on `(source, page)` pairs. A broken page target counts as
      retrieved ONLY if a retrieved chunk has the exact same `(source, page)`.
    - `gold_sources` alone: whole-file target, counts as broken ONLY if ALL pages of that
      file are non-ok, and counts as retrieved if any chunk from that file was retrieved.
    """
    from rageval.metrics.ir import compute_ir_metrics

    ir = compute_ir_metrics(retrieved_chunks, case)
    q_recall = base_recall if base_recall is not None else ir.get("recall_at_5")
    if q_recall is None:
        return None

    if corpus_audit is None or not corpus_audit.page_diagnostics:
        return round(q_recall, 4)

    broken_pages: set[tuple[str, int]] = {
        (Path(d.source).name.lower(), int(d.page))
        for d in corpus_audit.page_diagnostics
        if d.status != "ok"
    }
    if not broken_pages:
        return round(q_recall, 4)

    pages_by_source: dict[str, list[PageDiagnostic]] = {}
    for d in corpus_audit.page_diagnostics:
        pages_by_source.setdefault(Path(d.source).name.lower(), []).append(d)

    retrieved_page_pairs: set[tuple[str, int]] = {
        (Path(c.source).name.lower(), int(c.page))
        for c in retrieved_chunks
        if getattr(c, "page", None) is not None
    }
    retrieved_sources: set[str] = {Path(c.source).name.lower() for c in retrieved_chunks}

    gold_pages = getattr(case, "gold_pages", None) or []
    if gold_pages:
        targets: list[tuple[str, int | None]] = [
            (Path(str(gp.get("source", ""))).name.lower(), int(gp["page"]) if gp.get("page") is not None else None)
            for gp in gold_pages
        ]
        missed_broken = 0
        for src, pg in targets:
            if pg is not None:
                if (src, pg) in broken_pages and (src, pg) not in retrieved_page_pairs:
                    missed_broken += 1
            else:
                file_diags = pages_by_source.get(src, [])
                all_broken = bool(file_diags) and all(d.status != "ok" for d in file_diags)
                if all_broken and src not in retrieved_sources:
                    missed_broken += 1
        if missed_broken == 0:
            return round(q_recall, 4)
        healthy_or_healed_frac = (len(targets) - missed_broken) / len(targets)
        return round(min(q_recall, healthy_or_healed_frac), 4)

    gold_srcs = [Path(s).name.lower() for s in (getattr(case, "gold_sources", None) or [])]
    if not gold_srcs:
        return round(q_recall, 4)

    missed_broken = 0
    for src in gold_srcs:
        file_diags = pages_by_source.get(src, [])
        all_broken = bool(file_diags) and all(d.status != "ok" for d in file_diags)
        if all_broken and src not in retrieved_sources:
            missed_broken += 1

    if missed_broken == 0:
        return round(q_recall, 4)
    healthy_or_healed_frac = (len(gold_srcs) - missed_broken) / len(gold_srcs)
    return round(min(q_recall, healthy_or_healed_frac), 4)


def create_raster_scanned_pdf(output_path: Path | str, *, width: int = 32, height: int = 16) -> Path:
    """Programmatically generate a valid minimal image-only (raster/scanned) PDF with zero text layer."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    raw_pixels = bytearray()
    for y in range(height):
        for x in range(width):
            raw_pixels.append(220 if (y % 4 == 0 or x % 8 == 0) else 255)
    img_stream = zlib.compress(bytes(raw_pixels))
    content_stream = b"q 400 0 0 200 100 500 cm /Im0 Do Q\n"

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
            f"/Length {len(img_stream)} >>\nstream\n".encode("ascii")
            + img_stream
            + b"\nendstream\nendobj\n"
        ),
        (
            f"5 0 obj\n<< /Length {len(content_stream)} >>\nstream\n".encode("ascii")
            + content_stream
            + b"endstream\nendobj\n"
        ),
    ]

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    out.write_bytes(bytes(pdf))
    return out
