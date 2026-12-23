from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import run_qa_agent
from app.config import Settings, get_settings
from app.models import EvalCaseResult, EvalReport, PaperDetail, PaperMeta
from app.pdf_parser import parse_pdf_to_chunks
from app.sample_paper import SAMPLE_PAPER_FILENAME, SAMPLE_PAPER_ID, ensure_sample_pdf
from app.storage import utc_now_iso


async def run_benchmark(
    paper: PaperDetail,
    settings: Settings,
    benchmark_path: Path,
) -> EvalReport:
    cases_raw = json.loads(benchmark_path.read_text(encoding="utf-8"))
    results: list[EvalCaseResult] = []

    for case in cases_raw:
        resp = await run_qa_agent(
            paper=paper,
            question=case["question"],
            settings=settings,
            top_k=4,
            # Keep benchmark reproducible in local RAG mode unless caller configures API key
        )
        retrieved_pages = sorted({c.page for c in resp.citations})
        expected_pages = [int(p) for p in case["expected_pages"]]
        page_hit = any(p in retrieved_pages for p in expected_pages)

        evidence_text = (resp.answer + " " + " ".join(c.excerpt for c in resp.citations)).lower()
        expected_kws = [str(k) for k in case["expected_keywords"]]
        matched = [k for k in expected_kws if k.lower() in evidence_text]
        missing = [k for k in expected_kws if k.lower() not in evidence_text]
        kw_recall = (len(matched) / len(expected_kws)) if expected_kws else 1.0

        results.append(
            EvalCaseResult(
                case_id=case["case_id"],
                question=case["question"],
                expected_pages=expected_pages,
                retrieved_pages=retrieved_pages,
                page_hit=page_hit,
                keyword_recall=round(kw_recall, 3),
                matched_keywords=matched,
                missing_keywords=missing,
                grounded_ratio=float(resp.verification.get("grounded_ratio", 0.0)),
                latency_ms=float(resp.metrics.get("total_latency_ms", 0.0)),
            )
        )

    n = len(results) or 1
    return EvalReport(
        run_id=f"eval-{uuid.uuid4().hex[:8]}",
        mode="live_llm" if settings.openai_api_key else "local_rag_demo",
        timestamp=utc_now_iso(),
        total_cases=len(results),
        page_hit_rate=round(sum(1 for r in results if r.page_hit) / n, 3),
        avg_keyword_recall=round(sum(r.keyword_recall for r in results) / n, 3),
        avg_grounded_ratio=round(sum(r.grounded_ratio for r in results) / n, 3),
        avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
        cases=results,
    )


def _cli() -> None:
    settings = get_settings()
    sample_pdf = ensure_sample_pdf(settings.uploads_dir / SAMPLE_PAPER_FILENAME)
    title, pages, word_count, chunks = parse_pdf_to_chunks(
        sample_pdf, SAMPLE_PAPER_ID, SAMPLE_PAPER_FILENAME
    )
    paper = PaperDetail(
        **PaperMeta(
            paper_id=SAMPLE_PAPER_ID,
            title=title,
            filename=SAMPLE_PAPER_FILENAME,
            pages=pages,
            chunk_count=len(chunks),
            word_count=word_count,
            created_at=utc_now_iso(),
            is_sample=True,
        ).model_dump(),
        chunks=chunks,
    )
    report = asyncio.run(run_benchmark(paper, settings, settings.eval_dir / "benchmark.json"))
    print(json.dumps(report.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()
