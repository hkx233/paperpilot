from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import (
    DEFAULT_SUMMARY_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    run_qa_agent,
    run_summarize_agent,
)
from app.config import get_settings
from app.models import (
    AgentResponse,
    AskRequest,
    EvalReport,
    HistoryItem,
    PaperDetail,
    PaperMeta,
    SummarizeRequest,
)
from app.pdf_parser import parse_pdf_to_chunks
from app.sample_paper import (
    SAMPLE_PAPER_FILENAME,
    SAMPLE_PAPER_ID,
    ensure_sample_pdf,
)
from app.storage import Storage, utc_now_iso
from eval.run_eval import run_benchmark

settings = get_settings()
storage = Storage(settings.db_path)

app = FastAPI(
    title="PaperPilot API",
    description="Multi-agent AI paper reading, citation-grounded Q&A, and evaluation workbench.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ingest_pdf(
    pdf_path: Path,
    paper_id: str,
    original_filename: str,
    is_sample: bool = False,
) -> PaperMeta:
    title, pages, word_count, chunks = parse_pdf_to_chunks(
        pdf_path=pdf_path,
        paper_id=paper_id,
        fallback_filename=original_filename,
    )
    meta = PaperMeta(
        paper_id=paper_id,
        title=title,
        filename=original_filename,
        pages=pages,
        chunk_count=len(chunks),
        word_count=word_count,
        created_at=utc_now_iso(),
        is_sample=is_sample,
    )
    storage.save_paper(meta, chunks)
    return meta


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "paperpilot",
        "mode": "live_llm" if settings.openai_api_key else "local_rag_demo",
        "default_model": settings.openai_model if settings.openai_api_key else "bm25-extractive-v1",
        "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
        "default_summary_prompt": DEFAULT_SUMMARY_PROMPT,
    }


@app.get("/api/papers", response_model=list[PaperMeta])
def list_papers() -> list[PaperMeta]:
    return storage.list_papers()


@app.post("/api/papers/sample", response_model=PaperMeta)
def load_sample_paper() -> PaperMeta:
    existing = storage.get_paper(SAMPLE_PAPER_ID, include_chunks=False)
    if existing:
        return PaperMeta(**existing.model_dump(exclude={"chunks"}))
    sample_path = settings.uploads_dir / SAMPLE_PAPER_FILENAME
    ensure_sample_pdf(sample_path)
    return _ingest_pdf(sample_path, SAMPLE_PAPER_ID, SAMPLE_PAPER_FILENAME, is_sample=True)


@app.post("/api/papers/upload", response_model=PaperMeta)
async def upload_paper(file: UploadFile = File(...)) -> PaperMeta:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    paper_id = f"p-{uuid.uuid4().hex[:10]}"
    safe_name = Path(file.filename).name
    dest = settings.uploads_dir / f"{paper_id}.pdf"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.max_upload_mb} MB limit.",
                    )
                out.write(chunk)
        return _ingest_pdf(dest, paper_id, safe_name, is_sample=False)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=f"Failed to parse PDF: {exc}") from exc


@app.get("/api/papers/{paper_id}", response_model=PaperDetail)
def get_paper(paper_id: str) -> PaperDetail:
    paper = storage.get_paper(paper_id, include_chunks=True)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found.")
    return paper


@app.delete("/api/papers/{paper_id}")
def delete_paper(paper_id: str) -> dict[str, bool]:
    deleted = storage.delete_paper(paper_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Paper not found.")
    pdf_path = settings.uploads_dir / (
        SAMPLE_PAPER_FILENAME if paper_id == SAMPLE_PAPER_ID else f"{paper_id}.pdf"
    )
    if pdf_path.exists():
        pdf_path.unlink(missing_ok=True)
    return {"deleted": True}


@app.post("/api/papers/{paper_id}/ask", response_model=AgentResponse)
async def ask_paper(paper_id: str, req: AskRequest) -> AgentResponse:
    paper = storage.get_paper(paper_id, include_chunks=True)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found.")
    resp = await run_qa_agent(
        paper=paper,
        question=req.question.strip(),
        settings=settings,
        top_k=req.top_k,
        system_prompt=req.system_prompt,
        api_key=req.api_key,
        base_url=req.base_url,
        model=req.model,
    )
    storage.save_qa(resp)
    return resp


@app.post("/api/papers/{paper_id}/summarize", response_model=AgentResponse)
async def summarize_paper(paper_id: str, req: SummarizeRequest) -> AgentResponse:
    paper = storage.get_paper(paper_id, include_chunks=True)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found.")
    resp = await run_summarize_agent(
        paper=paper,
        settings=settings,
        language=req.language,
        system_prompt=req.system_prompt,
        api_key=req.api_key,
        base_url=req.base_url,
        model=req.model,
    )
    storage.save_qa(resp)
    return resp


@app.get("/api/papers/{paper_id}/history", response_model=list[HistoryItem])
def get_paper_history(paper_id: str) -> list[HistoryItem]:
    paper = storage.get_paper(paper_id, include_chunks=False)
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found.")
    return storage.get_history(paper_id)


@app.get("/api/eval/latest", response_model=EvalReport | None)
def get_latest_eval() -> EvalReport | None:
    return storage.get_latest_eval_report()


@app.post("/api/eval/run", response_model=EvalReport)
async def trigger_eval() -> EvalReport:
    sample_path = settings.uploads_dir / SAMPLE_PAPER_FILENAME
    ensure_sample_pdf(sample_path)
    paper = storage.get_paper(SAMPLE_PAPER_ID, include_chunks=True)
    if not paper:
        _ingest_pdf(sample_path, SAMPLE_PAPER_ID, SAMPLE_PAPER_FILENAME, is_sample=True)
        paper = storage.get_paper(SAMPLE_PAPER_ID, include_chunks=True)
    assert paper is not None
    report = await run_benchmark(paper=paper, settings=settings, benchmark_path=settings.eval_dir / "benchmark.json")
    storage.save_eval_report(report)
    return report


app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")
