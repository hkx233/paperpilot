from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PaperChunk(BaseModel):
    chunk_id: str
    paper_id: str
    page: int
    section: str
    text: str
    char_count: int


class PaperMeta(BaseModel):
    paper_id: str
    title: str
    filename: str
    pages: int
    chunk_count: int
    word_count: int
    created_at: str
    is_sample: bool = False


class PaperDetail(PaperMeta):
    chunks: list[PaperChunk] = Field(default_factory=list)


class Citation(BaseModel):
    citation_id: int
    chunk_id: str
    page: int
    section: str
    score: float
    excerpt: str


class TraceStep(BaseModel):
    step: str
    tool: str
    status: Literal["ok", "fallback", "error"]
    latency_ms: float
    detail: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500)
    top_k: int = Field(default=4, ge=1, le=8)
    system_prompt: str | None = Field(default=None, max_length=2500)
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None


class SummarizeRequest(BaseModel):
    language: Literal["zh", "en"] = "zh"
    system_prompt: str | None = Field(default=None, max_length=2500)
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None


class AgentResponse(BaseModel):
    paper_id: str
    question: str
    mode: Literal["live_llm", "local_rag_demo"]
    model: str
    answer: str
    citations: list[Citation]
    trace: list[TraceStep]
    verification: dict[str, Any]
    metrics: dict[str, Any]
    created_at: str


class HistoryItem(BaseModel):
    id: int
    paper_id: str
    question: str
    mode: str
    model: str
    answer: str
    citations: list[Citation]
    trace: list[TraceStep]
    verification: dict[str, Any]
    metrics: dict[str, Any]
    created_at: str


class EvalCaseResult(BaseModel):
    case_id: str
    question: str
    expected_pages: list[int]
    retrieved_pages: list[int]
    page_hit: bool
    keyword_recall: float
    matched_keywords: list[str]
    missing_keywords: list[str]
    grounded_ratio: float
    latency_ms: float


class EvalReport(BaseModel):
    run_id: str
    mode: str
    timestamp: str
    total_cases: int
    page_hit_rate: float
    avg_keyword_recall: float
    avg_grounded_ratio: float
    avg_latency_ms: float
    cases: list[EvalCaseResult]
