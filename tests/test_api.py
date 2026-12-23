from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.pdf_parser import parse_pdf_to_chunks
from app.retriever import BM25Retriever
from app.sample_paper import ensure_sample_pdf


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "paperpilot"
    assert data["mode"] in ("live_llm", "local_rag_demo")


def test_index_served(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "PaperPilot" in resp.text


def test_sample_pdf_parse_and_bm25(tmp_path: Path) -> None:
    pdf_path = ensure_sample_pdf(tmp_path / "sample.pdf")
    title, pages, word_count, chunks = parse_pdf_to_chunks(pdf_path, "t1", "sample.pdf")
    assert "VerifyRAG" in title
    assert pages == 4
    assert word_count > 200
    assert len(chunks) >= 4

    retriever = BM25Retriever(chunks)
    hits = retriever.search("chunk size overlap 850", top_k=2)
    assert len(hits) == 2
    assert hits[0][0].page == 2


def test_end_to_end_sample_qa_summary_and_eval(client: TestClient) -> None:
    # Load sample paper
    load_resp = client.post("/api/papers/sample")
    assert load_resp.status_code == 200
    meta = load_resp.json()
    paper_id = meta["paper_id"]
    assert meta["pages"] == 4

    # Detail includes chunks
    detail_resp = client.get(f"/api/papers/{paper_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["chunks"]) >= 4

    # Ask question
    ask_resp = client.post(
        f"/api/papers/{paper_id}/ask",
        json={"question": "What citation hit-rate improvement did VerifyRAG achieve?", "top_k": 4},
    )
    assert ask_resp.status_code == 200
    qa = ask_resp.json()
    assert qa["citations"]
    assert qa["trace"]
    assert qa["verification"]["grounded_ratio"] == 1.0
    assert "91.7%" in qa["answer"]

    # Summary
    sum_resp = client.post(f"/api/papers/{paper_id}/summarize", json={"language": "zh"})
    assert sum_resp.status_code == 200
    summary = sum_resp.json()
    assert summary["citations"]
    assert summary["verification"]["passed"] is True

    # History persisted
    hist_resp = client.get(f"/api/papers/{paper_id}/history")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()) >= 2

    # Run benchmark eval
    eval_resp = client.post("/api/eval/run")
    assert eval_resp.status_code == 200
    report = eval_resp.json()
    assert report["total_cases"] == 6
    assert report["page_hit_rate"] >= 0.8
    assert report["avg_grounded_ratio"] == 1.0


def test_upload_rejects_non_pdf(client: TestClient) -> None:
    resp = client.post(
        "/api/papers/upload",
        files={"file": ("notes.txt", io.BytesIO(b"not a pdf"), "text/plain")},
    )
    assert resp.status_code == 400
