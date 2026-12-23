from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.models import (
    AgentResponse,
    Citation,
    EvalReport,
    HistoryItem,
    PaperChunk,
    PaperDetail,
    PaperMeta,
    TraceStep,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    paper_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    pages INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    word_count INTEGER NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    paper_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS qa_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    model TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    verification_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS eval_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );
                """
            )

    def save_paper(self, meta: PaperMeta, chunks: list[PaperChunk]) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO papers
                    (paper_id, title, filename, pages, chunk_count, word_count, is_sample, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    meta.paper_id,
                    meta.title,
                    meta.filename,
                    meta.pages,
                    meta.chunk_count,
                    meta.word_count,
                    1 if meta.is_sample else 0,
                    meta.created_at,
                ),
            )
            conn.execute("DELETE FROM chunks WHERE paper_id = ?", (meta.paper_id,))
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, paper_id, page, section, text, char_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (c.chunk_id, c.paper_id, c.page, c.section, c.text, c.char_count)
                    for c in chunks
                ],
            )

    def list_papers(self) -> list[PaperMeta]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM papers ORDER BY created_at DESC"
            ).fetchall()
        return [
            PaperMeta(
                paper_id=r["paper_id"],
                title=r["title"],
                filename=r["filename"],
                pages=r["pages"],
                chunk_count=r["chunk_count"],
                word_count=r["word_count"],
                is_sample=bool(r["is_sample"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def get_paper(self, paper_id: str, include_chunks: bool = True) -> PaperDetail | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
            ).fetchone()
            if not row:
                return None
            chunks: list[PaperChunk] = []
            if include_chunks:
                chunk_rows = conn.execute(
                    "SELECT * FROM chunks WHERE paper_id = ? ORDER BY page ASC, rowid ASC",
                    (paper_id,),
                ).fetchall()
                chunks = [
                    PaperChunk(
                        chunk_id=cr["chunk_id"],
                        paper_id=cr["paper_id"],
                        page=cr["page"],
                        section=cr["section"],
                        text=cr["text"],
                        char_count=cr["char_count"],
                    )
                    for cr in chunk_rows
                ]
        return PaperDetail(
            paper_id=row["paper_id"],
            title=row["title"],
            filename=row["filename"],
            pages=row["pages"],
            chunk_count=row["chunk_count"],
            word_count=row["word_count"],
            is_sample=bool(row["is_sample"]),
            created_at=row["created_at"],
            chunks=chunks,
        )

    def delete_paper(self, paper_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
            return cur.rowcount > 0

    def save_qa(self, resp: AgentResponse) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO qa_history
                    (paper_id, question, mode, model, answer, citations_json, trace_json, verification_json, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resp.paper_id,
                    resp.question,
                    resp.mode,
                    resp.model,
                    resp.answer,
                    json.dumps([c.model_dump() for c in resp.citations], ensure_ascii=False),
                    json.dumps([t.model_dump() for t in resp.trace], ensure_ascii=False),
                    json.dumps(resp.verification, ensure_ascii=False),
                    json.dumps(resp.metrics, ensure_ascii=False),
                    resp.created_at,
                ),
            )
            return int(cur.lastrowid)

    def get_history(self, paper_id: str, limit: int = 30) -> list[HistoryItem]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM qa_history
                WHERE paper_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (paper_id, limit),
            ).fetchall()
        items: list[HistoryItem] = []
        for r in rows:
            items.append(
                HistoryItem(
                    id=r["id"],
                    paper_id=r["paper_id"],
                    question=r["question"],
                    mode=r["mode"],
                    model=r["model"],
                    answer=r["answer"],
                    citations=[Citation(**c) for c in json.loads(r["citations_json"])],
                    trace=[TraceStep(**t) for t in json.loads(r["trace_json"])],
                    verification=json.loads(r["verification_json"]),
                    metrics=json.loads(r["metrics_json"]),
                    created_at=r["created_at"],
                )
            )
        return items

    def save_eval_report(self, report: EvalReport) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_runs (run_id, timestamp, report_json) VALUES (?, ?, ?)",
                (report.run_id, report.timestamp, report.model_dump_json()),
            )

    def get_latest_eval_report(self) -> EvalReport | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT report_json FROM eval_runs ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return EvalReport.model_validate_json(row["report_json"])
