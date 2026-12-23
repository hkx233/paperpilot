from __future__ import annotations

import json
import re
import time
from typing import Any

from app.config import Settings
from app.llm_client import OpenAICompatibleClient
from app.models import AgentResponse, Citation, PaperChunk, PaperDetail, TraceStep
from app.retriever import BM25Retriever, tokenize
from app.storage import utc_now_iso

DEFAULT_SYSTEM_PROMPT = (
    "You are PaperPilot, a rigorous research assistant. Answer strictly using the "
    "provided paper excerpts. Cite every key claim inline using bracketed numbers "
    "such as [1], [2]. If the paper does not contain the answer, state that clearly. "
    "Reply in the same language as the user's question."
)

DEFAULT_SUMMARY_PROMPT = (
    "You are PaperPilot, a research paper analyst. Produce a crisp structured summary "
    "covering: (1) Core Problem, (2) Proposed Method, (3) Key Experiments & Metrics, "
    "(4) Limitations, and (5) Practical Takeaways. Cite evidence inline using [1], [2], etc."
)

_SEARCH_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "search_paper_chunks",
            "description": "Retrieve the most relevant passages from the uploaded paper PDF using BM25 search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Focused search query keywords"},
                    "top_k": {"type": "integer", "description": "Number of passages to fetch (1-6)", "default": 4},
                },
                "required": ["query"],
            },
        },
    }
]

_INTENT_EXPANSIONS: list[tuple[tuple[str, ...], str]] = [
    (("方法", "架构", "框架", "怎么做", "method", "architecture", "pipeline"), "method architecture framework workflow"),
    (("实验", "指标", "结果", "对比", "提升", "数据集", "experiment", "result", "metric", "benchmark", "dataset"), "experiment benchmark metric accuracy baseline table"),
    (("局限", "缺点", "不足", "未来", "limitation", "weakness", "future", "failure"), "limitation weakness future work failure"),
    (("问题", "背景", "动机", "研究", "problem", "motivation", "goal"), "abstract introduction problem motivation"),
    (("结论", "总结", "贡献", "conclusion", "contribution", "summary"), "conclusion contribution summary"),
]


def _plan_search_query(question: str) -> tuple[str, list[str]]:
    q_lower = question.lower()
    expansions: list[str] = []
    for triggers, boost in _INTENT_EXPANSIONS:
        if any(t in q_lower for t in triggers):
            expansions.append(boost)
    expanded = f"{question} {' '.join(expansions)}".strip()
    return expanded, expansions


def _make_excerpt(text: str, query: str, max_len: int = 240) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    q_tokens = set(tokenize(query))
    sentences = re.split(r"(?<=[.!?。！？])\s+", clean)
    best_sent = sentences[0]
    best_score = -1
    for sent in sentences:
        s_tokens = set(tokenize(sent))
        overlap = len(q_tokens & s_tokens)
        if overlap > best_score:
            best_score = overlap
            best_sent = sent
    if len(best_sent) <= max_len:
        return best_sent
    return best_sent[: max_len - 3].rstrip() + "..."


def _build_citations(results: list[tuple[PaperChunk, float]], query: str) -> list[Citation]:
    citations: list[Citation] = []
    for idx, (chunk, score) in enumerate(results, start=1):
        citations.append(
            Citation(
                citation_id=idx,
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                section=chunk.section,
                score=score,
                excerpt=_make_excerpt(chunk.text, query),
            )
        )
    return citations


def _verify_citations(answer: str, citations: list[Citation]) -> dict[str, Any]:
    cited_ids = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
    valid_ids = {c.citation_id for c in citations}
    valid_cited = [cid for cid in cited_ids if cid in valid_ids]
    invalid_cited = [cid for cid in cited_ids if cid not in valid_ids]
    grounded_ratio = (len(valid_cited) / len(cited_ids)) if cited_ids else 0.0
    return {
        "cited_ids": cited_ids,
        "valid_cited_ids": valid_cited,
        "invalid_cited_ids": invalid_cited,
        "total_available": len(citations),
        "grounded_ratio": round(grounded_ratio, 3),
        "passed": len(valid_cited) > 0 and len(invalid_cited) == 0,
    }


def _synthesize_local_answer(question: str, citations: list[Citation], chunks: list[PaperChunk]) -> str:
    """Transparent extractive synthesis used when no external LLM API key is configured."""
    if not citations:
        return "No relevant text segments were found in this paper for your question."

    q_tokens = set(tokenize(question))
    ranked_sentences: list[tuple[float, int, str, str]] = []
    chunk_by_id = {c.chunk_id: c for c in chunks}

    for cit in citations:
        chunk = chunk_by_id.get(cit.chunk_id)
        if not chunk:
            continue
        raw_clean = re.sub(r"\s+", " ", chunk.text).strip()
        for sent in re.split(r"(?<=[.!?。！？])\s+", raw_clean):
            s = sent.strip()
            if len(s) < 25:
                continue
            s_tokens = set(tokenize(s))
            overlap = len(q_tokens & s_tokens)
            # Slight bonus for informative digits/metrics in paper QA
            metric_bonus = 0.6 if re.search(r"\b\d+(?:\.\d+)?%?\b", s) else 0.0
            score = overlap * 2.0 + cit.score * 0.25 + metric_bonus
            ranked_sentences.append((score, cit.citation_id, cit.section, s))

    ranked_sentences.sort(key=lambda x: x[0], reverse=True)
    selected: list[tuple[int, str, str]] = []
    seen_texts: set[str] = set()
    for _, cid, section, sent in ranked_sentences:
        norm = sent.lower()[:80]
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        selected.append((cid, section, sent))
        if len(selected) >= 4:
            break

    if not selected:
        selected = [(c.citation_id, c.section, c.excerpt) for c in citations[:3]]

    lines = [
        "> **Local RAG Demo Mode**（未配置 API Key，以下为真实 BM25 检索 + 原文句级抽取结果；配置 OpenAI / DeepSeek Key 后可切换至大模型深度综合 + Function Calling。）",
        "",
        "根据论文相关段落检索，核心证据如下：",
        "",
    ]
    for cid, section, sent in selected:
        lines.append(f"- {sent} [{cid}]（*{section}*）")

    lines.append("")
    pages = sorted({c.page for c in citations})
    lines.append(f"相关证据位于第 **{', '.join(str(p) for p in pages)}** 页，点击右侧引用卡片可核对原文摘录。")
    return "\n".join(lines)


def _synthesize_local_summary(paper: PaperDetail, language: str = "zh") -> tuple[str, list[Citation]]:
    buckets = [
        ("核心问题 / Core Problem" if language == "zh" else "Core Problem", ("abstract", "introduction", "problem", "motivation")),
        ("方法与架构 / Method" if language == "zh" else "Proposed Method", ("method", "architecture", "system", "approach")),
        ("实验与指标 / Experiments" if language == "zh" else "Experiments & Metrics", ("experiment", "result", "evaluation", "table", "benchmark")),
        ("局限与未来方向 / Limitations" if language == "zh" else "Limitations & Future Work", ("limitation", "discussion", "future", "conclusion")),
    ]
    citations: list[Citation] = []
    used_ids: set[str] = set()
    sections_md: list[str] = []

    if language == "zh":
        sections_md.append(
            "> **Local RAG Demo Mode**（未配置 API Key，基于论文章节切分与关键词定位自动生成的结构化导读；配置 API Key 后由大模型生成深度总结。）"
        )
    else:
        sections_md.append(
            "> **Local RAG Demo Mode** (No API key configured; structured digest built from real section-aware PDF chunks.)"
        )
    sections_md.append("")
    sections_md.append(f"### {paper.title}")
    sections_md.append("")

    for heading, keywords in buckets:
        matched: PaperChunk | None = None
        for ch in paper.chunks:
            if ch.chunk_id in used_ids:
                continue
            low = ch.section.lower()
            if any(k in low for k in keywords):
                matched = ch
                break
        if matched is None:
            for ch in paper.chunks:
                if ch.chunk_id not in used_ids:
                    matched = ch
                    break
        if matched is None:
            continue
        used_ids.add(matched.chunk_id)
        cid = len(citations) + 1
        excerpt = _make_excerpt(matched.text, " ".join(keywords), max_len=320)
        citations.append(
            Citation(
                citation_id=cid,
                chunk_id=matched.chunk_id,
                page=matched.page,
                section=matched.section,
                score=1.0,
                excerpt=excerpt,
            )
        )
        sections_md.append(f"**{heading}**")
        sections_md.append(f"{excerpt} [{cid}]（p.{matched.page}）")
        sections_md.append("")

    return "\n".join(sections_md).strip(), citations


def _resolve_llm_config(
    settings: Settings,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> tuple[str, str, str]:
    eff_key = (api_key or settings.openai_api_key or "").strip()
    eff_base = (base_url or settings.openai_base_url or "https://api.openai.com/v1").strip().rstrip("/")
    eff_model = (model or settings.openai_model or "gpt-4o-mini").strip()
    return eff_key, eff_base, eff_model


async def run_qa_agent(
    paper: PaperDetail,
    question: str,
    settings: Settings,
    top_k: int = 4,
    system_prompt: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> AgentResponse:
    total_start = time.perf_counter()
    trace: list[TraceStep] = []

    # Step 1: Query planning & intent expansion
    t0 = time.perf_counter()
    expanded_query, expansions = _plan_search_query(question)
    trace.append(
        TraceStep(
            step="1. Plan Query",
            tool="query_planner",
            status="ok",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            detail=f"Expanded with {len(expansions)} intent hint(s)" if expansions else "Direct query search",
            metadata={"expanded_query": expanded_query[:180], "intent_hints": expansions},
        )
    )

    # Step 2: BM25 retrieval over paper chunks
    t0 = time.perf_counter()
    retriever = BM25Retriever(paper.chunks)
    hits = retriever.search(expanded_query, top_k=top_k)
    citations = _build_citations(hits, expanded_query)
    trace.append(
        TraceStep(
            step="2. Retrieve Evidence",
            tool="bm25_search",
            status="ok",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            detail=f"Fetched {len(citations)} chunk(s) from pages {sorted({c.page for c in citations})}",
            metadata={"chunk_ids": [c.chunk_id for c in citations]},
        )
    )

    eff_key, eff_base, eff_model = _resolve_llm_config(settings, api_key, base_url, model)
    prompt_tokens = 0
    completion_tokens = 0
    est_cost = 0.0
    mode = "local_rag_demo"
    used_model = "bm25-extractive-v1"
    answer = ""

    # Step 3: Answer synthesis (Live LLM with Function Calling vs Local Demo fallback)
    if eff_key:
        client = OpenAICompatibleClient(
            api_key=eff_key,
            base_url=eff_base,
            model=eff_model,
            price_input_per_m=settings.price_input_per_m,
            price_output_per_m=settings.price_output_per_m,
        )
        chunk_by_id = {c.chunk_id: c for c in paper.chunks}
        context_block = "\n\n".join(
            f"[{c.citation_id}] (Page {c.page}, Section: {c.section})\n{chunk_by_id[c.chunk_id].text}"
            for c in citations
            if c.chunk_id in chunk_by_id
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()},
            {
                "role": "user",
                "content": (
                    f"Paper Title: {paper.title}\n\n"
                    f"Retrieved Excerpts:\n{context_block}\n\n"
                    f"Question: {question}\n\n"
                    "If you need additional evidence from another section, call `search_paper_chunks` first."
                ),
            },
        ]
        try:
            t0 = time.perf_counter()
            first = await client.chat(messages, tools=_SEARCH_TOOL_SCHEMA, temperature=0.2)
            prompt_tokens += first.prompt_tokens
            completion_tokens += first.completion_tokens
            est_cost += first.estimated_cost_usd
            used_model = first.model
            mode = "live_llm"

            if first.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": first.content or None,
                        "tool_calls": first.tool_calls,
                    }
                )
                extra_count = 0
                for tc in first.tool_calls[:2]:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    sub_q = str(args.get("query") or question)
                    sub_k = max(1, min(6, int(args.get("top_k", 3))))
                    sub_hits = retriever.search(sub_q, top_k=sub_k)
                    existing_ids = {c.chunk_id for c in citations}
                    added: list[dict[str, Any]] = []
                    for ch, sc in sub_hits:
                        if ch.chunk_id not in existing_ids:
                            cid = len(citations) + 1
                            new_cit = Citation(
                                citation_id=cid,
                                chunk_id=ch.chunk_id,
                                page=ch.page,
                                section=ch.section,
                                score=sc,
                                excerpt=_make_excerpt(ch.text, sub_q),
                            )
                            citations.append(new_cit)
                            existing_ids.add(ch.chunk_id)
                            extra_count += 1
                            added.append({"citation_id": cid, "page": ch.page, "section": ch.section, "text": ch.text})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", "call_0"),
                            "content": json.dumps({"added_chunks": added}, ensure_ascii=False),
                        }
                    )
                trace.append(
                    TraceStep(
                        step="3a. Tool Call",
                        tool="search_paper_chunks",
                        status="ok",
                        latency_ms=first.latency_ms,
                        detail=f"Model requested {len(first.tool_calls)} extra search call(s), added {extra_count} chunk(s)",
                    )
                )
                second = await client.chat(messages, tools=None, temperature=0.2)
                prompt_tokens += second.prompt_tokens
                completion_tokens += second.completion_tokens
                est_cost += second.estimated_cost_usd
                answer = second.content
                synth_latency = second.latency_ms
            else:
                answer = first.content
                synth_latency = first.latency_ms

            trace.append(
                TraceStep(
                    step="3. Generate Answer",
                    tool=f"llm:{used_model}",
                    status="ok",
                    latency_ms=synth_latency,
                    detail=f"Tokens: {prompt_tokens} in / {completion_tokens} out",
                    metadata={"base_url": eff_base},
                )
            )
        except Exception as exc:
            mode = "local_rag_demo"
            used_model = "bm25-extractive-fallback"
            answer = _synthesize_local_answer(question, citations, paper.chunks)
            trace.append(
                TraceStep(
                    step="3. Generate Answer",
                    tool="llm_fallback",
                    status="fallback",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"LLM call failed; gracefully fell back to Local RAG ({exc})",
                )
            )
    else:
        t0 = time.perf_counter()
        answer = _synthesize_local_answer(question, citations, paper.chunks)
        trace.append(
            TraceStep(
                step="3. Generate Answer",
                tool="extractive_synthesizer",
                status="ok",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail="No API key set — produced citation-grounded Local RAG answer",
            )
        )

    # Step 4: Citation verification
    t0 = time.perf_counter()
    verification = _verify_citations(answer, citations)
    trace.append(
        TraceStep(
            step="4. Verify Citations",
            tool="citation_verifier",
            status="ok" if verification["passed"] else "fallback",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            detail=(
                f"Valid citations: {len(verification['valid_cited_ids'])}, "
                f"invalid: {len(verification['invalid_cited_ids'])}, "
                f"grounded ratio: {verification['grounded_ratio']:.0%}"
            ),
            metadata=verification,
        )
    )

    total_latency_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    return AgentResponse(
        paper_id=paper.paper_id,
        question=question,
        mode=mode,  # type: ignore[arg-type]
        model=used_model,
        answer=answer,
        citations=citations,
        trace=trace,
        verification=verification,
        metrics={
            "total_latency_ms": total_latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": round(est_cost, 6),
        },
        created_at=utc_now_iso(),
    )


async def run_summarize_agent(
    paper: PaperDetail,
    settings: Settings,
    language: str = "zh",
    system_prompt: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> AgentResponse:
    total_start = time.perf_counter()
    trace: list[TraceStep] = []
    eff_key, eff_base, eff_model = _resolve_llm_config(settings, api_key, base_url, model)

    mode = "local_rag_demo"
    used_model = "section-digest-v1"
    prompt_tokens = 0
    completion_tokens = 0
    est_cost = 0.0

    # Select up to 8 representative chunks spread across the paper
    selected_chunks = paper.chunks[:8] if len(paper.chunks) <= 8 else [
        paper.chunks[int(i * (len(paper.chunks) - 1) / 7)] for i in range(8)
    ]
    citations = [
        Citation(
            citation_id=idx,
            chunk_id=ch.chunk_id,
            page=ch.page,
            section=ch.section,
            score=1.0,
            excerpt=_make_excerpt(ch.text, ch.section, max_len=240),
        )
        for idx, ch in enumerate(selected_chunks, start=1)
    ]
    trace.append(
        TraceStep(
            step="1. Sample Sections",
            tool="section_sampler",
            status="ok",
            latency_ms=1.0,
            detail=f"Selected {len(citations)} representative chunk(s) across {paper.pages} page(s)",
        )
    )

    if eff_key:
        client = OpenAICompatibleClient(
            api_key=eff_key,
            base_url=eff_base,
            model=eff_model,
            price_input_per_m=settings.price_input_per_m,
            price_output_per_m=settings.price_output_per_m,
        )
        lang_hint = "Write the summary in Simplified Chinese." if language == "zh" else "Write the summary in English."
        ctx = "\n\n".join(
            f"[{idx}] (Page {ch.page}, Section: {ch.section})\n{ch.text}"
            for idx, ch in enumerate(selected_chunks, start=1)
        )
        t0 = time.perf_counter()
        try:
            res = await client.chat(
                [
                    {"role": "system", "content": f"{(system_prompt or DEFAULT_SUMMARY_PROMPT).strip()} {lang_hint}"},
                    {"role": "user", "content": f"Paper: {paper.title}\n\nExcerpts:\n{ctx}"},
                ],
                temperature=0.2,
            )
            answer = res.content
            mode = "live_llm"
            used_model = res.model
            prompt_tokens = res.prompt_tokens
            completion_tokens = res.completion_tokens
            est_cost = res.estimated_cost_usd
            trace.append(
                TraceStep(
                    step="2. Synthesize Summary",
                    tool=f"llm:{used_model}",
                    status="ok",
                    latency_ms=res.latency_ms,
                    detail=f"Tokens: {prompt_tokens} in / {completion_tokens} out",
                )
            )
        except Exception as exc:
            answer, citations = _synthesize_local_summary(paper, language=language)
            used_model = "section-digest-fallback"
            trace.append(
                TraceStep(
                    step="2. Synthesize Summary",
                    tool="summary_fallback",
                    status="fallback",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    detail=f"LLM failed; fell back to section digest ({exc})",
                )
            )
    else:
        t0 = time.perf_counter()
        answer, citations = _synthesize_local_summary(paper, language=language)
        trace.append(
            TraceStep(
                step="2. Synthesize Summary",
                tool="section_digest",
                status="ok",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                detail="Built structured summary from parsed paper sections",
            )
        )

    verification = _verify_citations(answer, citations)
    trace.append(
        TraceStep(
            step="3. Verify Citations",
            tool="citation_verifier",
            status="ok" if verification["passed"] else "fallback",
            latency_ms=0.5,
            detail=f"Grounded ratio: {verification['grounded_ratio']:.0%}",
            metadata=verification,
        )
    )

    return AgentResponse(
        paper_id=paper.paper_id,
        question="[Structured Paper Summary]" if language == "en" else "[结构化论文精读总结]",
        mode=mode,  # type: ignore[arg-type]
        model=used_model,
        answer=answer,
        citations=citations,
        trace=trace,
        verification=verification,
        metrics={
            "total_latency_ms": round((time.perf_counter() - total_start) * 1000.0, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "estimated_cost_usd": round(est_cost, 6),
        },
        created_at=utc_now_iso(),
    )
