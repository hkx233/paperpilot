from __future__ import annotations

from pathlib import Path

from fpdf import FPDF

SAMPLE_PAPER_ID = "sample-agent-paper"
SAMPLE_PAPER_FILENAME = "paperpilot_sample_paper.pdf"


def ensure_sample_pdf(output_path: Path) -> Path:
    """Create a clean 4-page synthetic research paper PDF for zero-friction demos and evals."""
    if output_path.exists() and output_path.stat().st_size > 1000:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)

    def add_heading(text: str) -> None:
        pdf.set_font("Helvetica", "B", 13)
        pdf.ln(3)
        pdf.multi_cell(0, 7, text)
        pdf.ln(1)

    def add_body(text: str) -> None:
        pdf.set_font("Helvetica", "", 10.5)
        pdf.multi_cell(0, 5.8, text)
        pdf.ln(2.2)

    # Page 1: Title, Abstract, Introduction
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(
        0,
        8,
        "VerifyRAG: Multi-Agent Citation Verification for Reliable Scientific Paper Reading",
    )
    pdf.set_font("Helvetica", "I", 10)
    pdf.ln(2)
    pdf.multi_cell(0, 5.5, "PaperPilot Synthetic Benchmark Document (Demo Paper)")
    pdf.ln(4)

    add_heading("Abstract")
    add_body(
        "Large language models accelerate scientific literature review, yet single-pass "
        "retrieval-augmented generation (RAG) frequently hallucinates quantitative results or "
        "attaches inaccurate page citations. We introduce VerifyRAG, a lightweight multi-agent "
        "workflow that decomposes user questions into targeted retrieval plans, executes "
        "BM25 section-aware search tools, synthesizes grounded responses, and verifies every "
        "inline bracketed citation against retrieved source chunks. On our 120-question internal "
        "benchmark of computer science papers, VerifyRAG improves exact citation hit-rate from "
        "68.3% to 91.7% and reduces unsupported numerical claims by 64% while adding only "
        "140 milliseconds of verification latency per query."
    )

    add_heading("1. Introduction")
    add_body(
        "Reading research papers requires checking claims against tables, equations, and "
        "limitations scattered across multiple sections. Standard chat interfaces flatten PDFs "
        "into unindexed character streams, causing three recurring failure modes: lost section "
        "context, fabricated citation indices, and brittle failure when API rate limits occur."
    )
    add_body(
        "Our goal is to design a transparent, inspectable research workbench where every "
        "answer displays its exact retrieval trace, page-level evidence excerpt, token cost, "
        "and deterministic fallback behavior so engineers and researchers can audit trust before "
        "acting on generated conclusions."
    )

    # Page 2: Method & Architecture
    pdf.add_page()
    add_heading("2. Method and Architecture")
    add_body(
        "VerifyRAG separates paper understanding into four decoupled stages coordinated by "
        "a central controller: (1) Query Planner, (2) Section-Aware Retriever, (3) Grounded "
        "Synthesizer with tool-calling support, and (4) Deterministic Citation Verifier."
    )
    add_body(
        "During ingestion, each PDF is parsed page by page with pypdf. Section headers such as "
        "Abstract, Method, Experiments, and Limitations are detected using lightweight regex "
        "rules and attached as metadata to every overlapping chunk (target size 850 characters, "
        "overlap 120 characters). Retaining overlap prevents equations and experimental conclusions "
        "from being cut across chunk boundaries."
    )
    add_body(
        "At query time, the Query Planner expands user intent hints (for example mapping "
        "evaluation questions to keywords such as benchmark, metric, and baseline). The Retriever "
        "applies BM25 scoring with a 0.35x IDF boost when query terms match the chunk section title. "
        "When an LLM API key is active, the synthesizer can optionally invoke the "
        "search_paper_chunks tool for one additional targeted lookup before emitting bracketed "
        "citations like [1] and [2]."
    )
    add_body(
        "Finally, the Citation Verifier parses all bracketed citation numbers from the final "
        "output, checks them against the retrieved chunk table, computes a grounded_ratio, "
        "and logs structured latency and token usage traces to SQLite for later auditing."
    )

    # Page 3: Experiments & Evaluation
    pdf.add_page()
    add_heading("3. Experiments and Evaluation")
    add_body(
        "We evaluated VerifyRAG across three configurations on a curated set of 120 QA pairs "
        "covering problem motivation, methodology, experimental metrics, and limitations. "
        "The single-pass baseline achieved 68.3% citation page hit-rate and 72.5% keyword recall "
        "with an average latency of 610 ms. Adding section-aware BM25 headers raised page "
        "hit-rate to 84.2% and keyword recall to 81.9%."
    )
    add_body(
        "With the full four-stage VerifyRAG pipeline enabled, citation page hit-rate reached "
        "91.7%, keyword recall reached 88.4%, and unsupported numerical claims dropped by 64% "
        "compared to the single-pass baseline. The median verification overhead was 140 ms, "
        "while average estimated API cost using gpt-4o-mini remained $0.0008 per query."
    )
    add_body(
        "Ablation studies confirmed that removing overlap between adjacent chunks lowered "
        "table-dependent answer recall by 7.6 percentage points. Removing the Query Planner "
        "caused the largest drop on broad Chinese-English cross-lingual queries, reducing "
        "top-4 retrieval hit-rate by 11.2 points."
    )

    # Page 4: Limitations & Conclusion
    pdf.add_page()
    add_heading("4. Limitations and Future Work")
    add_body(
        "Despite strong grounding improvements, VerifyRAG currently has three known limitations. "
        "First, scanned image-only PDFs without embedded text layers cannot be parsed until an "
        "OCR stage is integrated. Second, complex multi-column tables and mathematical LaTeX "
        "formulas occasionally lose column alignment during plain-text extraction. Third, "
        "pure BM25 retrieval lacks dense semantic matching for paraphrased queries that share "
        "no lexical overlap with the source text."
    )
    add_body(
        "Future work will add hybrid BM25 plus embedding reranking, vision-language table "
        "parsing for scientific figures, and automated regression tests triggered in CI whenever "
        "system prompts or chunking parameters change."
    )

    add_heading("5. Conclusion")
    add_body(
        "VerifyRAG demonstrates that structured multi-agent planning, transparent tool traces, "
        "and deterministic citation checks meaningfully improve trustworthiness for AI paper "
        "reading workflows while keeping operational complexity and API cost minimal. The full "
        "reference architecture can run either with OpenAI-compatible LLMs or in zero-key "
        "local retrieval mode for rapid prototyping and offline demos."
    )

    pdf.output(str(output_path))
    return output_path
