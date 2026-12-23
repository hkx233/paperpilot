(() => {
  const state = {
    papers: [],
    activePaperId: null,
    activePaper: null,
    defaultPrompt: "",
    serverMode: "local_rag_demo",
    config: {
      apiKey: sessionStorage.getItem("pp_api_key") || "",
      baseUrl: sessionStorage.getItem("pp_base_url") || "https://api.openai.com/v1",
      model: sessionStorage.getItem("pp_model") || "gpt-4o-mini",
      systemPrompt: sessionStorage.getItem("pp_system_prompt") || "",
    },
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, ms = 2600) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), ms);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdownLite(text) {
    const lines = String(text || "").split("\n");
    const html = [];
    let inList = false;

    const inline = (s) =>
      escapeHtml(s)
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*(.+?)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(
          /\[(\d+)\]/g,
          '<button type="button" class="cite-pill" data-cid="$1">[$1]</button>'
        );

    for (const raw of lines) {
      const line = raw.trim();
      if (!line) {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        continue;
      }
      if (line.startsWith("> ")) {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        html.push(`<blockquote>${inline(line.slice(2))}</blockquote>`);
      } else if (line.startsWith("### ")) {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        html.push(`<h3>${inline(line.slice(4))}</h3>`);
      } else if (line.startsWith("- ") || line.startsWith("* ")) {
        if (!inList) {
          html.push("<ul>");
          inList = true;
        }
        html.push(`<li>${inline(line.slice(2))}</li>`);
      } else {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        html.push(`<p>${inline(line)}</p>`);
      }
    }
    if (inList) html.push("</ul>");
    return html.join("");
  }

  function updateModeBadge() {
    const badge = $("modeBadge");
    const isLive = Boolean(state.config.apiKey.trim()) || state.serverMode === "live_llm";
    badge.textContent = isLive ? "LIVE LLM + TOOLS" : "LOCAL RAG DEMO";
    badge.className = `mode-badge ${isLive ? "live" : "demo"}`;
  }

  async function api(url, opts = {}) {
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let detail = `${resp.status} ${resp.statusText}`;
      try {
        const data = await resp.json();
        detail = data.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return resp.json();
  }

  function renderPaperList() {
    const list = $("paperList");
    if (!state.papers.length) {
      list.innerHTML = '<div class="empty-hint">暂无论文，点击上方上传或加载示例论文。</div>';
      return;
    }
    list.innerHTML = state.papers
      .map(
        (p) => `
      <div class="paper-item ${p.paper_id === state.activePaperId ? "active" : ""}" data-id="${escapeHtml(p.paper_id)}">
        <div class="paper-item-title">${escapeHtml(p.title)}</div>
        <div class="paper-item-meta">${p.pages} 页 · ${p.chunk_count} 切块${p.is_sample ? " · 示例" : ""}</div>
        <button class="paper-del" data-del="${escapeHtml(p.paper_id)}" title="删除">✕</button>
      </div>`
      )
      .join("");

    list.querySelectorAll(".paper-item").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.dataset.del) return;
        selectPaper(el.dataset.id);
      });
    });
    list.querySelectorAll(".paper-del").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const id = btn.dataset.del;
        try {
          await api(`/api/papers/${encodeURIComponent(id)}`, { method: "DELETE" });
          showToast("已删除论文");
          await refreshPapers();
        } catch (err) {
          showToast(`删除失败: ${err.message}`);
        }
      });
    });
  }

  function renderChunks(chunks) {
    const wrap = $("chunksList");
    if (!chunks || !chunks.length) {
      wrap.innerHTML = '<div class="empty-hint">请先加载一篇论文以查看页级切块结果。</div>';
      return;
    }
    wrap.innerHTML = chunks
      .map(
        (c) => `
      <div class="chunk-card">
        <div class="chunk-head">
          <span>${escapeHtml(c.section)}</span>
          <span>p.${c.page} · ${c.char_count} chars · ${escapeHtml(c.chunk_id)}</span>
        </div>
        <p class="chunk-text">${escapeHtml(c.text)}</p>
      </div>`
      )
      .join("");
  }

  function renderInspector(record) {
    if (!record) {
      $("metricsGrid").innerHTML = `
        <div class="mini-card"><span>延迟</span><strong>—</strong></div>
        <div class="mini-card"><span>引用率</span><strong>—</strong></div>
        <div class="mini-card"><span>Tokens</span><strong>—</strong></div>
        <div class="mini-card"><span>估算成本</span><strong>—</strong></div>`;
      $("traceList").innerHTML = '<div class="empty-hint">发送提问或生成总结后显示多步调用链路。</div>';
      $("citationList").innerHTML = '<div class="empty-hint">检索命中的论文原文摘录与页码会展示在这里。</div>';
      return;
    }

    const m = record.metrics || {};
    const v = record.verification || {};
    const totalTokens = (m.prompt_tokens || 0) + (m.completion_tokens || 0);
    const ratioPct = `${Math.round((v.grounded_ratio || 0) * 100)}%`;

    $("metricsGrid").innerHTML = `
      <div class="mini-card"><span>端到端延迟</span><strong>${m.total_latency_ms ?? 0} ms</strong></div>
      <div class="mini-card"><span>引用校验通过</span><strong>${ratioPct}</strong></div>
      <div class="mini-card"><span>Tokens</span><strong>${totalTokens}</strong></div>
      <div class="mini-card"><span>估算成本</span><strong>$${Number(m.estimated_cost_usd || 0).toFixed(4)}</strong></div>`;

    $("traceList").innerHTML = (record.trace || [])
      .map(
        (t) => `
      <div class="trace-item ${t.status === "fallback" ? "fallback" : ""}">
        <div class="trace-top">
          <span>${escapeHtml(t.step)}</span>
          <span>${t.latency_ms} ms</span>
        </div>
        <div class="trace-detail"><strong>${escapeHtml(t.tool)}</strong> · ${escapeHtml(t.detail)}</div>
      </div>`
      )
      .join("");

    $("citationList").innerHTML = (record.citations || [])
      .map(
        (c) => `
      <div class="citation-card" id="cit-card-${c.citation_id}">
        <div class="citation-head">
          <span>[${c.citation_id}] p.${c.page} · ${escapeHtml(c.section)}</span>
          <span>BM25: ${c.score}</span>
        </div>
        <p class="citation-excerpt">${escapeHtml(c.excerpt)}</p>
      </div>`
      )
      .join("");
  }

  function highlightCitation(cid) {
    document.querySelectorAll(".citation-card").forEach((el) => el.classList.remove("highlight"));
    const target = document.getElementById(`cit-card-${cid}`);
    if (target) {
      target.classList.add("highlight");
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function appendChatPair(record) {
    const feed = $("chatFeed");
    const welcome = feed.querySelector(".welcome-card");
    if (welcome) welcome.remove();

    const userEl = document.createElement("div");
    userEl.className = "msg user";
    userEl.innerHTML = `<div class="msg-meta"><span>你</span><span>${escapeHtml(record.created_at || "")}</span></div><div>${escapeHtml(record.question)}</div>`;
    feed.appendChild(userEl);

    const astEl = document.createElement("div");
    astEl.className = "msg assistant selected";
    document.querySelectorAll(".msg.assistant").forEach((m) => m.classList.remove("selected"));
    astEl.innerHTML = `
      <div class="msg-meta">
        <span>PaperPilot · ${escapeHtml(record.model)} (${record.mode === "live_llm" ? "Live LLM" : "Local RAG"})</span>
        <span>${record.metrics?.total_latency_ms ?? 0} ms</span>
      </div>
      <div class="msg-body">${renderMarkdownLite(record.answer)}</div>`;
    astEl.addEventListener("click", (e) => {
      if (e.target.dataset.cid) {
        renderInspector(record);
        highlightCitation(e.target.dataset.cid);
        return;
      }
      document.querySelectorAll(".msg.assistant").forEach((m) => m.classList.remove("selected"));
      astEl.classList.add("selected");
      renderInspector(record);
    });
    feed.appendChild(astEl);
    feed.scrollTop = feed.scrollHeight;
    renderInspector(record);
  }

  async function selectPaper(paperId) {
    state.activePaperId = paperId;
    renderPaperList();
    try {
      const [detail, history] = await Promise.all([
        api(`/api/papers/${encodeURIComponent(paperId)}`),
        api(`/api/papers/${encodeURIComponent(paperId)}/history`),
      ]);
      state.activePaper = detail;
      $("activePaperTitle").textContent = detail.title;
      $("activePaperMeta").textContent = `${detail.filename} · ${detail.pages} 页 · ${detail.word_count} 词 · ${detail.chunk_count} 个切块`;
      renderChunks(detail.chunks);

      const feed = $("chatFeed");
      feed.innerHTML = "";
      if (!history.length) {
        feed.innerHTML = `
          <div class="welcome-card">
            <h2>已加载：${escapeHtml(detail.title)}</h2>
            <p>点击上方「生成结构化总结」或直接在底部提问，右侧将实时展示 Agent 调用轨迹与页级原文证据。</p>
          </div>`;
        renderInspector(null);
      } else {
        // History comes newest-first; render chronologically
        [...history].reverse().forEach(appendChatPair);
      }
    } catch (err) {
      showToast(`加载论文失败: ${err.message}`);
    }
  }

  async function refreshPapers(autoSelectId = null) {
    state.papers = await api("/api/papers");
    if (autoSelectId) {
      await selectPaper(autoSelectId);
      return;
    }
    if (state.papers.length && !state.papers.some((p) => p.paper_id === state.activePaperId)) {
      await selectPaper(state.papers[0].paper_id);
      return;
    }
    if (!state.papers.length) {
      state.activePaperId = null;
      state.activePaper = null;
      $("activePaperTitle").textContent = "选择或加载一篇论文开始精读";
      $("activePaperMeta").textContent = "支持 PDF 页级解析 · BM25 检索 · 引用校验 · 效果评测";
      renderChunks([]);
      renderInspector(null);
    }
    renderPaperList();
  }

  function llmPayloadOverrides() {
    const out = {};
    if (state.config.apiKey.trim()) out.api_key = state.config.apiKey.trim();
    if (state.config.baseUrl.trim()) out.base_url = state.config.baseUrl.trim();
    if (state.config.model.trim()) out.model = state.config.model.trim();
    if (state.config.systemPrompt.trim()) out.system_prompt = state.config.systemPrompt.trim();
    return out;
  }

  async function askQuestion(question) {
    if (!state.activePaperId) {
      showToast("请先上传 PDF 或点击「加载示例论文」");
      return;
    }
    const q = question.trim();
    if (!q) return;
    $("askBtn").disabled = true;
    $("askBtn").textContent = "思考中…";
    try {
      const resp = await api(`/api/papers/${encodeURIComponent(state.activePaperId)}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          top_k: Number($("topKSelect").value || 4),
          ...llmPayloadOverrides(),
        }),
      });
      appendChatPair(resp);
      $("questionInput").value = "";
    } catch (err) {
      showToast(`提问失败: ${err.message}`);
    } finally {
      $("askBtn").disabled = false;
      $("askBtn").textContent = "发送提问";
    }
  }

  async function runSummary(language) {
    if (!state.activePaperId) {
      showToast("请先上传 PDF 或点击「加载示例论文」");
      return;
    }
    showToast("正在生成结构化总结…", 1800);
    try {
      const resp = await api(`/api/papers/${encodeURIComponent(state.activePaperId)}/summarize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ language, ...llmPayloadOverrides() }),
      });
      appendChatPair(resp);
    } catch (err) {
      showToast(`总结失败: ${err.message}`);
    }
  }

  function renderEvalReport(report) {
    if (!report) return;
    $("evalSummary").innerHTML = `
      <div class="kpi-card"><span>页码命中率 (Page Hit)</span><strong>${Math.round(report.page_hit_rate * 100)}%</strong></div>
      <div class="kpi-card"><span>关键词召回 (Recall)</span><strong>${Math.round(report.avg_keyword_recall * 100)}%</strong></div>
      <div class="kpi-card"><span>引用校验率 (Grounded)</span><strong>${Math.round(report.avg_grounded_ratio * 100)}%</strong></div>
      <div class="kpi-card"><span>平均耗时 (Latency)</span><strong>${report.avg_latency_ms} ms</strong></div>`;

    $("evalTableWrap").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>测试问题</th>
            <th>期望页码</th>
            <th>命中页码</th>
            <th>状态</th>
            <th>关键事实命中</th>
            <th>耗时</th>
          </tr>
        </thead>
        <tbody>
          ${report.cases
            .map(
              (c) => `
            <tr>
              <td><strong>${escapeHtml(c.case_id)}</strong></td>
              <td>${escapeHtml(c.question)}</td>
              <td>${c.expected_pages.join(", ")}</td>
              <td>${c.retrieved_pages.join(", ")}</td>
              <td><span class="pill ${c.page_hit ? "ok" : "fail"}">${c.page_hit ? "HIT" : "MISS"}</span></td>
              <td>${Math.round(c.keyword_recall * 100)}% (${escapeHtml(c.matched_keywords.join(", ") || "—")})</td>
              <td>${c.latency_ms} ms</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  // Event wiring
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  $("loadSampleBtn").addEventListener("click", async () => {
    try {
      const meta = await api("/api/papers/sample", { method: "POST" });
      showToast("示例论文已就绪");
      await refreshPapers(meta.paper_id);
    } catch (err) {
      showToast(`加载示例失败: ${err.message}`);
    }
  });

  $("pdfInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    showToast(`正在解析 ${file.name}…`, 2000);
    try {
      const meta = await api("/api/papers/upload", { method: "POST", body: fd });
      showToast("解析完成");
      await refreshPapers(meta.paper_id);
    } catch (err) {
      showToast(`上传失败: ${err.message}`);
    } finally {
      e.target.value = "";
    }
  });

  $("askForm").addEventListener("submit", (e) => {
    e.preventDefault();
    askQuestion($("questionInput").value);
  });

  $("questionInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      askQuestion($("questionInput").value);
    }
  });

  $("summarizeZhBtn").addEventListener("click", () => runSummary("zh"));
  $("summarizeEnBtn").addEventListener("click", () => runSummary("en"));
  document.querySelectorAll(".quick-q").forEach((chip) => {
    chip.addEventListener("click", () => askQuestion(chip.dataset.q));
  });

  $("runEvalBtn").addEventListener("click", async () => {
    const btn = $("runEvalBtn");
    btn.disabled = true;
    btn.textContent = "评测运行中…";
    try {
      const report = await api("/api/eval/run", { method: "POST" });
      renderEvalReport(report);
      showToast(`评测完成：页码命中率 ${Math.round(report.page_hit_rate * 100)}%`);
      await refreshPapers();
    } catch (err) {
      showToast(`评测失败: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "运行评测 Benchmark";
    }
  });

  // Settings modal
  $("openSettingsBtn").addEventListener("click", () => {
    $("cfgApiKey").value = state.config.apiKey;
    $("cfgBaseUrl").value = state.config.baseUrl;
    $("cfgModel").value = state.config.model;
    $("cfgPrompt").value = state.config.systemPrompt || state.defaultPrompt;
    $("settingsModal").classList.remove("hidden");
  });
  $("closeSettingsBtn").addEventListener("click", () => $("settingsModal").classList.add("hidden"));
  $("resetPromptBtn").addEventListener("click", () => {
    $("cfgPrompt").value = state.defaultPrompt;
  });
  $("saveSettingsBtn").addEventListener("click", () => {
    state.config.apiKey = $("cfgApiKey").value.trim();
    state.config.baseUrl = $("cfgBaseUrl").value.trim() || "https://api.openai.com/v1";
    state.config.model = $("cfgModel").value.trim() || "gpt-4o-mini";
    state.config.systemPrompt = $("cfgPrompt").value.trim();
    sessionStorage.setItem("pp_api_key", state.config.apiKey);
    sessionStorage.setItem("pp_base_url", state.config.baseUrl);
    sessionStorage.setItem("pp_model", state.config.model);
    sessionStorage.setItem("pp_system_prompt", state.config.systemPrompt);
    updateModeBadge();
    $("settingsModal").classList.add("hidden");
    showToast("设置已保存");
  });

  // Init
  (async function init() {
    try {
      const health = await api("/api/health");
      state.serverMode = health.mode;
      state.defaultPrompt = health.default_system_prompt || "";
      updateModeBadge();
      await refreshPapers();
      const latestEval = await api("/api/eval/latest");
      if (latestEval) renderEvalReport(latestEval);
    } catch (err) {
      showToast(`初始化失败: ${err.message}`);
    }
  })();
})();
