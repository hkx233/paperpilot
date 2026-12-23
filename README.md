# PaperPilot · Multi-Agent Paper Reading & Evaluation Workbench

PaperPilot 是一个轻量、透明、可复现的 **AI 论文精读与多步 Agent 调研工作台**，完整覆盖从 PDF 页级解析、章节感知切块、BM25 检索、工具调用（Function Calling）、引用校验到标准化效果评测（Benchmark）的工程闭环。

## 核心亮点

- **零 Key 可跑 + 可插拔大模型**：
  - 未配置 API Key 时自动运行 **Local RAG Demo Mode**（真实 PDF 解析 + BM25 检索 + 原文句级抽取），无虚假数据，界面明确标注运行模式。
  - 填写任意 OpenAI 兼容接口（OpenAI / DeepSeek / 通义千问 / SiliconFlow 等）后自动切换至 **Live LLM + Function Calling** 模式，支持模型在回答过程中自主调用 `search_paper_chunks` 补充证据。
- **四阶段可观测 Agent 工作流**：
  1. `Plan Query`：识别问题意图（方法 / 实验 / 局限 / 动机等），自动扩展检索关键词。
  2. `Retrieve Evidence`：基于纯 Python BM25 + 章节标题加权（0.35x IDF boost），支持中英文混合分词。
  3. `Generate Answer`：结合检索原文与可实时调试的 System Prompt 生成答案，内置重试与优雅降级（LLM 失败自动回退本地检索）。
  4. `Verify Citations`：正则提取 `[1]`、`[2]` 等引用编号，校验是否全部落在真实检索证据内并计算 `grounded_ratio`。
- **交互式证据核对界面**：左侧论文库、中间对话/切块/评测三标签页、右侧实时显示延迟、Tokens、估算成本、Agent 执行轨迹与原文摘录卡片（点击回答内 `[1]` 自动高亮定位右侧卡片）。
- **可复现评测基准（Benchmark）**：内置 6 组标准化问答测试集（`eval/benchmark.json`），支持 CLI 与网页一键运行。

## 技术栈

- **后端**：Python 3.12 · FastAPI · Uvicorn · Pydantic · pypdf · httpx · SQLite · fpdf2
- **前端**：原生 HTML / CSS / ES6 JavaScript（零构建依赖，静态资源由 FastAPI 直接托管）
- **测试与部署**：pytest · Dockerfile · Render Blueprint (`render.yaml`)

## 项目结构

```text
.
├── app/
│   ├── main.py           # FastAPI 路由、文件上传、静态托管与健康检查
│   ├── agent.py          # 四阶段 Agent 工作流、Function Calling 与引用校验
│   ├── llm_client.py     # 异步 OpenAI 兼容客户端（重试、耗时、Token 成本统计）
│   ├── pdf_parser.py     # 页级 PDF 解析与章节感知重叠切块
│   ├── retriever.py      # 中英文混合分词 + BM25 章节加权检索
│   ├── storage.py        # SQLite 持久化（论文、切块、问答历史、评测报告）
│   ├── sample_paper.py   # 一键生成示例论文 PDF（VerifyRAG 4页示例）
│   └── config.py         # 环境变量与配置加载
├── static/               # 三栏响应式前端工作台
├── eval/                 # 评测基准数据集与 CLI 评测脚本
├── tests/                # pytest 接口与核心链路测试
├── Dockerfile
├── render.yaml
└── .env.example
```

## 快速启动（本地）

```bash
# 1. 创建虚拟环境并安装依赖（推荐 uv）
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe fastapi uvicorn pypdf python-multipart httpx pydantic fpdf2 pytest

# 2. （可选）配置大模型 API，留空则直接进入 Local RAG Demo Mode
copy .env.example .env

# 3. 启动服务
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

浏览器访问 `http://127.0.0.1:8000`，点击左侧 **「加载示例论文」** 即可体验完整流程。

## 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health` | 健康检查与当前运行模式 |
| `GET` | `/api/papers` | 获取论文列表 |
| `POST` | `/api/papers/sample` | 一键加载内置示例论文 |
| `POST` | `/api/papers/upload` | 上传并解析 PDF（限制 20MB，非 PDF 返回 400） |
| `GET` | `/api/papers/{id}` | 获取论文元信息与全部切块 |
| `DELETE` | `/api/papers/{id}` | 删除论文及其切块/历史 |
| `POST` | `/api/papers/{id}/summarize` | 生成结构化总结（支持中英文） |
| `POST` | `/api/papers/{id}/ask` | 执行四阶段 Agent 问答（支持覆盖 Prompt/模型） |
| `GET` | `/api/papers/{id}/history` | 获取历史问答与 Trace |
| `POST` | `/api/eval/run` | 运行 6 题标准化评测 Benchmark |
| `GET` | `/api/eval/latest` | 获取最近一次评测报告 |

## 实测结果（Local RAG Demo Mode）

运行以下命令可复现（测试基于内置 4 页示例论文，不含外部 LLM 网络耗时）：

```bash
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe eval\run_eval.py
```

- **pytest 自动化测试**：`5 passed`（覆盖健康检查、首页托管、PDF 解析、BM25、端到端问答/总结/历史/评测、非法文件拦截）。
- **Benchmark 实测指标**：
  - `total_cases`：`6`
  - `page_hit_rate`：`100%`（6 / 6 命中期望页码）
  - `avg_keyword_recall`：`88.9%`（4 题全中，2 题因 240 字符摘录窗口截断各漏 1 个关键词）
  - `avg_grounded_ratio`：`100%`（所有引用编号均对应真实检索切块）
  - `avg_latency_ms`：`1.84 ms`（仅本地检索与抽取耗时，Live LLM 延迟视外部 API 而定）

## 云端部署（Render / Docker）

### 方式一：Render 一键部署（推荐，免费层可用）
1. 将本仓库推送到你的 GitHub（注意 `.gitignore` 已排除 `.env`、`data/` 与私有目录）。
2. 登录 [Render](https://render.com) → **New → Blueprint** → 选择本仓库，Render 会自动识别 `render.yaml` 与 `Dockerfile`。
3. 如需启用真实大模型，在 Environment 中填入 `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`。

### 方式二：任意支持 Docker 的服务器
```bash
docker build -t paperpilot .
docker run -d -p 8000:8000 --name paperpilot -e OPENAI_API_KEY="" paperpilot
```

## Multi-Agent Development Workflow

本项目采用 **Agentic Coding（多 Agent 协同研发）** 方式完成设计与验证：

1. **需求与架构拆解**：先明确最小闭环边界（PDF 解析 → 检索 → Agent Trace → 评测 → 部署），拆分后端 API、前端工作台、评测与测试模块。
2. **工具编排与任务推进**：日常结合 Orca 管理 Codex、Antigravity 与 DeepSeek Harness 等 Coding Agent，按模块分工实现代码、编写自动化测试并交叉检查边界条件（如非 PDF 上传、LLM 请求超时降级、中英文混合检索）。
3. **验证驱动交付**：每次改动均通过 `pytest` 端到端接口测试与 `eval/run_eval.py` 指标复测，确保所有引用指标与页面效果真实可复现。
4. **已知局限与下一步**：当前尚未接入扫描版 PDF 的 OCR 与稠密向量（Embedding）混合检索；摘录截断策略（240 字符）在多要点问题下可能遗漏次要关键词，后续可扩展为基于句群重排的动态摘要窗口。

## 环境变量说明

详见 `.env.example`：

- `OPENAI_API_KEY`：留空即运行 Local RAG Demo Mode；填入后启用 Live LLM + Function Calling。
- `OPENAI_BASE_URL`：默认 `https://api.openai.com/v1`（可改为 DeepSeek 等兼容地址）。
- `OPENAI_MODEL`：默认 `gpt-4o-mini`。
- `DATA_DIR`：SQLite 与上传文件目录，默认 `data`。
