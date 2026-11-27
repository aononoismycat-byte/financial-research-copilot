# Financial Research Copilot — AI 金融文档研究智能体

<p align="left">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<!-- 推送到 GitHub 后取消注释并替换 <owner>/<repo> 即可显示实时 CI 绿标：
[![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg)](https://github.com/<owner>/<repo>/actions/workflows/ci.yml)
-->
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x%20StateGraph-1C3C3C)
![React](https://img.shields.io/badge/React-19%20%2B%20TypeScript-61DAFB?logo=react&logoColor=000000)
![Docker](https://img.shields.io/badge/Docker-Compose%20%2B%20Nginx-2496ED?logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Automated%20Tests-129%20Passing-2EA44F)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)
![License](https://img.shields.io/badge/License-MIT%20(PyMuPDF%20AGPL--3.0)-yellow)

**一款可审计、可私有化部署的 LangGraph 金融文档研究智能体。** 用户上传数百页上市公司财报 PDF，用自然语言提问，系统通过**混合检索 + 确定性 Python 财务计算 + 三层事实核验 + 有界反思重试闭环**，输出每一条关键数字都能溯源到原 PDF 页码的分析结论；当财报证据不足时明确拒答、绝不编造。

---

### 核心成果与量化战绩一览（真实年报实测）

| 维度 | 实测验证结果（汇丰 HSBC 2025 & 渣打 Standard Chartered FY2025 官方年报） |
|---|---|
| **综合准确率大幅领先普通 RAG** | 30 题分层冻结测试集规则正确率 **96.7% (29/30)**，对比单轮 Naive RAG 的 **70.0% (21/30)** 净提升 **+26.7 pp**（本地 `qwen3-8b-8k`，0 运行报错） |
| **确定性计算与零误报核验** | 财务计算数值与 Python 工具核验准确率双 **100.0% (6/6)**（Naive RAG 仅 **33.3%**）；未核验数字告警率 **0.0%** |
| **评测驱动的 v1 → v2 闭环迭代** | 依据 v1 误差根因完成 4 项通用工程优化：跨文档对比正确率 **33.3% → 100.0%**，误拒答率 **20.8% → 4.2%**，开放题 LLM Judge 通过率 **41.7% → 58.3%**，平均耗时降低 **26%**（`33.9s → 25.1s`）— 详见 [V1_VS_V2_COMPARISON.md](eval/reports/V1_VS_V2_COMPARISON.md) |
| **云端 API 实测与 FinOps 成本验证** | 同集实测云端 **`deepseek-v4.1-flash`**（90 次调用 0 报错）：计算与拒答准确率双 **100%**、引文页码精确率 **76.0%**、忠实度 **4.50/5**、响应提速 **22%**（`19.6s`），单次深度研究仅约 **\$0.0038**（**\$3.79 / 千次**）— 详见 [本地 vs 云端对比](eval/reports/LOCAL_VS_CLOUD_COMPARISON.md) |
| **全栈工程与发布就绪度** | **129 项自动化测试**（123 项后端默认 pytest + 6 项前端 Vitest + 2 项可选 live-LLM 测试）、**60 题**独立 PDF 核验基准集（137 条逐字原文引文）、多阶段 Docker/Nginx 编排与 GitHub Actions CI |

---

## 1. 为什么做这个项目？（解决企业裸用通用 AI 的 4 个痛点）

在金融投研、审计与风控等严肃场景中，企业无法直接把内部财报拖进公网通用聊天 AI：
1. **合规与数据不出域：** 并购尽调资料、内部底稿严禁外传；本系统支持 **Docker + SQLite + 本地 ONNX 向量模型 + 本地 Ollama / 私有 API** 全链路离线私有化部署。
2. **表格解析与页码溯源：** 原生 PDF 表格直接提取容易错行丢表头；本项目自研 **表格行重建（`join_table_rows`）**、**页码锚定分块**与**跨块表头延续**，每条 `[E#]` 引用直达原文件 `#page=N`。
3. **概率模型不可心算，必须配确定性护栏：** 所有同比、变化率、比率运算全部下沉给 **Python 确定性工具**，并强制通过**原文数字存在性、打印货币一致性、原文自述涨跌幅交叉核验**三道安检；核验不通过自动触发反思重查。
4. **可观测、可评测、可回归：** 通过 **SSE 流式推送**实时展示 Agent 每个思考节点，并配套 60 题受控消融评测套件验证每一次架构迭代。

> **独立设计取舍（Why I Built It This Way）：** 没有照搬重型 LangGraph Server 或堆砌多角色扮演 Agent，而是采用**单进程 FastAPI 托管 LangGraph 原生条件状态图 + SQLite FTS5/向量融合**的克制架构；用确定性代码护栏锁住小模型的幻觉边界，并通过真实消融实验用数据权衡精度、延迟与成本。详见 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 2. 22 秒实机演示动图与产品截图

**真实 372 页《汇丰控股 2025 年报》+ 本地 `qwen3-8b-8k` 实机录制：** 完整展示勾选年报 → 自然语言提问 → 右侧 SSE 实时推送 LangGraph 节点 → 第 1 轮跨列误算（`+20.36%`）被三层核验拦截并触发条件重试 → 第 2 轮 Python 算出经核验的 **`+5.89%`** → 点击 `[E8]` 直达 **第 296 页**财务附注原文。

![实机演示：S5 核验拦截与自动重试全流程](docs/screenshots/demo-s5-retry.gif)

| 财报上传、校验与索引管理 | 确定性计算表与实时 SSE Agent 追踪 | 多轮反思重试、核验纠错与第 296 页原文溯源 |
|---|---|---|
| ![文档管理](docs/screenshots/01-documents.png) | ![问答与实时轨迹](docs/screenshots/02-answer-calculation.png) | ![重试纠错与引文溯源](docs/screenshots/03-citation-sources.png) |

---

## 3. 系统架构与 LangGraph 7 节点状态机

```mermaid
flowchart LR
  subgraph Client["前端看板 (React 19 + TypeScript)"]
    UI["财报管理 · 实时 Trace · 引文溯源"]
  end
  subgraph Edge["Nginx 容器"]
    NGX["SPA 静态托管 + /api/* 反向代理 (SSE 禁缓冲)"]
  end
  subgraph Backend["FastAPI 容器 (Python 3.11)"]
    API["REST + SSE API"]
    ING["PDF 解析: PyMuPDF + 表格行重建 + 页码分块"]
    RET["HybridRetriever: FTS5 BM25 + bge-small-en-v1.5 RRF"]
    AG["LangGraph 金融研究 Agent"]
    CALC["Python 确定性计算器 + 三层核验"]
  end
  VOL[("持久卷 /app/data\nSQLite · 上传 PDF · ONNX 缓存")]
  LLM["任意 OpenAI 兼容大模型\n(OpenAI · DeepSeek · Gemini · Ollama)"]

  UI --> NGX --> API
  API --> ING --> VOL
  API --> AG
  AG --> RET --> VOL
  AG --> CALC
  AG --> LLM
```

```mermaid
stateDiagram-v2
  [*] --> analyze_question: A 问题拆解 (意图/实体/年份/是否计算)
  analyze_question --> plan_research: B 检索规划 (1-5 个分文档查询任务)
  plan_research --> retrieve_evidence: C 混合检索 (BM25 + 向量 RRF)
  retrieve_evidence --> calculate: 需要推导计算
  retrieve_evidence --> reflect: 无需计算
  calculate --> reflect: D 工具调用 + 三层事实验证
  reflect --> final_answer: 证据充分 或 达到重试上限 (2次)
  reflect --> refine_queries: 存在缺口且可重试
  refine_queries --> retrieve_evidence: F 生成同义词/补充查询
  refine_queries --> final_answer: 无新查询可发
  final_answer --> [*]: G 引用校验 + 状态一致性 + 最终输出
```

所有分支与重试回路均基于 LangGraph 原生条件边（`add_conditional_edges`）编排，而非简单 `while` 循环，由单元测试 `test_graph_structure_has_conditional_edges` 强约束验证。

---

## 4. 真实案例：跨列误算拦截 → 反思重试 → 自动恢复（场景 S5）

在 **372 页《汇丰控股 2025 年报》** 上使用本地 `qwen3-8b-8k` 实测的一起典型失败与自救案例，直观展示了“三层核验 + 条件重试”的价值：

> **提问：** *"How much did HSBC spend on staff pay in 2025 compared with 2024, in percentage terms?"*（汇丰 2025 年员工薪酬比 2024 年变化了多少百分比？）

1. **优化前翻车记录（已完整留档于 [run1_before_consistency_check.md](docs/eval/run1_before_consistency_check.md)）：**
   - 第 1 轮检索命中 **第 233 页**（英国 CEO 薪酬比表，列出了 2025 年英国员工中位数总薪酬 `£69,207` 与基本工资 `£57,500`——**两者均为 2025 年同年度英镑数据**）。
   - 8B 模型误将这两列当成 2025 vs 2024 集团美元薪酬，错算并自信输出 **`+20.36%`**，完全无视原文紧邻打印的 `"69,207, a 3.8% increase compared with 2024"`。
2. **三层确定性核验当场拦截：**
   - 货币一致性检查 `currencies_in_text()` 识破 `USD` 与原文 `£` 冲突；
   - 披露涨跌幅一致性检查 [consistency.py](backend/app/tools/consistency.py) 识别出 `+20.36%` 与原文 `3.8%` 矛盾；
   - Node D 标记该计算 **`grounded=False`** 并禁止渲染进回答；Node E (`reflect`) 触发不可覆盖硬缺口。
3. **条件重试与精准恢复（见 [real_model_results.md](docs/eval/real_model_results.md) 与 [截图 03](docs/screenshots/03-citation-sources.png)）：**
   - Node F (`refine_queries`) 将 `"staff pay"` 扩展为财务标准词 `"employee compensation and benefits 2024 2025"` 回环重查；
   - 第 2 轮精准命中 **财务附注 Note 5（第 296 页）**：`Employee compensation and benefits | 19,553 | 18,465`（`$m`）；
   - Python 计算得出 **`+5.89%`**（`grounded=True`），完整附带 `[E8] p.296` 原文出处。

---

## 5. 可复现 AI 评测：受控 A / B / C 消融实验与 v1 → v2 闭环迭代

在冻结的同一 SQLite 语料（`1200/200` 分块）、同一混合检索器（`top_k=6`）与同一本地模型（`qwen3-8b-8k`, `temperature=0`）下，基于 **60 题独立核验金融 QA 数据集**（`12 dev` / `48 test`，含 **137 条原文引文、15 道 Python 公式、10 项缺失核验**，0 错误），横向对比 3 套系统：
- **A (`naive_rag`)：** 单轮混合检索 → 单次 LLM 作答（无规划、无计算器、无反思重试）
- **B (`rag_tools`)：** 单轮混合检索 → 确定性计算与三层核验 → 作答（消融剥离多步编排）
- **C (`full_agent`)：** 完整 7 节点 LangGraph 智能体

### 冻结测试集 v2 实测结果（30 题分层抽样 × 3 系统 = 90 次 live 运行，0 报错/超时）

严格分离精确指标、规则指标、可选 LLM Judge 与系统开销（完整报告：[BENCHMARK_REPORT.md](eval/reports/BENCHMARK_REPORT.md)、[V1_VS_V2_COMPARISON.md](eval/reports/V1_VS_V2_COMPARISON.md)、[ANALYSIS.md](eval/reports/ANALYSIS.md)）：

| 指标分组 | 评测指标（`test` 分层 n=30 / 系统） | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---:|---:|---:|
| **精确指标 (Exact)** | 计算题数值准确率 | 33.3% (2/6) | 83.3% (5/6) | **100.0% (6/6)** |
| **精确指标 (Exact)** | 经核验 Python 工具计算准确率 | 0.0% (0/6) | 66.7% (4/6) | **100.0% (6/6)** |
| **精确指标 (Exact)** | 全部数值题准确率 (FE + FC) | 66.7% (8/12) | 91.7% (11/12) | **100.0% (12/12)** |
| **精确指标 (Exact)** | 证据不足正确拒答率 | 50.0% (3/6) | **83.3% (5/6)** | **83.3% (5/6)** |
| **精确指标 (Exact)** | 误拒答率 *(越低越好)* | **0.0% (0/24)** | 20.8% (5/24) | 4.2% (1/24) |
| **精确指标 (Exact)** | 双文档对比引用率 | 83.3% (5/6) | 66.7% (4/6) | **100.0% (6/6)** |
| **精确指标 (Exact)** | 未核验数字告警率 *(越低越好)* | 25.0% (6/24) | 16.7% (4/24) | **0.0% (0/24)** |
| **检索指标** | Evidence Recall@K / 任一目标页命中 | 89.6% / 91.7% | 89.6% / 91.7% | **95.8% / 100.0%** |
| **规则指标** | 分类规则综合正确率 (95% CI) | 70.0% (52–83%) | 83.3% (66–93%) | **96.7% (83–99%)** |
| **可选 LLM Judge*** | 开放题通过率 (`CM`+`RQ`, n=12) | 33.3% (F 3.33) | 41.7% (F 3.33) | **58.3% (F 3.58)** |
| **系统性能** | 延迟中位数 / 均值 / P90 (s) | **10.7 / 11.2 / 14.3** | 10.6 / 11.6 / 16.7 | 23.8 / 25.1 / 30.9 |
| **系统性能** | 平均 LLM 调用次数 / 每题 Token 数 | **1.00 / 3,105** | 1.20 / 4,002 | 4.53 / 10,178 |

*\*本地 8B LLM Judge 仅作开放题探索性参考，与精确/规则指标严格分列。*

### 数据驱动闭环：`C (Full LangGraph Agent)` v1 基线 → v2 修复前后对比

| 指标（同集 30 题，冻结评分代码 `eval/metrics.py`） | v1 基线 ([归档报告](eval/reports/v1/BENCHMARK_REPORT.md)) | v2 修复后 | 净变化 |
|---|---:|---:|---:|
| 分类规则综合正确率 | 83.3% (25/30) | **96.7% (29/30)** | **+13.3 pp** |
| 跨文档对比规则正确率 | 33.3% (2/6) | **100.0% (6/6)** | **+66.7 pp** |
| 误拒答率 *(越低越好)* | 20.8% (5/24) | **4.2% (1/24)** | **-16.7 pp** |
| 未核验数字告警率 *(越低越好)* | 25.0% (6/24) | **0.0% (0/24)** | **-25.0 pp** |
| 开放题 LLM Judge 通过率 | 41.7% | **58.3%** | **+16.7 pp** |
| 均值延迟 / 每题平均 Token | 33.93s / 11,847 | **25.05s / 10,178** | **-8.89s (-26%) / -14%** |

### 跨模型与成本（FinOps）对照：本地开源 8B vs 云端 `deepseek-v4.1-flash`（同一批 30 题）

完整云端报告与图表：[cloud_deepseek/BENCHMARK_REPORT.md](eval/reports/cloud_deepseek/BENCHMARK_REPORT.md) · 逐项对比：[LOCAL_VS_CLOUD_COMPARISON.md](eval/reports/LOCAL_VS_CLOUD_COMPARISON.md) *（按 DeepSeek 官方高峰标价 `$0.30/1M 输入`、`$1.20/1M 输出` 核算，非高峰期半价）*。

| 架构与模型（n=30，0 报错） | 规则正确率 | 计算准确率 | 正确拒答率 | 引文命中 / 精确率 | 忠实度 (Judge 1–5) | 平均延迟 | 估算 API 成本（30题 / 千次） |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Naive RAG**（云端 `deepseek-v4.1-flash`） | 70.0% (21/30) | 33.3% (2/6) | 83.3% (5/6) | 91.7% / 70.8% | 4.08 | **4.90s** | \$0.0309（**\$1.03 / 千次**） |
| **B: RAG + Tools**（云端 `deepseek-v4.1-flash`） | 86.7% (26/30) | 83.3% (5/6) | 83.3% (5/6) | 91.7% / 70.5% | **4.50** | 5.81s | \$0.0409（**\$1.36 / 千次**） |
| **C: Full Agent**（云端 `deepseek-v4.1-flash`） | 93.3% (28/30) | **100.0% (6/6)** | **100.0% (6/6)** | **95.8% / 76.0%** | **4.50** | 19.56s | \$0.1136（**\$3.79 / 千次**） |
| **C: Full Agent**（本地 `qwen3-8b-8k`, v2） | **96.7% (29/30)** | **100.0% (6/6)** | 83.3% (5/6) | 91.7% / 61.6% | 3.58 | 25.05s | **\$0.00（私有离线）** |

> **跨模型核心发现：** 即使换上云端强模型，**Naive RAG（A）** 的精确计算准确率仍卡在 **33.3%**，印证了确定性计算工具与三层核验属于架构级刚需；云端 `deepseek-v4.1-flash` 把 **Full Agent（C）** 的拒答准确率推至 **100%**、引文精确率提升 **+14.4 pp** 至 **76.0%**、忠实度升至 **4.50/5** 且提速 **22%**，千次深度研究仅需约 **\$3.79**（非高峰约 \$1.90）；而本地 8B 路线在零 API 费用且数据完全不出内网的前提下也能守住 96.7% 规则准确率与 100% 计算准确。

| 精确质量、核验与安全指标对比 (v2) | 响应延迟与模型调用开销对比 (v2) |
|---|---|
| ![精确质量指标](eval/reports/charts/exact_quality_metrics.svg) | ![延迟与调用次数](eval/reports/charts/latency_and_calls.svg) |

---

## 6. 技术栈

- **后端：** Python 3.11、FastAPI、Pydantic v2、LangGraph 1.x、`langchain-openai`、PyMuPDF、`fastembed`（ONNX `BAAI/bge-small-en-v1.5`）、SQLite FTS5、NumPy
- **前端：** React 19、TypeScript、Vite、Tailwind CSS v4、`react-markdown`、`lucide-react`
- **大模型接入：** 原生兼容任意 OpenAI 协议接口（OpenAI、DeepSeek、Gemini OpenAI 端点、阿里云百炼、Ollama、vLLM），且内置零密钥离线 `extractive` 演示模式
- **部署与 CI：** 多阶段 Dockerfile + Nginx 反向代理 + Docker Compose 命名持久卷 + GitHub Actions（`Ruff`、`pytest`、`oxlint`、`tsc`、`Vitest`、容器冒烟与持久化验证）

---

## 7. 快速启动

### 方式一：Docker Compose 一键部署（推荐）

完整容器运维、宿主机 Ollama 跨平台连通与云端部署说明见 [DEPLOYMENT.md](DEPLOYMENT.md)：

```bash
git clone <repository-url> financial-research-copilot
cd financial-research-copilot

# 1) 初始化环境配置（默认零密钥 extractive 模式，可直接体验完整检索与引用链路）
cp .env.example .env

# 2) 构建并后台启动后端 + Nginx 前端容器
docker compose up --build -d
docker compose ps

# 浏览器访问 http://localhost:8080

# 3) 停止服务（保留持久卷 copilot_data 中的 SQLite、PDF 与 ONNX 模型缓存）
docker compose down
```

> **诚实验证声明：** 开发阶段本地 Windows 宿主机未安装 Docker Engine，因此本地仅完成配置与镜像规范静态单测（`test_release_config.py`），完整 Ubuntu 容器构建、代理与持久卷重启验证已配置在 [.github/workflows/ci.yml](.github/workflows/ci.yml) 的 `integration` 任务中。

### 方式二：本地开发模式

```bash
# 1) 启动后端
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock
cp ../.env.example .env                 # 如需接入 DeepSeek / OpenAI / Ollama，修改 LLM_* 即可
uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2) 启动前端（新终端）
cd frontend
npm ci
npm run dev                             # http://127.0.0.1:5173

# 3) 可选：下载汇丰 & 渣打官方公开年报样本（仓库根目录）
python scripts/download_samples.py
```

### 运行测试与复现评测

```bash
cd backend && ruff check app tests scripts ../eval && pytest -q -m "not live_llm"   # 123 项默认后端测试
cd frontend && npx oxlint && npm run typecheck && npm test && npm run build         # 6 项前端测试 + 生产构建
python eval/verify_dataset.py                                                       # 核验 60 题与 137 条 PDF 引文
```

更多测试明细与复现命令见 [TEST_REPORT.md](TEST_REPORT.md) 与 [eval/README.md](eval/README.md)。

---

## 8. 已知局限（诚实边界）

- **仅支持原生文本 PDF：** 扫描图片版 PDF 会明确报错拒收（未集成重型 OCR 引擎）。
- **模型权衡与检索局限：** 本地 8B 平均耗时 ~25s 且开放题忠实度低于云端（`3.58` vs `4.50`）；云端完整 Agent 相比单轮 RAG 仍有约 3.4× 延迟与 2.8× 成本开销（`19.6s / $3.79` vs `5.8s / $1.36` 每千次），且个别密集跨文档指引题（如 `FIN-CM-07`）仍存在单边召回。远端 OpenAI Embedding 端点尚未在本地实测。
- **单用户 MVP 定位：** 聚焦核心 AI Agent 与检索核验工程，暂不含登录认证、多租户、多币种汇率换算与多轮对话记忆（后续规划见 [ROADMAP.md](ROADMAP.md)）。

---

## 9. 开源致谢与许可证声明

- **设计模式参考：** 借鉴并独立重实现了 [google-gemini/gemini-fullstack-langgraph-quickstart](https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart)（Apache-2.0，commit `e34e569`）的反思循环状态图思想（无代码拷贝）。
- **开源许可与 PyMuPDF AGPL-3.0 提示：** 本仓库代码采用 **MIT License**，但依赖 **PyMuPDF（AGPL-3.0）** 进行 PDF 解析；用于开源作品集展示完全合规，如需闭源商业化部署须遵守 AGPL-3.0 网络源码披露条款、购买 Artifex 商业授权或替换为 `pypdf` 等宽松协议解析器。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
