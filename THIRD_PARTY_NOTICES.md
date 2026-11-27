# Third-party notices

## Reference project (design patterns adapted)

**google-gemini/gemini-fullstack-langgraph-quickstart** — Apache License 2.0
https://github.com/google-gemini/gemini-fullstack-langgraph-quickstart (inspected at commit `e34e569`)

Adapted ideas (re-implemented, no files copied verbatim):

* `TypedDict` graph state with `operator.add` reducers for accumulated lists (`backend/app/agent/state.py`).
* Reflection node returning structured `is_sufficient / knowledge_gap / follow_up_queries`
  (`ReflectionResult` in `backend/app/agent/schemas.py`).
* Routing function that loops back to research until sufficient or a max-loop count is reached
  (`route_after_reflection` in `backend/app/agent/graph.py`).
* Front-end "activity timeline" built from per-node update events (`frontend/src/components/TraceTimeline.tsx`).

Not reused: Gemini/Google Search integration, LangGraph Server deployment, UI components, prompts.

## Runtime dependencies

| Package | License | Use |
|---|---|---|
| LangGraph, LangChain Core, langchain-openai | MIT | agent graph, chat-model abstraction, tool calling |
| FastAPI, Starlette, Uvicorn | MIT / BSD-3 | HTTP API |
| Pydantic, pydantic-settings | MIT | schemas, configuration |
| PyMuPDF | **AGPL-3.0** (or Artifex commercial) | PDF text extraction |
| fastembed (Qdrant), onnxruntime | Apache-2.0 / MIT | local embeddings & optional Stage-2 cross-encoder reranking |
| BAAI/bge-small-en-v1.5 (model weights) | MIT | default Stage-1 dense embedding model |
| jinaai/jina-reranker-v1-turbo-en (model weights) | Apache-2.0 | optional Stage-2 ONNX cross-encoder reranker |
| NumPy, httpx | BSD-3 | vectors, HTTP client |
| React, Vite, Tailwind CSS, lucide-react, react-markdown | MIT / ISC | front-end |
| Vitest, Testing Library, pytest | MIT | tests |

> PyMuPDF is AGPL-3.0. That is fine for this open-source portfolio project; a closed-source
> deployment would need a commercial PyMuPDF license or a different PDF library (e.g. pypdf).

## Model used for real-model verification

Qwen3-8B (Alibaba Qwen team), Apache-2.0, served locally through Ollama (`ollama/Modelfile.qwen3-8b-8k`).

## Sample documents

Public annual-report PDFs from HSBC Holdings plc and Standard Chartered PLC are downloaded at test
time (`scripts/download_samples.py`) and are not redistributed; see `samples/SOURCES.md`.
