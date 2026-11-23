# Frontend — Financial Research Copilot

React 19 + TypeScript + Vite + Tailwind CSS v4 dashboard for the LangGraph research agent.

```bash
npm ci
npm run dev        # http://127.0.0.1:5173, proxies /api -> http://127.0.0.1:8000 (override with VITE_BACKEND_URL)
npm test           # Vitest: SSE parser + citation-link rendering
npm run build      # type-check (tsc -b) + production bundle
npx oxlint         # lint
```

Structure:

- `src/App.tsx` — state: documents, selection, chat messages, streaming run, active citation.
- `src/lib/api.ts` — typed REST client and `streamAsk()` (fetch + incremental SSE parsing).
- `src/lib/sse.ts` — `text/event-stream` parser (unit tested).
- `src/components/` — `DocumentPanel` (upload/list/status), `ChatPanel`, `AnswerCard` (status, calculation table,
  warnings, clickable `[E#]` citations), `TraceTimeline` (live LangGraph node events), `SourcesList` (page links,
  snippets, full passages).

See the root [README](../README.md) for the full project.
