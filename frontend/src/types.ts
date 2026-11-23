// Types mirroring the FastAPI / Pydantic schemas in backend/app/api/schemas.py
// and backend/app/agent/schemas.py.

export type DocumentStatus = 'pending' | 'processing' | 'ready' | 'failed'

export interface DocumentInfo {
  id: string
  original_name: string
  size_bytes: number
  company: string | null
  fiscal_year: number | null
  title: string | null
  page_count: number | null
  chunk_count: number
  status: DocumentStatus
  error: string | null
  warnings: string[]
  embedding_model: string | null
  created_at: string
  updated_at: string
}

export interface Health {
  status: 'ok'
  version: string
  llm_provider: string
  llm_model: string
  embedding_provider: string
  documents_ready: number
}

export interface MetricInput {
  value: number | null
  unit: string
  period: string
  label: string
}

export interface CalculationResult {
  tool: 'yoy_growth' | 'percent_change' | 'ratio'
  ok: boolean
  value: number | null
  display: string | null
  formula: string
  inputs: MetricInput[]
  warnings: string[]
  error: string | null
  metric: string
  evidence_ids: string[]
  grounded: boolean | null
  grounding_notes: string[]
}

export interface Citation {
  evidence_id: string
  document_id: string
  document_name: string
  page: number
  snippet: string
  passage: string
}

export type AnswerStatus = 'answered' | 'partial' | 'insufficient_evidence' | 'error'

export interface FinalAnswer {
  status: AnswerStatus
  answer_markdown: string
  direct_answer: string
  analysis: string
  citations: Citation[]
  calculations: CalculationResult[]
  limitations: string[]
  warnings: string[]
  mode: 'llm' | 'extractive'
  model: string
}

export interface TraceEvent {
  node: string
  title: string
  detail: string
  data: Record<string, unknown>
}

export interface FinalPayload {
  answer: FinalAnswer
  trace: TraceEvent[]
  llm_calls: number
  retrieval_rounds: number
  duration_s: number
}

export type StreamEvent =
  | { event: 'start'; data: { run_id: string; mode: string; model: string } }
  | { event: 'node'; data: { node: string; events: TraceEvent[] } }
  | { event: 'final'; data: FinalPayload }
  | { event: 'error'; data: { message: string } }
  | { event: 'done'; data: { run_id: string } }

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  pending?: boolean
  error?: string
  result?: FinalPayload
  trace: TraceEvent[]
  documentIds: string[]
}
