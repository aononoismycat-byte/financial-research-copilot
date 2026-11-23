import { SSEParser } from './sse'
import type { DocumentInfo, Health, StreamEvent } from '../types'

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? ''

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch {
    throw new ApiError(0, 'Backend unreachable. Is the API server running on port 8000?')
  }
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail || `HTTP ${res.status}`)
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

export const api = {
  health: () => request<Health>('/api/health'),
  listDocuments: () => request<DocumentInfo[]>('/api/documents'),
  deleteDocument: (id: string) => request<void>(`/api/documents/${id}`, { method: 'DELETE' }),
  reindexDocument: (id: string) => request<DocumentInfo>(`/api/documents/${id}/reindex`, { method: 'POST' }),
  updateDocument: (id: string, body: { company?: string; fiscal_year?: number }) =>
    request<DocumentInfo>(`/api/documents/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  uploadDocument: (file: File, company?: string, fiscalYear?: string) => {
    const form = new FormData()
    form.append('file', file)
    if (company) form.append('company', company)
    if (fiscalYear) form.append('fiscal_year', fiscalYear)
    return request<{ document: DocumentInfo; duplicate: boolean }>('/api/documents', {
      method: 'POST',
      body: form,
    })
  },
  fileUrl: (id: string, page?: number) => `${BASE}/api/documents/${id}/file${page ? `#page=${page}` : ''}`,

  /** Run the agent and receive node-by-node progress over Server-Sent Events. */
  async streamAsk(
    question: string,
    documentIds: string[],
    onEvent: (e: StreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    let res: Response
    try {
      res = await fetch(`${BASE}/api/agent/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify({ question, document_ids: documentIds }),
        signal,
      })
    } catch (err) {
      if ((err as Error).name === 'AbortError') throw err
      throw new ApiError(0, 'Backend unreachable. Is the API server running on port 8000?')
    }
    if (!res.ok || !res.body) {
      let detail = res.statusText
      try {
        detail = (await res.json()).detail ?? detail
      } catch {
        /* ignore */
      }
      throw new ApiError(res.status, String(detail))
    }
    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    const parser = new SSEParser()
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      for (const ev of parser.push(decoder.decode(value, { stream: true }))) onEvent(ev)
    }
  },
}
