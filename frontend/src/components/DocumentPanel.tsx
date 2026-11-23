import { useRef, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FileText,
  Loader2,
  RefreshCw,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import { api } from '../lib/api'
import { formatBytes } from '../lib/format'
import type { DocumentInfo } from '../types'

interface Props {
  documents: DocumentInfo[]
  selected: Set<string>
  onToggle: (id: string) => void
  onChanged: () => void
  loadError: string | null
}

const MAX_MB = 60

export function DocumentPanel({ documents, selected, onToggle, onChanged, loadError }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [company, setCompany] = useState('')
  const [year, setYear] = useState('')
  const [uploading, setUploading] = useState(false)
  const [message, setMessage] = useState<{ kind: 'error' | 'info'; text: string } | null>(null)
  const [dragOver, setDragOver] = useState(false)

  async function upload(files: FileList | null) {
    if (!files || !files.length) return
    setMessage(null)
    for (const file of Array.from(files)) {
      if (!file.name.toLowerCase().endsWith('.pdf')) {
        setMessage({ kind: 'error', text: `${file.name}: only PDF files are supported.` })
        continue
      }
      if (file.size > MAX_MB * 1024 * 1024) {
        setMessage({ kind: 'error', text: `${file.name}: exceeds ${MAX_MB} MB limit.` })
        continue
      }
      setUploading(true)
      try {
        const res = await api.uploadDocument(file, company.trim() || undefined, year.trim() || undefined)
        setMessage({
          kind: 'info',
          text: res.duplicate ? `${file.name} was already uploaded.` : `${file.name} uploaded — indexing…`,
        })
        onChanged()
      } catch (err) {
        setMessage({ kind: 'error', text: `${file.name}: ${(err as Error).message}` })
      } finally {
        setUploading(false)
      }
    }
    if (inputRef.current) inputRef.current.value = ''
  }

  async function remove(doc: DocumentInfo) {
    if (!confirm(`Delete ${doc.original_name} and its index?`)) return
    try {
      await api.deleteDocument(doc.id)
      onChanged()
    } catch (err) {
      setMessage({ kind: 'error', text: (err as Error).message })
    }
  }

  async function reindex(doc: DocumentInfo) {
    try {
      await api.reindexDocument(doc.id)
      onChanged()
    } catch (err) {
      setMessage({ kind: 'error', text: (err as Error).message })
    }
  }

  return (
    <aside className="flex h-full w-64 shrink-0 flex-col xl:w-80 border-r border-slate-200 bg-white">
      <div className="border-b border-slate-200 p-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">Financial reports</h2>
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            void upload(e.dataTransfer.files)
          }}
          onClick={() => inputRef.current?.click()}
          className={`mt-3 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-5 text-center transition ${
            dragOver ? 'border-brand-500 bg-brand-50' : 'border-slate-200 hover:border-brand-500 hover:bg-slate-50'
          }`}
          data-testid="upload-zone"
        >
          {uploading ? (
            <Loader2 className="h-6 w-6 animate-spin text-brand-600" />
          ) : (
            <UploadCloud className="h-6 w-6 text-brand-600" />
          )}
          <p className="mt-2 text-sm font-medium text-slate-700">Drop annual report PDF</p>
          <p className="text-xs text-slate-400">or click to browse · max {MAX_MB} MB · text-based PDFs</p>
          <input
            ref={inputRef}
            type="file"
            accept="application/pdf,.pdf"
            multiple
            hidden
            onChange={(e) => void upload(e.target.files)}
          />
        </div>
        <div className="mt-2 grid grid-cols-5 gap-2">
          <input
            value={company}
            onChange={(e) => setCompany(e.target.value)}
            placeholder="Company (optional)"
            className="col-span-3 rounded-md border border-slate-200 px-2 py-1.5 text-xs focus:border-brand-500 focus:outline-none"
          />
          <input
            value={year}
            onChange={(e) => setYear(e.target.value.replace(/[^0-9]/g, '').slice(0, 4))}
            placeholder="FY"
            className="col-span-2 rounded-md border border-slate-200 px-2 py-1.5 text-xs focus:border-brand-500 focus:outline-none"
          />
        </div>
        {message && (
          <p
            className={`mt-2 rounded-md px-2 py-1.5 text-xs ${
              message.kind === 'error' ? 'bg-red-50 text-red-700' : 'bg-brand-50 text-brand-700'
            }`}
            role={message.kind === 'error' ? 'alert' : 'status'}
          >
            {message.text}
          </p>
        )}
      </div>

      <div className="flex items-center justify-between px-4 pt-3 text-xs text-slate-500">
        <span>
          {documents.length} document{documents.length === 1 ? '' : 's'} · {selected.size} selected
        </span>
      </div>
      {loadError && <p className="mx-4 mt-2 rounded-md bg-red-50 px-2 py-1.5 text-xs text-red-700">{loadError}</p>}

      <ul className="scrollbar-thin flex-1 space-y-2 overflow-y-auto p-3" data-testid="document-list">
        {documents.length === 0 && !loadError && (
          <li className="px-2 py-6 text-center text-xs text-slate-400">
            No reports yet. Upload a company annual report to begin.
          </li>
        )}
        {documents.map((doc) => {
          const ready = doc.status === 'ready'
          const checked = selected.has(doc.id)
          return (
            <li
              key={doc.id}
              className={`group rounded-lg border p-3 transition ${
                checked ? 'border-brand-500 bg-brand-50/60' : 'border-slate-200 hover:border-slate-300'
              }`}
            >
              <div className="flex items-start gap-2">
                <input
                  type="checkbox"
                  className="mt-1 accent-brand-600"
                  disabled={!ready}
                  checked={checked}
                  onChange={() => onToggle(doc.id)}
                  aria-label={`Select ${doc.original_name}`}
                />
                <FileText className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium text-slate-800" title={doc.original_name}>
                    {doc.original_name}
                  </p>
                  <p className="truncate text-xs text-slate-500">
                    {doc.company ?? 'Unknown company'} · FY{doc.fiscal_year ?? '?'}
                  </p>
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]">
                    <StatusBadge status={doc.status} />
                    {ready && (
                      <span className="text-slate-400">
                        {doc.page_count} pages · {doc.chunk_count} chunks · {formatBytes(doc.size_bytes)}
                      </span>
                    )}
                  </div>
                  {doc.error && <p className="mt-1.5 text-xs text-red-600">{doc.error}</p>}
                  {ready && !doc.embedding_model && (
                    <p className="mt-1 text-[11px] text-amber-600">Lexical search only (no embeddings)</p>
                  )}
                </div>
              </div>
              <div className="mt-2 flex justify-end gap-1 opacity-70 group-hover:opacity-100">
                {ready && (
                  <a
                    href={api.fileUrl(doc.id)}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                    title="Open PDF"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                )}
                {(doc.status === 'failed' || ready) && (
                  <button
                    onClick={() => void reindex(doc)}
                    className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                    title="Re-index"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                  </button>
                )}
                <button
                  onClick={() => void remove(doc)}
                  className="rounded p-1 text-slate-500 hover:bg-red-50 hover:text-red-600"
                  title="Delete"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </li>
          )
        })}
      </ul>
    </aside>
  )
}

function StatusBadge({ status }: { status: DocumentInfo['status'] }) {
  if (status === 'ready')
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 font-medium text-emerald-700">
        <CheckCircle2 className="h-3 w-3" /> Indexed
      </span>
    )
  if (status === 'failed')
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-red-50 px-2 py-0.5 font-medium text-red-700">
        <AlertTriangle className="h-3 w-3" /> Failed
      </span>
    )
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 font-medium text-amber-700">
      <Loader2 className="h-3 w-3 animate-spin" /> {status === 'pending' ? 'Queued' : 'Indexing'}
    </span>
  )
}
