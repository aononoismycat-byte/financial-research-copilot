import { useEffect, useRef, useState } from 'react'
import { ChevronDown, ChevronUp, ExternalLink, Quote } from 'lucide-react'
import { api } from '../lib/api'
import type { Citation } from '../types'

export function SourcesList({ citations, active }: { citations: Citation[]; active: string | null }) {
  const refs = useRef<Record<string, HTMLLIElement | null>>({})
  const [expanded, setExpanded] = useState<Set<string>>(new Set())
  useEffect(() => {
    if (active) refs.current[active]?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [active])

  if (!citations.length)
    return <p className="p-4 text-xs text-slate-400">Cited passages from the reports will be listed here.</p>
  return (
    <ul className="space-y-2 p-3" data-testid="sources-list">
      {citations.map((c) => {
        const open = expanded.has(c.evidence_id)
        return (
          <li
            key={c.evidence_id}
            ref={(el) => {
              refs.current[c.evidence_id] = el
            }}
            className={`rounded-lg border p-3 transition ${
              active === c.evidence_id ? 'border-brand-500 bg-brand-50 shadow-sm' : 'border-slate-200 bg-white'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="rounded bg-brand-100 px-1.5 py-0.5 text-[11px] font-bold text-brand-700">
                {c.evidence_id}
              </span>
              <a
                href={api.fileUrl(c.document_id, c.page)}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-[11px] font-medium text-brand-600 hover:underline"
                title="Open the PDF at this page"
              >
                Page {c.page} <ExternalLink className="h-3 w-3" />
              </a>
            </div>
            <p className="mt-1.5 truncate text-xs font-medium text-slate-700" title={c.document_name}>
              {c.document_name}
            </p>
            <p className="mt-1.5 flex gap-1.5 text-xs leading-relaxed text-slate-600">
              <Quote className="mt-0.5 h-3 w-3 shrink-0 text-slate-300" />
              <span className="whitespace-pre-line">{c.snippet}</span>
            </p>
            {c.passage && c.passage !== c.snippet && (
              <>
                <button
                  onClick={() =>
                    setExpanded((prev) => {
                      const next = new Set(prev)
                      if (next.has(c.evidence_id)) next.delete(c.evidence_id)
                      else next.add(c.evidence_id)
                      return next
                    })
                  }
                  className="mt-2 inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 hover:text-slate-800"
                >
                  {open ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                  {open ? 'Hide full passage' : 'Show full passage'}
                </button>
                {open && (
                  <pre className="mt-1.5 max-h-72 overflow-auto whitespace-pre-wrap rounded-md bg-slate-50 p-2 font-sans text-[11px] leading-relaxed text-slate-600">
                    {c.passage}
                  </pre>
                )}
              </>
            )}
          </li>
        )
      })}
    </ul>
  )
}
