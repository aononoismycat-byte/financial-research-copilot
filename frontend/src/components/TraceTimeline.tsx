import {
  Brain,
  Calculator,
  CheckCircle2,
  FileSearch,
  ListChecks,
  Loader2,
  RotateCcw,
  ScanSearch,
  Sparkles,
  Zap,
} from 'lucide-react'
import { NODE_LABELS } from '../lib/format'
import type { TraceEvent } from '../types'

const ICONS: Record<string, typeof Brain> = {
  route_query: Zap,
  fast_plan: ListChecks,
  analyze_question: Brain,
  plan_research: ListChecks,
  retrieve_evidence: FileSearch,
  calculate: Calculator,
  reflect: ScanSearch,
  refine_queries: RotateCcw,
  final_answer: Sparkles,
}

export function TraceTimeline({ trace, running }: { trace: TraceEvent[]; running: boolean }) {
  if (!trace.length && !running)
    return <p className="p-4 text-xs text-slate-400">Agent steps appear here while a question is being researched.</p>
  return (
    <ol className="relative space-y-3 p-4" data-testid="trace-timeline">
      {trace.map((ev, i) => {
        const Icon = ICONS[ev.node] ?? CheckCircle2
        const isRetry = ev.node === 'refine_queries'
        const insufficient = ev.node === 'reflect' && ev.title.includes('insufficient')
        return (
          <li key={i} className="flex gap-3">
            <div
              className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full ${
                isRetry
                  ? 'bg-amber-100 text-amber-700'
                  : insufficient
                    ? 'bg-orange-100 text-orange-700'
                    : 'bg-brand-100 text-brand-700'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
            </div>
            <div className="min-w-0 flex-1 pt-0.5">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                {NODE_LABELS[ev.node] ?? ev.node}
              </p>
              <p className="text-sm font-medium text-slate-800">{ev.title}</p>
              {ev.detail && <p className="mt-0.5 break-words text-xs text-slate-500">{ev.detail}</p>}
            </div>
          </li>
        )
      })}
      {running && (
        <li className="flex items-center gap-3 text-xs text-slate-500">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-slate-100">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          </div>
          Working…
        </li>
      )}
    </ol>
  )
}
