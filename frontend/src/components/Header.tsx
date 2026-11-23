import { Activity, Cpu, Database, LineChart } from 'lucide-react'
import type { Health } from '../types'

export function Header({ health, healthError }: { health: Health | null; healthError: string | null }) {
  return (
    <header className="flex h-14 shrink-0 items-center justify-between border-b border-slate-200 bg-white px-5">
      <div className="flex items-center gap-2.5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-brand-500 to-brand-700 text-white">
          <LineChart className="h-4 w-4" />
        </div>
        <div>
          <p className="text-sm font-semibold text-ink-900">Financial Research Copilot</p>
          <p className="text-[11px] text-slate-400">LangGraph agent · evidence-grounded answers</p>
        </div>
      </div>
      <div className="flex items-center gap-2 text-[11px]">
        {healthError ? (
          <span className="rounded-full bg-red-50 px-2.5 py-1 font-medium text-red-700">API offline</span>
        ) : health ? (
          <>
            <Pill icon={<Cpu className="h-3 w-3" />}>
              {health.llm_provider === 'extractive' ? 'No LLM (extractive)' : `LLM: ${health.llm_model}`}
            </Pill>
            <Pill icon={<Database className="h-3 w-3" />}>Embeddings: {health.embedding_provider}</Pill>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 font-medium text-emerald-700">
              <Activity className="h-3 w-3" /> API v{health.version}
            </span>
          </>
        ) : (
          <span className="text-slate-400">Connecting…</span>
        )}
      </div>
    </header>
  )
}

function Pill({ icon, children }: { icon: React.ReactNode; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1 text-slate-600">
      {icon}
      {children}
    </span>
  )
}
