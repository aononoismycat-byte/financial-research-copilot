import ReactMarkdown from 'react-markdown'
import { AlertTriangle, Calculator, CheckCircle2, CircleHelp, Info, ShieldAlert } from 'lucide-react'
import { linkCitations } from '../lib/format'
import type { CalculationResult, FinalPayload } from '../types'

interface Props {
  result: FinalPayload
  activeCitation: string | null
  onCitationClick: (id: string) => void
}

const STATUS_STYLE = {
  answered: { label: 'Answered with evidence', cls: 'bg-emerald-50 text-emerald-700', Icon: CheckCircle2 },
  partial: { label: 'Partially answered', cls: 'bg-amber-50 text-amber-700', Icon: CircleHelp },
  insufficient_evidence: { label: 'Insufficient evidence', cls: 'bg-slate-100 text-slate-700', Icon: ShieldAlert },
  error: { label: 'Error', cls: 'bg-red-50 text-red-700', Icon: AlertTriangle },
} as const

export function AnswerCard({ result, activeCitation, onCitationClick }: Props) {
  const { answer } = result
  const style = STATUS_STYLE[answer.status]
  const markdown = linkCitations(answer.answer_markdown.replace(/\*\*Calculations[\s\S]*?(?=\n\*\*Analysis|\n\*\*Limitations|$)/, ''))

  return (
    <div className="space-y-3" data-testid="answer-card">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-medium ${style.cls}`}>
          <style.Icon className="h-3.5 w-3.5" /> {style.label}
        </span>
        {answer.mode === 'extractive' ? (
          <span className="rounded-full bg-violet-50 px-2 py-0.5 font-medium text-violet-700">
            Extractive mode · no LLM
          </span>
        ) : (
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-slate-600">{answer.model}</span>
        )}
        <span className="text-slate-400">
          {result.retrieval_rounds} retrieval round{result.retrieval_rounds === 1 ? '' : 's'} · {result.llm_calls} LLM
          call{result.llm_calls === 1 ? '' : 's'} · {result.duration_s}s
        </span>
      </div>

      <div className="prose-answer text-sm text-slate-700">
        <ReactMarkdown
          components={{
            a: ({ href, children }) => {
              if (href?.startsWith('#cite-')) {
                const id = href.slice(6)
                return (
                  <button
                    type="button"
                    onClick={() => onCitationClick(id)}
                    className={`mx-0.5 inline-flex items-center rounded px-1 py-px align-baseline text-[11px] font-semibold transition ${
                      activeCitation === id
                        ? 'bg-brand-600 text-white'
                        : 'bg-brand-100 text-brand-700 hover:bg-brand-600 hover:text-white'
                    }`}
                  >
                    {children}
                  </button>
                )
              }
              return (
                <a href={href} target="_blank" rel="noreferrer" className="text-brand-600 underline">
                  {children}
                </a>
              )
            },
          }}
        >
          {markdown}
        </ReactMarkdown>
      </div>

      {answer.calculations.length > 0 && (
        <CalculationTable calcs={answer.calculations} onCitationClick={onCitationClick} />
      )}

      {answer.warnings.length > 0 && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
          <p className="mb-1 flex items-center gap-1 font-semibold">
            <AlertTriangle className="h-3.5 w-3.5" /> Verification warnings
          </p>
          <ul className="list-disc space-y-0.5 pl-4">
            {answer.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

function CalculationTable({
  calcs,
  onCitationClick,
}: {
  calcs: CalculationResult[]
  onCitationClick: (id: string) => void
}) {
  return (
    <div className="overflow-hidden rounded-lg border border-slate-200">
      <div className="flex items-center gap-1.5 border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-600">
        <Calculator className="h-3.5 w-3.5" /> Deterministic calculations (Python tools)
      </div>
      <table className="w-full text-xs">
        <thead className="text-left text-slate-400">
          <tr>
            <th className="px-3 py-1.5 font-medium">Metric</th>
            <th className="px-3 py-1.5 font-medium">Inputs</th>
            <th className="px-3 py-1.5 font-medium">Result</th>
            <th className="px-3 py-1.5 font-medium">Sources</th>
          </tr>
        </thead>
        <tbody>
          {calcs.map((c, i) => (
            <tr key={i} className="border-t border-slate-100 align-top">
              <td className="px-3 py-2">
                <div className="font-medium text-slate-700">{c.metric || c.tool}</div>
                <div className="text-[11px] text-slate-400">
                  {c.tool} · <code>{c.formula}</code>
                </div>
              </td>
              <td className="px-3 py-2 text-slate-600">
                {c.inputs.map((inp, j) => (
                  <div key={j}>
                    {inp.period || inp.label}: {inp.value ?? '—'} {inp.unit}
                  </div>
                ))}
              </td>
              <td className="px-3 py-2">
                {c.ok ? (
                  <span className={c.grounded ? 'font-semibold text-slate-900' : 'text-slate-400 line-through'}>
                    {c.display}
                  </span>
                ) : (
                  <span className="text-red-600">Failed: {c.error}</span>
                )}
                {c.ok && (
                  <div className={`mt-0.5 text-[11px] ${c.grounded ? 'text-emerald-600' : 'text-amber-600'}`}>
                    {c.grounded ? '✓ inputs verified in cited evidence' : '✗ rejected: inputs failed verification'}
                  </div>
                )}
                {c.ok &&
                  !c.grounded &&
                  c.grounding_notes.map((n) => (
                    <div key={n} className="mt-0.5 text-[11px] text-amber-700">
                      {n}
                    </div>
                  ))}
                {c.warnings.map((w) => (
                  <div key={w} className="mt-0.5 flex items-start gap-1 text-[11px] text-amber-600">
                    <Info className="mt-px h-3 w-3 shrink-0" /> {w}
                  </div>
                ))}
              </td>
              <td className="px-3 py-2">
                {c.evidence_ids.map((id) => (
                  <button
                    key={id}
                    onClick={() => onCitationClick(id)}
                    className="mr-1 rounded bg-brand-100 px-1 text-[11px] font-semibold text-brand-700 hover:bg-brand-600 hover:text-white"
                  >
                    {id}
                  </button>
                ))}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
