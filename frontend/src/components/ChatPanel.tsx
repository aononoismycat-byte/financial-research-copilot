import { useEffect, useRef, useState } from 'react'
import { ArrowUp, Bot, Loader2, Square, User } from 'lucide-react'
import { AnswerCard } from './AnswerCard'
import { EXAMPLE_QUESTIONS } from '../lib/format'
import type { ChatMessage } from '../types'

interface Props {
  messages: ChatMessage[]
  running: boolean
  canAsk: boolean
  activeMessageId: string | null
  activeCitation: string | null
  onAsk: (q: string) => void
  onStop: () => void
  onSelectMessage: (id: string) => void
  onCitationClick: (messageId: string, citationId: string) => void
}

export function ChatPanel(props: Props) {
  const { messages, running, canAsk, onAsk, onStop } = props
  const [input, setInput] = useState('')
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  function submit(q: string) {
    const question = q.trim()
    if (!question || running || !canAsk) return
    onAsk(question)
    setInput('')
  }

  return (
    <section className="flex min-w-0 flex-1 flex-col">
      <div className="scrollbar-thin flex-1 overflow-y-auto px-6 py-6">
        {messages.length === 0 ? (
          <Welcome canAsk={canAsk} onPick={submit} />
        ) : (
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.map((m) => (
              <MessageBubble key={m.id} m={m} {...props} />
            ))}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <div className="border-t border-slate-200 bg-white px-6 py-4">
        <form
          className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl border border-slate-200 bg-white p-2 shadow-sm focus-within:border-brand-500"
          onSubmit={(e) => {
            e.preventDefault()
            submit(input)
          }}
        >
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                submit(input)
              }
            }}
            rows={1}
            maxLength={1000}
            placeholder={canAsk ? 'Ask about the selected reports…' : 'Select at least one indexed report to ask a question'}
            disabled={!canAsk}
            className="max-h-40 min-h-[40px] flex-1 resize-none bg-transparent px-2 py-2 text-sm focus:outline-none disabled:cursor-not-allowed"
            aria-label="Question"
          />
          {running ? (
            <button
              type="button"
              onClick={onStop}
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-800 text-white hover:bg-slate-700"
              title="Stop"
            >
              <Square className="h-3.5 w-3.5" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={!canAsk || !input.trim()}
              className="flex h-9 w-9 items-center justify-center rounded-xl bg-brand-600 text-white transition hover:bg-brand-700 disabled:bg-slate-200 disabled:text-slate-400"
              title="Ask"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          )}
        </form>
        <p className="mx-auto mt-2 max-w-3xl text-center text-[11px] text-slate-400">
          Answers are generated only from the selected reports. Always verify figures against the cited pages.
        </p>
      </div>
    </section>
  )
}

function Welcome({ canAsk, onPick }: { canAsk: boolean; onPick: (q: string) => void }) {
  return (
    <div className="mx-auto flex max-w-2xl flex-col items-center pt-16 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-brand-600 text-white shadow-lg shadow-brand-500/30">
        <Bot className="h-6 w-6" />
      </div>
      <h1 className="mt-4 text-2xl font-semibold text-ink-900">Research company filings with evidence</h1>
      <p className="mt-2 text-sm text-slate-500">
        Upload annual reports, select them on the left, and ask questions. The agent plans searches, retrieves
        passages, runs deterministic calculations, checks its evidence and cites every page it relies on.
      </p>
      <div className="mt-8 grid w-full gap-2 sm:grid-cols-2">
        {EXAMPLE_QUESTIONS.map((q) => (
          <button
            key={q}
            disabled={!canAsk}
            onClick={() => onPick(q)}
            className="rounded-xl border border-slate-200 bg-white p-3 text-left text-sm text-slate-600 transition hover:border-brand-500 hover:text-slate-900 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>
    </div>
  )
}

function MessageBubble({
  m,
  activeMessageId,
  activeCitation,
  onSelectMessage,
  onCitationClick,
}: { m: ChatMessage } & Props) {
  if (m.role === 'user')
    return (
      <div className="flex justify-end gap-3">
        <div className="max-w-[80%] rounded-2xl rounded-tr-sm bg-brand-600 px-4 py-2.5 text-sm text-white">{m.content}</div>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-slate-200">
          <User className="h-4 w-4 text-slate-600" />
        </div>
      </div>
    )
  const selected = activeMessageId === m.id
  return (
    <div className="flex gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-ink-900">
        <Bot className="h-4 w-4 text-white" />
      </div>
      <div
        onClick={() => onSelectMessage(m.id)}
        className={`min-w-0 flex-1 cursor-default rounded-2xl rounded-tl-sm border bg-white p-4 shadow-sm ${
          selected ? 'border-brand-500/50' : 'border-slate-200'
        }`}
      >
        {m.pending && !m.result && (
          <div className="flex items-center gap-2 text-sm text-slate-500">
            <Loader2 className="h-4 w-4 animate-spin" />
            {m.trace.length ? m.trace[m.trace.length - 1].title + '…' : 'Starting research agent…'}
          </div>
        )}
        {m.error && (
          <p className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700" role="alert">
            {m.error}
          </p>
        )}
        {m.result && (
          <AnswerCard
            result={m.result}
            activeCitation={selected ? activeCitation : null}
            onCitationClick={(cid) => onCitationClick(m.id, cid)}
          />
        )}
      </div>
    </div>
  )
}
