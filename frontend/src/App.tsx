import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { FileSearch, ListTree } from 'lucide-react'
import { Header } from './components/Header'
import { DocumentPanel } from './components/DocumentPanel'
import { ChatPanel } from './components/ChatPanel'
import { TraceTimeline } from './components/TraceTimeline'
import { SourcesList } from './components/SourcesList'
import { api } from './lib/api'
import type { ChatMessage, DocumentInfo, Health, StreamEvent } from './types'

const uid = () => Math.random().toString(36).slice(2, 10)

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [healthError, setHealthError] = useState<string | null>(null)
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [docsError, setDocsError] = useState<string | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [running, setRunning] = useState(false)
  const [activeMessageId, setActiveMessageId] = useState<string | null>(null)
  const [activeCitation, setActiveCitation] = useState<string | null>(null)
  const [tab, setTab] = useState<'trace' | 'sources'>('trace')
  const abortRef = useRef<AbortController | null>(null)
  const knownReady = useRef<Set<string>>(new Set())

  const applyDocuments = useCallback((docs: DocumentInfo[]) => {
    setDocuments(docs)
    setDocsError(null)
    // auto-select documents the first time they become ready
    setSelected((prev) => {
      const next = new Set([...prev].filter((id) => docs.some((d) => d.id === id && d.status === 'ready')))
      for (const d of docs) {
        if (d.status === 'ready' && !knownReady.current.has(d.id)) {
          knownReady.current.add(d.id)
          next.add(d.id)
        }
      }
      return next
    })
  }, [])

  const refreshDocuments = useCallback(async () => {
    try {
      applyDocuments(await api.listDocuments())
    } catch (err) {
      setDocsError((err as Error).message)
    }
  }, [applyDocuments])

  useEffect(() => {
    let active = true
    api
      .health()
      .then((h) => {
        if (!active) return
        setHealth(h)
        setHealthError(null)
      })
      .catch((err: Error) => {
        if (active) setHealthError(err.message)
      })
    api
      .listDocuments()
      .then((docs) => {
        if (active) applyDocuments(docs)
      })
      .catch((err: Error) => {
        if (active) setDocsError(err.message)
      })
    return () => {
      active = false
    }
  }, [applyDocuments])

  // Poll while any document is still being indexed.
  const indexing = documents.some((d) => d.status === 'pending' || d.status === 'processing')
  useEffect(() => {
    if (!indexing) return
    const t = setInterval(() => void refreshDocuments(), 2000)
    return () => clearInterval(t)
  }, [indexing, refreshDocuments])

  const updateMessage = (id: string, fn: (m: ChatMessage) => ChatMessage) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? fn(m) : m)))

  async function ask(question: string) {
    const docIds = [...selected]
    const userMsg: ChatMessage = { id: uid(), role: 'user', content: question, trace: [], documentIds: docIds }
    const botId = uid()
    const botMsg: ChatMessage = { id: botId, role: 'assistant', content: '', pending: true, trace: [], documentIds: docIds }
    setMessages((prev) => [...prev, userMsg, botMsg])
    setActiveMessageId(botId)
    setActiveCitation(null)
    setTab('trace')
    setRunning(true)
    const controller = new AbortController()
    abortRef.current = controller
    let finished = false
    try {
      await api.streamAsk(
        question,
        docIds,
        (ev: StreamEvent) => {
          if (ev.event === 'node') {
            updateMessage(botId, (m) => ({ ...m, trace: [...m.trace, ...ev.data.events] }))
          } else if (ev.event === 'final') {
            finished = true
            updateMessage(botId, (m) => ({ ...m, pending: false, result: ev.data }))
            if (ev.data.answer.citations.length) setTab('sources')
          } else if (ev.event === 'error') {
            finished = true
            updateMessage(botId, (m) => ({ ...m, pending: false, error: ev.data.message }))
          }
        },
        controller.signal,
      )
      if (!finished) updateMessage(botId, (m) => ({ ...m, pending: false, error: 'Stream ended without an answer.' }))
    } catch (err) {
      const e = err as Error
      updateMessage(botId, (m) => ({
        ...m,
        pending: false,
        error: e.name === 'AbortError' ? 'Stopped by user.' : e.message,
      }))
    } finally {
      setRunning(false)
      abortRef.current = null
    }
  }

  const activeMessage = useMemo(
    () => messages.find((m) => m.id === activeMessageId) ?? null,
    [messages, activeMessageId],
  )
  const citations = activeMessage?.result?.answer.citations ?? []
  const readyCount = documents.filter((d) => d.status === 'ready').length

  return (
    <div className="flex h-full flex-col">
      <Header health={health} healthError={healthError} />
      <div className="flex min-h-0 flex-1">
        <DocumentPanel
          documents={documents}
          selected={selected}
          loadError={docsError}
          onChanged={() => void refreshDocuments()}
          onToggle={(id) =>
            setSelected((prev) => {
              const next = new Set(prev)
              if (next.has(id)) next.delete(id)
              else next.add(id)
              return next
            })
          }
        />
        <ChatPanel
          messages={messages}
          running={running}
          canAsk={selected.size > 0 && readyCount > 0}
          activeMessageId={activeMessageId}
          activeCitation={activeCitation}
          onAsk={(q) => void ask(q)}
          onStop={() => abortRef.current?.abort()}
          onSelectMessage={(id) => setActiveMessageId(id)}
          onCitationClick={(mid, cid) => {
            setActiveMessageId(mid)
            setActiveCitation(cid)
            setTab('sources')
          }}
        />
        <aside className="flex w-80 shrink-0 flex-col border-l 2xl:w-96 border-slate-200 bg-slate-50/60">
          <div className="flex border-b border-slate-200 bg-white text-sm">
            <TabButton active={tab === 'trace'} onClick={() => setTab('trace')} icon={<ListTree className="h-4 w-4" />}>
              Agent trace
            </TabButton>
            <TabButton
              active={tab === 'sources'}
              onClick={() => setTab('sources')}
              icon={<FileSearch className="h-4 w-4" />}
            >
              Sources {citations.length ? `(${citations.length})` : ''}
            </TabButton>
          </div>
          <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto">
            {tab === 'trace' ? (
              <TraceTimeline
                trace={activeMessage?.trace ?? []}
                running={Boolean(activeMessage?.pending && running)}
              />
            ) : (
              <SourcesList citations={citations} active={activeCitation} />
            )}
          </div>
        </aside>
      </div>
    </div>
  )
}

function TabButton({
  active,
  onClick,
  icon,
  children,
}: {
  active: boolean
  onClick: () => void
  icon: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <button
      onClick={onClick}
      className={`flex flex-1 items-center justify-center gap-1.5 border-b-2 px-3 py-3 font-medium transition ${
        active ? 'border-brand-600 text-brand-700' : 'border-transparent text-slate-500 hover:text-slate-800'
      }`}
    >
      {icon}
      {children}
    </button>
  )
}
