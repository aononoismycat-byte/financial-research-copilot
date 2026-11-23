import { describe, expect, it } from 'vitest'
import { SSEParser } from './sse'
import { linkCitations } from './format'

describe('SSEParser', () => {
  it('parses events split across arbitrary chunks', () => {
    const p = new SSEParser()
    const payload =
      'event: start\ndata: {"run_id":"r1","mode":"llm","model":"m"}\n\n' +
      'event: node\ndata: {"node":"plan_research","events":[]}\n\n' +
      'event: done\ndata: {"run_id":"r1"}\n\n'
    const out = [] as ReturnType<SSEParser['push']>
    for (let i = 0; i < payload.length; i += 7) out.push(...p.push(payload.slice(i, i + 7)))
    expect(out.map((e) => e.event)).toEqual(['start', 'node', 'done'])
    expect(out[1]).toEqual({ event: 'node', data: { node: 'plan_research', events: [] } })
  })

  it('handles CRLF and ignores comments / malformed JSON', () => {
    const p = new SSEParser()
    const out = p.push(': keep-alive\r\n\r\nevent: error\r\ndata: {"message":"x"}\r\n\r\nevent: node\ndata: {bad\n\n')
    expect(out).toEqual([{ event: 'error', data: { message: 'x' } }])
  })
})

describe('linkCitations', () => {
  it('turns [E#] markers into citation links', () => {
    expect(linkCitations('PBT was $29.9bn [E1][E12].')).toBe('PBT was $29.9bn [E1](#cite-E1)[E12](#cite-E12).')
  })
  it('leaves other brackets alone', () => {
    expect(linkCitations('[note] and [E] and [e1]')).toBe('[note] and [E] and [e1]')
  })
})
