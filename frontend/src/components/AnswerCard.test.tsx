import '@testing-library/jest-dom/vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AnswerCard } from './AnswerCard'
import type { FinalPayload } from '../types'

afterEach(() => cleanup())

function makePayload(overrides?: Partial<FinalPayload['answer']>): FinalPayload {
  return {
    llm_calls: 5,
    retrieval_rounds: 1,
    duration_s: 12.4,
    trace: [],
    answer: {
      status: 'answered',
      answer_markdown: '**Answer.** Profit after tax fell -7.47% YoY [E1].',
      direct_answer: 'Profit after tax fell -7.47% YoY [E1].',
      analysis: '',
      citations: [
        {
          evidence_id: 'E1',
          document_id: 'doc1',
          document_name: 'hsbc-strategic-report-2025.pdf',
          page: 16,
          snippet: 'Profit after tax | 23,131 | 24,999',
          passage: 'Full page 16 income statement table',
        },
      ],
      calculations: [
        {
          tool: 'yoy_growth',
          ok: true,
          value: -7.472299,
          display: '-7.47% YoY (2024 -> 2025)',
          formula: '(current - prior) / |prior| x 100',
          inputs: [
            { value: 23131, unit: '$m', period: 'FY2025', label: 'Profit after tax' },
            { value: 24999, unit: '$m', period: 'FY2024', label: 'Profit after tax' },
          ],
          warnings: [],
          error: null,
          metric: 'Profit after tax',
          evidence_ids: ['E1'],
          grounded: true,
          grounding_notes: [],
        },
      ],
      limitations: [],
      warnings: [],
      mode: 'llm',
      model: 'qwen3-8b-8k',
      ...overrides,
    },
  }
}

describe('AnswerCard', () => {
  it('renders grounded calculation and triggers citation click', () => {
    const onCitationClick = vi.fn()
    render(<AnswerCard result={makePayload()} activeCitation={null} onCitationClick={onCitationClick} />)

    expect(screen.getByText('Answered with evidence')).toBeInTheDocument()
    expect(screen.getByText('-7.47% YoY (2024 -> 2025)')).toBeInTheDocument()
    expect(screen.getByText(/inputs verified in cited evidence/)).toBeInTheDocument()

    const chips = screen.getAllByRole('button', { name: 'E1' })
    fireEvent.click(chips[0])
    expect(onCitationClick).toHaveBeenCalledWith('E1')
  })

  it('clearly flags rejected ungrounded calculations and verification warnings', () => {
    const payload = makePayload({
      status: 'insufficient_evidence',
      warnings: ["Calculation 'staff pay' was rejected by verification: unit conflict"],
      calculations: [
        {
          tool: 'percent_change',
          ok: true,
          value: 20.36,
          display: '+20.36%',
          formula: '(new - old) / |old| x 100',
          inputs: [
            { value: 57500, unit: 'USD m', period: 'FY2024', label: 'staff pay' },
            { value: 69207, unit: 'USD m', period: 'FY2025', label: 'staff pay' },
          ],
          warnings: [],
          error: null,
          metric: 'staff pay',
          evidence_ids: ['E1'],
          grounded: false,
          grounding_notes: ["unit 'USD m' conflicts with currency printed in cited evidence (GBP)"],
        },
      ],
    })
    render(<AnswerCard result={payload} activeCitation={null} onCitationClick={vi.fn()} />)

    expect(screen.getByText('Insufficient evidence')).toBeInTheDocument()
    expect(screen.getByText(/rejected: inputs failed verification/)).toBeInTheDocument()
    expect(screen.getByText(/conflicts with currency printed in cited evidence/)).toBeInTheDocument()
    expect(screen.getByText('Verification warnings')).toBeInTheDocument()
  })
})
