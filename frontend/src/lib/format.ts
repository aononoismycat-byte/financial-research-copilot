/** Convert `[E3]` citation markers into markdown links handled by the renderer. */
export function linkCitations(markdown: string): string {
  return markdown.replace(/\[(E\d+)\]/g, (_m, id: string) => `[${id}](#cite-${id})`)
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`
  return `${(n / 1024 / 1024).toFixed(1)} MB`
}

export const NODE_LABELS: Record<string, string> = {
  route_query: 'Adaptive router',
  fast_plan: 'Fast deterministic plan',
  analyze_question: 'Analyze question',
  plan_research: 'Research planning',
  retrieve_evidence: 'Evidence retrieval',
  calculate: 'Financial calculation',
  reflect: 'Evidence reflection',
  refine_queries: 'Conditional retry',
  final_answer: 'Final answer',
}

export const EXAMPLE_QUESTIONS = [
  'What was HSBC’s reported profit before tax in 2025?',
  'How did HSBC’s profit after tax change year over year from 2024 to 2025?',
  'What are the principal risks highlighted in the annual report?',
  'Compare the liquidity risk discussions of HSBC and Standard Chartered.',
]
