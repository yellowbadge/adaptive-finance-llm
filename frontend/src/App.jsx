import { useState } from 'react'
import './App.css'

// Mirrors afllm.prompting.NUMERIC_TASK_TYPES - these are the only two
// task types that get the inline verified-calculation treatment instead
// of the always-on caution banner (see LAUNCH.md).
const NUMERIC_TASK_TYPES = new Set([
  'ratio_calculation_and_interpretation',
  'multi_step_financial_reasoning',
])

const TASK_TYPE_LABELS = {
  ratio_calculation_and_interpretation: 'Ratio calculation',
  multi_step_financial_reasoning: 'Multi-step calculation',
  risk_and_uncertainty_caveat: 'Caveat / risk',
  finance_concept_explanation: 'Concept explanation',
  answering_when_source_is_insufficient: 'Insufficient source',
}

function taskTypeBadge(taskType) {
  const isNumeric = NUMERIC_TASK_TYPES.has(taskType)
  return {
    label: TASK_TYPE_LABELS[taskType] ?? 'Unclassified',
    className: isNumeric ? 'badge badge-numeric' : 'badge badge-qualitative',
  }
}

function App() {
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)

  async function handleSubmit(e) {
    e.preventDefault()
    if (!question.trim()) {
      setError('Enter a question first.')
      return
    }
    setError(null)
    setLoading(true)
    try {
      const response = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      })
      if (!response.ok) {
        throw new Error(response.status === 503 ? 'Model not ready yet.' : 'Request failed.')
      }
      setResult(await response.json())
    } catch (err) {
      setError(err.message)
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <h1>Finance Q&A</h1>
      <form onSubmit={handleSubmit} className="ask-form">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about a company's filings"
        />
        <button type="submit" disabled={loading}>
          {loading ? 'Asking…' : 'Ask'}
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="answer-card">
          <span className={taskTypeBadge(result.task_type).className}>
            {taskTypeBadge(result.task_type).label}
          </span>
          <p className="answer-text">{result.answer}</p>

          {result.requires_caution_banner && (
            <div className="caution">
              <p className="caution-headline">Lower confidence - verify independently.</p>
              {result.risk_flags.length > 0 && (
                <ul className="risk-flags">
                  {result.risk_flags.map((flag) => (
                    <li key={flag}>{flag}</li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {result.sources.length > 0 && (
            <div className="sources">
              <p className="sources-label">Sources</p>
              {result.sources.map((source) => (
                <p key={source} className="source-item">{source}</p>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default App
