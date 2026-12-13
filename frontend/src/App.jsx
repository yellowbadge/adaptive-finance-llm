import { useState } from 'react'
import './App.css'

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
          {result.task_type && <span className="badge">{result.task_type}</span>}
          <p className="answer-text">{result.answer}</p>

          {result.requires_caution_banner && (
            <div className="caution">
              Lower confidence - verify independently.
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
