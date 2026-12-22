import { useEffect, useState } from 'react'
import {
  Search,
  CheckCircle,
  XCircle,
  Loader2,
  GitCompare,
  Zap,
  Database,
  Layers
} from 'lucide-react'
import axios from 'axios'
import './App.css'

const API_BASE = import.meta.env.VITE_API_URL || ''

const SAMPLE_QUESTIONS = [
  'How can I learn Python quickly?',
  'What is the step by step guide to invest in share market in india?',
  'What are the best ways to lose weight?'
]

const SAMPLE_PAIRS = [
  {
    label: 'Duplicate Pair',
    q1: 'How can I learn Python quickly?',
    q2: 'What is the fastest way to learn Python programming?'
  },
  {
    label: 'Non-Duplicate Pair',
    q1: 'What is the story of Kohinoor Diamond?',
    q2: 'How can I increase the speed of my internet connection?'
  }
]

function App() {
  const [activeTab, setActiveTab] = useState('detector')
  const [stats, setStats] = useState(null)

  // Detector state
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState('hybrid')
  const [rerank, setRerank] = useState(true)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  // Pairwise compare state
  const [q1, setQ1] = useState('')
  const [q2, setQ2] = useState('')
  const [compareLoading, setCompareLoading] = useState(false)
  const [compareResult, setCompareResult] = useState(null)
  const [compareError, setCompareError] = useState(null)

  useEffect(() => {
    axios
      .get(`${API_BASE}/api/stats`)
      .then((res) => setStats(res.data))
      .catch(() => {})
  }, [])

  const handleCheck = async (overrideQuestion) => {
    const queryText = (overrideQuestion ?? question).trim()
    if (!queryText) return
    if (overrideQuestion !== undefined) setQuestion(overrideQuestion)

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const response = await axios.post(`${API_BASE}/api/predict`, {
        question: queryText,
        top_k: 5,
        mode,
        rerank
      })
      setResult(response.data)
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to check question. Ensure the backend server is running.')
    } finally {
      setLoading(false)
    }
  }

  const handleCompare = async () => {
    if (!q1.trim() || !q2.trim()) return

    setCompareLoading(true)
    setCompareError(null)
    setCompareResult(null)

    try {
      const response = await axios.post(`${API_BASE}/api/compare`, {
        question1: q1.trim(),
        question2: q2.trim()
      })
      setCompareResult(response.data)
    } catch (err) {
      setCompareError(err.response?.data?.detail || 'Failed to compare questions.')
    } finally {
      setCompareLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 via-blue-50 to-indigo-100 text-slate-800">
      <div className="max-w-5xl mx-auto px-4 py-8">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-100 text-indigo-700 text-xs font-semibold mb-3">
            <Layers className="w-3.5 h-3.5" />
            Hybrid Retrieval (ChromaDB + BM25 + RRF) & Cross-Encoder Reranking
          </div>
          <h1 className="text-4xl font-bold text-slate-900 mb-2">
            Semantic Duplicate Question Detector
          </h1>
          <p className="text-slate-600 text-base max-w-2xl mx-auto">
            End-to-end NLP & information retrieval system trained and evaluated on Quora Question Pairs.
          </p>

          {stats && (
            <div className="mt-4 flex flex-wrap justify-center gap-3 text-xs text-slate-600">
              <span className="inline-flex items-center gap-1.5 bg-white px-3 py-1.5 rounded-full shadow-sm border border-slate-200">
                <Database className="w-3.5 h-3.5 text-blue-600" />
                {stats.indexed_questions_vector.toLocaleString()} Vector Docs
              </span>
              <span className="inline-flex items-center gap-1.5 bg-white px-3 py-1.5 rounded-full shadow-sm border border-slate-200">
                <Zap className="w-3.5 h-3.5 text-amber-600" />
                BM25 {stats.hybrid_enabled ? `Active (${stats.indexed_questions_bm25.toLocaleString()} docs)` : 'Not Indexed'}
              </span>
            </div>
          )}
        </div>

        {/* Navigation Tabs */}
        <div className="flex justify-center gap-2 mb-6">
          <button
            onClick={() => setActiveTab('detector')}
            className={`px-4 py-2.5 rounded-xl font-medium text-sm flex items-center gap-2 transition-all ${
              activeTab === 'detector'
                ? 'bg-blue-600 text-white shadow-md'
                : 'bg-white text-slate-700 hover:bg-slate-100 border border-slate-200'
            }`}
          >
            <Search className="w-4 h-4" />
            Duplicate Search
          </button>
          <button
            onClick={() => setActiveTab('compare')}
            className={`px-4 py-2.5 rounded-xl font-medium text-sm flex items-center gap-2 transition-all ${
              activeTab === 'compare'
                ? 'bg-blue-600 text-white shadow-md'
                : 'bg-white text-slate-700 hover:bg-slate-100 border border-slate-200'
            }`}
          >
            <GitCompare className="w-4 h-4" />
            Pairwise Compare
          </button>
        </div>

        {/* TAB 1: Duplicate Search */}
        {activeTab === 'detector' && (
          <div className="bg-white rounded-2xl shadow-xl p-6 md:p-8 border border-slate-100">
            <div className="mb-4">
              <label className="block text-sm font-medium text-slate-700 mb-2">
                Enter a question to check against the indexed corpus
              </label>
              <div className="flex flex-col sm:flex-row gap-3">
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleCheck()}
                  placeholder="e.g., How can I learn Java quickly?"
                  className="flex-1 px-4 py-3 border border-slate-300 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none text-base"
                  disabled={loading}
                />
                <button
                  onClick={() => handleCheck()}
                  disabled={loading || !question.trim()}
                  className="px-6 py-3 bg-blue-600 text-white rounded-xl hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed flex items-center justify-center gap-2 font-medium transition-colors"
                >
                  {loading ? (
                    <>
                      <Loader2 className="w-5 h-5 animate-spin" />
                      Analyzing...
                    </>
                  ) : (
                    <>
                      <Search className="w-5 h-5" />
                      Check Question
                    </>
                  )}
                </button>
              </div>
            </div>

            {/* Pipeline Controls */}
            <div className="flex flex-wrap items-center justify-between gap-4 pb-5 mb-5 border-b border-slate-100">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-xs font-medium text-slate-500">Retrieval Mode:</span>
                {['hybrid', 'vector', 'bm25'].map((m) => (
                  <button
                    key={m}
                    onClick={() => setMode(m)}
                    className={`px-3 py-1 rounded-lg text-xs font-semibold uppercase tracking-wide transition-colors ${
                      mode === m
                        ? 'bg-indigo-600 text-white'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>

              <label className="inline-flex items-center gap-2 cursor-pointer text-sm text-slate-700">
                <input
                  type="checkbox"
                  checked={rerank}
                  onChange={(e) => setRerank(e.target.checked)}
                  className="rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                />
                Cross-Encoder Reranking
              </label>
            </div>

            {/* Sample Questions */}
            <div className="mb-6 flex flex-wrap items-center gap-2">
              <span className="text-xs text-slate-500">Try sample:</span>
              {SAMPLE_QUESTIONS.map((sq, idx) => (
                <button
                  key={idx}
                  onClick={() => handleCheck(sq)}
                  className="text-xs px-3 py-1 bg-slate-100 hover:bg-blue-50 hover:text-blue-700 text-slate-700 rounded-full transition-colors"
                >
                  {sq}
                </button>
              ))}
            </div>

            {error && (
              <div className="mb-6 p-4 bg-red-50 border border-red-200 rounded-xl text-red-700 text-sm">
                {error}
              </div>
            )}

            {result && (
              <div>
                <div
                  className={`mb-6 p-5 rounded-xl border ${
                    result.is_duplicate
                      ? 'bg-emerald-50 border-emerald-200'
                      : 'bg-amber-50 border-amber-200'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex items-center gap-3">
                      {result.is_duplicate ? (
                        <CheckCircle className="w-8 h-8 text-emerald-600" />
                      ) : (
                        <XCircle className="w-8 h-8 text-amber-600" />
                      )}
                      <div>
                        <h2 className="text-xl font-bold text-slate-900">
                          {result.is_duplicate ? 'Likely Duplicate Found' : 'No Exact Duplicate Found'}
                        </h2>
                        <p className="text-sm text-slate-600">
                          Top Confidence: <span className="font-semibold">{(result.confidence * 100).toFixed(1)}%</span>
                        </p>
                      </div>
                    </div>
                    <div className="flex gap-2 text-xs">
                      <span className="px-2.5 py-1 bg-white rounded-lg border border-slate-200 font-medium">
                        Mode: {result.retrieval_mode.toUpperCase()}
                      </span>
                      <span className="px-2.5 py-1 bg-white rounded-lg border border-slate-200 font-medium">
                        {result.latency_ms} ms
                      </span>
                    </div>
                  </div>
                </div>

                {result.similar_questions && result.similar_questions.length > 0 && (
                  <div>
                    <h3 className="text-lg font-semibold text-slate-800 mb-3">
                      Top Retrieved Questions
                    </h3>
                    <div className="space-y-3">
                      {result.similar_questions.map((item, index) => (
                        <div
                          key={index}
                          className="p-4 bg-slate-50 rounded-xl border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                        >
                          <p className="text-slate-800 font-medium flex-1">{item.question}</p>
                          <div className="flex items-center gap-2 shrink-0">
                            {item.retrieval_score !== null && item.retrieval_score !== undefined && (
                              <span className="px-2.5 py-1 bg-slate-200 text-slate-700 rounded-lg text-xs font-medium">
                                Retrieval: {(item.retrieval_score * 100).toFixed(1)}%
                              </span>
                            )}
                            <span className="px-3 py-1 bg-blue-100 text-blue-800 rounded-lg text-xs font-bold">
                              {item.cross_encoder_score !== null && item.cross_encoder_score !== undefined
                                ? `Rerank: ${(item.cross_encoder_score * 100).toFixed(1)}%`
                                : `Score: ${(item.score * 100).toFixed(1)}%`}
                            </span>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* TAB 2: Pairwise Compare */}
        {activeTab === 'compare' && (
          <div className="bg-white rounded-2xl shadow-xl p-6 md:p-8 border border-slate-100">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-5">
              <h2 className="text-lg font-semibold text-slate-800">Compare Two Questions Directly</h2>
              <div className="flex gap-2">
                {SAMPLE_PAIRS.map((pair, idx) => (
                  <button
                    key={idx}
                    onClick={() => {
                      setQ1(pair.q1)
                      setQ2(pair.q2)
                    }}
                    className="text-xs px-3 py-1.5 bg-slate-100 hover:bg-blue-50 hover:text-blue-700 rounded-lg font-medium transition-colors"
                  >
                    Load {pair.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-5">
              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">Question 1</label>
                <textarea
                  rows={3}
                  value={q1}
                  onChange={(e) => setQ1(e.target.value)}
                  placeholder="Enter first question..."
                  className="w-full px-4 py-3 border border-slate-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none text-sm"
                />
              </div>
              <div>
                <label className="block text-sm font-medium text-slate-700 mb-1.5">Question 2</label>
                <textarea
                  rows={3}
                  value={q2}
                  onChange={(e) => setQ2(e.target.value)}
                  placeholder="Enter second question..."
                  className="w-full px-4 py-3 border border-slate-300 rounded-xl focus:ring-2 focus:ring-blue-500 outline-none text-sm"
                />
              </div>
            </div>

            <button
              onClick={handleCompare}
              disabled={compareLoading || !q1.trim() || !q2.trim()}
              className="w-full sm:w-auto px-6 py-3 bg-blue-600 text-white rounded-xl hover:bg-blue-700 disabled:bg-slate-300 disabled:cursor-not-allowed flex items-center justify-center gap-2 font-medium transition-colors"
            >
              {compareLoading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Comparing...
                </>
              ) : (
                <>
                  <GitCompare className="w-5 h-5" />
                  Compare Pair
                </>
              )}
            </button>

            {compareError && (
              <div className="mt-5 p-4 bg-red-50 border border-red-200 rounded-xl text-red-700 text-sm">
                {compareError}
              </div>
            )}

            {compareResult && (
              <div className="mt-6 p-5 rounded-xl border border-slate-200 bg-slate-50">
                <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
                  <div className="flex items-center gap-3">
                    {compareResult.is_duplicate ? (
                      <CheckCircle className="w-8 h-8 text-emerald-600" />
                    ) : (
                      <XCircle className="w-8 h-8 text-red-500" />
                    )}
                    <div>
                      <h3 className="text-xl font-bold text-slate-900">
                        {compareResult.is_duplicate ? 'Duplicate Questions' : 'Not Duplicates'}
                      </h3>
                      <p className="text-xs text-slate-500">Evaluated in {compareResult.latency_ms} ms</p>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="bg-white p-4 rounded-xl border border-slate-200">
                    <div className="text-xs text-slate-500 mb-1">Bi-Encoder Cosine Similarity</div>
                    <div className="text-2xl font-bold text-indigo-600">
                      {(compareResult.bi_encoder_similarity * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="bg-white p-4 rounded-xl border border-slate-200">
                    <div className="text-xs text-slate-500 mb-1">Cross-Encoder Probability</div>
                    <div className="text-2xl font-bold text-blue-600">
                      {(compareResult.cross_encoder_score * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

export default App
