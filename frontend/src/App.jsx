import { useEffect, useState } from "react";
import { getEvaluation, getHealth, querySentinel } from "./api/sentinelApi.js";
import ModelEvaluation from "./components/ModelEvaluation.jsx";
import "./App.css";

const EXAMPLES = [
  "What are common symptoms of asthma?",
  "How are current insulin preparations produced?",
  "What evidence supports a diagnosis of diabetes?",
];

function percentage(value) {
  return `${Math.round((Number(value) || 0) * 100)}%`;
}

function App() {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(3);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [backend, setBackend] = useState("checking");
  const [evaluation, setEvaluation] = useState(null);
  const [evaluationError, setEvaluationError] = useState("");

  useEffect(() => {
    let active = true;
    getHealth()
      .then((health) => {
        if (active) {
          setBackend(health.faithfulness_model_ready ? "ready" : "model-missing");
        }
      })
      .catch(() => {
        if (active) setBackend("offline");
      });
    getEvaluation()
      .then((report) => {
        if (active) setEvaluation(report);
      })
      .catch((requestError) => {
        if (active) setEvaluationError(requestError.message || "Unable to load evaluation metrics.");
      });
    return () => {
      active = false;
    };
  }, []);

  async function submit(event) {
    event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion || loading) return;

    setLoading(true);
    setError("");
    setResult(null);
    try {
      setResult(await querySentinel(trimmedQuestion, Number(topK)));
    } catch (requestError) {
      setError(requestError.message || "Unable to reach the Sentinel API.");
    } finally {
      setLoading(false);
    }
  }

  function useExample(example) {
    setQuestion(example);
    setError("");
    setResult(null);
  }

  const conformal = result?.conformal;
  const predictionSet = conformal?.prediction_set;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Sentinel home">
          <span className="brand-mark" aria-hidden="true">S</span>
          <span>
            <strong>sentinel</strong>
            <small>evidence review</small>
          </span>
        </a>
        <div className={`service-status status-${backend}`} role="status">
          <span className="status-dot" />
          {backend === "ready" && "RoBERTa LoRA ready"}
          {backend === "checking" && "Checking model"}
          {backend === "offline" && "API unavailable"}
          {backend === "model-missing" && "RoBERTa LoRA unavailable"}
        </div>
      </header>

      <section className="hero">
        <div className="eyebrow"><span /> MEDICAL EVIDENCE ASSISTANT</div>
        <h1>Answers grounded in<br /><em>verified evidence.</em></h1>
        <p>
          Ask a medical question. Sentinel retrieves supporting textbook
          passages, then checks the generated answer with its RoBERTa LoRA
          faithfulness model.
        </p>
      </section>

      <ModelEvaluation evaluation={evaluation} error={evaluationError} />

      <section className="query-panel" aria-label="Ask Sentinel">
        <form onSubmit={submit}>
          <label htmlFor="question">Your question</label>
          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder="Ask a question to review against medical sources..."
            rows={3}
            maxLength={2000}
            required
          />
          <div className="form-footer">
            <label className="results-control" htmlFor="top-k">
              Evidence passages
              <select
                id="top-k"
                value={topK}
                onChange={(event) => setTopK(event.target.value)}
              >
                {[3, 5, 8, 10].map((count) => (
                  <option key={count} value={count}>{count}</option>
                ))}
              </select>
            </label>
            <button type="submit" disabled={loading || !question.trim()}>
              {loading ? "Reviewing evidence…" : "Review answer"}
              {!loading && <span aria-hidden="true"> ↗</span>}
            </button>
          </div>
        </form>

        <div className="examples">
          <span>TRY AN EXAMPLE</span>
          {EXAMPLES.map((example) => (
            <button key={example} type="button" onClick={() => useExample(example)}>
              {example}
            </button>
          ))}
        </div>
      </section>

      {error && (
        <div className="error-banner" role="alert">
          <strong>Request failed</strong>
          <span>{error}</span>
          {backend !== "ready" && (
            <small>Start the FastAPI backend and confirm the RoBERTa LoRA model can load.</small>
          )}
        </div>
      )}

      {loading && (
        <div className="loading-card" role="status">
          <span className="spinner" />
          Retrieving evidence and checking answer faithfulness…
        </div>
      )}

      {result && (
        <section className="results" aria-live="polite">
          <div className={`decision-card decision-${result.decision?.toLowerCase()}`}>
            <div className="decision-icon" aria-hidden="true">
              {result.decision === "ANSWER" ? "✓" : "!"}
            </div>
            <div>
              <span className="section-kicker">SENTINEL DECISION</span>
              <h2>{result.decision === "ANSWER" ? "Evidence supports an answer" : "Not enough confidence to answer"}</h2>
              {result.reason && <p>{result.reason}</p>}
            </div>
            <span className="decision-label">{result.decision}</span>
          </div>

          {result.answer && (
            <article className="content-card answer-card">
              <div className="card-heading">
                <div>
                  <span className="section-kicker">RESPONSE</span>
                  <h2>Answer</h2>
                </div>
              </div>
              <p className="answer-text">{result.answer}</p>
            </article>
          )}

          <div className="metrics-grid">
            <article className="content-card metric-card">
              <span className="section-kicker">MODEL ASSESSMENT</span>
              <h2>Faithfulness</h2>
              <div className="metric-value">{percentage(result.faithfulness_probability)}</div>
              <div className="meter" aria-label={`Faithfulness ${percentage(result.faithfulness_probability)}`}>
                <span style={{ width: percentage(result.faithfulness_probability) }} />
              </div>
              <p>RoBERTa LoRA score · {result.classifier_label || "UNASSESSED"}</p>
            </article>

            <article className="content-card conformal-card">
              <span className="section-kicker">UNCERTAINTY CHECK</span>
              <h2>Conformal prediction</h2>
              {conformal?.status === "calibrated" ? (
                <>
                  <div className="prediction-set">
                    {predictionSet?.length
                      ? predictionSet.map((label) => <span key={label}>{label}</span>)
                      : <span>Empty set — abstain</span>}
                  </div>
                  <p>
                    {`Target error rate: ${percentage(conformal.alpha)} · `}
                    {`${conformal.calibration_size} calibration examples`}
                  </p>
                </>
              ) : (
                <p className="not-calibrated">
                  Not calibrated yet. This result uses the model&apos;s existing
                  threshold; no conformal coverage guarantee is available.
                </p>
              )}
            </article>
          </div>

          <section className="evidence-section">
            <div className="evidence-heading">
              <div>
                <span className="section-kicker">RETRIEVED SOURCES</span>
                <h2>Evidence reviewed</h2>
              </div>
              <span className="evidence-count">
                {result.retrieved_chunks?.length || 0} passages
              </span>
            </div>
            {result.retrieved_chunks?.length ? (
              <div className="evidence-list">
                {result.retrieved_chunks.map((chunk, index) => (
                  <article className="content-card evidence-card" key={chunk.id || index}>
                    <div className="evidence-meta">
                      <span className="source-number">{String(index + 1).padStart(2, "0")}</span>
                      <h3>{chunk.title || "Medical source"}</h3>
                      {chunk.confidence && (
                        <span className={`confidence confidence-${chunk.confidence}`}>
                          {chunk.confidence}
                        </span>
                      )}
                    </div>
                    <p>{chunk.text}</p>
                  </article>
                ))}
              </div>
            ) : (
              <div className="empty-evidence">No supporting passages were retrieved.</div>
            )}
          </section>
          <p className="medical-disclaimer">
            Research prototype only. This tool is not a diagnosis or substitute
            for advice from a qualified healthcare professional.
          </p>
        </section>
      )}

      {!result && !loading && (
        <footer className="page-footer">
          <span>Retrieval-augmented medical answer review</span>
          <span>Research prototype · Not for clinical decisions</span>
        </footer>
      )}
    </main>
  );
}

export default App;
