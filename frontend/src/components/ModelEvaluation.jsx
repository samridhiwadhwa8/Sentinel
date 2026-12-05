function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function MetricCard({ label, value, description }) {
  return (
    <article className="evaluation-metric">
      <span>{label}</span>
      <strong>{percent(value)}</strong>
      <small>{description}</small>
    </article>
  );
}

function ConfusionMatrix({ matrix }) {
  const maximum = Math.max(...matrix.flat(), 1);
  const cells = [
    { row: 0, column: 0, label: "Correctly flagged unfaithful", value: matrix[0][0] },
    { row: 0, column: 1, label: "Missed unfaithful answer", value: matrix[0][1] },
    { row: 1, column: 0, label: "Faithful answer flagged", value: matrix[1][0] },
    { row: 1, column: 1, label: "Correctly flagged faithful", value: matrix[1][1] },
  ];

  return (
    <div className="matrix-wrap">
      <div className="matrix-axis matrix-axis-top">Predicted label</div>
      <div className="matrix-body">
        <div className="matrix-axis matrix-axis-side">Actual label</div>
        <div className="matrix-content">
          <div className="matrix-labels"><span>UNFAITHFUL</span><span>FAITHFUL</span></div>
          <div className="matrix-grid">
            {cells.map((cell) => {
              const isCorrect = cell.row === cell.column;
              const opacity = 0.08 + 0.72 * (cell.value / maximum);
              return (
                <div
                  className={`matrix-cell ${isCorrect ? "matrix-correct" : "matrix-error"}`}
                  key={`${cell.row}-${cell.column}`}
                  style={{ "--cell-opacity": opacity }}
                  title={`${cell.label}: ${cell.value.toLocaleString()}`}
                >
                  <strong>{cell.value.toLocaleString()}</strong>
                  <small>{cell.label}</small>
                </div>
              );
            })}
          </div>
          <div className="matrix-labels matrix-row-labels">
            <span>UNFAITHFUL</span><span>FAITHFUL</span>
          </div>
        </div>
      </div>
      <div className="matrix-legend">
        <span><i className="legend-correct" /> Correct</span>
        <span><i className="legend-error" /> Misclassified</span>
      </div>
    </div>
  );
}

function RiskCoverageChart({ points }) {
  const width = 620;
  const height = 270;
  const padding = { top: 16, right: 18, bottom: 42, left: 52 };
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;
  const maxRisk = Math.max(...points.map((point) => point.unfaithful_risk), 0.1);
  const yMax = Math.min(1, Math.ceil(maxRisk * 10) / 10);
  const coordinates = points.map((point) => ({
    x: padding.left + point.coverage * chartWidth,
    y: padding.top + chartHeight - (point.unfaithful_risk / yMax) * chartHeight,
  }));
  const line = coordinates.map((point) => `${point.x},${point.y}`).join(" ");
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((fraction) => fraction * yMax);

  return (
    <div className="chart-frame">
      <svg
        className="risk-chart"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Unfaithful answer risk as a function of answer coverage"
      >
        {yTicks.map((tick) => {
          const y = padding.top + chartHeight - (tick / yMax) * chartHeight;
          return (
            <g key={tick}>
              <line x1={padding.left} y1={y} x2={width - padding.right} y2={y} className="chart-grid" />
              <text x={padding.left - 10} y={y + 4} textAnchor="end" className="chart-tick">
                {percent(tick)}
              </text>
            </g>
          );
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const x = padding.left + tick * chartWidth;
          return (
            <g key={tick}>
              <line x1={x} y1={padding.top} x2={x} y2={padding.top + chartHeight} className="chart-grid chart-grid-vertical" />
              <text x={x} y={height - padding.bottom + 20} textAnchor="middle" className="chart-tick">
                {percent(tick)}
              </text>
            </g>
          );
        })}
        <polyline points={line} className="risk-line" />
        {coordinates.filter((_, index) => index % 10 === 0 || index === coordinates.length - 1).map((point) => (
          <circle key={`${point.x}-${point.y}`} cx={point.x} cy={point.y} r="3" className="risk-point" />
        ))}
        <text x={padding.left + chartWidth / 2} y={height - 5} textAnchor="middle" className="chart-axis-label">
          Answer coverage
        </text>
        <text
          x="14"
          y={padding.top + chartHeight / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${padding.top + chartHeight / 2})`}
          className="chart-axis-label"
        >
          Unfaithful answer risk
        </text>
      </svg>
    </div>
  );
}

function ModelEvaluation({ evaluation, error }) {
  if (error) {
    return (
      <section className="evaluation-section">
        <div className="evaluation-heading">
          <div><span className="section-kicker">MODEL PERFORMANCE</span><h2>Evaluation dashboard</h2></div>
        </div>
        <div className="evaluation-error" role="status">
          Saved evaluation report unavailable: {error}
        </div>
      </section>
    );
  }

  if (!evaluation) {
    return (
      <section className="evaluation-section" aria-label="Model evaluation">
        <div className="evaluation-heading">
          <div><span className="section-kicker">MODEL PERFORMANCE</span><h2>Evaluation dashboard</h2></div>
          <span className="report-badge">Loading saved test report…</span>
        </div>
      </section>
    );
  }

  const test = evaluation.test;
  const testSize = evaluation.sizes.test.toLocaleString();
  const trainSize = evaluation.sizes.train.toLocaleString();
  const validationSize = evaluation.sizes.validation.toLocaleString();

  return (
    <section className="evaluation-section" aria-labelledby="evaluation-title">
      <div className="evaluation-heading">
        <div>
          <span className="section-kicker">MODEL PERFORMANCE</span>
          <h2 id="evaluation-title">Classifier evaluation</h2>
          <p>
            Saved held-out test results for {evaluation.model} on {evaluation.dataset}.
          </p>
        </div>
        <span className="report-badge">TEST SET · {testSize} EXAMPLES</span>
      </div>

      <div className="evaluation-metrics">
        <MetricCard label="Accuracy" value={test.accuracy} description="All test examples" />
        <MetricCard label="Unfaithful recall" value={test.unfaithful_recall} description="Unfaithful answers caught" />
        <MetricCard label="Unfaithful F1" value={test.unfaithful_f1} description="Precision / recall balance" />
        <MetricCard label="ROC-AUC" value={test.unfaithful_roc_auc} description="Class discrimination" />
      </div>

      <div className="evaluation-grid">
        <article className="content-card evaluation-chart-card">
          <div className="chart-heading">
            <div><span className="section-kicker">TEST SET</span><h3>Confusion matrix</h3></div>
            <span className="chart-caption">Rows: actual · Columns: predicted</span>
          </div>
          <ConfusionMatrix matrix={test.confusion_matrix} />
        </article>

        <article className="content-card evaluation-chart-card">
          <div className="chart-heading">
            <div><span className="section-kicker">SELECTIVE PREDICTION</span><h3>Risk vs. coverage</h3></div>
            <span className="chart-stat">AURC {test.aurc.toFixed(3)}</span>
          </div>
          <p className="chart-description">
            Unfaithful-answer rate among the highest-confidence predictions as more answers are included.
          </p>
          <RiskCoverageChart points={test.risk_coverage} />
        </article>
      </div>

      <div className="evaluation-footnote">
        <span>
          Precision {percent(test.unfaithful_precision)} · Macro F1 {percent(test.macro_f1)} · PR-AUC {percent(test.unfaithful_pr_auc)}
        </span>
        <span>
          Train {trainSize} / validation {validationSize} / test {testSize}
        </span>
      </div>
      <p className="evaluation-caveat">
        These are saved test-set evaluation results, not live query statistics or a clinical accuracy guarantee.
        The operating threshold was selected on the validation split to maximize UNFAITHFUL F1.
      </p>
    </section>
  );
}

export default ModelEvaluation;
