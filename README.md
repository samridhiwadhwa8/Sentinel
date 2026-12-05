# Sentinel Retrieval

Sentinel Retrieval is a medical evidence-review prototype. It combines hybrid retrieval over MedRAG textbook passages with grounded answer generation, a RoBERTa LoRA faithfulness classifier, and optional split-conformal uncertainty checks.

The UI can show the retrieved sources and the final `ANSWER` or `ABSTAIN` decision. Sentinel is a research tool, not a diagnostic system or a substitute for qualified medical advice.

## Features

- React/Vite evidence-review interface
- FastAPI backend with health and evaluation endpoints
- Dense retrieval using `all-MiniLM-L6-v2`
- Sparse BM25 retrieval with Reciprocal Rank Fusion
- Rejects queries without a recognized medical topic before retrieval
- Retrieval fallback containing accredited textbook excerpts
- Grounded answer generation through local Ollama
- Extractive fallback when Ollama is unavailable
- RoBERTa LoRA faithfulness classification
- Faithfulness and conformal abstention safeguards
- Model evaluation dashboard

## Architecture

```mermaid
flowchart TD
    UI[React/Vite evidence review UI] -->|POST /api/sentinel| API[FastAPI API]
    UI -->|GET /api/health| API
    UI -->|GET /api/evaluation| API
    API --> ORCH[Sentinel orchestrator]
    ORCH --> DOMAIN{Recognized medical topic?}
    DOMAIN -->|Yes| RETRIEVE[Retrieve evidence]
    DOMAIN -->|No| ABSTAIN_DOMAIN[ABSTAIN: not a medical query]

    subgraph Retrieval
        RETRIEVE --> FULL{Full MedRAG index loaded?}
        FULL -->|Yes| DENSE[MiniLM dense search]
        FULL -->|Yes| BM25[BM25 sparse search]
        DENSE --> RRF[Reciprocal Rank Fusion]
        BM25 --> RRF
        RRF --> CHUNKS[Top-K evidence chunks]
        FULL -->|No| FALLBACK[Rank built-in textbook excerpts]
        FALLBACK --> CHUNKS
        MEDRAG[MedRAG textbooks] --> CHROMA[ChromaDB]
        CHROMA --> DENSE
    end

    CHUNKS --> EVIDENCE{Evidence retrieved?}
    EVIDENCE -->|No| ABSTAIN_EMPTY[ABSTAIN: no evidence]
    EVIDENCE -->|Yes| OLLAMA{Ollama available?}
    OLLAMA -->|Yes| GENERATE[Generate answer from evidence]
    OLLAMA -->|No| EXTRACT[Extractive answer fallback]
    GENERATE --> CHECK[RoBERTa LoRA faithfulness check]
    EXTRACT --> CHECK
    CHECK --> CONFORMAL[Optional split-conformal check]
    CONFORMAL --> DECISION{Safety decision}
    DECISION -->|Threshold and uncertainty checks pass| ANSWER[ANSWER]
    DECISION -->|Low confidence or uncertain| ABSTAIN[ABSTAIN]
    ANSWER --> RESULT[Answer, sources, decision, metrics]
    ABSTAIN --> RESULT
    ABSTAIN_EMPTY --> RESULT
    ABSTAIN_DOMAIN --> RESULT
    RESULT --> UI
```

## Request Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI
    participant API as FastAPI
    participant Retrieval
    participant Ollama
    participant Classifier

    User->>UI: Enter a medical question
    UI->>API: POST /api/sentinel
    API->>Retrieval: retrieve(question, top_k)

    alt Full MedRAG index is available
        Retrieval->>Retrieval: Dense search + BM25 + RRF
    else Full index is unavailable
        Retrieval->>Retrieval: Rank built-in textbook excerpts
    end

    Retrieval-->>API: Evidence chunks and confidence
    API->>Ollama: Generate from retrieved chunks only
    Ollama-->>API: Grounded answer or extraction fallback
    API->>Classifier: Score answer against evidence
    Classifier-->>API: Faithfulness probability and label
    API->>API: Apply threshold and conformal checks
    API-->>UI: Answer, sources, decision, and metrics
    UI-->>User: Show result or abstention reason
```

## Decision Gates

```mermaid
flowchart TD
    Q[Incoming question] --> D0{Recognized medical topic?}
    D0 -->|No| A0[ABSTAIN: not a medical query]
    D0 -->|Yes| START[Retrieved evidence]
    START --> G1{Any evidence?}
    G1 -->|No| A1[ABSTAIN: no evidence]
    G1 -->|Yes| G2{All chunks low confidence<br/>or out of domain?}
    G2 -->|Yes| A2[ABSTAIN: out of domain]
    G2 -->|No| G3{Generated answer indicates<br/>insufficient evidence?}
    G3 -->|Yes| A3[ABSTAIN: insufficient evidence]
    G3 -->|No| G4{Faithfulness score meets threshold?}
    G4 -->|No| A4[ABSTAIN: below threshold]
    G4 -->|Yes| G5{Conformal calibration available?}
    G5 -->|No| ANSWER[ANSWER]
    G5 -->|Yes| G6{Prediction set is exactly<br/>FAITHFUL?}
    G6 -->|Yes| ANSWER
    G6 -->|No| A5[ABSTAIN: conformal uncertainty]
```

## Project Structure

```text
sentinel-retrieval/
├── api.py                         # FastAPI application
├── src/
│   ├── sentinel.py                # End-to-end decision orchestration
│   ├── retrieve.py                # Dense, BM25, RRF, and fallback retrieval
│   ├── llm.py                     # Ollama integration and extractive fallback
│   ├── faithfulness.py            # Faithfulness model and fallback checker
│   ├── conformal.py               # Split-conformal prediction sets
│   ├── evaluation.py              # Evaluation dashboard loader
│   └── build_database.py          # MedRAG ChromaDB index builder
├── frontend/
│   └── src/
│       ├── App.jsx                # Main evidence-review UI
│       └── api/sentinelApi.js     # Backend API client
├── models/
│   └── sentinel_faithfulness_roberta_lora/
│       ├── adapter_model.safetensors
│       ├── adapter_config.json
│       ├── threshold.json
│       ├── evaluation.json
│       └── tokenizer assets
└── tests/
```

## Requirements

- Python 3.10 or newer
- Node.js 18 or newer
- npm
- Ollama
- Sufficient disk and memory for the local language and embedding models

The first run of retrieval may download the MedRAG/textbooks dataset and sentence-transformer assets.

## Setup

### 1. Create a Python environment

From the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install peft
```

If PowerShell blocks activation, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
. .\.venv\Scripts\Activate.ps1
```

### 2. Install and start Ollama

Install Ollama, then run the configured model:

```powershell
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

Ollama must remain available at `http://localhost:11434`. If it is offline or times out, Sentinel uses an extractive grounding fallback instead of failing the request.

### 3. Prepare the full retrieval index

The application loads `MedRAG/textbooks` and may fall back to a built-in index if the full dataset cannot be loaded.

To build a persistent ChromaDB index:

```powershell
python src\build_database.py
```

The index is written under `data/chroma_db` and is used automatically by `src/retrieve.py`.

### 4. Start the backend

```powershell
python api.py
```

The API runs at `http://127.0.0.1:8000`. Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### 5. Start the frontend

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Vite proxies `/api` requests to `http://127.0.0.1:8000`.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend and faithfulness-model readiness |
| `GET` | `/api/evaluation` | Saved classifier test metrics |
| `POST` | `/api/sentinel` | Retrieve evidence, generate, verify, and decide |

Example request:

```powershell
$body = @{
    question = "What are common symptoms of asthma?"
    top_k = 3
} | ConvertTo-Json

Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/api/sentinel" `
  -ContentType "application/json" `
  -Body $body
```

Example response fields:

```json
{
  "question": "What are common symptoms of asthma?",
  "retrieved_chunks": [],
  "answer": "...",
  "faithfulness_probability": 0.82,
  "unfaithfulness_probability": 0.18,
  "classifier_label": "FAITHFUL",
  "conformal": {
    "status": "calibrated",
    "prediction_set": ["FAITHFUL"],
    "alpha": 0.1,
    "calibration_size": 200
  },
  "decision": "ANSWER",
  "reason": null
}
```

## Decision Policy

Sentinel returns `ANSWER` only when all of the following conditions hold:

- At least one evidence chunk was retrieved.
- Retrieved evidence is not entirely low-confidence or out-of-domain.
- The generated answer does not contain an explicit evidence-abstention phrase.
- Faithfulness probability meets the configured threshold.
- The conformal prediction set is either unavailable or uniquely contains `FAITHFUL`.

Otherwise, Sentinel returns `ABSTAIN` with a reason explaining the evidence or uncertainty issue.

The threshold is loaded from `models/sentinel_faithfulness_roberta_lora/threshold.json`.

## Testing

Run the Python test suite from the project root:

```powershell
python -m pytest tests test_sentinel.py
```

Build the frontend:

```powershell
cd frontend
npm run build
```

You can also run the basic pipeline directly:

```powershell
python test_sentinel.py
```

## Notes

- The full MedRAG index loader is resilient: startup falls back to built-in excerpts if its dependencies or dataset are unavailable.
- The faithfulness module prefers the local RoBERTa LoRA adapter and can report the service as degraded if it cannot load.
- Conformal output is only calibrated when `conformal_calibration.json` is present and valid.
- Answers should be treated as evidence summaries rather than clinical recommendations.

## Disclaimer

This project is an educational and research prototype. It is not approved for diagnosis, treatment decisions, emergency triage, or other clinical use. Users should consult qualified healthcare professionals for personal medical advice.
