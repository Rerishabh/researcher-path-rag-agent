# Researcher | The Arcade

An AI-powered Google Cloud skill badge recommendation agent built for the Google Cloud Arcade.

## Architecture & Features

- **Retrieval-Augmented Generation (RAG):** Embeds user queries via `ML.GENERATE_EMBEDDING` and retrieves top-4 matching skill badges from `arcade_knowledge.badge_embeddings` using BigQuery `VECTOR_SEARCH`.
- **Grounded Generation:** Uses `gemini-3.5-flash` via the Google Gen AI SDK on Vertex AI (`location="global"`) with strict catalog-only grounding and clickable source attribution.
- **Web Chat Interface & Guardrails:** Serves an interactive Flask web UI with per-IP rate limiting (20 requests/minute), lifetime token cost tracking, and `X-Verify-Token` verification support.

## Architecture Diagram

## Architecture Diagram

```mermaid
flowchart TD
    User["User Browser / Researcher Web UI"]
    App["Google Cloud Run / Flask + Gunicorn"]

    subgraph Guardrails["Runtime Guardrails"]
        RL["Per-IP Rate Limiter / 20 requests per minute"]
        Budget["Lifetime Cost Guard / Token Cost Tracking"]
        Verify["X-Verify-Token / Verification Check"]
    end

    subgraph BigQuery["Google BigQuery"]
        Embed["ML.GENERATE_EMBEDDING"]
        Search["VECTOR_SEARCH / Top-4 Badge Matches"]
        Embed --> Search
    end

    Gemini["Vertex AI / Gemini 3.5 Flash"]

    User -->|"POST /chat"| App
    App --> RL
    RL --> Budget
    Budget --> Verify
    Verify --> Embed
    Search -->|"Retrieved Badge Context and Source Links"| App
    App -->|"Grounded Prompt and Session History"| Gemini
    Gemini -->|"Catalog-Grounded Answer"| App
    App -->|"Markdown Response and Clickable Badge Links"| User
```

## Tech Stack

- **Backend:** Python 3.11, Flask, Gunicorn
- **AI & Retrieval:** Google Gen AI SDK (`google-genai`), Vertex AI (`gemini-3.5-flash`), BigQuery (`VECTOR_SEARCH`, `ML.GENERATE_EMBEDDING`)
- **Deployment:** Docker, Google Cloud Run (`us-central1`)

## Project Structure

```text
researcher-path-rag-agent/
├── main.py
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

## Local & Cloud Run Deployment

### Required Environment Variables

- `DEVSHELL_PROJECT_ID`: Google Cloud project ID hosting BigQuery and Vertex AI.
- `VERIFY_TOKEN` (optional): Verification token for automated endpoint checks.

### Deploy to Cloud Run

```bash
gcloud run deploy arcade-agent \
  --source . \
  --region us-central1 \
  --no-invoker-iam-check \
  --max-instances=1 \
  --set-env-vars DEVSHELL_PROJECT_ID=researcher-path-rag-agent
```

## Disclaimer

This project was developed as part of a Google Cloud Arcade learning challenge.
