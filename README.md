# AI-Powered Service Desk

An independent Python portfolio project for answering support questions, classifying tickets and looking up synthetic ticket status.

## Features
- FastAPI REST endpoints and interactive Swagger documentation
- OpenAI chat and embedding APIs
- Retrieval-augmented generation (RAG) with ChromaDB cosine similarity search
- Prompt-based ticket classification with Pydantic validation
- Read-only LLM function calling for demo ticket lookup
- Docker and automated pytest checks through GitHub Actions

## Architecture

User request → FastAPI → ChromaDB retrieval → OpenAI → answer and retrieved source IDs.

The classification endpoint uses structured JSON output. The assistant endpoint allows a single round of read-only tool calls.

## Run locally

Requires Python 3.11 and an OpenAI API key with API billing/access enabled.

```bash
pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY in .env locally. Never commit it.
uvicorn app:app --reload
```

Open http://localhost:8000/docs to try the endpoints.

| Endpoint | Example message |
| --- | --- |
| GET /health | No body |
| POST /answer | My verification code did not arrive |
| POST /classify | I cannot access my account |
| POST /assistant | What is the status of DEMO-100? |

POST requests use JSON: `{"message":"My verification code did not arrive"}`.

## Docker

```bash
docker build -t ai-service-desk .
docker run --env-file .env -p 8000:8000 ai-service-desk
```

## Tests

```bash
python -m pytest -q
```

Tests do not require a paid API key. Live AI calls require separate manual verification.

## Scope and limitations

All documents and tickets are synthetic. ChromaDB uses an in-memory collection rebuilt when the process restarts. Retrieved sources are candidates, not verified citations. This is a learning and portfolio prototype, not a production service: authentication, rate limiting, persistent storage, comprehensive evaluation and monitoring are not included. Do not send real personal data or secrets to the API.
