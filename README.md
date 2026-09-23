# PM Task RAG Backend

A typed FastAPI backend for document ingestion, custom retrieval-augmented
generation, conversational memory, and LLM-assisted interview booking.

## Features

- Upload `.pdf` and `.txt` documents.
- Choose fixed-size or semantic chunking.
- Generate OpenAI embeddings and store vectors in Qdrant.
- Persist document and chunk metadata in PostgreSQL.
- Answer multi-turn questions with a custom RAG pipeline.
- Store chat history and booking state in Redis.
- Extract interview name, email, date, and time with structured LLM output.
- Save completed bookings in PostgreSQL.
- Health checks for PostgreSQL, Redis, and Qdrant.

The project does not use FAISS, Chroma, or `RetrievalQAChain`.

## Requirements

- Python 3.12 or newer
- `uv`
- Docker and Docker Compose
- An OpenAI API key

## Quick Start

Install dependencies and create local configuration:

```bash
uv sync
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`, then start PostgreSQL, Redis, and Qdrant:

```bash
docker compose up -d
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

### Local Infrastructure

The included [docker-compose.yml](docker-compose.yml) provisions all required
local infrastructure:

| Service | Container image | Host port | Local connection | Default credentials |
| --- | --- | ---: | --- | --- |
| PostgreSQL | `postgres:16-alpine` | `5432` | `postgresql+asyncpg://postgres:postgres@localhost:5432/ragdb` | user `postgres`, password `postgres`, database `ragdb` |
| Redis | `redis:7-alpine` | `6379` | `redis://localhost:6379/0` | no password |
| Qdrant | `qdrant/qdrant:latest` | `6333` | `http://localhost:6333` | no authentication |

Start the services and confirm their containers are healthy:

```bash
docker compose up -d
docker compose ps
```

The PostgreSQL and Redis containers include Docker health checks. Qdrant is
available at `http://localhost:6333/dashboard` and its API is available at
`http://localhost:6333`. After the containers are ready, apply the database
migrations and start the API:

```bash
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --port 8000
```

Check all three dependencies through the application health endpoint:

```bash
curl http://localhost:8000/health
```

Stop the local services when finished:

```bash
docker compose down
```

To remove the persisted PostgreSQL and Qdrant data volumes as well:

```bash
docker compose down -v
```

The API is available at `http://localhost:8000`. Interactive OpenAPI
documentation is available at `http://localhost:8000/docs`, and the service
health endpoint is `http://localhost:8000/health`.

## Configuration

All settings are read from environment variables or `.env`. The template is
available in [.env.example](.env.example). The default local services are:

| Service    | Default                                                       |
| ---------- | ------------------------------------------------------------- |
| PostgreSQL | `postgresql+asyncpg://postgres:postgres@localhost:5432/ragdb` |
| Redis      | `redis://localhost:6379/0`                                    |
| Qdrant     | `http://localhost:6333`                                       |

The default embedding model is `text-embedding-3-small`, with a vector size of 1536. Update `QDRANT_VECTOR_SIZE` if you use a different embedding model.

## API Examples

Upload a document using the semantic chunker:

```bash
curl -X POST 'http://localhost:8000/api/v1/documents?chunking_strategy=semantic' \
  -F 'file=@path/to/document.pdf'
```

Ask a question using a persistent chat session:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-session","message":"What does the document say about refunds?"}'
```

Read the stored conversation history:

```bash
curl http://localhost:8000/api/v1/chat/demo-session/history
```

Interview booking is handled through the chat endpoint. The assistant asks for
any missing name, email, date, or time, then persists the completed booking.

## Seed Data

Ingest a local PDF or text file through the production ingestion pipeline:

```bash
uv run python scripts/seed_data.py path/to/document.pdf \
  --chunking-strategy semantic
```

## Development

Run tests, linting, and compilation checks with:

```bash
uv run pytest
uv run ruff check app tests scripts alembic
uv run python -m compileall -q app scripts alembic
```

## Project Structure

```text
app/
  api/          FastAPI routes
  db/           SQLAlchemy sessions and repositories
  llm/          LLM protocol and OpenAI client
  models/       PostgreSQL ORM models
  schemas/      Request and response schemas
  services/     Ingestion, RAG, booking, memory, embeddings, and vectors
alembic/        Database migrations
scripts/        Local operational commands
tests/          Unit and integration test suites
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
