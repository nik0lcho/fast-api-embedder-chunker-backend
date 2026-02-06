## FastAPI code chunking + embedding pipeline

### What it does
- `POST /jobs` enqueues a Celery task that runs two long steps on the server:
  1) `scripts.chunk_codebase`: tree-sitter based chunking of a local repo path into JSONL chunks.
  2) `scripts.embedder`: embeds composite chunks with OpenAI and upserts into Postgres (with `vector` + `pg_trgm`).
- `GET /jobs/{id}` returns Celery task state and last info.

### Architecture (high level)
1) **API layer (FastAPI)** receives a job request and enqueues a Celery task.
2) **Celery worker** pulls the task from Redis and runs:
   - `scripts.chunk_codebase` to produce `atomic_chunks.jsonl` and `composite_chunks.jsonl`.
   - `scripts.embedder` to call OpenAI embeddings and upsert into Postgres.
3) **Postgres** stores chunk text + metadata + vector embeddings; **Redis** is the Celery broker/backend.

### Prerequisites
- Python environment with dependencies installed from `requirements.txt`.
- Redis running (broker + backend for Celery).
- Postgres running with extensions `vector` and `pg_trgm` installed.
- An OpenAI API key in `OPENAI_API_KEY`.

### Running locally
1) Start Redis (broker + backend): `docker compose up redis`.
2) Ensure Postgres is running locally with `vector` and `pg_trgm` extensions enabled for the target DB.
3) Env vars (example in `.env`):
   - `OPENAI_API_KEY`
   - `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE` (defaults point to localhost/rag_db1)
   - `PGMAINTENANCE_DB` (used for createdb; defaults to `postgres`)
   - `BASE_JOB_DIR` (where job outputs are stored; defaults to `/tmp`)
   - `REDIS_BROKER_URL`, `REDIS_BACKEND_URL` (default `redis://localhost:6379/0` and `/1`)
4) Install deps: `pip install -r requirements.txt`. Vue SFC parsing will use regex fallback by default; if you want tree-sitter-level Vue parsing, install a compatible binding (e.g. `pip install tree-sitter tree_sitter_vue3` if available for your platform). The chunker will gracefully fall back when the binding is absent.
5) Run the API server: `uvicorn app.api:app --reload`.
6) Run a worker: `celery -A app.celery_app.celery_app worker -l info`.

### Example `.env`
```dotenv
OPENAI_API_KEY=sk-...

PGHOST=localhost
PGPORT=5432
PGUSER=postgres
PGPASSWORD=postgres
PGDATABASE=rag_db1
PGMAINTENANCE_DB=postgres

BASE_JOB_DIR=/tmp

REDIS_BROKER_URL=redis://localhost:6379/0
REDIS_BACKEND_URL=redis://localhost:6379/1
```

### Create the Postgres extensions
Run this in `psql` connected to your target database:
```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
```

### Run a job from the terminal (curl)
Start a job:
```sh
curl -X POST http://127.0.0.1:8000/jobs \
  -H "Content-Type: application/json" \
  -d '{"repo_path":"/abs/path/to/repo","repo_id":"my-repo","target_tokens":300,"tolerance":50,"overlap_tokens":50}'
```

Check job status:
```sh
curl http://127.0.0.1:8000/jobs/<job_id>
```

Typical responses:
```json
{"job_id":"...","state":"STARTED","info":{"pid":12345,"hostname":"celery@host"}}
```
```json
{"job_id":"...","state":"SUCCESS","info":{"status":"completed"}}
```

### Run a job from the browser UI (FastAPI docs)
FastAPI exposes interactive docs:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

From Swagger UI:
1) Open `POST /jobs`, click **Try it out**, paste the JSON body, and **Execute**.
2) Copy the returned `job_id`.
3) Open `GET /jobs/{job_id}`, click **Try it out**, paste the ID, and **Execute**.

### API contract
- `POST /jobs` body:
  ```json
  {
    "repo_path": "/abs/path/to/repo",
    "repo_id": "my-repo",
    "target_tokens": 300,
    "tolerance": 50,
    "overlap_tokens": 50
  }
  ```
  - `repo_path` must be an existing directory on the server; root and home dirs are rejected.
- `GET /jobs/{id}` returns `{ job_id, state, info }` (Celery states: PENDING, STARTED, SUCCESS, FAILURE, etc.).

### Outputs
- Per-job folder under `BASE_JOB_DIR/<job_id>/` containing `atomic_chunks.jsonl` and `composite_chunks.jsonl`.

### Notes
- Chunking can take ~2 minutes; embedding may take ~1 hour. Tasks run asynchronously via Celery.
- If Vue SFCs are present, make sure `tree-sitter-vue3` installs correctly (wheel availability varies by platform).
