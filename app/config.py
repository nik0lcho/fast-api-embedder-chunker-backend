import os
from dotenv import load_dotenv
from pathlib import Path
load_dotenv(Path(".env"))


REDIS_BROKER_URL = os.getenv("REDIS_BROKER_URL", "redis://localhost:6379/0")
REDIS_BACKEND_URL = os.getenv("REDIS_BACKEND_URL", "redis://localhost:6379/1")

VECTOR_DB_URL = os.getenv("VECTOR_DB_URL")
VECTOR_DB_API_KEY = os.getenv("VECTOR_DB_API_KEY")

# Postgres settings used by scripts/embedder.py
PGHOST = os.getenv("PGHOST", "localhost")
PGPORT = os.getenv("PGPORT", "5432")
PGUSER = os.getenv("PGUSER", "postgres")
PGPASSWORD = os.getenv("PGPASSWORD", "postgres")
PGDATABASE = os.getenv("PGDATABASE", "rag_db1")
PGMAINTENANCE_DB = os.getenv("PGMAINTENANCE_DB", "postgres")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

BASE_JOB_DIR = os.getenv("BASE_JOB_DIR", "/tmp")
