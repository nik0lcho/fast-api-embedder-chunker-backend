import subprocess
from pathlib import Path
from app.celery_app import celery_app
from app.config import BASE_JOB_DIR
import os
import logging

log = logging.getLogger(__name__)

@celery_app.task(bind=True)
def run_pipeline(self, payload: dict):
    job_id = self.request.id
    job_dir = Path(BASE_JOB_DIR) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    composite_path = job_dir / "composite_chunks.jsonl"

    chunk_cmd = [
        "python", "-m", "scripts.chunk_codebase",
        payload["repo_path"],
        "--repo-id", payload["repo_id"],
        "--target-tokens", str(payload["target_tokens"]),
        "--tolerance", str(payload["tolerance"]),
        "--overlap-tokens", str(payload["overlap_tokens"]),
        "--output-dir", str(job_dir),
    ]

    log.info("starting chunk step", extra={"job_id": job_id})
    subprocess.run(chunk_cmd, check=True)

    # Fail fast if chunk output missing
    if not composite_path.exists():
        raise FileNotFoundError(f"Expected chunk output not found: {composite_path}")

    embed_cmd = [
        "python", "-m", "scripts.embedder",
        "--input", str(composite_path)
    ]

    log.info("starting embed step", extra={"job_id": job_id})
    subprocess.run(embed_cmd, check=True)

    return {"status": "completed"}
