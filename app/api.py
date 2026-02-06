from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, field_validator
from celery.result import AsyncResult
from app.celery_app import celery_app
from app.tasks import run_pipeline


app = FastAPI()

class PipelineRequest(BaseModel):
    repo_path: str
    repo_id: str
    target_tokens: int = 300
    tolerance: int = 50
    overlap_tokens: int = 50

    @field_validator("repo_path")
    def repo_path_must_exist(cls, v: str):
        from pathlib import Path
        p = Path(v)
        if not p.exists() or not p.is_dir():
            raise ValueError("repo_path must be an existing directory on the server")
        # Basic sandbox: forbid root and home to reduce risk of arbitrary access
        forbidden = {"/", str(Path.home())}
        for f in forbidden:
            try:
                if p.resolve() == Path(f).resolve():
                    raise ValueError("repo_path not allowed")
            except Exception:
                pass
        return str(p.resolve())

@app.post("/jobs")
def start_job(req: PipelineRequest):
    task = run_pipeline.delay(req.dict())
    return {"job_id": task.id}

@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    result = AsyncResult(job_id, app=celery_app)

    info = result.info
    if isinstance(info, Exception):
        info = {"error": str(info)}
    else:
        try:
            info = jsonable_encoder(info)
        except Exception:
            info = {"info": str(info)}

    return {
        "job_id": job_id,
        "state": result.state,
        "info": info,
    }
