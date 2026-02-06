from celery import Celery
from app.config import REDIS_BROKER_URL, REDIS_BACKEND_URL

celery_app = Celery(
    "pipeline",
    broker=REDIS_BROKER_URL,
    backend=REDIS_BACKEND_URL,
    include=["app.tasks"],
)

celery_app.conf.update(
    task_track_started=True,
    result_extended=True,
)
