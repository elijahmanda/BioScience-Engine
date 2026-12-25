"""Long work, one job at a time, with progress and cancelling."""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

from ..pipeline import Cancelled

log = logging.getLogger(__name__)
Tell = Callable[[str, float], None]


@dataclass
class Job:
    kind: str
    title: str
    work: Callable[[Tell], dict]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: str = "waiting"  # waiting, running, done, failed, cancelled
    stage: str = "Waiting"
    share: float = 0.0
    error: str = ""
    result: dict = field(default_factory=dict)
    began: float = 0.0
    ended: float = 0.0
    stop: threading.Event = field(default_factory=threading.Event)

    def tell(self, stage: str, share: float) -> None:
        if self.stop.is_set():
            raise Cancelled("cancelled")
        self.stage, self.share = stage, share

    def public(self) -> dict:
        seconds = (self.ended or time.time()) - self.began if self.began else 0
        return {
            "id": self.id, "kind": self.kind, "title": self.title, "state": self.state,
            "stage": self.stage, "share": round(self.share, 4), "error": self.error,
            "result": self.result, "seconds": round(seconds, 1),
        }  # fmt: skip


class Jobs:
    KEEP = 50

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[Job] = queue.Queue()
        threading.Thread(target=self._loop, daemon=True, name="jobs").start()

    def add(self, kind: str, title: str, work: Callable[[Tell], dict]) -> dict:
        job = Job(kind, title, work)
        self._jobs[job.id] = job
        for old in list(self._jobs.values())[: -self.KEEP]:
            if old.state not in ("waiting", "running"):
                del self._jobs[old.id]
        self._queue.put(job)
        return job.public()

    def list(self) -> list[dict]:
        return [j.public() for j in reversed(list(self._jobs.values()))]

    def get(self, job_id: str) -> dict:
        return self._jobs[job_id].public()

    def cancel(self, job_id: str) -> dict:
        job = self._jobs[job_id]
        job.stop.set()
        if job.state == "waiting":
            job.state = job.stage = "cancelled"
        return job.public()

    def _loop(self) -> None:
        while True:
            job = self._queue.get()
            if job.stop.is_set():
                continue
            job.state, job.began = "running", time.time()
            try:
                job.result = job.work(job.tell)
                job.state, job.share, job.stage = "done", 1.0, "Done"
            except Cancelled:
                job.state = job.stage = "cancelled"
            except (OSError, ValueError, RuntimeError, MemoryError) as err:
                job.state, job.error = "failed", str(err) or type(err).__name__
            except Exception as err:
                log.exception("job %s failed", job.title)
                job.state, job.error = "failed", f"Unexpected error: {type(err).__name__}: {err}"
            job.ended = time.time()
