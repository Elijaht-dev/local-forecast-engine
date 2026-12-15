"""Durable queue, forecast archive, and versioned local storage."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import time
from uuid import uuid4

from .contracts import Dataset, Number
from .forecast import metrics

SCHEMA = """
CREATE TABLE jobs (
    id TEXT PRIMARY KEY, project TEXT, kind TEXT NOT NULL, state TEXT NOT NULL,
    created INTEGER NOT NULL, updated INTEGER NOT NULL, request TEXT,
    worker INTEGER, message TEXT, result TEXT, error TEXT
);
CREATE INDEX job_queue ON jobs(state, created);
CREATE INDEX project_jobs ON jobs(project, updated DESC);
CREATE TABLE forecasts (
    id TEXT PRIMARY KEY, project TEXT NOT NULL, series TEXT NOT NULL,
    issued INTEGER NOT NULL, result TEXT NOT NULL
);
CREATE INDEX project_forecasts ON forecasts(project, issued DESC);
CREATE TABLE samples (
    project TEXT NOT NULL, series TEXT NOT NULL, step INTEGER NOT NULL,
    start INTEGER NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (project, series, step, start)
) WITHOUT ROWID;
CREATE INDEX sample_retention ON samples(start);
CREATE TABLE inputs (
    project TEXT NOT NULL, key TEXT NOT NULL, step INTEGER NOT NULL,
    first INTEGER NOT NULL, received INTEGER NOT NULL, values_json TEXT NOT NULL,
    PRIMARY KEY (project, key, step, received, first)
) WITHOUT ROWID;
CREATE INDEX input_retention ON inputs(received);
CREATE TABLE strategy (project TEXT PRIMARY KEY, config TEXT, state TEXT);
CREATE TABLE trials (project TEXT, config TEXT, origin INTEGER, result TEXT, PRIMARY KEY(project,config,origin));
CREATE TABLE generation (project TEXT PRIMARY KEY, job TEXT);
PRAGMA user_version=1;
"""


class QueueFull(Exception):
    """All queue slots are occupied."""


class Store:
    def __init__(self, data_dir: Path, retention_days: int = 90) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "adaptive.sqlite3"
        self.retention_days = retention_days

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def migrate(self) -> None:
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "\nCOMMIT;")
            elif version != 1:
                raise RuntimeError(f"Unsupported database version {version}")

    def purge(self, now: int) -> None:
        oldest = now - self.retention_days * 86400
        with self.connect() as db:
            db.execute("DELETE FROM trials WHERE origin < ?", (oldest,))
            db.execute("DELETE FROM forecasts WHERE issued < ?", (oldest,))
            db.execute("DELETE FROM inputs WHERE received < ?", (oldest,))
            db.execute("DELETE FROM samples WHERE start < ?", (oldest,))
            db.execute(
                "DELETE FROM jobs WHERE updated < ? AND state IN ('succeeded', 'failed', 'cancelled')",
                (oldest,),
            )

    def merge_dataset(self, dataset: Dataset, *, capture_future: bool) -> Dataset:
        """Fill purged intervals from local cache and retain observations/inputs."""
        oldest = int(time()) - self.retention_days * 86400
        with self.connect() as db:

            def merge(key: str, values: list[Number]) -> list[Number]:
                existing = dict(
                    db.execute(
                        "SELECT start,value FROM samples WHERE project=? AND series=? AND step=? "
                        "AND start>=? AND start<?",
                        (dataset.project_id, key, dataset.step, dataset.start, dataset.cutoff),
                    ).fetchall()
                )
                db.executemany(
                    "INSERT INTO samples VALUES (?, ?, ?, ?, ?) ON CONFLICT DO UPDATE SET value=excluded.value",
                    (
                        (dataset.project_id, key, dataset.step, stamp, value)
                        for index, value in enumerate(values)
                        if value is not None
                        and (stamp := dataset.start + index * dataset.step) >= oldest
                    ),
                )
                return [
                    value
                    if value is not None
                    else existing.get(dataset.start + index * dataset.step)
                    for index, value in enumerate(values)
                ]

            target = merge(dataset.series_key, dataset.target)
            inputs = []
            for item in dataset.covariates:
                history = merge("input-" + item.key, item.history)
                inputs.append(item.model_copy(update={"history": history}))
                if capture_future and item.future is not None and item.received_at is not None:
                    # The engine's clock is a lower bound on when it first saw this snapshot.
                    receipt = max(item.received_at, int(time()))
                    db.execute(
                        "INSERT OR IGNORE INTO inputs VALUES (?,?,?,?,?,?)",
                        (
                            dataset.project_id,
                            item.key,
                            dataset.step,
                            dataset.cutoff,
                            receipt,
                            json.dumps(item.future),
                        ),
                    )
        return dataset.model_copy(update={"target": target, "covariates": inputs})

    def known_at(self, dataset: Dataset, key: str, origin: int) -> list[Number] | None:
        with self.connect() as db:
            rows = db.execute(
                "SELECT first,values_json FROM inputs WHERE project=? AND key=? AND step=? "
                "AND received<=? AND first<=? AND first>? ORDER BY received DESC, first DESC LIMIT 1",
                (dataset.project_id, key, dataset.step, origin, origin, origin - 7 * 86400),
            )
            row = rows.fetchone()
        if row is None:
            return None
        values = json.loads(row["values_json"])
        offset = (origin - row["first"]) // dataset.step
        aligned = values[offset : offset + dataset.horizon]
        return (
            aligned + [None] * (dataset.horizon - len(aligned))
            if any(x is not None for x in aligned)
            else None
        )

    def enqueue(self, kind: str, request: dict, project: str | None = None) -> dict:
        job = uuid4().hex
        now = int(time())
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT count(*) FROM jobs WHERE state IN ('queued','running','cancelling')"
            ).fetchone()[0] >= (24 if kind == "forecast" and request.get("publish") else 20):
                raise QueueFull
            db.execute(
                "INSERT INTO jobs(id,project,kind,state,created,updated,request) VALUES (?,?,?,'queued',?,?,?)",
                (job, project, kind, now, now, json.dumps(request, allow_nan=False)),
            )
            if kind == "forecast" and request.get("publish"):
                db.execute("INSERT OR REPLACE INTO generation VALUES (?,?)", (project, job))
                db.execute(
                    "UPDATE jobs SET state='cancelled', request=NULL WHERE project=? AND kind='trial' AND state='queued' AND json_extract(request,'$.dataset.config_key')<>?",
                    (project, request["dataset"]["config_key"]),
                )
        return self.job(job)

    def invalidate(self, project):
        """Fence outstanding jobs and remove historical trials on project changes."""
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO generation VALUES (?,?)", (project, "invalidated"))
            db.execute("DELETE FROM strategy WHERE project=?", (project,))
            db.execute("DELETE FROM trials WHERE project=?", (project,))
            db.execute(
                "UPDATE jobs SET request=NULL,state=CASE state WHEN 'queued' THEN 'cancelled' ELSE 'cancelling' END WHERE project=? AND state IN ('queued','running')",
                (project,),
            )

    def has_publication(self):
        with self.connect() as db:
            return (
                db.execute(
                    "SELECT 1 FROM jobs WHERE state='queued' AND kind='forecast' AND json_extract(request,'$.publish')=1 LIMIT 1"
                ).fetchone()
                is not None
            )

    def strategy(self, d):
        with self.connect() as db:
            row = db.execute(
                "SELECT state FROM strategy WHERE project=? AND config=?",
                (d.project_id, d.config_key),
            ).fetchone()
        return json.loads(row[0]) if row else {}

    def record_trial(self, d, result):
        with self.connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO trials VALUES (?,?,?,?)",
                (d.project_id, d.config_key, d.cutoff, json.dumps(result, allow_nan=False)),
            )

    def job(self, job_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT id,project,kind,state,created,updated,message,result,error FROM jobs WHERE id=?",
                (job_id,),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["result"] = json.loads(item["result"]) if item["result"] else None
        return item

    def claim(self, pid: int) -> tuple[str, str, dict] | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT id,kind,request FROM jobs WHERE state='queued' ORDER BY CASE WHEN kind='forecast' AND json_extract(request,'$.publish')=1 THEN 0 WHEN kind='forecast' THEN 1 WHEN kind='trial' THEN 3 ELSE 2 END, created,rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            db.execute(
                "UPDATE jobs SET state='running',worker=?,updated=? WHERE id=?",
                (pid, int(time()), row["id"]),
            )
        return row["id"], row["kind"], json.loads(row["request"])

    def active(self, pid: int) -> tuple[str, str, int] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT state,kind,updated FROM jobs WHERE worker=? AND state IN ('running','cancelling')",
                (pid,),
            ).fetchone()
        return tuple(row) if row else None

    def progress(self, job: str, message: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE jobs SET message=? WHERE id=? AND state='running'", (message, job))

    def succeed(self, job: str, result: dict, *, publish: bool = False) -> bool:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if publish and result.get("project_id"):
                generation = db.execute(
                    "SELECT job FROM generation WHERE project=?", (result["project_id"],)
                ).fetchone()
                if generation and generation[0] != job:
                    db.execute(
                        "UPDATE jobs SET state='cancelled',request=NULL,worker=NULL WHERE id=?",
                        (job,),
                    )
                    return False
            if publish:
                result["available_at"] = int(time())
                result["queue_to_result_seconds"] = (
                    result["available_at"]
                    - db.execute("SELECT created FROM jobs WHERE id=?", (job,)).fetchone()[0]
                )
            state = result.pop("_strategy", None)
            body = json.dumps(result, allow_nan=False)
            updated = db.execute(
                "UPDATE jobs SET state='succeeded',updated=?,result=?,request=NULL,worker=NULL,message=NULL "
                "WHERE id=? AND state='running'",
                (int(time()), body, job),
            )
            if updated.rowcount and publish:
                if state:
                    db.execute(
                        "INSERT OR REPLACE INTO strategy VALUES (?,?,?)",
                        (
                            result["project_id"],
                            result["config_key"],
                            json.dumps(state, allow_nan=False),
                        ),
                    )
                db.execute(
                    "INSERT INTO forecasts VALUES (?,?,?,?,?)",
                    (job, result["project_id"], result["series_key"], result["issued_at"], body),
                )
        return bool(updated.rowcount)

    def fail(self, job: str, error: str) -> bool:
        with self.connect() as db:
            updated = db.execute(
                "UPDATE jobs SET state='failed',updated=?,error=?,request=NULL,worker=NULL,message=NULL "
                "WHERE id=? AND state='running'",
                (int(time()), error, job),
            )
        return bool(updated.rowcount)

    def cancel(self, job: str) -> dict | None:
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state=CASE state WHEN 'running' THEN 'cancelling' ELSE 'cancelled' END, "
                "updated=?, request=NULL WHERE id=? AND state IN ('queued','running')",
                (int(time()), job),
            )
        return self.job(job)

    def defer(self, pid):
        with self.connect() as db:
            return db.execute(
                "UPDATE jobs SET state='queued',worker=NULL,message='Yielding to publication' WHERE worker=? AND state='running' AND kind IN ('trial','install','backtest')",
                (pid,),
            ).rowcount

    def recover(self, error: str, pid: int | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state=CASE state WHEN 'cancelling' THEN 'cancelled' ELSE 'failed' END, "
                "updated=?, error=CASE state WHEN 'cancelling' THEN NULL ELSE ? END, "
                "worker=NULL,request=NULL,message=NULL WHERE state IN ('running','cancelling') "
                "AND (? IS NULL OR worker=?)",
                (int(time()), error, pid, pid),
            )

    def delivered(self, project, job):
        """Timestamp first acknowledgment using the engine clock, also after a restart."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """UPDATE forecasts SET result=json_set(result,'$.delivered_at',?)
                  WHERE project=? AND id=? AND json_extract(result,'$.delivered_at') IS NULL""",
                (int(time()), project, job),
            )
            row = db.execute(
                "SELECT json_extract(result,'$.delivered_at') FROM forecasts WHERE project=? AND id=?",
                (project, job),
            ).fetchone()
        return row[0] if row else None

    def latest(self, project: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT id,result FROM forecasts WHERE project=? ORDER BY issued DESC,rowid DESC LIMIT 1",
                (project,),
            ).fetchone()
        return {**json.loads(row["result"]), "id": row["id"]} if row else None

    def latest_backtest(self, project: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT result FROM jobs WHERE project=? AND kind='backtest' AND state='succeeded' "
                "ORDER BY updated DESC,rowid DESC LIMIT 1",
                (project,),
            ).fetchone()
        return json.loads(row["result"]) if row else None

    def score(self, project: str) -> dict:
        """Score distinct target intervals by exact lead step and effective configuration."""
        latest = self.latest(project)
        if not latest:
            return {"runs": 0, **metrics([])}
        step = latest["step_minutes"] * 60
        with self.connect() as db:
            actual = dict(
                db.execute(
                    "SELECT start,value FROM samples WHERE project=? AND series=? AND step=?",
                    (project, latest["series_key"], step),
                ).fetchall()
            )
            # Runs are newest first. For each lead, suppress repeated publications
            # within the same grid interval without retaining all predicted points.
            by_lead = {}
            runs = late = missing = undelivered = 0
            totals = [0, 0.0, 0.0, 0, 0]
            for row in db.execute(
                "SELECT result FROM forecasts WHERE project=? ORDER BY issued DESC,rowid DESC",
                (project,),
            ):
                run = json.loads(row[0])
                if any(
                    run.get(key) != latest.get(key)
                    for key in (
                        "config_key",
                        "series_key",
                        "model",
                        "revision",
                        "step_minutes",
                        "used_keys",
                        "nominal",
                    )
                ):
                    continue
                runs += 1
                if run.get("confirm_delivery") and not run.get("delivered_at"):
                    undelivered += 1
                    continue
                for point in run["points"]:
                    start = point["start"]
                    if start < run.get("delivered_at", run.get("available_at", run["issued_at"])):
                        late += 1
                        continue
                    if start not in actual:
                        continue
                    lead = (start - run["cutoff"]) // 60
                    bucket = by_lead.setdefault(lead, [0, 0.0, 0.0, 0, 0, None])
                    if bucket[-1] is not None and start >= bucket[-1]:
                        continue
                    bucket[-1] = start
                    if point["value"] is None:
                        missing += 1
                        continue
                    value = actual[start]
                    interval = point["p10"] is not None and point["p90"] is not None
                    for acc in (totals, bucket):
                        acc[0] += 1
                        acc[1] += abs(value - point["value"])
                        acc[2] += abs(value)
                        acc[3] += int(interval)
                        acc[4] += int(interval and point["p10"] <= value <= point["p90"])

        def stats(acc):
            n, err, amount, intervals, hits = acc[:5]
            return dict(
                count=n,
                mae=err / n if n else None,
                wape=err / amount if amount else None,
                interval_count=intervals,
                coverage=hits / intervals if intervals else None,
            )

        return dict(
            runs=runs,
            unit=latest["unit"],
            excluded_started=late,
            undelivered=undelivered,
            missing=missing,
            leads=[dict(minutes=k, **stats(v)) for k, v in sorted(by_lead.items()) if v[0]],
            **stats(totals),
        )
