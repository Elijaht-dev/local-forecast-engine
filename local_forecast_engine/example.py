"""Submit a small forecast to the local engine using its HTTP API."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, sleep, time
from urllib.request import Request, urlopen


def main() -> None:
    base = f"http://127.0.0.1:{os.environ.get('LF_PORT', '8099')}/v1"
    data_dir = Path(os.environ.get("LF_DATA_DIR", "/data"))
    token = os.environ.get("LF_TOKEN") or (data_dir / "api-token").read_text().strip()

    def request(path, body=None):
        req = Request(
            base + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    job = request(
        "/forecasts",
        {
            "model": "persistence",
            "dataset": {
                "project_id": "standalone-example",
                "series_key": "power",
                "unit": "W",
                "step_minutes": 60,
                "cutoff": int(time()) // 3600 * 3600,
                "target": [110, 125, 120],
                "horizon": 3,
            },
        },
    )
    deadline = monotonic() + 60
    while job["state"] in {"queued", "running", "cancelling"}:
        if monotonic() >= deadline:
            raise SystemExit(
                f"Job {job['id']} is still {job['state']}. Check /v1/jobs/{job['id']}."
            )
        sleep(0.25)
        job = request(f"/jobs/{job['id']}")
    if job["state"] != "succeeded":
        raise SystemExit(f"Job {job['id']} ended as {job['state']}: {job.get('error')}")
    result = job["result"]
    for point in result["points"]:
        start = datetime.fromtimestamp(point["start"], UTC)
        print(f"{start:%Y-%m-%d %H:%M} UTC  {point['value']:g} {result['unit']}")


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        raise SystemExit(f"Local forecast example failed: {exc}") from exc
