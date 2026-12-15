"""Simulated Supervisor for isolated Docker testing. Never use on an actual HA host."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic, sleep, time
from urllib.request import Request, urlopen


class Discovery(BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/discovery"
        assert self.headers["Authorization"] == "Bearer isolated-qa"
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert message["service"] == "local_forecast"
        if not self.server.retry:
            self.server.retry = True
            self.send_error(503)
            return
        self.server.config = message["config"]
        self.send_response(200)
        self.end_headers()


def main():
    with HTTPServer(("0.0.0.0", 80), Discovery) as server:
        server.timeout = 2
        server.retry = False
        server.config = None
        started = monotonic()
        while not server.config and monotonic() - started < 40:
            server.handle_request()
        assert server.config and server.retry

        def api(path, body=None):
            request = Request(
                server.config["url"] + "/v1" + path,
                data=json.dumps(body).encode() if body is not None else None,
                headers={
                    "Authorization": "Bearer " + server.config["token"],
                    "Content-Type": "application/json",
                },
            )
            with urlopen(request, timeout=5) as response:
                return json.load(response)

        assert api("/health")["ready"]
        assert not any(m["installed"] for m in api("/models") if not m["baseline"])
        job = api(
            "/forecasts",
            dict(
                model="auto",
                publish=True,
                dataset=dict(
                    project_id="offline",
                    series_key="temperature",
                    unit="°C",
                    step_minutes=60,
                    cutoff=int(time()) // 3600 * 3600,
                    horizon=48,
                    target=[18, 19, 20, 20, 19, 18] * 112,
                ),
            ),
        )
        while job["state"] in {"running", "queued"} and monotonic() - started < 60:
            sleep(0.25)
            job = api("/jobs/" + job["id"])
        result = api("/projects/offline/forecast")
        assert result["id"] == job["id"] and result["nominal"] and len(result["points"]) == 48
        assert result["model"] == "seasonal" and result["summary"]["minimum"] == 18
        print(
            "Isolated discovery and 48 temperature points after simulated 503",
            round(monotonic() - started, 2),
            "s",
            result["peak_rss_mb"],
            "MiB worker RSS",
        )


if __name__ == "__main__":
    main()
