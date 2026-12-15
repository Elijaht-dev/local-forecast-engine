from datetime import datetime
from random import Random
from time import time
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.error import URLError

import pytest

from local_forecast_engine import __main__ as app
from local_forecast_engine.adaptive import review, run, trial
from local_forecast_engine.contracts import Dataset, ForecastRequest, Rule
from local_forecast_engine.forecast import predict
from local_forecast_engine.objectives import day_bounds, evaluate, summarize
from local_forecast_engine.store import Store

NOW = int(time()) // 86400 * 86400


def data(**changes):
    defaults = dict(
        project_id="home",
        series_key="reading",
        unit="W",
        step_minutes=60,
        cutoff=NOW,
        horizon=4,
        target=[10.0] * 360,
    )
    return Dataset(**(defaults | changes))


def series(values, step=900, start=0):
    return [dict(start=start + i * step, value=v) for i, v in enumerate(values)]


@pytest.fixture
def store(tmp_path):
    db = Store(tmp_path)
    db.migrate()
    return db


def test_solar_continuous_windows_read_in_real_time():
    points = series([2.2, 1.8, 2.3, 2.4])
    rule = dict(threshold=2, minutes=30)

    def at(minutes):
        return summarize(points, 900, rule, minutes * 60, 1, "kW")

    result = at(0)
    assert result["total"] == pytest.approx(2.175)
    assert result["duration"] == 45 and result["longest"] == 30
    assert result["crossing"] == 0 and result["next_start"] == 1800
    assert at(30)["can_start"] is True
    assert at(40)["can_start"] is False
    assert at(40)["remaining_seconds"] == 1200
    assert at(40)["windows"] == [dict(start=1800, end=3600)]
    assert summarize(series([1]), 900, {}, 0, unit="kW")["total"] == 0.25


def test_electricity_tied_peak_and_no_night_clipping():
    curve = predict(data(), "persistence", False, None)
    assert curve[0]["value"] == 10
    result = summarize(series([10, 42, 42, 5], 3600), 3600, {}, 0, unit="W")
    assert result["maximum"] == 42 and result["peak"] == 3600 and result["total"] == 99


def test_heating_duration_and_gap():
    rule = dict(threshold=18, direction="below", minutes=15)
    result = summarize(series([20, 18, 16, 19, 17]), 900, rule, 0)
    assert result["duration"] == 45 and result["minimum"] == 16
    gap = summarize(series([20, None, 16, None, 17]), 900, rule, 0)
    assert gap["event"] == "unknown" and gap["duration"] is gap["minimum"] is None
    assert len(gap["windows"]) == 2 and gap["next_start"] is None
    assert summarize(series([22, 22]), 900, rule, 0)["duration"] == 0


@pytest.mark.parametrize(
    "a,b,event",
    [
        ([30, 18], [25, 19], "hit"),
        ([30, 30], [25, 19], "miss"),
        ([25, 20], [30, 30], "false_alarm"),
        ([30, 30], [30, 30], "quiet"),
    ],
)
def test_battery_events(a, b, event):
    rule = dict(threshold=20, direction="below", weights={"crossing": 1})
    assert evaluate(series(a), series(b), 900, rule, "%", "UTC", 0, 30)["event"] == event
    assert summarize(series([20, 20]), 900, rule, 0, 20)["event"] == "already"
    assert evaluate(series(a), series([25, None]), 900, rule, "%", "UTC", 0, 30) is None


def test_water_zero_missing_and_rate():
    def total(values, unit, counter):
        return summarize(series(values), 900, dict(counter=counter), 0, unit=unit)["total"]

    assert total([0, 0], "L", True) == 0
    assert total([0, None], "L", True) is None
    assert total([2, 1], "L/min", False) == 45


@pytest.mark.parametrize("date,hours", [("2026-03-28", 23), ("2026-10-24", 25)])
def test_tomorrow(date, hours):
    origin = int(datetime.fromisoformat(date + "T12:00:00+00:00").timestamp())
    start, end = day_bounds(origin, "Europe/Paris")
    assert end - start == hours * 3600
    pts = series([1] * 48, 3600, origin)
    assert (
        summarize(pts, 3600, {"window": "tomorrow"}, origin, None, "kW", "Europe/Paris")["total"]
        == hours
    )


def test_expert_uses_positive_tolerances():
    with pytest.raises(ValueError):
        Rule(weights={"curve": 1, "peak": 2})
    with pytest.raises(ValueError):
        data(rule={"minutes": 30, "threshold": 0})
    rule = Rule(weights={"curve": 1, "peak": 3}, tolerances={"curve": 2, "peak": 15})
    r = evaluate(series([4, 2]), series([2, 4]), 900, rule.model_dump(), "W", "UTC", 0)
    assert r["contributions"] == {"curve": 0.25, "peak": 0.75} and r["loss"] == 1


def test_local_regression_learns_useful_signal():
    rng = Random(76)
    x = [rng.random() for _ in range(364)]
    d = data(
        target=[3 + 40 * i for i in x[:-4]],
        covariates=[dict(key="temp", history=x[:-4], future=x[-4:], received_at=NOW)],
    )

    def error(use):
        return sum(
            abs(p["value"] - (3 + 40 * v))
            for p, v in zip(predict(d, "ridge", use, None), x[-4:], strict=True)
        )

    assert error(True) < error(False) * 0.1


def test_publish_and_screen_do_not_replace_active(store, tmp_path):
    d = data()
    runner = SimpleNamespace(data_dir=tmp_path, name=None)
    result, pending = run(ForecastRequest(dataset=d, model="auto", publish=True), store, runner)
    assert result["model"] == "seasonal" and result["nominal"]
    assert trial(pending, runner, store)["recorded"]
    assert store.latest("home") is None
    assert review(store, d, result["_strategy"])["screening"]["observations"] == 8


@pytest.mark.parametrize("case", ["win", "late", "missing", "quiet", "repeat"])
def test_decisions_require_paired_independent_evidence(store, case):
    d = data(rule=dict(weights={"crossing": 1}, threshold=50) if case == "quiet" else {})
    store.merge_dataset(d, capture_future=False)
    state = dict(
        active={"model": "seasonal", "keys": []},
        testing={"model": "ridge", "keys": []},
        since=d.start,
    )
    for i in range(6):
        origin = d.start + (i + 1) * (3600 if case == "repeat" else 86400)
        store.record_trial(
            d.model_copy(update={"cutoff": origin}),
            dict(
                active=state["active"],
                candidate=state["testing"],
                ready=origin + (3700 if case == "late" and i == 0 else 10),
                reference=[15] * 4,
                points=None if case == "missing" and i == 0 else [10] * 4,
            ),
        )
    evidence = review(store, d, state)
    assert evidence["promote"] is (case == "win")
    if case == "repeat":
        assert evidence["days"] == 1


def test_missing_source_and_failure_recover(store, tmp_path):
    runner = SimpleNamespace(data_dir=tmp_path, name=None)

    def execute(d):
        return run(ForecastRequest(dataset=d, model="ridge", publish=True), store, runner)[0]

    assert execute(data(missing_inputs=["weather"]))["reason"] == "missing_input"
    assert execute(data(target=[2] * 4))["reason"] == "model_failure"
    assert execute(data())["nominal"]


def test_queue_reserves_publication_and_rejects_late_answers(store):
    task = store.enqueue("install", {})
    store.claim(42)
    payload = dict(publish=True, dataset={"config_key": "x"})
    old = store.enqueue("forecast", payload, "home")
    assert store.has_publication() and store.defer(42)
    assert store.claim(43)[0] == old["id"]
    new = store.enqueue("forecast", payload, "home")
    assert not store.succeed(old["id"], {"project_id": "home"}, publish=True)
    assert store.claim(43)[0] == new["id"]
    store.invalidate("home")
    assert not store.succeed(new["id"], {"project_id": "home"}, publish=True)
    assert store.claim(44)[0] == task["id"]


def test_24_hour_lead_survives_96_renewals(store, monkeypatch):
    d = data(step_minutes=15, target=[10] * 300)
    store.merge_dataset(d, capture_future=False)
    for i in range(97):
        start = NOW - (97 - i) * 900
        monkeypatch.setattr("local_forecast_engine.store.time", lambda: start + 1)
        job = store.enqueue("forecast", {}, "home")
        store.claim(42)
        point = dict(start=start + 86400, value=9, p10=8, p90=11)
        store.succeed(
            job["id"],
            dict(
                project_id="home",
                series_key=d.series_key,
                config_key=d.config_key,
                unit="W",
                model="ridge",
                cutoff=start,
                issued_at=start + 1,
                step_minutes=15,
                points=[point],
            ),
            publish=True,
        )
    score = store.score("home")
    assert score["runs"] == 97 and score["mae"] == 1
    assert score["leads"][0]["minutes"] == 1440 and score["coverage"] == 1


def test_discovery_delays_until_healthy_and_retries(monkeypatch, caplog):
    calls = []

    def request(url, timeout):
        calls.append(url)
        if len(calls) in (1, 3):
            raise URLError("temporary")
        return MagicMock()

    monkeypatch.setattr(app, "urlopen", request)
    monkeypatch.setattr(app, "sleep", lambda delay: None)
    app.advertise(8099, "secret", "private")
    assert len(calls) == 5 and calls[0] == calls[1] == calls[3]
    assert calls[-1].full_url == "http://supervisor/discovery"
    assert "secret" not in caplog.text and "private" not in caplog.text
