"""Reproducible, synthetic hourly benchmarks. Run as python -m scripts.validate_scenarios."""

import json
from datetime import UTC, datetime
from math import sin, tau
from random import Random

from local_forecast_engine.contracts import BacktestRequest, Dataset
from local_forecast_engine.forecast import backtest


def scenarios():
    rng = Random(72)
    pv, load, heat, battery, water = [], [], [], [], []
    for day in range(56):
        cloud = rng.uniform(0.35, 1)
        idle = day % 5 == 1
        for hour in range(24):
            pv.append(round(4 * cloud * max(0, sin((hour - 6) * tau / 24)), 3))
            peak = 19 if day % 7 < 5 else 13
            load.append(350 + 1200 * (hour == peak) + rng.uniform(-100, 150))
            heat.append(19 + 2.2 * sin((hour - 8) * tau / 24) + rng.uniform(-0.45, 0.45))
            battery.append(max(0, min(100, 94 - (2 if idle else 4) * hour + rng.uniform(-2, 2))))
            water.append(0 if idle or hour not in (7, 12, 19) else rng.randint(8, 50))
    yield (
        "solar",
        "kW",
        pv,
        {
            "weights": {"total": 1, "duration": 1},
            "tolerances": {"total": 1, "duration": 60},
            "threshold": 2,
        },
    )
    yield (
        "electricity",
        "W",
        load,
        {
            "weights": {"curve": 1, "peak": 1, "maximum": 1},
            "tolerances": {"curve": 100, "peak": 60, "maximum": 100},
        },
    )
    yield (
        "heating",
        "°C",
        heat,
        {
            "weights": {"minimum": 1, "duration": 1},
            "tolerances": {"minimum": 1, "duration": 60},
            "threshold": 18,
            "direction": "below",
        },
    )
    yield (
        "battery",
        "%",
        battery,
        {"weights": {"crossing": 1}, "direction": "below", "threshold": 20},
    )
    yield "water", "L", water, {"weights": {"total": 1}, "counter": True}


def main():
    variants = [
        dict(model=m) for m in ("persistence", "previous-day", "previous-week", "seasonal", "ridge")
    ]
    results = {}
    for name, unit, values, rule in scenarios():
        d = Dataset(
            project_id=name,
            series_key=name,
            unit=unit,
            step_minutes=60,
            cutoff=int(datetime(2026, 3, 2, tzinfo=UTC).timestamp()),
            horizon=24,
            target=values,
            rule=rule,
        )
        report = backtest(
            BacktestRequest(dataset=d, variants=variants, folds=10),
            None,
            lambda *_: None,
            lambda _: None,
        )
        assert report["common_count"] == 240
        results[name] = report
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
