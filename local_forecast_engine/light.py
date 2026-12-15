"""CPU-only forecasts fit from past data on every run. No model files or network."""

from collections import defaultdict
from datetime import datetime
from math import cos, sin, tau
from statistics import median
from zoneinfo import ZoneInfo


def lightweight(data, model, use_inputs):
    import numpy as np

    zone = ZoneInfo(data.timezone)
    count = len(data.target)
    day = 86400 // data.step
    slots = defaultdict(list)
    calendar = []
    for i in range(count + data.horizon):
        local = datetime.fromtimestamp(data.start + i * data.step, zone)
        slot = local.hour * 60 + local.minute
        phase = tau * slot / 1440
        calendar.append(
            (
                slot,
                sin(phase),
                cos(phase),
                sin(2 * phase),
                cos(2 * phase),
                float(local.weekday() >= 5),
                sin(tau * local.weekday() / 7),
                cos(tau * local.weekday() / 7),
            )
        )
        if i < count and data.target[i] is not None:
            slots[slot].append(data.target[i])
    latest = next(x for x in reversed(data.target) if x is not None)
    if model == "seasonal" or model == "auto" and count < day * 3:
        return [median(slots[c[0]][-14:]) if slots[c[0]] else latest for c in calendar[count:]]
    if sum(x is not None for x in data.target) < 32:
        if model == "auto":
            return lightweight(data, "seasonal", False)
        raise ValueError("Local regression requires 32 measured intervals")

    inputs = []
    if use_inputs:
        for item in data.covariates:
            if not any(x is not None for x in item.history):
                continue
            inputs.append(item.history + (item.future or [None] * data.horizon))
        if data.solar:
            from .forecast import solar_elevations

            inputs.append(solar_elevations(data))

    series = data.target.copy()

    def features(i):
        # Recursive lag values never read target measurements beyond the cutoff.
        row = list(calendar[i][1:])
        for lag in (1, day, 7 * day):
            row.append(series[i - lag] if i >= lag else None)
        for values in inputs:
            row.extend(
                [values[i], values[i - 1] if i else None, values[i - day] if i >= day else None]
            )
        return row

    rows = [i for i, x in enumerate(series) if x is not None]
    x = np.array([features(i) for i in rows], dtype=float)
    y = np.array([series[i] for i in rows], dtype=float)
    valid = np.isfinite(x)
    mean = np.nansum(x, axis=0) / np.maximum(valid.sum(axis=0), 1)
    scale = np.where(valid, x - mean, 0).std(axis=0)
    scale[scale < 1e-8] = 1
    design = np.where(valid, (x - mean) / scale, 0)
    center = y.mean()
    coef = np.linalg.solve(design.T @ design + np.eye(x.shape[1]) * 3, design.T @ (y - center))
    for i in range(count, count + data.horizon):
        row = np.array(features(i), dtype=float)
        value = float(center + np.where(np.isfinite(row), (row - mean) / scale, 0) @ coef)
        if data.rule.counter and y.min() >= 0:
            value = max(value, 0)
        if data.unit == "%" and y.min() >= 0 and y.max() <= 100:
            value = max(0, min(100, value))
        series.append(value)
    return series[count:]
