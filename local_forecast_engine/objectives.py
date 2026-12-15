"""Pure interval rules shared with the Home Assistant client. All times are UTC seconds."""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

OBJECTIVES = ("curve", "total", "minimum", "maximum", "peak", "crossing", "duration")
# Multiplier from one hour of measured rate to the indicated unit.
RATES = {
    "W": ("Wh", 1),
    "kW": ("kWh", 1),
    "MW": ("MWh", 1),
    "L/min": ("L", 60),
    "L/h": ("L", 1),
    "m³/h": ("m³", 1),
    "gal/min": ("gal", 60),
    "L/s": ("L", 3600),
}


def day_bounds(stamp, timezone):
    zone = ZoneInfo(timezone)
    day = datetime.fromtimestamp(stamp, zone).date()
    return tuple(
        int(datetime.combine(day + timedelta(days=n), time.min, zone).timestamp()) for n in (1, 2)
    )


def summarize(points, step, rule, now, previous=None, unit="", timezone="UTC", origin=None):
    """Events are evaluated on a grid, never interpolated across missing readings."""
    if not points:
        return {}
    first = points[0]["start"]
    start, end = first, points[-1]["start"] + step
    if rule.get("window") == "tomorrow":
        start, end = day_bounds(origin if origin is not None else now, timezone)
    data = {p["start"]: p["value"] for p in points}
    if start != first:
        previous = data.get(start - step)
    stamps = range(start, end, step)
    values = [data.get(t) for t in stamps]
    complete = None not in values and (end - start) % step == 0
    total_unit, factor = RATES.get(unit, (unit, None))
    counter = rule.get("counter", False)
    if counter:
        total_unit, factor = unit, None
    out = dict(
        start=start,
        end=end,
        complete=complete,
        total_unit=total_unit,
        minimum=None,
        maximum=None,
        peak=None,
        total=None,
    )
    if complete:
        peak = max(values)
        out.update(minimum=min(values), maximum=peak, peak=start + values.index(peak) * step)
        if counter or factor is not None:
            out["total"] = sum(values) * (1 if counter else factor * step / 3600)
    threshold = rule.get("threshold")
    if threshold is None:
        return out

    def matches(value):
        return (
            value >= threshold if rule.get("direction", "above") == "above" else value <= threshold
        )

    minimum = rule.get("minutes", step // 60) * 60
    spans = []
    crossing = None
    state = "absent"
    for t, v in zip(stamps, values, strict=True):
        if v is None:
            if state == "absent":
                state = "unknown"
            continue
        if not matches(v):
            continue
        if state == "absent":
            if t == start and previous is None:
                state = "unknown"
            elif t == start and matches(previous):
                state = "already"
            else:
                state = "crossed"
                crossing = t
        if spans and spans[-1][1] == t:
            spans[-1][1] += step
        else:
            spans.append([t, t + step])
    windows = [dict(start=a, end=b) for a, b in spans if b - a >= minimum]
    usable = [w for w in windows if w["end"] - max(w["start"], now) >= minimum]
    current = next((b for a, b in spans if a <= now < b), None)
    can_start = any(w["start"] <= now for w in usable)
    if not can_start and (
        now < start
        or now >= end
        or any(
            v is None and t < now + minimum and t + step > now
            for t, v in zip(stamps, values, strict=True)
        )
    ):
        can_start = None
    out.update(
        event=state,
        crossing=crossing,
        duration=sum(b - a for a, b in spans) // 60 if complete else None,
        longest=max((b - a for a, b in spans), default=0) // 60 if complete else None,
        windows=windows,
        remaining_seconds=current - now if current else 0,
        next_start=next((w["start"] for w in usable if w["start"] >= now), None)
        if complete
        else None,
        can_start=can_start,
    )
    return out


_DEFAULT = object()


def evaluate(
    predicted, actual, step, rule, unit, zone, origin, previous=None, *, actual_previous=_DEFAULT
):
    """Return one loss per objective in physical units, then normalize for ranking."""
    if not actual or len(actual) != len(predicted):
        return None
    forecast = summarize(predicted, step, rule, origin, previous, unit, zone, origin)
    truth = summarize(
        actual,
        step,
        rule,
        origin,
        previous if actual_previous is _DEFAULT else actual_previous,
        unit,
        zone,
        origin,
    )
    if not truth["complete"] or not forecast["complete"]:
        return None
    errors = {}
    event = None
    weights = rule.get("weights") or {"curve": 1}
    for key in weights:
        if key == "curve":
            pairs = [
                abs(p["value"] - a["value"])
                for p, a in zip(predicted, actual, strict=True)
                if truth["start"] <= a["start"] < truth["end"]
            ]
            errors[key] = sum(pairs) / len(pairs)
        elif key == "crossing":
            if "unknown" in (forecast.get("event"), truth.get("event")):
                return None
            expected, got = truth["crossing"], forecast["crossing"]
            if expected is not None and got is not None:
                event = "hit"
                errors[key] = abs(got - expected) / 60
            elif truth["event"] == forecast["event"]:
                event = "quiet"
                errors[key] = 0
            else:
                event = "miss" if expected is not None else "false_alarm"
                errors[key] = (truth["end"] - truth["start"]) / 60
        else:
            if truth.get(key) is None or forecast.get(key) is None:
                return None
            errors[key] = abs(forecast[key] - truth[key]) / (60 if key == "peak" else 1)
    tolerances = rule.get("tolerances", {})
    contributions = {
        k: errors[k] * w / tolerances.get(k, 1) / sum(weights.values()) for k, w in weights.items()
    }
    return dict(
        loss=sum(contributions.values()), errors=errors, contributions=contributions, event=event
    )
