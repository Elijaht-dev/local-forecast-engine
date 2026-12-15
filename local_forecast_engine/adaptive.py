"""Paired, prospective trials on frozen inputs. Trial results never publish directly."""

import json
from datetime import datetime
from statistics import mean, stdev
from time import time
from zoneinfo import ZoneInfo

from .contracts import BacktestRequest, Dataset
from .forecast import backtest, forecast_result, predict
from .models import MODELS, capacity, installed
from .objectives import day_bounds, evaluate, summarize


def subset(d, option):
    return d.model_copy(update={"covariates": [c for c in d.covariates if c.key in option["keys"]]})


def review(store, d, state):
    """One paired decision per local day. Keep only the last four weeks of evidence."""
    challenger = state.get("testing")
    if not challenger:
        return {}
    with store.connect() as db:
        rows = db.execute(
            "SELECT origin,result FROM trials WHERE project=? AND config=? AND origin>=? ORDER BY origin",
            (d.project_id, d.config_key, max(state["since"], d.cutoff - 28 * 86400)),
        ).fetchall()
        delivered = dict(
            db.execute(
                "SELECT id,json_extract(result,'$.delivered_at') FROM forecasts WHERE project=? AND issued>=?",
                (d.project_id, d.cutoff - 29 * 86400),
            )
        )
        actual = dict(
            db.execute(
                "SELECT start,value FROM samples WHERE project=? AND series=? AND step=? AND start>=? AND start<?",
                (d.project_id, d.series_key, d.step, d.cutoff - 29 * 86400, d.cutoff),
            ).fetchall()
        )
    days = {}
    observed_events = set()
    late = failed = incomplete = 0
    screening = None
    rule = d.rule.model_dump()
    for origin, raw in rows:
        rec = json.loads(raw)
        if rec["candidate"] != challenger or rec["active"] != state["active"]:
            continue
        if rec.get("screening") is not None:
            screening = rec["screening"]
        if rec.get("rejected"):
            return {"rejected": True, "screening": screening}
        if not rec.get("points") or any(v is None for v in rec["points"]):
            failed += 1
            continue
        first = origin + d.step
        if d.rule.window == "tomorrow":
            first = day_bounds(origin, d.timezone)[0]
        if rec.get("publication") and not delivered.get(rec["publication"]):
            if first <= d.cutoff:
                late += 1
            continue
        if max(rec["ready"], delivered.get(rec.get("publication")) or 0) > first:
            late += 1
            continue
        end = origin + len(rec["points"]) * d.step
        if d.rule.window == "tomorrow":
            end = day_bounds(origin, d.timezone)[1]
        if end > d.cutoff or end <= first or end > origin + len(rec["points"]) * d.step:
            continue
        day = datetime.fromtimestamp(origin, ZoneInfo(d.timezone)).date()
        if day in days:
            continue
        truth = [{"start": t, "value": actual.get(t)} for t in range(first, end, d.step)]
        if any(p["value"] is None for p in truth):
            incomplete += 1
            continue
        scores = []
        for values in (rec["reference"], rec["points"]):
            sequence = [
                {"start": p["start"], "value": values[(p["start"] - origin) // d.step]}
                for p in truth
            ]
            scores.append(
                evaluate(
                    sequence,
                    truth,
                    d.step,
                    rule,
                    d.unit,
                    d.timezone,
                    origin,
                    values[(first - origin) // d.step - 1],
                    actual_previous=actual.get(first - d.step),
                )
            )
        if all(scores):
            if scores[0]["event"] in ("hit", "miss"):
                observed_events.add(
                    summarize(
                        truth,
                        d.step,
                        rule,
                        origin,
                        actual.get(first - d.step),
                        d.unit,
                        d.timezone,
                        origin,
                    )["crossing"]
                )
            days[day] = scores[0]["loss"] - scores[1]["loss"]
        else:
            failed += 1
    diffs = list(days.values())
    n = len(diffs)
    gain = mean(diffs) if n else None
    events = len(observed_events)
    enough = n >= 5 and ("crossing" not in rule["weights"] or events >= 3)
    margin = 2 * stdev(diffs) / n**0.5 if n > 1 else None
    promote = enough and not late and not failed and gain > max(0.01, margin)
    return dict(
        days=n,
        screening=screening,
        events=events,
        incomplete=incomplete,
        gain=gain,
        late=late,
        failed=failed,
        margin=margin,
        promote=promote,
        drift=n >= 3 and min(diffs[-3:]) > 0,
    )


def candidates(d, active, runner):
    choices = [
        dict(model=name, keys=[])
        for name in ("seasonal", "ridge", "previous-day", "previous-week", "persistence")
    ]
    choices.extend(
        dict(model=name, keys=active["keys"])
        for name, spec in MODELS.items()
        if installed(runner.data_dir, name) and capacity(runner.data_dir, spec)["compatible"]
    )
    if active["model"] not in MODELS and active["model"] != "ridge":
        choices[0:0] = [
            dict(model="ridge", keys=[item.key])
            for item in d.covariates
            if item.key not in d.missing_inputs and any(v is not None for v in item.history)
        ]
    if active["model"] == "ridge" or active["model"] in MODELS:
        for item in d.covariates:
            if item.key not in d.missing_inputs and any(v is not None for v in item.history):
                choices.insert(
                    0, dict(model=active["model"], keys=sorted(set(active["keys"]) ^ {item.key}))
                )
    return [c for c in choices if c != active]


def run(request, store, runner):
    d = request.dataset
    auto = request.model == "auto"
    state = store.strategy(d) if auto else {}
    keys = sorted(
        c.key for c in d.covariates if request.use_inputs and any(x is not None for x in c.history)
    )
    active = state.setdefault(
        "active",
        dict(
            model="seasonal" if auto else request.model,
            keys=sorted(set(keys) | set(d.missing_inputs))
            if request.use_inputs and (request.model in MODELS or request.model == "ridge")
            else [],
        ),
    )
    evidence = review(store, d, state) if request.publish and auto else {}
    if evidence.get("promote") and set(state["testing"]["keys"]) <= set(keys) - set(
        d.missing_inputs
    ):
        state["previous"] = active
        state["active"] = active = state.pop("testing")
        state["last_change"] = {"at": d.cutoff, "gain": evidence["gain"], "days": evidence["days"]}
    elif (
        evidence.get("rejected")
        or evidence.get("days", 0) >= 8
        or evidence.get("failed", 0) + evidence.get("late", 0) >= 3
        or (state.get("testing") and d.cutoff - state["since"] > 28 * 86400)
    ):
        state.pop("testing", None)
    reason = None
    for option in (
        active,
        state.get("previous"),
        dict(model="seasonal", keys=[]),
        dict(model="persistence", keys=[]),
    ):
        if not option:
            continue
        model = option["model"]
        if not set(option["keys"]) <= set(keys) - set(d.missing_inputs):
            reason = "missing_input"
            continue
        if (
            model in MODELS
            and not capacity(runner.data_dir, MODELS[model])["compatible"]
            and runner.name != model
        ):
            reason = "resources"
            continue
        try:
            selected = subset(d, option)
            points = predict(selected, model, request.use_inputs, runner)
            if request.publish and any(p["value"] is None for p in points):
                raise ValueError("Incomplete forecast")
            issued = int(time())
            result = forecast_result(selected, model, points, issued)
            break
        except Exception:
            if not request.publish:
                raise
            reason = reason or "model_failure"
    else:
        raise ValueError("No compatible model can produce a forecast")
    rule = d.rule.model_dump()
    result.update(
        confirm_delivery=d.confirm_delivery,
        nominal=reason is None,
        reason=reason,
        used_keys=option["keys"],
        rule=rule,
        summary=summarize(points, d.step, rule, issued, d.target[-1], d.unit, d.timezone, d.cutoff),
    )
    pending = None
    if auto and request.publish:
        if "testing" not in state:
            options = candidates(d, active, runner)
            index = state.get("index", 0)
            state.update(
                testing=options[index % len(options)], index=index + 1, since=d.cutoff, next_trial=0
            )
            if evidence:
                state["last_review"] = evidence
            evidence = {}
        candidate = state["testing"]
        season = datetime.fromtimestamp(d.cutoff, ZoneInfo(d.timezone)).month // 3
        if state.get("season") != season:
            state.update(season=season, next_trial=0)
        if evidence.get("drift"):
            state["next_trial"] = min(state["next_trial"], state.get("last_trial", 0) + 6 * 3600)
        if not reason and state["next_trial"] <= d.cutoff and d.horizon > 1:
            pending = dict(
                dataset=d.model_dump(),
                candidate=candidate,
                active=active,
                reference=[p["value"] for p in points],
                previous=d.target[-1],
                screen=evidence.get("screening") is None,
            )
            interval = 6 if not evidence.get("days") or evidence.get("drift") else 24
            state["last_trial"] = d.cutoff
            state["next_trial"] = d.cutoff + interval * 3600
        result.update(
            _strategy=state,
            adaptation={
                **evidence,
                "candidate": candidate,
                "next_trial": state["next_trial"],
                "last_change": state.get("last_change"),
                "previous": state.get("last_review"),
            },
        )
    return result, pending


def trial(payload, runner, store):
    d = Dataset.model_validate(payload.pop("dataset"))
    option = payload["candidate"]
    name = option["model"]
    if name in MODELS and not capacity(runner.data_dir, MODELS[name])["compatible"]:
        return {"deferred": "resources"}
    if not set(option["keys"]) <= {c.key for c in d.covariates} - set(d.missing_inputs):
        return {"deferred": "source"}
    try:
        if payload.pop("screen", False) and len(d.target) > d.horizon + 32:
            # This is a feasibility filter. Only subsequent live trials can promote a model.
            test = BacktestRequest(dataset=subset(d, option), variants=[{"model": name}], folds=2)
            result = backtest(test, runner, store.known_at, lambda _: None)
            row = result["variants"][0]
            payload["screening"] = {"loss": row["loss"], "observations": row["available"]}
            if not row["available"] or not row["runtime_ok"]:
                store.record_trial(d, {**payload, "rejected": True})
                return {"rejected": True}
        pts = predict(subset(d, option), name, True, runner)
        payload["points"] = [p["value"] for p in pts]
    except Exception:  # Never omit failures when comparing a challenger.
        payload["points"] = None
    payload["ready"] = int(time())
    store.record_trial(d, payload)
    return {"recorded": True}
