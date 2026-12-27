"""The loop: researcher -> builder -> run -> critic, until the budget is used up."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from app.config import CONFIG, DATA
from app.features import BadFeature
from app.lab import Lab, Result, compare

RUNS = DATA / "runs"
TRIES = 3  # how often the builder may repair an experiment that does not run


def run(lab: Lab, team, experiments: int, say=print) -> dict:
    if experiments < 1:
        raise ValueError("Run at least one experiment")
    started = datetime.now()
    use_mlflow()
    champion = CONFIG["baseline"]
    best = lab.run(champion)
    log = [
        {
            "id": 0,
            "hypothesis": "The starting point: four simple features.",
            "decision": "baseline",
            "caught": best.caught,
            "periods": best.periods,
            "spec": champion,
        }
    ]
    state = {
        "team": team.name,
        "started": f"{started:%Y-%m-%d %H:%M}",
        "experiments": log,
        "champion": 0,
        "cost_usd": 0.0,
        "final": None,
    }
    path = RUNS / f"{started:%Y%m%d-%H%M%S}.json"
    save(state, path)
    record(state, log[0], best)
    say(f"  0  {best.caught:.1%}  baseline")

    for number in range(1, experiments + 1):
        try:
            entry, result = one(lab, team, number, champion, best, log)
        except RuntimeError as error:  # Claude is not reachable, or your plan's limit is used up
            if number == 1:
                raise
            say(f"Stopped before experiment {number}. {error}")
            break
        if entry["decision"] == "kept":
            champion, best = entry["spec"], result
            state["champion"] = number
        log.append(entry)
        state["cost_usd"] = round(team.cost, 4)
        record(state, entry, result)
        save(state, path)
        score = f"{result.caught:.1%}" if result else "  -  "
        say(f"{number:>3}  {score}  {entry['decision']:<8}  {entry['hypothesis']}")

    state["final"] = final_test(lab, champion)
    save(state, path)
    return state


def one(lab: Lab, team, number: int, champion: dict, best: Result, log: list) -> tuple:
    """One experiment: an idea, a build, a run and a review."""
    if number == 1:  # the human goes first
        idea = {
            "hypothesis": CONFIG["hypothesis"].strip(),
            "because": "The human asked for this one.",
            "test": "Add what is needed to test it.",
        }
    else:
        idea = team.research([brief(e) for e in log])
    entry = {"id": number, **idea}
    try:
        change, spec, result = build(lab, team, idea, champion, log)
    except BadFeature as error:
        return {**entry, "decision": "failed", "reason": str(error)}, None
    against = compare(result.flags, best.flags)
    passed = (
        against["sure"] >= CONFIG["min_sure"] and against["periods_better"] >= CONFIG["min_periods"]
    )
    review = team.criticise(
        {
            "hypothesis": idea,
            "change": change,
            "champion": {"spec": champion, "caught": best.caught, "periods": best.periods},
            "caught": result.caught,
            "periods": result.periods,
            "against_champion": against,
            "importance": result.importance,
            "passes_the_rules": passed,
        }
    )
    # The critic can stop a change that passed the rules. It can never wave one through.
    decision = "rejected" if not passed else "vetoed" if review["veto"] else "kept"
    entry.update(
        decision=decision,
        caught=result.caught,
        periods=result.periods,
        against=against,
        change=change,
        spec=spec,
        verdict=review["hypothesis"],
        reason=review["reason"],
        advice=review["advice"],
    )
    return entry, result


def build(lab: Lab, team, idea: dict, champion: dict, log: list) -> tuple[dict, dict, Result]:
    """If an experiment does not run, the builder gets the error message and tries again."""
    error = None
    for attempt in range(TRIES):
        try:
            change = team.build(idea, champion, error)
            spec = apply(change, champion)
            for old in log:
                if old.get("spec") == spec:
                    raise BadFeature(f"This is the same as experiment {old['id']}")
            return change, spec, lab.run(spec)
        except BadFeature as problem:
            error = str(problem)
            if attempt == TRIES - 1:
                raise
    raise AssertionError


def apply(change: dict, champion: dict) -> dict:
    add, drop, model = change.get("add") or [], change.get("drop") or [], change.get("model")
    if not isinstance(add, list) or not isinstance(drop, list):
        raise BadFeature("add and drop must be lists")
    if not all(isinstance(f, dict) for f in add) or not all(isinstance(n, str) for n in drop):
        raise BadFeature("add takes features, drop takes names")
    if model is not None and not (
        isinstance(model, dict) and isinstance(model.get("params") or {}, dict)
    ):
        raise BadFeature('model must be null or {"kind": "...", "params": {...}}')
    names = [f["name"] for f in champion["features"]]
    if unknown := set(drop) - set(names):
        raise BadFeature(f"The champion has no feature {', '.join(sorted(unknown))}")
    kept = [f for f in champion["features"] if f["name"] not in drop]
    return {"features": kept + add, "model": model or champion["model"]}


def brief(entry: dict) -> dict:
    """What the researcher reads about an old experiment."""
    wanted = ("id", "hypothesis", "decision", "caught", "change", "verdict", "reason", "advice")
    short = {k: entry[k] for k in wanted if k in entry}
    if "against" in entry:
        short["gain"] = round(entry["against"]["gain"], 4)
    if entry["decision"] in ("baseline", "kept"):
        short["spec"] = entry["spec"]
    return short


def final_test(lab: Lab, champion: dict) -> dict:
    start, end = (lab.final_test(spec) for spec in (CONFIG["baseline"], champion))
    against = compare([end], [start])
    return {
        "baseline": float(np.mean(start)),
        "champion": float(np.mean(end)),
        "late_orders": len(end),
        **{k: against[k] for k in ("gain", "low", "high")},
    }


def save(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")


def latest() -> dict:
    runs = sorted(RUNS.glob("*.json"))
    if not runs:
        raise FileNotFoundError("No run yet. Start with: uv run python -m app.cli demo")
    return json.loads(runs[-1].read_text(encoding="utf-8"))


def use_mlflow() -> None:
    import mlflow  # slow to load, so only when a run needs it

    DATA.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(DATA / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("late-orders") is None:
        mlflow.create_experiment("late-orders", artifact_location=(DATA / "mlflow").as_uri())
    mlflow.set_experiment("late-orders")


def record(state: dict, entry: dict, result: Result | None) -> None:
    import mlflow

    with mlflow.start_run(run_name=f"{state['started']} #{entry['id']}"):
        mlflow.set_tags(
            {
                "team": state["team"],
                "loop": state["started"],
                "hypothesis": entry["hypothesis"],
                "decision": entry["decision"],
                "reason": entry.get("reason", ""),
            }
        )
        mlflow.log_dict(entry, "experiment.json")
        if result is None:
            return
        model = entry["spec"]["model"]
        mlflow.log_params({"model": model["kind"], **(model.get("params") or {})})
        mlflow.log_param("features", len(entry["spec"]["features"]))
        mlflow.log_metrics(
            {
                "caught": result.caught,
                "auc": result.auc,
                "average_precision": result.average_precision,
                **{f"caught_period_{i}": v for i, v in enumerate(result.periods, 1)},
            }
        )
