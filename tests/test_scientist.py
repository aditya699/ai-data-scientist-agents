import json

import numpy as np
import pandas as pd
import pytest

from app import agents, data, loop, report
from app.config import CONFIG
from app.features import KEYS, STATS, BadFeature, Features
from app.lab import check, compare, riskiest

DISTANCE = {"name": "km", "sql": "distance_km(seller_lat, seller_lng, customer_lat, customer_lng)"}


def look(key: str, stat: str, days: int) -> dict:
    return {"name": "f", "history": {"key": key, "stat": stat, "days": days}}


# --- No peeking at the future ---


@pytest.mark.parametrize("stat", STATS)
@pytest.mark.parametrize("key", KEYS)
def test_history_matches_a_slow_and_obvious_version(orders, lab, key, stat):
    got = lab.features.column(look(key, stat, 30))
    happened = {"orders": "purchased_at", "avg_days": "delivered_at", "late_rate": "known_at"}[stat]

    def before(row, everyone=False):
        now = row.purchased_at
        old = orders[(orders[happened] < now) & (orders[happened] >= now - pd.Timedelta(days=30))]
        return old if key == "all" or everyone else old[old[key] == row[key]]

    for i in (700, 1500, 2600, 3900):
        row = orders.iloc[i]
        old = before(row)
        if stat == "orders":
            want = len(old)
        elif stat == "avg_days":
            want = ((old.delivered_at - old.purchased_at).dt.total_seconds() / 86400).mean()
        elif key == "all":
            want = old.late.mean()
        else:
            want = (old.late.sum() + 20 * before(row, everyone=True).late.mean()) / (len(old) + 20)
        assert got[i] == pytest.approx(want, nan_ok=True)


def test_changing_the_future_changes_no_feature(orders):
    now = orders.purchased_at.iloc[2000]
    changed = orders.copy()
    changed.loc[changed.known_at >= now, "late"] = 1
    later = changed.delivered_at >= now
    changed.loc[later, "delivered_at"] += pd.Timedelta(days=40)
    before, after = Features(orders), Features(changed)
    for key in KEYS:
        for stat in STATS:
            old = before.column(look(key, stat, 60))[:2001]
            new = after.column(look(key, stat, 60))[:2001]
            pd.testing.assert_series_equal(old, new)


@pytest.mark.parametrize(
    "sql",
    [
        "late",
        "delivered_at",
        "known_at",
        "avg(price) over ()",
        "(select max(price) from orders)",
        "(FROM orders limit 1)",
        "sum(price)",
        "price; drop table orders",
        "read_csv('secrets.csv')",
        "purchased_at",
        "no_such_column",
    ],
)
def test_bad_sql_is_refused(lab, sql):
    with pytest.raises(BadFeature):
        lab.features.column({"name": "f", "sql": sql})


@pytest.mark.parametrize(
    "history",
    [
        {"key": "late", "stat": "orders", "days": 7},
        {"key": "seller_id", "stat": "late", "days": 7},
        {"key": "seller_id", "stat": "orders", "days": 0},
        {"key": "seller_id", "stat": "orders", "days": "7"},
    ],
)
def test_bad_history_is_refused(lab, history):
    with pytest.raises(BadFeature):
        lab.features.column({"name": "f", "history": history})


def test_training_uses_only_outcomes_known_before_the_period(lab, monkeypatch):
    from app import lab as module

    class Spy:
        def fit(self, table, late):
            self.rows = table.index

        def predict_proba(self, table):
            return np.zeros((len(table), 2))

    spy = Spy()
    monkeypatch.setattr(module, "make_model", lambda *_: spy)
    spec = CONFIG["baseline"]
    lab._fit(spec, lab.features.table(spec["features"]), CONFIG["validate"][0])
    assert lab.orders.known_at[spy.rows].max() < pd.Timestamp("2017-11-01")


# --- Experiments ---


def test_distance_is_found_and_scores_repeat(lab):
    base = CONFIG["baseline"]
    spec = {**base, "features": [*base["features"], DISTANCE]}
    old, new = lab.run(base), lab.run(spec)
    assert compare(new.flags, old.flags)["sure"] > 0.95
    assert lab.run(spec).caught == new.caught
    assert max(new.importance, key=new.importance.get) == "km"


@pytest.mark.parametrize("kind", ["logistic", "boosting", "forest"])
def test_every_model_takes_text_and_missing_numbers(lab, kind):
    features = [
        {"name": "category", "sql": "category"},
        {"name": "gap", "sql": "case when price > 100 then price end"},
        {"name": "empty", "sql": "null::double"},
    ]
    result = lab.run({"features": features, "model": {"kind": kind, "params": {}}})
    assert 0 <= result.caught <= 1


def test_the_riskiest_share_is_exact_even_when_all_risks_are_equal():
    assert riskiest(np.zeros(1000)).sum() == 100


def test_no_change_is_never_an_improvement():
    same = [np.array([True, False] * 50)] * 3
    assert compare(same, same)["sure"] == 0


@pytest.mark.parametrize(
    "model",
    [
        {"kind": "magic"},
        {"kind": "logistic", "params": {"alpha": 1e9}},
        {"kind": "boosting", "params": {"max_iter": 100.5}},
        {"kind": "boosting", "params": {"verbose": 1}},
    ],
)
def test_bad_models_are_refused(model):
    with pytest.raises(BadFeature):
        check({**CONFIG["baseline"], "model": model})


# --- The loop ---


class FakeTeam:
    name, cost = "fake", 0.0

    def __init__(self, changes, veto=False):
        self.changes, self.veto, self.errors, self.seen = list(changes), veto, [], []

    def research(self, history):
        self.seen.append(history)
        return {"hypothesis": "h", "because": "b", "test": "t"}

    def build(self, idea, champion, error):
        self.errors.append(error)
        return self.changes.pop(0)

    def criticise(self, experiment):
        return {"hypothesis": "supported", "veto": self.veto, "reason": "r", "advice": "a"}


@pytest.fixture(autouse=True)
def quiet(monkeypatch, tmp_path):
    monkeypatch.setattr(loop, "RUNS", tmp_path)
    monkeypatch.setattr(loop, "use_mlflow", lambda: None)
    monkeypatch.setattr(loop, "record", lambda *_: None)


ADD_DISTANCE = {"add": [DISTANCE], "drop": [], "model": None}


def test_a_good_change_becomes_the_champion(lab):
    state = loop.run(lab, FakeTeam([ADD_DISTANCE]), 1, say=lambda _: None)
    assert state["champion"] == 1
    assert state["final"]["champion"] > state["final"]["baseline"]
    assert loop.latest() == json.loads(json.dumps(state))


def test_the_critic_can_veto_but_not_promote(lab):
    state = loop.run(lab, FakeTeam([ADD_DISTANCE], veto=True), 1, say=lambda _: None)
    assert state["experiments"][1]["decision"] == "vetoed"
    noise = {"add": [{"name": "n", "sql": "second(purchased_at)"}], "drop": [], "model": None}
    state = loop.run(lab, FakeTeam([noise]), 1, say=lambda _: None)
    assert state["experiments"][1]["decision"] == "rejected"
    assert state["champion"] == 0


def test_the_builder_gets_the_error_and_a_repeat_is_refused(lab):
    bad = {"add": [{"name": "x", "sql": "late"}], "drop": [], "model": None}
    nothing = {"add": [], "drop": [], "model": None}
    team = FakeTeam([bad, nothing, ADD_DISTANCE, bad, bad, bad])
    state = loop.run(lab, team, 2, say=lambda _: None)
    assert "late" in team.errors[1] and "same as experiment 0" in team.errors[2]
    assert [e["decision"] for e in state["experiments"]] == ["baseline", "kept", "failed"]


def test_agents_never_see_the_final_test(lab):
    team = FakeTeam([ADD_DISTANCE, {"add": [], "drop": ["items"], "model": None}])
    loop.run(lab, team, 2, say=lambda _: None)
    assert "final" not in json.dumps(team.seen)


def test_a_run_that_loses_claude_still_ends_with_a_final_test(lab):
    class Tired(FakeTeam):
        def research(self, history):
            raise RuntimeError("limit reached")

    state = loop.run(lab, Tired([ADD_DISTANCE]), 5, say=lambda _: None)
    assert len(state["experiments"]) == 2 and state["final"]


@pytest.mark.parametrize(
    "change", [{"add": "km"}, {"add": ["km"]}, {"drop": ["nope"]}, {"model": "forest"}]
)
def test_strange_replies_become_a_clear_error(change):
    with pytest.raises(BadFeature):
        loop.apply(change, CONFIG["baseline"])


def test_a_reply_without_json_is_asked_again(monkeypatch):
    good = '```json\n{"hypothesis": "h", "because": "b", "test": "t"}\n```'
    replies = iter(["Sure!", good])
    monkeypatch.setattr(agents, "claude", lambda *_: (next(replies), 0.01))
    team = agents.ClaudeTeam()
    assert team.research([])["hypothesis"] == "h"
    assert team.cost == pytest.approx(0.02)


def test_the_plan_is_valid_and_starts_with_the_human_hypothesis(lab):
    team = agents.ScriptedTeam()
    assert team.plan[0]["hypothesis"] == CONFIG["hypothesis"]
    for step in team.plan:
        spec = loop.apply({"add": step.get("add"), "model": step.get("model")}, CONFIG["baseline"])
        check(spec)
        lab.features.table(spec["features"])


def test_the_report_escapes_what_agents_write(lab, tmp_path):
    state = loop.run(lab, FakeTeam([ADD_DISTANCE]), 1, say=lambda _: None)
    state["experiments"][1]["hypothesis"] = "<script>alert(1)</script>"
    page = report.write(state, tmp_path / "r.html").read_text(encoding="utf-8")
    assert "<script>" not in page and "{{" not in page


def test_the_agents_are_offered_only_safe_columns():
    assert not {"late", "delivered_at", "known_at", "order_id"} & set(data.COLUMNS)
