"""Turns a feature written by an agent into numbers, and makes it impossible to peek at the future.

An agent can write two kinds of feature:

    {"name": "distance", "sql": "distance_km(seller_lat, seller_lng, customer_lat, customer_lng)"}
    {"name": "seller_late", "history": {"key": "seller_id", "stat": "late_rate", "days": 90}}

`sql` is calculated on one order, from columns known at purchase. `history` looks back from the
moment of purchase and uses only what was already known then.
"""

import json
import re

import duckdb
import numpy as np
import pandas as pd

from app.data import COLUMNS

KEYS = ("all", "seller_id", "seller_state", "customer_state", "customer_zip3", "route", "category")
STATS = {
    "late_rate": "share of late orders, among orders whose outcome was already known",
    "avg_days": "average delivery days, among orders already delivered",
    "orders": "number of orders placed",
}
MAX_FEATURES = 25
PRIOR = 20  # a seller with 2 orders is pulled towards the average, as if it had 20 average ones

# A window function or a subquery could read orders that were placed later.
FORBIDDEN = re.compile(
    r";|--|/\*|\b(select|from|over|with|values|table|pivot|copy)\b", re.IGNORECASE
)
MACRO = """create macro distance_km(lat1, lng1, lat2, lng2) as
    2 * 6371 * asin(sqrt(least(1, pow(sin(radians(lat2 - lat1) / 2), 2) + cos(radians(lat1))
    * cos(radians(lat2)) * pow(sin(radians(lng2 - lng1) / 2), 2))))"""


class BadFeature(ValueError):
    """The message goes back to the agent, so it says how to fix the feature."""


class Features:
    def __init__(self, orders: pd.DataFrame):
        self.orders = orders.reset_index(drop=True)
        self.cache: dict[str, pd.Series] = {}
        safe = self.orders[list(COLUMNS)].assign(row_number=np.arange(len(orders)))
        self.db = duckdb.connect()
        self.db.register("safe", safe)
        self.db.execute("create table orders as select * from safe")
        self.db.unregister("safe")
        self.db.execute(MACRO)
        self.db.execute("set enable_external_access = false")
        self.db.execute("set lock_configuration = true")

    def table(self, features: list[dict]) -> pd.DataFrame:
        return pd.DataFrame({f["name"]: self.column(f) for f in features})

    def column(self, feature: dict) -> pd.Series:
        check(feature)
        key = json.dumps({k: feature.get(k) for k in ("sql", "history")}, sort_keys=True)
        if key not in self.cache:
            make = self._history if feature.get("history") else self._sql
            self.cache[key] = make(feature)
        return self.cache[key]

    def _sql(self, feature: dict) -> pd.Series:
        try:
            query = f"select ({feature['sql']}) as value from orders order by row_number"
            values = self.db.execute(query).df()["value"]
        except duckdb.Error as error:
            raise BadFeature(f"{feature['name']}: {str(error).splitlines()[0]}") from None
        if len(values) != len(self.orders):
            raise BadFeature(f"{feature['name']}: use one value per order, not a total")
        if pd.api.types.is_datetime64_any_dtype(values):
            raise BadFeature(f"{feature['name']}: a date is not a feature, use hour() or month()")
        if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            return values.astype(float).replace([np.inf, -np.inf], np.nan)
        return values.astype("string").fillna("missing").astype(object)

    def _history(self, feature: dict) -> pd.Series:
        key, stat, days = (feature["history"][k] for k in ("key", "stat", "days"))
        orders = self.orders
        group = np.zeros(len(orders), dtype=np.int64)
        if key != "all":
            group = pd.factorize(orders[key])[0].astype(np.int64)
        if stat == "orders":
            count, _ = _look_back(group, orders.purchased_at, np.ones(len(orders)), orders, days)
            return pd.Series(count)
        if stat == "avg_days":
            took = (orders.delivered_at - orders.purchased_at).dt.total_seconds() / 86400
            count, total = _look_back(group, orders.delivered_at, took.to_numpy(), orders, days)
            return pd.Series(np.divide(total, count, np.full(len(count), np.nan), where=count > 0))
        late = orders.late.to_numpy(dtype=float)
        count, total = _look_back(group, orders.known_at, late, orders, days)
        n, t = _look_back(np.zeros_like(group), orders.known_at, late, orders, days)
        average = np.divide(t, n, np.full(len(n), np.nan), where=n > 0)
        return pd.Series(average if key == "all" else (total + PRIOR * average) / (count + PRIOR))


def _look_back(group, happened, value, orders, days) -> tuple[np.ndarray, np.ndarray]:
    """For each order: how many events of its group happened in the `days` before its purchase,
    and their total. Group and time are packed into one
    sorted number, so it takes two binary searches."""
    far = 10**11  # seconds, more than any timestamp

    def seconds(times: pd.Series) -> np.ndarray:
        return times.to_numpy().astype("datetime64[s]").astype(np.int64)

    events = group * far + seconds(happened)
    order = np.argsort(events, kind="stable")
    events, running = events[order], np.concatenate([[0], np.cumsum(value[order])])
    now = group * far + seconds(orders.purchased_at)
    first = np.searchsorted(events, now - days * 86400, side="left")
    last = np.searchsorted(events, now, side="left")  # "left" leaves out this very second
    return (last - first).astype(float), running[last] - running[first]


def check(feature: dict) -> None:
    if not isinstance(feature, dict) or not re.fullmatch(
        r"[a-z][a-z0-9_]{0,39}", str(feature.get("name"))
    ):
        raise BadFeature(f"Every feature needs a short snake_case name: {feature}")
    name, sql, history = feature["name"], feature.get("sql"), feature.get("history")
    if bool(sql) == bool(history):
        raise BadFeature(f"{name}: give either sql or history")
    if sql:
        if not isinstance(sql, str) or len(sql) > 1000:
            raise BadFeature(f"{name}: sql must be one short expression")
        if word := FORBIDDEN.search(sql):
            raise BadFeature(
                f"{name}: '{word.group()}' is not allowed. Write one expression on one order, "
                "or use history to look back"
            )
        return
    if not isinstance(history, dict) or history.get("key") not in KEYS:
        raise BadFeature(f"{name}: history key must be one of {', '.join(KEYS)}")
    if history.get("stat") not in STATS:
        raise BadFeature(f"{name}: history stat must be one of {', '.join(STATS)}")
    if type(history.get("days")) is not int or not 1 <= history["days"] <= 365:
        raise BadFeature(f"{name}: history days must be a whole number from 1 to 365")
