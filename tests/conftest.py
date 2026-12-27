import numpy as np
import pandas as pd
import pytest

from app.lab import Lab


@pytest.fixture(scope="session")
def orders() -> pd.DataFrame:
    """4,000 made-up orders in the shape of the real table, so the tests need no download. Orders
    are late when the seller is far away."""
    rng = np.random.default_rng(1)
    n = 4000
    start = pd.Timestamp("2017-06-01")
    bought = start + pd.to_timedelta(np.sort(rng.uniform(0, 440, n)), unit="D").floor("s")
    seller = rng.integers(0, 40, n)
    lat, lng = rng.uniform(-30, 0, 40), rng.uniform(-60, -40, 40)
    customer_lat, customer_lng = rng.uniform(-30, 0, n), rng.uniform(-60, -40, n)
    far = np.hypot(lat[seller] - customer_lat, lng[seller] - customer_lng)
    late = (rng.random(n) < np.clip((far - 12) / 20, 0.02, 0.9)).astype(int)
    promised = rng.integers(10, 30, n)
    due = pd.Series(bought).dt.normalize() + pd.to_timedelta(promised, unit="D")
    delivered = due + pd.to_timedelta(np.where(late, 3.0, -4.0), unit="D")
    state = np.where(customer_lat < -15, "SP", "BA")
    return pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(n)],
            "purchased_at": bought,
            "promised_days": promised,
            "items": rng.integers(1, 4, n),
            "sellers": 1,
            "price": rng.gamma(2, 60, n),
            "freight": rng.gamma(2, 10, n),
            "payment_type": rng.choice(["credit_card", "boleto"], n),
            "installments": 1,
            "weight_g": rng.gamma(2, 800, n),
            "volume_cm3": rng.gamma(2, 5000, n),
            "category": rng.choice(["toys", "garden"], n),
            "seller_id": [f"s{i}" for i in seller],
            "seller_state": "SP",
            "customer_state": state,
            "customer_zip3": [f"{i:03}" for i in rng.integers(0, 50, n)],
            "route": [f"SP>{s}" for s in state],
            "seller_lat": lat[seller],
            "seller_lng": lng[seller],
            "customer_lat": customer_lat,
            "customer_lng": customer_lng,
            "delivered_at": delivered,
            "late": late,
            "known_at": np.minimum(delivered, due + pd.Timedelta(days=1)),
        }
    )


@pytest.fixture(scope="session")
def lab(orders) -> Lab:
    return Lab(orders)
