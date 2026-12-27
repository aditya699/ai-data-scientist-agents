# How it works

## 1. The data

`app/data.py` downloads about 100,000 real orders from [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
a Brazilian marketplace, and makes one row per order.

An order is **late** if it arrives after the promised day. About 7% are, but the share jumps from 1%
in one month to 19% in another. That is why we never split the data at random. We train on the past
and predict the months that follow, as you would at work.

## 2. The score

A team can only follow up on some orders. So we sort new orders by risk, take the top 10%, and ask:
**what share of all late orders is in there?** A random list catches 10%.

Accuracy would be useless here. A model that says "never late" is right 93% of the time.

## 3. The three agents

| Agent | Its job | It returns |
|---|---|---|
| Researcher | Reads every experiment so far and proposes one new idea | A hypothesis |
| Builder | Turns it into the smallest change to the champion | Features and a model, as JSON |
| Critic | Tries to prove the result wrong | A verdict, and advice for the next idea |

Each is one call to Claude, with a prompt in `app/agents.py`. They have no tools and no files. You give
the first hypothesis, in `app/config.yaml`.

**Code does everything that can be calculated.** It trains the model, measures the score, and applies the
rules, so no agent can invent a number.

## 4. When is a change kept?

`app/loop.py` keeps a change only if all three are true:

1. It is better in at least 2 of the 3 validation periods.
2. It is better in 95% of 2,000 resamples, so it is probably not luck.
3. The critic finds no fault that makes the number untrustworthy.

The critic can stop a change that passed the rules. It cannot save one that failed them.

## 5. Why can it not cheat?

A model that knows the future looks brilliant and is useless. This is called **leakage**. Agents fall
into it easily, so `app/features.py` makes it hard:

- **The future is hidden.** The delivery date is not in the table that agents can use.
- **Looking back is done by our code.** To use a seller's record, the agent writes
  `{"key": "seller_id", "stat": "late_rate", "days": 90}`. The code uses only outcomes that were known
  at the moment of purchase.
- **Training stops in time.** If an order's outcome was not known when a period begins, the model does
  not train on it.
- **The last months stay closed.** After the last experiment, the code opens them once.

The tests change the future and check that no feature moves.

## 6. MLflow

Every experiment is one run in MLflow, with its hypothesis, features, settings, scores and decision:

```bash
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

Open http://127.0.0.1:5000, choose **late-orders**, and sort by `caught`.

# Try your own hypothesis

Change one line in `app/config.yaml`:

```yaml
hypothesis: Orders placed on a Friday are late more often.
```

Then run `uv run python -m app.cli run --experiments 5`.

# Use your own data

1. Write your own `SQL` in `app/data.py`. You need the order time, the answer (`late`, 0 or 1), and
   `known_at`, the moment when that answer became known. The last one is what prevents leakage.
2. List the safe columns in `COLUMNS`, with a short description. The agents read it.
3. In `app/features.py`, change `KEYS` to the things worth looking back on.
4. In `app/config.yaml`, change the problem, the hypothesis, the baseline and the dates.

The same loop works for returns, cancelled orders, customers who leave, or late payments.

# Now make it yours

- Put a cost on it: a follow-up costs 5, a late order costs 40. Then choose the 10% for a reason.
- Let two builders work on the same hypothesis and keep the better one.
- Add weather or public holidays, joined on the day of the purchase.
- Give the researcher a memory of old runs, so that a new run does not start from zero.
