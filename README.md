# AI data scientist agents

Three AI agents that work like a data scientist, in a loop, on 95,000 real e-commerce orders. The
goal: predict which orders will arrive late.

```
your hypothesis  ->  researcher  ->  builder  ->  run it  ->  critic  ->  keep or reject
                     what to test    features,    code,       is it         |
                          ^          model        MLflow      really better? |
                          +-------------------------------------------------+
```

![Every experiment, and what the critic said](docs/screenshot.jpg)

You do the part that stays human: the problem, the score, the first hypothesis, and the rules for what
counts as proof. They are all in [`app/config.yaml`](app/config.yaml).

## Run it

You need [uv](https://docs.astral.sh/uv/), on Windows, macOS or Linux.

```bash
git clone https://github.com/aditya699/ai-data-scientist-agents
cd ai-data-scientist-agents
uv sync
uv run python -m app.cli demo
```

This downloads the data (45 MB), replays 20 experiments from a fixed plan, and writes
`data/report.html`. It needs no AI and no API key, and takes a few minutes.

Now let the agents think for themselves. This uses [Claude Code](https://claude.com/claude-code) and
your own plan, with about three short calls for each experiment:

```bash
uv run python -m app.cli run --experiments 20
```

See every experiment in MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

## Does it work?

The score: **of all late orders, how many are in the riskiest 10%?** We measured it on May to August
2018, which stayed closed until the last experiment was over.

| | Experiments | Late orders caught |
|---|---|---|
| Random list | | 10% |
| Baseline, four simple features | | 16.9% |
| **The agents, with Claude Haiku** | 15 | **22.2%** |
| A fixed plan that we wrote, no AI | 20 | 22.4% |

- **The agents beat the baseline** by 5.2 points (95% range: 1.8 to 8.6).
- **They did not beat a good plan.** On this data the two are level. The agents got there without
  anyone writing the plan.
- **The human's hypothesis was a good one.** Adding the distance between seller and customer raised the
  validation score from 12.7% to 14.9%.
- **Most ideas fail.** Haiku kept 4 of 15. Product category, weight and the month did not help.
- **Late orders are hard to predict.** Most of them are still missed.

This is one run of each. In the Haiku run, one Haiku agent answered the prompts of all three roles in a
row, so it remembered its earlier answers. The `run` command starts a fresh call each time, so your
result will differ. See every experiment of
[Haiku](results/claude-haiku.json) and [the plan](results/plan.json).

## Learn it

- **[docs/guide.md](docs/guide.md)**: how each piece works, and how to use your own data
- **[docs/resume.md](docs/resume.md)**: CV bullets and interview questions

```
app/config.yaml       problem, hypothesis, score, rules   <- start here
app/loop.py           the loop, and what is kept          <- then here
app/agents.py         the three prompts
app/features.py       features that cannot see the future
app/lab.py            trains, scores, checks for luck
app/data.py           downloads and prepares the orders
app/plan.yaml         the fixed plan for the demo
app/report.py         writes the page (report.html)
results/              the recorded runs
```

Run the tests with `uv run pytest`.

## Know the limits

- **Better prediction is not a cause.** Distance helps to predict late orders. That does not prove that
  it makes them late.
- **The critic makes mistakes too.** In experiment 9 it said that two periods improved, when only one
  did. That is why code applies the rules.
- **More experiments mean more luck.** Quote the final test, not the best validation score. If you run
  the loop again and again and look at the final test each time, it stops being a fair test.
- **Cancelled and lost orders are left out.** Only delivered orders have an answer.
- **The `run` command is new.** Its prompts, loop and rules were tested as described above, but not yet
  the full run through the Claude Code command line.

MIT licence for the code. The data is the [Brazilian E-Commerce Public Dataset by
Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), under CC BY-NC-SA 4.0: not for
commercial use. It is downloaded from Kaggle and is not part of this repo.
