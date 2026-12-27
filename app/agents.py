"""The three agents. Each is one Claude call with its own job, no tools and no files: text in, JSON
out. Code runs the experiments, so an agent cannot invent a score.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile

import yaml

from app.config import CONFIG, ROOT
from app.data import COLUMNS
from app.features import KEYS, STATS, BadFeature
from app.lab import MODELS

RESEARCHER = """You are the researcher in a team of three. You choose what to test next.

Problem: {problem}
Score: of all late orders, the share found in the riskiest {share:.0%}. Random is {share:.0%}.

Read the experiments so far, above all the critic's advice. Then propose ONE new hypothesis: a \
belief about why orders arrive late, or about which kind of model suits this data, that one \
experiment can test. Do not repeat an idea that was tried. If small variations keep failing, try \
something different. Dropping features or changing the model is allowed too.

{can}

Reply with only this JSON:
{{"hypothesis": "one plain sentence", "because": "one sentence: why it could be true", \
"test": "one or two sentences telling the builder what to change"}}"""

BUILDER = """You are the builder in a team of three. You turn a hypothesis into one experiment.

You change the current champion as little as possible, so that the result says something about the \
hypothesis and nothing else.

{can}

Reply with only this JSON, leaving a list empty if you do not need it:
{{"add": [features], "drop": ["names of champion features"], \
"model": null to keep the champion's model, or {{"kind": "...", "params": {{...}}}}}}"""

CRITIC = """You are the critic in a team of three. You try to prove the experiment wrong.

Problem: {problem}
Score ("caught"): of all late orders, the share found in the riskiest {share:.0%}.

You get one finished experiment, compared with the champion on three later periods. Ask yourself:
- Does it test the hypothesis, or did something else change too?
- Is the gain in every period, or does one lucky period carry it?
- "sure" is the share of resamples in which it was better. Code already rejects it under \
{min_sure:.0%}.
- Does any feature look like it knows the future, or make no sense for a new order?
- "importance" is what the last period loses when a feature is shuffled. Is the new feature used?

Veto only for a concrete fault that makes the number untrustworthy, not because a gain is small.
A better prediction does not prove a cause, so never say that it does.

Reply with only this JSON:
{{"hypothesis": "supported, not supported or unclear", "veto": true or false, \
"reason": "at most two short sentences, with numbers", \
"advice": "one sentence: what the researcher should try next"}}"""

CAN = f"""What a feature can be (all of it is known when the order is placed):
1. {{"name": "snake_case", "sql": "one DuckDB expression on one order"}}
   Columns: {"; ".join(f"{k} ({v})" for k, v in COLUMNS.items())}.
   distance_km(lat1, lng1, lat2, lng2) exists. Use hour(), dayofweek(), month() for dates.
   No select, no window functions.
2. {{"name": "snake_case", "history": {{"key": "...", "stat": "...", "days": 1 to 365}}}}
   Looks back from the purchase. Keys: {", ".join(KEYS)}.
   Stats: {"; ".join(f"{k} ({v})" for k, v in STATS.items())}.
Models and the lowest and highest value of each setting: {json.dumps(MODELS)}"""


class ClaudeTeam:
    def __init__(self, model: str = "haiku"):
        self.name = f"Claude ({model})"
        self.model = model
        self.cost = 0.0

    def research(self, history: list[dict]) -> dict:
        reply = self._ask(RESEARCHER, {"experiments": history}, {"hypothesis", "because", "test"})
        return {k: str(reply[k]) for k in ("hypothesis", "because", "test")}

    def build(self, idea: dict, champion: dict, error: str | None) -> dict:
        job = {"hypothesis": idea, "champion": champion}
        if error:
            job["your_last_try_failed"] = error
        return self._ask(BUILDER, job, {"add", "drop", "model"})

    def criticise(self, experiment: dict) -> dict:
        wanted = {"hypothesis", "veto", "reason", "advice"}
        reply = self._ask(CRITIC, experiment, wanted)
        return {
            "hypothesis": str(reply["hypothesis"]),
            "veto": reply["veto"] is True,
            "reason": str(reply["reason"]),
            "advice": str(reply["advice"]),
        }

    def _ask(self, role: str, job: dict, wanted: set[str]) -> dict:
        prompt = role.format(
            problem=CONFIG["problem"].strip(),
            share=CONFIG["flag_share"],
            min_sure=CONFIG["min_sure"],
            can=CAN,
        )
        prompt += "\n\n" + json.dumps(job, ensure_ascii=False)
        for _ in range(3):
            text, cost = claude(prompt, self.model)
            self.cost += cost
            found = re.search(r"\{.*\}", text, re.DOTALL)
            try:
                reply = json.loads(found.group()) if found else None
            except json.JSONDecodeError:
                continue
            if isinstance(reply, dict) and wanted <= reply.keys():
                return reply
        raise RuntimeError(f"Claude gave no usable JSON three times. The last reply: {text[:300]}")


class ScriptedTeam:
    """Replays the ideas in plan.yaml. No AI: it shows the loop, and it is what Claude must beat."""

    name = "a fixed plan, no AI"
    cost = 0.0

    def __init__(self):
        self.plan = yaml.safe_load((ROOT / "app" / "plan.yaml").read_text(encoding="utf-8"))

    def research(self, history: list[dict]) -> dict:
        done = len(history) - 1  # experiment 0 is the baseline
        idea = self.plan[done % len(self.plan)]
        return {"hypothesis": idea["hypothesis"], "because": "", "test": "See app/plan.yaml"}

    def build(self, idea: dict, champion: dict, error: str | None) -> dict:
        if error:
            raise BadFeature(error)
        step = next(s for s in self.plan if s["hypothesis"] == idea["hypothesis"])
        return {"add": step.get("add", []), "drop": [], "model": step.get("model")}

    def criticise(self, experiment: dict) -> dict:
        passed = experiment["passes_the_rules"]
        return {
            "hypothesis": "supported" if passed else "not supported",
            "veto": False,
            "reason": "Better than the champion, and not by luck."
            if passed
            else "No gain that we can tell from luck.",
            "advice": "",
        }


def claude(prompt: str, model: str, timeout: int = 240) -> tuple[str, float]:
    """Runs Claude Code once, with your own plan. No tools, no files, no settings."""
    program = shutil.which("claude")
    if not program:
        raise RuntimeError("Install Claude Code first: https://claude.com/claude-code")
    with tempfile.TemporaryDirectory(prefix="scientist-", ignore_cleanup_errors=True) as empty:
        process = subprocess.Popen(
            [
                *(program, "-p", "--model", model, "--output-format", "json", "--tools", ""),
                *("--system-prompt", "You reply with one JSON object and nothing else."),
                *("--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=empty,
        )
        try:
            out, err = process.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Claude Code took longer than {timeout} seconds") from None
        finally:
            _stop(process)
    try:
        reply = json.loads(out)
    except json.JSONDecodeError:
        raise RuntimeError(f"Claude Code could not start: {(err or out)[-300:]}") from None
    if reply.get("is_error"):
        raise RuntimeError(f"Claude Code could not finish: {reply.get('result')}")
    return reply.get("result") or "", reply.get("total_cost_usd") or 0.0


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":  # claude.cmd starts node: stop the whole family
        command = ["taskkill", "/F", "/T", "/PID", str(process.pid)]
        subprocess.run(command, capture_output=True, check=False)
    else:
        process.kill()
    process.wait()
