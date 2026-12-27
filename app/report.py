"""Writes the page of one run: the score of every experiment, and what the team learned."""

from html import escape
from pathlib import Path

from app.config import CONFIG, DATA, ROOT

PAGE = DATA / "report.html"
WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 860, 300, 44, 16, 14, 30


def write(state: dict, page: Path = PAGE) -> Path:
    log, final = state["experiments"], state["final"]
    kept = [e for e in log if e["decision"] == "kept"]
    html = (ROOT / "app" / "report.html").read_text(encoding="utf-8")
    first, last = (f"{day:%d %b %Y}" for day in CONFIG["final_test"])
    values = {
        "team": escape(state["team"]),
        "started": state["started"],
        "tried": str(len(log) - 1),
        "kept": str(len(kept)),
        "final": final_text(final, first, last),
        "chart": chart(log),
        "rows": "".join(row(e) for e in log),
        "features": features(log[state["champion"]]["spec"]),
    }
    for key, value in values.items():
        html = html.replace("{{" + key + "}}", value)
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(html, encoding="utf-8")
    return page


def final_text(final: dict | None, first: str, last: str) -> str:
    if not final:
        return "<p>This run stopped before the final test.</p>"
    clear = final["low"] > 0
    note = "" if clear else " That range includes zero, so this may be luck."
    return (
        f"<p class='big'>{final['champion']:.1%} <span>of late orders caught</span></p>"
        f"<p>The baseline catches {final['baseline']:.1%} and a random list 10%. The gain is "
        f"{100 * final['gain']:+.1f} points (95% range {100 * final['low']:+.1f} to "
        f"{100 * final['high']:+.1f}).{note}</p>"
        f"<p class='soft'>Orders from {first} until {last}, which no agent ever saw.</p>"
    )


def chart(log: list[dict]) -> str:
    done = [e for e in log if "caught" in e]
    top = max(0.2, max(e["caught"] for e in done) * 1.1)
    step = (WIDTH - LEFT - RIGHT) / max(len(log) - 1, 1)

    def x(number: float) -> float:
        return round(LEFT + number * step, 1)

    def y(value: float) -> float:
        return round(TOP + (HEIGHT - TOP - BOTTOM) * (1 - value / top), 1)

    parts = []
    for tick in range(0, int(top * 100) + 1, 5):
        parts.append(
            f"<line class='grid' x1='{LEFT}' x2='{WIDTH - RIGHT}' y1='{y(tick / 100)}' "
            f"y2='{y(tick / 100)}'/><text x='{LEFT - 8}' y='{y(tick / 100) + 4}' "
            f"text-anchor='end'>{tick}%</text>"
        )
    every = 1 if len(log) <= 16 else 5
    for number in range(0, len(log), every):
        parts.append(f"<text x='{x(number)}' y='{HEIGHT - 8}' text-anchor='middle'>{number}</text>")
    path, best = "", 0.0
    for entry in log:
        if entry["decision"] in ("baseline", "kept"):
            best = entry["caught"]
            path += f"{'V' if path else f'M{x(0)} '}{y(best)}"
        path += f"H{x(min(entry['id'] + 1, len(log) - 1))}"
    parts.append(f"<path class='best' d='{path}'/>")
    for entry in done:
        good = entry["decision"] in ("baseline", "kept")
        label = f"#{entry['id']} {entry['decision']}, {entry['caught']:.1%}: {entry['hypothesis']}"
        parts.append(
            f"<g class='{'kept' if good else 'not'}'><title>{escape(label)}</title>"
            f"<circle class='hit' cx='{x(entry['id'])}' cy='{y(entry['caught'])}' r='13'/>"
            f"<circle cx='{x(entry['id'])}' cy='{y(entry['caught'])}' r='{5 if good else 4}'/></g>"
        )
    return (
        f"<svg viewBox='0 0 {WIDTH} {HEIGHT}' role='img' aria-label='Share of late orders caught, "
        f"by experiment. The table below has every number.'>{''.join(parts)}</svg>"
    )


def row(entry: dict) -> str:
    score = f"{entry['caught']:.1%}" if "caught" in entry else "–"
    reason = f"<p class='soft'>{escape(entry['reason'])}</p>" if entry.get("reason") else ""
    return (
        f"<tr class='{entry['decision']}'><td>{entry['id']}</td>"
        f"<td>{escape(entry['hypothesis'])}{reason}</td>"
        f"<td>{entry['decision']}</td><td>{score}</td></tr>"
    )


def features(spec: dict) -> str:
    items = []
    for feature in spec["features"]:
        look = feature.get("history")
        how = f"{look['stat']} by {look['key']}, {look['days']} days" if look else feature["sql"]
        items.append(f"<li>{escape(feature['name'])} <code>{escape(how)}</code></li>")
    params = ", ".join(f"{k} {v}" for k, v in (spec["model"].get("params") or {}).items())
    model = spec["model"]["kind"] + (f" ({params})" if params else "")
    return f"<p>Model: {escape(model)}</p><ul>{''.join(items)}</ul>"
