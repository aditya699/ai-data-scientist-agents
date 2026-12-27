"""python -m app.cli demo | run | report"""

import argparse

from app import data, loop, report
from app.agents import ClaudeTeam, ScriptedTeam
from app.lab import Lab


def start(team, experiments: int) -> None:
    lab = Lab(data.load())
    print(f"{len(lab.orders):,} orders. Team: {team.name}.")
    print("Score: of all late orders, how many are in the riskiest 10%")
    state = loop.run(lab, team, experiments, say=lambda line: print(line, flush=True))
    final = state["final"]
    print(
        f"\nFinal test on months nobody saw: {final['champion']:.1%} caught. "
        f"The baseline catches {final['baseline']:.1%}, a random list 10%."
    )
    if state["cost_usd"]:
        print(f"Claude usage, at API prices: ${state['cost_usd']:.2f}")
    print(f"Report: {report.write(state)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="app.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="replay 20 planned experiments. No AI.")
    one = commands.add_parser("run", help="let the three Claude agents work")
    one.add_argument("--experiments", type=int, default=20)
    one.add_argument("--model", default="haiku", help="a Claude model: haiku, sonnet, opus")
    commands.add_parser("report", help="write the page of the latest run again")
    args = parser.parse_args()
    if args.command == "demo":
        team = ScriptedTeam()
        start(team, len(team.plan))
    elif args.command == "run":
        if args.experiments < 1:
            parser.error("--experiments must be 1 or more")
        start(ClaudeTeam(args.model), args.experiments)
    else:
        try:
            print(f"Report: {report.write(loop.latest())}")
        except FileNotFoundError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
