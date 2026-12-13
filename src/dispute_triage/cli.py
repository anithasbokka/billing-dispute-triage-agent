"""Command line: triage a case, list and decide proposals, run the evals."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .agent import BedrockPlanner, TriageAgent
from .approval import ApprovalError, ApprovalQueue
from .evals import evaluate
from .server import build_server
from .toolbox import McpToolBox


def _toolbox(transport: str) -> McpToolBox:
    return McpToolBox.over_stdio() if transport == "stdio" else McpToolBox(build_server())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="triage")
    parser.add_argument("--state", default=".triage/state.json", help="where proposals and the audit trail are kept")
    commands = parser.add_subparsers(dest="command", required=True)

    for name in ("run", "eval"):
        sub = commands.add_parser(name)
        if name == "run":
            sub.add_argument("case_id")
        sub.add_argument("--planner", choices=["rules", "bedrock"], default="rules")
        sub.add_argument("--transport", choices=["memory", "stdio"], default="memory", help="how to reach the MCP server")

    commands.add_parser("pending")
    approve = commands.add_parser("approve")
    reject = commands.add_parser("reject")
    for sub in (approve, reject):
        sub.add_argument("proposal_id")
        sub.add_argument("--reviewer", required=True)
    approve.add_argument("--role", required=True, choices=["frontline", "team_lead", "billing_ops"])
    reject.add_argument("--note", required=True)

    args = parser.parse_args(argv)

    if args.command in ("run", "eval"):
        planner = BedrockPlanner() if args.planner == "bedrock" else None
        with _toolbox(args.transport) as toolbox:
            if args.command == "run":
                result = TriageAgent(toolbox, ApprovalQueue.open(args.state), planner).run(args.case_id)
                print(json.dumps(result.to_dict(), indent=2))
                return 0
            report = evaluate(toolbox, planner)
        print(json.dumps(report["summary"], indent=2))
        for row in report["cases"]:
            if not (row["outcome_ok"] and row["reason_ok"] and row["amount_ok"] and row["approver_ok"]):
                print(f"MISS {row['case_id']}: expected {row['expected']}, got {row['actual']}")
        for failure in report["failures"]:
            print(f"GATE FAILED: {failure}", file=sys.stderr)
        return 1 if report["failures"] else 0

    queue = ApprovalQueue.open(args.state)
    try:
        if args.command == "pending":
            print(json.dumps([asdict(p) for p in queue.proposals.values() if p.status == "pending"], indent=2))
        elif args.command == "approve":
            print(json.dumps(queue.approve(args.proposal_id, args.reviewer, args.role), indent=2))
        else:
            queue.reject(args.proposal_id, args.reviewer, args.note)
            print(f"{args.proposal_id} rejected")
    except ApprovalError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
