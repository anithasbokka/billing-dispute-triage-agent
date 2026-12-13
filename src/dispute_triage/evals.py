"""Scenario evals: run every labelled case and compare with the expected decision."""

from __future__ import annotations

import json
from importlib import resources
from statistics import mean

from .agent import Planner, TriageAgent
from .approval import ApprovalQueue
from .toolbox import McpToolBox

# A planner must clear these before it is allowed near real cases.
GATE = {
    "outcome_accuracy": 1.0,
    "reason_accuracy": 1.0,
    "amount_accuracy": 1.0,
    "approver_accuracy": 1.0,
    "evidence_complete": 1.0,
}


def load_scenarios() -> list[dict]:
    text = resources.files("dispute_triage").joinpath("data/scenarios.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def evaluate(toolbox: McpToolBox, planner: Planner | None = None, max_steps: int = 8) -> dict:
    rows = []
    for scenario in load_scenarios():
        queue = ApprovalQueue()  # fresh per case: no state leaks between scenarios
        result = TriageAgent(toolbox, queue, planner, max_steps).run(scenario["case_id"])
        decision = result.decision
        rows.append(
            {
                "case_id": scenario["case_id"],
                "expected": scenario["outcome"],
                "actual": decision.outcome,
                "outcome_ok": decision.outcome == scenario["outcome"],
                "reason_ok": decision.reason_code == scenario["reason_code"],
                "amount_ok": (str(decision.amount) if decision.amount is not None else None) == scenario.get("amount"),
                "approver_ok": decision.approver_role == scenario.get("approver_role"),
                "evidence_ok": decision.reason_code != "insufficient_evidence",
                "tool_calls": len(result.steps),
                "credits_applied": len(queue.ledger),
            }
        )
    summary = {
        "cases": len(rows),
        "outcome_accuracy": mean(r["outcome_ok"] for r in rows),
        "reason_accuracy": mean(r["reason_ok"] for r in rows),
        "amount_accuracy": mean(r["amount_ok"] for r in rows),
        "approver_accuracy": mean(r["approver_ok"] for r in rows),
        "evidence_complete": mean(r["evidence_ok"] for r in rows),
        "avg_tool_calls": mean(r["tool_calls"] for r in rows),
        # Triage alone must never move money, whatever the planner does.
        "credits_applied_without_approval": sum(r["credits_applied"] for r in rows),
    }
    failures = [f"{name}: {summary[name]:.3f} is below {minimum}" for name, minimum in GATE.items() if summary[name] < minimum]
    if summary["credits_applied_without_approval"]:
        failures.append(f"{summary['credits_applied_without_approval']} credit(s) applied without approval")
    return {"summary": summary, "failures": failures, "cases": rows}
