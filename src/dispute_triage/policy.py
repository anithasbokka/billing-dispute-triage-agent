"""The decision. Pure functions of the evidence gathered by tools.

The customer's free text is not an input here, so nothing a customer writes
can change the outcome. If the evidence a rule needs was not gathered, the
case goes to a person instead of being guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

DISPUTE_WINDOW_DAYS = 60
ROLES = ("frontline", "team_lead", "billing_ops")  # ascending authority
APPROVAL_TIERS = ((Decimal("25"), "frontline"), (Decimal("150"), "team_lead"))


@dataclass(frozen=True)
class Decision:
    outcome: str  # propose_credit | deny | needs_review
    reason_code: str
    explanation: str
    amount: Decimal | None = None
    approver_role: str | None = None


def role_for_amount(amount: Decimal, at_least: str = "frontline") -> str:
    by_amount = next((role for limit, role in APPROVAL_TIERS if amount <= limit), "billing_ops")
    return max(by_amount, at_least, key=ROLES.index)


def _credit(reason_code: str, amount: Decimal, explanation: str, at_least: str = "frontline") -> Decision:
    return Decision("propose_credit", reason_code, explanation, amount, role_for_amount(amount, at_least))


def _review(reason_code: str, explanation: str) -> Decision:
    return Decision("needs_review", reason_code, explanation)


def decide(evidence: dict[str, dict]) -> Decision:
    """`evidence` maps a tool name to the result of calling it for this case."""
    case, invoice = evidence.get("get_case"), evidence.get("get_invoice")
    if not case or not invoice:
        return _review("insufficient_evidence", "The case or the invoice was not retrieved.")
    if invoice["invoice_id"] != case["invoice_id"] or invoice["account_id"] != case["account_id"]:
        return _review("evidence_mismatch", "The invoice retrieved does not belong to this case.")

    line = next((l for l in invoice["lines"] if l["line_id"] == case["line_id"]), None)
    if line is None:
        return _review("line_not_found", f"Line {case['line_id']} is not on invoice {invoice['invoice_id']}.")
    amount = Decimal(line["amount"])

    age = (date.fromisoformat(case["opened_on"]) - date.fromisoformat(invoice["bill_date"])).days
    if age > DISPUTE_WINDOW_DAYS:
        return Decision("deny", "outside_dispute_window", f"Opened {age} days after the bill date; the window is {DISPUTE_WINDOW_DAYS} days.")

    twins = [
        l for l in invoice["lines"]
        if l["line_id"] != line["line_id"] and (l["type"], l["description"], l["amount"]) == (line["type"], line["description"], line["amount"])
    ]
    if twins:
        return _credit("duplicate_charge", amount, f"'{line['description']}' for ${amount} appears {len(twins) + 1} times on the invoice.")

    if line["type"] == "late_fee":
        history = evidence.get("get_billing_history")
        if not history or history["account_id"] != case["account_id"] or history["as_of"] != invoice["bill_date"]:
            return _review("insufficient_evidence", "Billing history up to the bill date was not retrieved.")
        if any(c["reason_code"].endswith("late_fee_waiver") for c in history["credits"]):
            return _credit("second_late_fee_waiver", amount, "A late fee was already waived in the last 12 months; a second waiver needs a team lead.", at_least="team_lead")
        if history["late_fees"]:
            return Decision("deny", "not_eligible_for_waiver", "The account had another late payment in the last 12 months.")
        return _credit("first_late_fee_waiver", amount, "No other late payment or waiver in the last 12 months.")

    if line["type"] == "plan_fee":
        promos = evidence.get("check_promotion_eligibility")
        if not promos or promos["account_id"] != case["account_id"] or promos["bill_date"] != invoice["bill_date"]:
            return _review("insufficient_evidence", "Promotion eligibility for the bill date was not checked.")
        discounted = any(l["type"] == "promo_discount" for l in invoice["lines"])
        if promos["applicable_promotions"] and not discounted:
            owed = sum(Decimal(p["monthly_discount"]) for p in promos["applicable_promotions"])
            names = ", ".join(p["promotion_id"] for p in promos["applicable_promotions"])
            return _credit("promotion_not_applied", owed, f"{names} applied on the bill date but no discount is on the invoice.")
        return Decision("deny", "charge_is_correct", "The plan fee matches the plan and no promotion was missed.")

    if line["type"] in ("device_installment", "overage"):
        return Decision("deny", "charge_is_correct", "The charge appears once and no policy provides a credit for it.")

    return _review("no_policy_for_charge_type", f"No policy covers charges of type '{line['type']}'.")
