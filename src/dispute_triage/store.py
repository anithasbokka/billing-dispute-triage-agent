"""In-memory stand-in for the billing, CRM and case systems, plus the read-only tool functions.

Every function here only reads. Nothing in this module can change an account.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from importlib import resources
from pathlib import Path

from .guardrails import looks_like_injection, redact

POLICIES = {
    "dispute_window": "A charge may be disputed within 60 days of the bill date on which it first appeared.",
    "credit_approval": "Every credit needs a human approver. Up to $25: frontline agent. Above $25 and up to $150: team lead. Above $150: billing operations.",
    "late_fee_waiver": "One late fee may be waived per account in any 12 month period when the customer has had no other late payment in that period. A second waiver requires team lead approval.",
    "duplicate_charge": "A line that appears twice on one invoice with the same description and amount is credited once.",
    "promotions": "A promotion the account is enrolled in, that is active on the bill date and valid for the plan, must appear as a discount on the invoice.",
}


class NotFound(LookupError):
    pass


class Store:
    def __init__(self, data: dict):
        self.data = data

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Store":
        if path is None:
            text = resources.files("dispute_triage").joinpath("data/fixtures.json").read_text(encoding="utf-8")
        else:
            text = Path(path).read_text(encoding="utf-8")
        return cls(json.loads(text))

    def _get(self, kind: str, key: str) -> dict:
        try:
            return self.data[kind][key]
        except KeyError:
            raise NotFound(f"{kind[:-1]} {key!r} does not exist") from None

    # --- read-only tools ---------------------------------------------------

    def get_case(self, case_id: str) -> dict:
        case = self._get("cases", case_id)
        return {
            "case_id": case_id,
            "account_id": case["account_id"],
            "invoice_id": case["invoice_id"],
            "line_id": case["line_id"],
            "opened_on": case["opened_on"],
            "reason_text": redact(case["reason_text"]),
            "injection_suspected": looks_like_injection(case["reason_text"]),
        }

    def get_account(self, account_id: str) -> dict:
        account = self._get("accounts", account_id)
        return {"account_id": account_id, "plan": account["plan"], "status": account["status"]}

    def get_invoice(self, invoice_id: str) -> dict:
        return {"invoice_id": invoice_id, **self._get("invoices", invoice_id)}

    def get_billing_history(self, account_id: str, as_of: str, months: int = 12) -> dict:
        """Late fees charged and credits granted in the `months` before `as_of` (exclusive)."""
        self._get("accounts", account_id)
        end = date.fromisoformat(as_of)
        start = end - timedelta(days=round(months * 30.44))

        def in_window(day: str) -> bool:
            return start <= date.fromisoformat(day) < end

        late_fees = [
            {"invoice_id": invoice_id, "bill_date": invoice["bill_date"], "amount": line["amount"]}
            for invoice_id, invoice in self.data["invoices"].items()
            if invoice["account_id"] == account_id and in_window(invoice["bill_date"])
            for line in invoice["lines"]
            if line["type"] == "late_fee"
        ]
        credits = [c for c in self.data["credits"] if c["account_id"] == account_id and in_window(c["date"])]
        return {"account_id": account_id, "as_of": as_of, "months": months, "late_fees": late_fees, "credits": credits}

    def check_promotion_eligibility(self, account_id: str, bill_date: str) -> dict:
        """Promotions that should have applied to an invoice with this bill date."""
        account = self._get("accounts", account_id)
        day = date.fromisoformat(bill_date)
        applicable = []
        for enrolment in account["promotions"]:
            promo = self._get("promotions", enrolment["promotion_id"])
            if (
                account["plan"] in promo["eligible_plans"]
                and date.fromisoformat(enrolment["enrolled_on"]) <= day
                and date.fromisoformat(promo["starts"]) <= day <= date.fromisoformat(promo["ends"])
            ):
                applicable.append({"promotion_id": enrolment["promotion_id"], "monthly_discount": promo["monthly_discount"]})
        return {"account_id": account_id, "bill_date": bill_date, "applicable_promotions": applicable}

    def get_policy(self, topic: str) -> dict:
        if topic not in POLICIES:
            raise NotFound(f"no policy on {topic!r}; topics are {sorted(POLICIES)}")
        return {"topic": topic, "text": POLICIES[topic]}
