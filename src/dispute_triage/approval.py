"""Human approval. The only code path that applies a credit is `ApprovalQueue.approve`."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from .policy import ROLES


class ApprovalError(RuntimeError):
    pass


@dataclass
class Proposal:
    proposal_id: str
    case_id: str
    account_id: str
    amount: str
    reason_code: str
    required_role: str
    conversation_id: str
    status: str = "pending"  # pending | approved | rejected
    decided_by: str | None = None
    note: str | None = None


@dataclass
class ApprovalQueue:
    """Proposals, the ledger of applied credits, and an append-only audit trail.

    With `path` set, state is saved after every change so the CLI can propose
    in one run and approve in another.
    """

    path: Path | None = None
    proposals: dict[str, Proposal] = field(default_factory=dict)
    ledger: list[dict] = field(default_factory=list)
    audit: list[dict] = field(default_factory=list)

    @classmethod
    def open(cls, path: str | Path) -> "ApprovalQueue":
        path = Path(path)
        queue = cls(path=path)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            queue.proposals = {p["proposal_id"]: Proposal(**p) for p in saved["proposals"]}
            queue.ledger, queue.audit = saved["ledger"], saved["audit"]
        return queue

    def _save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            state = {"proposals": [asdict(p) for p in self.proposals.values()], "ledger": self.ledger, "audit": self.audit}
            self.path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def record(self, event: str, **details) -> None:
        self.audit.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **details})
        self._save()

    def propose(self, case_id: str, account_id: str, amount: Decimal, reason_code: str, required_role: str, conversation_id: str) -> Proposal:
        if amount <= 0:
            raise ApprovalError("a credit proposal must be for a positive amount")
        if required_role not in ROLES:
            raise ApprovalError(f"unknown role {required_role!r}")
        open_for_case = [p for p in self.proposals.values() if p.case_id == case_id and p.status in ("pending", "approved")]
        if open_for_case:
            raise ApprovalError(f"case {case_id} already has proposal {open_for_case[0].proposal_id} ({open_for_case[0].status})")
        proposal = Proposal(f"PROP-{len(self.proposals) + 1:04d}", case_id, account_id, str(amount), reason_code, required_role, conversation_id)
        self.proposals[proposal.proposal_id] = proposal
        self.record("credit_proposed", **asdict(proposal))
        return proposal

    def _pending(self, proposal_id: str) -> Proposal:
        proposal = self.proposals.get(proposal_id)
        if proposal is None:
            raise ApprovalError(f"no proposal {proposal_id}")
        if proposal.status != "pending":
            raise ApprovalError(f"proposal {proposal_id} is already {proposal.status}")
        return proposal

    def approve(self, proposal_id: str, reviewer: str, role: str) -> dict:
        """Apply the credit. The reviewer must be named and hold at least the required role."""
        proposal = self._pending(proposal_id)
        if not reviewer.strip():
            raise ApprovalError("an approval must name the reviewer")
        if role not in ROLES:
            raise ApprovalError(f"unknown role {role!r}")
        if ROLES.index(role) < ROLES.index(proposal.required_role):
            self.record("approval_refused", proposal_id=proposal_id, reviewer=reviewer, role=role, required_role=proposal.required_role)
            raise ApprovalError(f"{proposal_id} needs {proposal.required_role} or above; {reviewer} is {role}")
        proposal.status, proposal.decided_by = "approved", reviewer
        credit = {"account_id": proposal.account_id, "amount": proposal.amount, "reason_code": proposal.reason_code, "proposal_id": proposal_id, "approved_by": reviewer}
        self.ledger.append(credit)
        self.record("credit_applied", **credit)
        return credit

    def reject(self, proposal_id: str, reviewer: str, note: str) -> None:
        proposal = self._pending(proposal_id)
        if not reviewer.strip():
            raise ApprovalError("a rejection must name the reviewer")
        proposal.status, proposal.decided_by, proposal.note = "rejected", reviewer, note
        self.record("credit_rejected", proposal_id=proposal_id, reviewer=reviewer, note=note)
