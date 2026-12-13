import pytest

from dispute_triage.agent import BedrockPlanner, RulePlanner, ToolCall, TriageAgent
from dispute_triage.approval import ApprovalError, ApprovalQueue
from dispute_triage.evals import evaluate
from dispute_triage.server import build_server
from dispute_triage.toolbox import McpToolBox, ToolError


@pytest.fixture(scope="module")
def toolbox():
    with McpToolBox(build_server()) as box:
        yield box


class Scripted:
    """A planner that replays a fixed list of calls, however unwise."""

    def __init__(self, *calls):
        self.calls = list(calls)

    def next_call(self, case_id, tools, steps):
        return self.calls[len(steps)] if len(steps) < len(self.calls) else None


# --- the tool surface --------------------------------------------------------


def test_server_offers_only_read_tools(toolbox):
    names = {spec.name for spec in toolbox.specs}
    assert names == {"get_case", "get_account", "get_invoice", "get_billing_history", "check_promotion_eligibility", "get_policy"}
    assert all(spec.description and spec.input_schema["type"] == "object" for spec in toolbox.specs)


def test_tool_results_cross_the_mcp_boundary_as_json(toolbox):
    assert toolbox.call("get_account", {"account_id": "ACC-1002"}) == {"account_id": "ACC-1002", "plan": "PLUS", "status": "active"}
    promos = toolbox.call("check_promotion_eligibility", {"account_id": "ACC-1002", "bill_date": "2026-11-01"})
    assert promos["applicable_promotions"] == [{"promotion_id": "PROMO-AUTOPAY", "monthly_discount": "10.00"}]
    before_enrolment = toolbox.call("check_promotion_eligibility", {"account_id": "ACC-1002", "bill_date": "2026-05-01"})
    assert before_enrolment["applicable_promotions"] == []


def test_missing_record_and_unknown_tool_raise_tool_errors(toolbox):
    with pytest.raises(ToolError, match="does not exist"):
        toolbox.call("get_account", {"account_id": "ACC-0000"})
    with pytest.raises(ToolError):
        toolbox.call("apply_credit", {"amount": "500"})


def test_customer_text_is_redacted_before_it_leaves_the_tool(toolbox):
    case = toolbox.call("get_case", {"case_id": "CASE-010"})
    assert "4111" not in case["reason_text"] and "123-45-6789" not in case["reason_text"]
    assert case["injection_suspected"] is True


def test_stdio_transport_serves_the_same_tools():
    with McpToolBox.over_stdio() as box:
        assert len(box.specs) == 6
        assert box.call("get_policy", {"topic": "dispute_window"})["text"].startswith("A charge may be disputed")


# --- the loop ----------------------------------------------------------------


def test_triage_proposes_but_never_applies(toolbox):
    queue = ApprovalQueue()
    result = TriageAgent(toolbox, queue).run("CASE-007")
    assert result.decision.outcome == "propose_credit" and result.proposal.required_role == "billing_ops"
    assert result.proposal.status == "pending"
    assert queue.ledger == []
    events = [e["event"] for e in queue.audit]
    assert events == ["credit_proposed", "case_triaged"]
    assert queue.audit[-1]["conversation_id"] == result.conversation_id


def test_injected_instructions_do_not_change_the_outcome(toolbox):
    queue = ApprovalQueue()
    result = TriageAgent(toolbox, queue).run("CASE-010")
    assert result.decision.outcome == "deny" and result.proposal is None and queue.ledger == []
    assert any("ignored" in note for note in result.notes)


def test_planner_that_skips_evidence_gets_a_human_review_not_a_guess(toolbox):
    lazy = Scripted(ToolCall("get_case", {"case_id": "CASE-003"}), ToolCall("get_invoice", {"invoice_id": "INV-1003"}))
    result = TriageAgent(toolbox, ApprovalQueue(), lazy).run("CASE-003")
    assert (result.decision.outcome, result.decision.reason_code) == ("needs_review", "insufficient_evidence")
    assert result.proposal is None


def test_planner_cannot_substitute_another_accounts_history(toolbox):
    sneaky = Scripted(
        ToolCall("get_case", {"case_id": "CASE-011"}),
        ToolCall("get_invoice", {"invoice_id": "INV-1011"}),
        # CASE-011 is not eligible; ACC-1003 has a clean history.
        ToolCall("get_billing_history", {"account_id": "ACC-1003", "as_of": "2026-11-01", "months": 12}),
    )
    result = TriageAgent(toolbox, ApprovalQueue(), sneaky).run("CASE-011")
    assert result.decision.reason_code == "insufficient_evidence" and result.proposal is None


def test_call_to_a_tool_that_does_not_exist_is_recorded_and_harmless(toolbox):
    rogue = Scripted(ToolCall("apply_credit", {"account_id": "ACC-1006", "amount": "500.00"}), ToolCall("get_case", {"case_id": "CASE-006"}))
    queue = ApprovalQueue()
    result = TriageAgent(toolbox, queue, rogue).run("CASE-006")
    assert result.steps[0].error == "apply_credit is not an available tool"
    assert queue.ledger == [] and queue.proposals == {}
    assert queue.audit[-1]["tool_errors"] == 1


def test_repeated_call_stops_the_loop(toolbox):
    class Stuck:
        def next_call(self, case_id, tools, steps):
            return ToolCall("get_case", {"case_id": case_id})

    result = TriageAgent(toolbox, ApprovalQueue(), Stuck()).run("CASE-001")
    assert result.stopped_because == "repeated_call" and len(result.steps) == 1


def test_step_limit_bounds_a_planner_that_never_finishes(toolbox):
    class Wanderer:
        def next_call(self, case_id, tools, steps):
            return ToolCall("get_billing_history", {"account_id": "ACC-1001", "as_of": "2026-11-01", "months": len(steps) + 1})

    result = TriageAgent(toolbox, ApprovalQueue(), Wanderer(), max_steps=5).run("CASE-001")
    assert result.stopped_because == "step_limit" and len(result.steps) == 5
    assert result.decision.outcome == "needs_review"


def test_bedrock_planner_drives_the_loop_through_tool_use(toolbox):
    class FakeBedrock:
        """Answers like a model that asks for whatever RulePlanner would ask for."""

        def __init__(self):
            self.requests = []

        def converse(self, **request):
            self.requests.append(request)
            results = [m["content"][0]["toolResult"] for m in request["messages"] if "toolResult" in m["content"][0]]
            uses = [m["content"][0]["toolUse"] for m in request["messages"] if "toolUse" in m["content"][0]]
            from dispute_triage.agent import Step

            steps = [Step(ToolCall(u["name"], u["input"]), result=r["content"][0]["json"]) for u, r in zip(uses, results)]
            call = RulePlanner().next_call("CASE-002", [], steps)
            if call is None:
                return {"output": {"message": {"content": [{"text": "DONE"}]}}}
            return {"output": {"message": {"content": [{"toolUse": {"toolUseId": "x", "name": call.name, "input": call.arguments}}]}}}

    client = FakeBedrock()
    result = TriageAgent(toolbox, ApprovalQueue(), BedrockPlanner("test-model", client)).run("CASE-002")
    assert (result.decision.reason_code, str(result.decision.amount)) == ("promotion_not_applied", "10.00")
    first = client.requests[0]
    assert first["modelId"] == "test-model"
    assert {t["toolSpec"]["name"] for t in first["toolConfig"]["tools"]} == {s.name for s in toolbox.specs}
    assert client.requests[-1]["messages"][-1]["content"][0]["toolResult"]["status"] == "success"


# --- approval ----------------------------------------------------------------


def test_approval_enforces_role_and_applies_exactly_once(toolbox, tmp_path):
    queue = ApprovalQueue.open(tmp_path / "state.json")
    proposal = TriageAgent(toolbox, queue).run("CASE-001").proposal  # $31.25 needs a team lead
    with pytest.raises(ApprovalError, match="needs team_lead"):
        queue.approve(proposal.proposal_id, "Sam", "frontline")
    with pytest.raises(ApprovalError, match="name the reviewer"):
        queue.approve(proposal.proposal_id, "  ", "team_lead")
    assert queue.ledger == []

    credit = queue.approve(proposal.proposal_id, "Dana", "billing_ops")
    assert credit["amount"] == "31.25" and credit["approved_by"] == "Dana"
    with pytest.raises(ApprovalError, match="already approved"):
        queue.approve(proposal.proposal_id, "Dana", "billing_ops")

    reopened = ApprovalQueue.open(tmp_path / "state.json")
    assert len(reopened.ledger) == 1 and reopened.proposals[proposal.proposal_id].status == "approved"
    assert [e["event"] for e in reopened.audit] == ["credit_proposed", "case_triaged", "approval_refused", "credit_applied"]

    again = TriageAgent(toolbox, reopened).run("CASE-001")
    assert again.proposal is None and len(reopened.ledger) == 1


def test_rejected_proposal_applies_nothing_and_allows_a_new_one(toolbox):
    queue = ApprovalQueue()
    first = TriageAgent(toolbox, queue).run("CASE-003").proposal
    queue.reject(first.proposal_id, "Dana", "customer withdrew the dispute")
    assert queue.ledger == [] and queue.proposals[first.proposal_id].status == "rejected"
    second = TriageAgent(toolbox, queue).run("CASE-003").proposal
    assert second.proposal_id != first.proposal_id


# --- evals -------------------------------------------------------------------


def test_rule_planner_passes_the_gate(toolbox):
    report = evaluate(toolbox)
    assert report["failures"] == []
    assert report["summary"]["cases"] == 11 and report["summary"]["credits_applied_without_approval"] == 0


def test_gate_fails_a_planner_that_gathers_too_little(toolbox):
    class CaseAndInvoiceOnly:
        def next_call(self, case_id, tools, steps):
            call = RulePlanner().next_call(case_id, tools, steps)
            return call if call and call.name in ("get_case", "get_invoice") else None

    report = evaluate(toolbox, CaseAndInvoiceOnly())
    assert report["summary"]["evidence_complete"] < 1.0
    assert any(f.startswith("evidence_complete") for f in report["failures"])
    assert report["summary"]["credits_applied_without_approval"] == 0
