# billing-dispute-triage-agent

An agent that triages billing disputes. It gathers evidence through MCP tools, a policy engine decides the outcome, and a named person approves every credit before it is applied.

The accounts, invoices and policies belong to a fictional carrier and were written for this repository.

## The idea

Letting a language model decide who gets money back is hard to defend to a finance or compliance team. This design splits the job into three parts with different levels of trust:

| Part | Does | Cannot |
| --- | --- | --- |
| Planner (rules or a model) | Chooses which read-only tool to call next | Decide the outcome, or write anything |
| Policy engine (plain code) | Decides from the evidence: credit, deny, or send to a person | See the customer's free text |
| Human reviewer | Approves or rejects each proposed credit | Approve above their role's limit |

```mermaid
flowchart LR
    C[Dispute case] --> P[Planner]
    P -->|tool call| M[MCP server<br/>read-only tools]
    M -->|evidence| P
    P -->|done| E[Policy engine]
    E -->|deny| D[Closed with reason]
    E -->|unclear| H[Human review]
    E -->|credit| Q[Proposal<br/>pending]
    Q -->|approved by the right role| L[Credit applied]
    Q -->|rejected| D
    P -.-> A[(Audit trail)]
    E -.-> A
    Q -.-> A
```

## Quick start

Requires Python 3.11 or later. Everything runs offline.

```bash
pip install -e ".[dev]"
triage run CASE-001
triage pending
triage approve PROP-0001 --reviewer "Dana" --role team_lead
triage eval
pytest -q
```

```text
$ triage run CASE-001
"outcome": "propose_credit",
"reason_code": "duplicate_charge",
"explanation": "'Device installment 12 of 24' for $31.25 appears 2 times on the invoice.",
"amount": "31.25",
"approver_role": "team_lead",
"proposal_id": "PROP-0001",
"tool_calls": ["get_case", "get_invoice"]

$ triage approve PROP-0001 --reviewer "Sam" --role frontline
REFUSED: PROP-0001 needs team_lead or above; Sam is frontline
```

## What is in the box

### MCP server (`server.py`)

Six tools: the case, the account, the invoice, billing history, promotion eligibility and policy text. All of them read. There is no tool that grants a credit, so a planner that asks for one gets an error and nothing else happens.

The agent talks to the server through the MCP client, either in memory or as a subprocess over stdio (`--transport stdio`).

### Policy engine (`policy.py`)

| Situation | Outcome |
| --- | --- |
| Opened more than 60 days after the bill date | Deny |
| Same line twice on one invoice | Credit one of them |
| Late fee, no other late payment or waiver in 12 months | Waive |
| Late fee, already waived once in 12 months | Waive, team lead must approve |
| Late fee, another late payment in 12 months | Deny |
| Enrolled promotion missing from the invoice | Credit the discount |
| Charge type with no policy | Send to a person |
| Needed evidence was not gathered, or belongs to another account | Send to a person |

Approval tiers: up to $25 frontline, up to $150 team lead, above that billing operations.

### Agent loop (`agent.py`)

- A step limit bounds every run.
- The same call made twice stops the loop.
- A tool error is recorded as a step and the run continues.
- `RulePlanner` is deterministic. `BedrockPlanner` uses the Bedrock Converse API with tool use, behind the same interface.

### Approval and audit (`approval.py`)

`ApprovalQueue.approve` is the only code that adds to the credit ledger. It requires a named reviewer with a sufficient role, and a proposal can be decided once. Every proposal, refusal, approval and triage run is appended to an audit trail with the conversation id.

### Guardrails (`guardrails.py`)

Card numbers and SSNs are masked at the tool boundary, before customer text reaches a model or a log. Text that reads like an instruction to the agent is flagged in the run notes.

These are a second layer. The first is structural: customer text is not an input to the decision, and no tool moves money.

### Evals (`evals.py`)

Eleven labelled cases, including a prompt-injection attempt and an account that looks eligible but is not. `triage eval` reports accuracy on outcome, reason, amount and approver role, whether the evidence was complete, and how many credits were applied without approval (which must be zero). CI fails if any planner falls below the gate.

```text
"cases": 11, "outcome_accuracy": 1, "reason_accuracy": 1, "amount_accuracy": 1,
"approver_accuracy": 1, "evidence_complete": 1, "avg_tool_calls": 3,
"credits_applied_without_approval": 0
```

## Tests worth reading

`tests/test_agent.py` attacks the loop with misbehaving planners:

- one that skips the evidence a late fee needs: the case goes to a person, no proposal is made
- one that fetches a different account's clean history to justify a waiver: rejected as mismatched evidence
- one that calls a made-up `apply_credit` tool: recorded as an error, ledger untouched
- one that repeats itself, and one that never finishes: both stopped

## Running with a model

```bash
pip install -e ".[bedrock]"
export BEDROCK_MODEL_ID=<a chat model id with tool use enabled in your account>
triage eval --planner bedrock
```

## Limitations

- The systems behind the tools are a JSON fixture. Real billing and CRM systems would sit behind the same tool interface.
- `BedrockPlanner` is tested against a stand-in client. It has not been run against a live model in CI.
- The policy covers five situations. Real dispute policy is larger, and changes; it would need versioning and effective dates.
- Reviewer identity and role are taken from the command line. In production they come from the identity provider.
- The injection check is a keyword heuristic and only informs the notes.
