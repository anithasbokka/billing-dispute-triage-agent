"""MCP server exposing the read-only billing tools.

Run it over stdio with `python -m dispute_triage.server`, or pass the object
from `build_server()` straight to an MCP client for an in-memory connection.
There is deliberately no tool that grants a credit.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .store import NotFound, Store


def build_server(store: Store | None = None) -> MCPServer:
    store = store or Store.load()
    server = MCPServer("billing-tools", instructions="Read-only billing, account and policy lookups for dispute triage.")

    def safely(call, *args) -> dict:
        # A missing record is an answer the caller can act on, not a crash.
        try:
            return call(*args)
        except NotFound as error:
            return {"error": str(error)}

    @server.tool()
    def get_case(case_id: str) -> dict:
        """The dispute case: which account, invoice and line are disputed, and when it was opened."""
        return safely(store.get_case, case_id)

    @server.tool()
    def get_account(account_id: str) -> dict:
        """The account's current plan and status."""
        return safely(store.get_account, account_id)

    @server.tool()
    def get_invoice(invoice_id: str) -> dict:
        """An invoice with its bill date and every line item."""
        return safely(store.get_invoice, invoice_id)

    @server.tool()
    def get_billing_history(account_id: str, as_of: str, months: int = 12) -> dict:
        """Late fees and credits on the account in the months before the date `as_of` (YYYY-MM-DD)."""
        return safely(store.get_billing_history, account_id, as_of, months)

    @server.tool()
    def check_promotion_eligibility(account_id: str, bill_date: str) -> dict:
        """Promotions that should have been applied to an invoice with this bill date (YYYY-MM-DD)."""
        return safely(store.check_promotion_eligibility, account_id, bill_date)

    @server.tool()
    def get_policy(topic: str) -> dict:
        """Policy text. Topics: dispute_window, credit_approval, late_fee_waiver, duplicate_charge, promotions."""
        return safely(store.get_policy, topic)

    return server


if __name__ == "__main__":
    build_server().run("stdio")
