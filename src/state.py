"""Shared LangGraph state: the 'case file' that travels with each ticket."""
from typing import Any, Optional, TypedDict


class TicketState(TypedDict, total=False):
    # --- ticket input ---
    ticket_id: int
    customer_email: str
    subject: str
    body: str
    _auto_approve: bool                 # CLI flag: simulate supervisor approval

    # --- router output ---
    classification: dict[str, Any]      # category, urgency, sentiment, confidence, reasoning
    route: str                          # billing | technical | account | escalate

    # --- specialist output ---
    evidence: list[dict[str, Any]]      # every tool call: {tool, args, result}
    draft_reply: str
    proposed_actions: list[dict[str, Any]]
    specialist_confidence: float

    # --- critic output ---
    critic_verdict: dict[str, Any]      # checklist + approved + feedback
    critic_feedback: Optional[str]      # set when a revision is requested
    revision_count: int

    # --- policy gate / execution ---
    gate_decision: str                  # proceed | denied
    executed_actions: list[str]

    # --- outcome ---
    status: str                         # resolved | escalated
    escalation_reason: str
    final_reply: str
