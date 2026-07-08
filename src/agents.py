"""The LLM agents: Router, three Specialists (billing/technical/account) and
the Critic. Each agent has its own system prompt, restricted toolset and a
structured (Pydantic) output so downstream logic is deterministic.
"""
import json
from typing import Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

import config
from src.console import detail, step, tool_call
from src.llm import get_chat_llm
from src.state import TicketState
from src.tools import ACCOUNT_TOOLS, BILLING_TOOLS, TECHNICAL_TOOLS

MAX_TOOL_ITERATIONS = 6


# ------------------------------------------------------ structured outputs --

class Classification(BaseModel):
    """Router's assessment of a ticket."""
    category: Literal["billing", "technical", "account", "escalate"] = Field(
        description="Which specialist should handle this, or 'escalate' for the human queue")
    intent: str = Field(description="One line: what the customer wants")
    urgency: Literal["low", "medium", "high"]
    sentiment: Literal["positive", "neutral", "negative", "angry"]
    confidence: float = Field(ge=0, le=1, description="Confidence in the routing decision")
    reasoning: str = Field(description="One or two sentences justifying the routing")


class ProposedAction(BaseModel):
    """A consequential action the specialist wants to take. It is NOT executed
    yet - the critic and the policy gate decide."""
    action_type: Literal["refund", "password_reset", "cancel_subscription"]
    target_id: str = Field(description="Order id for refunds; customer email for account actions")
    amount: float = Field(default=0.0, description="INR amount, refunds only")
    reason: str


class SpecialistOutput(BaseModel):
    draft_reply: str = Field(description="The full reply to send to the customer")
    proposed_actions: list[ProposedAction] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    notes_for_critic: str = Field(
        default="", description="Anything the reviewer should double-check")


class CriticVerdict(BaseModel):
    """Checklist review of the specialist's draft."""
    factually_accurate: bool = Field(
        description="Every claim in the draft is supported by the tool evidence")
    policy_compliant: bool = Field(
        description="Draft and proposed actions follow the knowledge base policies "
                    "(refund window, thresholds, contact policy, etc.)")
    tone_appropriate: bool = Field(description="Professional, empathetic, not over-apologetic")
    no_overpromising: bool = Field(
        description="No commitments beyond policy (timelines, compensation, guarantees)")
    approved: bool
    feedback: str = Field(description="If not approved: what exactly must change. Else brief note.")


# ---------------------------------------------------------------- prompts ---

ROUTER_PROMPT = f"""You are the ROUTER agent of a customer support system.
Classify the incoming ticket and decide who handles it:

- billing: orders, shipping/delivery status, refunds, payments, invoices, charges
- technical: app bugs, crashes, login errors, sync problems, feature questions
- account: password resets, profile/account changes, subscriptions/cancellations,
  and any general or out-of-scope request that a specialist should answer politely
- escalate: send DIRECTLY to a human for: legal threats (lawyer, court, consumer
  forum), fraud accusations, threats of harm, media enquiries, data-breach or
  privacy complaints, or a furious VIP/Enterprise customer

If a ticket has multiple intents, route to the specialist for the PRIMARY
(most consequential) intent and mention the secondary intent in your reasoning.
If your confidence is below {config.ROUTER_CONFIDENCE_THRESHOLD}, choose 'escalate'."""

SPECIALIST_COMMON = """
RULES (apply to every specialist):
1. ALWAYS gather evidence with your tools BEFORE drafting a reply. Verify the
   customer exists, verify any order/subscription they mention, and search the
   knowledge base before stating any policy.
2. You can only PROPOSE consequential actions (refund, password_reset,
   cancel_subscription). A reviewer and a policy gate decide if they execute.
   Word the reply accordingly (e.g. "I have initiated..." not "I have completed...").
3. Never invent order details, policies, timelines or compensation. If the
   evidence contradicts the customer's request (e.g. refund window expired),
   politely decline and explain, citing the policy.
4. Never share employee contact details or internal information.
5. Reply in a warm, professional tone. Greet the customer by name if known.
   Keep it under 180 words.
"""

SPECIALIST_PROMPTS = {
    "billing": "You are the BILLING specialist. You handle orders, shipping status, "
               "refunds, payments and invoices." + SPECIALIST_COMMON,
    "technical": "You are the TECHNICAL support specialist. You handle app issues, "
                 "crashes, login problems and feature questions. Always check the "
                 "system status for known incidents before generic troubleshooting."
                 + SPECIALIST_COMMON,
    "account": "You are the ACCOUNT specialist. You handle password resets, profile "
               "changes, subscriptions and cancellations, plus general enquiries. "
               "For simple refund requests that arrive bundled with account tasks, "
               "you may propose the refund action yourself if the evidence supports it."
               + SPECIALIST_COMMON,
}

SPECIALIST_TOOLSETS = {
    "billing": BILLING_TOOLS,
    "technical": TECHNICAL_TOOLS,
    "account": ACCOUNT_TOOLS,
}

CRITIC_PROMPT = """You are the CRITIC / QA agent. You review a support draft BEFORE
it reaches the customer. You are strict: customer-facing mistakes are costly.

Review the draft reply and proposed actions against the tool evidence and the
company policies quoted in the evidence. Fail the checklist item if:
- factually_accurate: any claim is not backed by evidence (wrong order status,
  wrong amounts, invented details)
- policy_compliant: e.g. a refund proposed outside the 30-day delivery window,
  refund amount exceeding order value, sharing employee contacts, cancelling an
  Enterprise subscription, sending reset links to unregistered emails
- tone_appropriate: rude, blaming, robotic or grovelling
- no_overpromising: instant refunds, guaranteed fixes, compensation not in policy

Set approved=true only when ALL four checks pass. When rejecting, give concrete,
actionable feedback so the specialist can fix the draft in one revision."""


# ------------------------------------------------------------ agent runs ----

def run_router(state: TicketState) -> Classification:
    step("ROUTER", "Analyzing and classifying the ticket ...")
    llm = get_chat_llm().with_structured_output(Classification, method="function_calling")
    result: Classification = llm.invoke([
        SystemMessage(content=ROUTER_PROMPT),
        HumanMessage(content=(
            f"From: {state['customer_email']}\n"
            f"Subject: {state['subject']}\n\n{state['body']}"
        )),
    ])
    step("ROUTER", f"category={result.category}  urgency={result.urgency}  "
                   f"sentiment={result.sentiment}  confidence={result.confidence:.2f}")
    detail("ROUTER", f"intent: {result.intent}")
    detail("ROUTER", f"reasoning: {result.reasoning}")
    return result


def run_specialist(state: TicketState, route: str) -> tuple[SpecialistOutput, list[dict]]:
    """Tool-use loop: the specialist gathers evidence with read-only tools,
    then produces a structured draft + proposed actions."""
    agent_label = route.upper()
    tools = SPECIALIST_TOOLSETS[route]
    tool_map = {t.name: t for t in tools}
    llm = get_chat_llm()
    llm_with_tools = llm.bind_tools(tools)

    revision_note = ""
    if state.get("critic_feedback"):
        revision_note = (
            "\n\nYOUR PREVIOUS DRAFT WAS REJECTED BY THE REVIEWER.\n"
            f"Previous draft:\n{state.get('draft_reply', '')}\n\n"
            f"Reviewer feedback (fix ALL of this):\n{state['critic_feedback']}"
        )
        step(agent_label, "Revising draft based on critic feedback ...")
    else:
        step(agent_label, "Gathering evidence with tools ...")

    messages: list = [
        SystemMessage(content=SPECIALIST_PROMPTS[route]),
        HumanMessage(content=(
            f"Ticket #{state['ticket_id']}\n"
            f"From: {state['customer_email']}\n"
            f"Subject: {state['subject']}\n\n{state['body']}\n"
            f"\nRouter assessment: {json.dumps(state.get('classification', {}))}"
            f"{revision_note}"
        )),
    ]

    evidence = list(state.get("evidence") or [])
    for _ in range(MAX_TOOL_ITERATIONS):
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)
        if not response.tool_calls:
            break
        for tc in response.tool_calls:
            tool_call(agent_label, tc["name"], tc["args"])
            try:
                result = str(tool_map[tc["name"]].invoke(tc["args"]))
            except Exception as exc:  # tool errors are evidence too
                result = f"TOOL ERROR: {exc}"
            detail(agent_label, result)
            evidence.append({"tool": tc["name"], "args": tc["args"], "result": result})
            messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    step(agent_label, "Drafting reply and proposed actions ...")
    messages.append(HumanMessage(content=(
        "Now produce your final output: the reply draft, any proposed actions "
        "(only if the evidence supports them), and your confidence.")))
    structured = llm.with_structured_output(SpecialistOutput, method="function_calling")
    output: SpecialistOutput = structured.invoke(messages)

    step(agent_label, f"Draft ready (confidence {output.confidence:.2f}), "
                      f"{len(output.proposed_actions)} proposed action(s)")
    for a in output.proposed_actions:
        detail(agent_label, f"proposed action: {a.action_type} target={a.target_id} "
                            f"amount=INR {a.amount:g} | {a.reason}")
    detail(agent_label, f"draft: {output.draft_reply}", max_len=600)
    return output, evidence


def run_critic(state: TicketState) -> CriticVerdict:
    step("CRITIC", "Reviewing draft against evidence and policy ...")
    evidence_text = "\n\n".join(
        f"TOOL {e['tool']}({json.dumps(e['args'])}):\n{e['result']}"
        for e in state.get("evidence", [])
    ) or "(no tool evidence collected)"

    actions_text = json.dumps(state.get("proposed_actions", []), indent=2)
    llm = get_chat_llm().with_structured_output(CriticVerdict, method="function_calling")
    verdict: CriticVerdict = llm.invoke([
        SystemMessage(content=CRITIC_PROMPT),
        HumanMessage(content=(
            f"CUSTOMER TICKET:\nFrom: {state['customer_email']}\n"
            f"Subject: {state['subject']}\n{state['body']}\n\n"
            f"TOOL EVIDENCE COLLECTED BY THE SPECIALIST:\n{evidence_text}\n\n"
            f"PROPOSED ACTIONS:\n{actions_text}\n\n"
            f"DRAFT REPLY UNDER REVIEW:\n{state.get('draft_reply', '')}"
        )),
    ])
    return verdict
