"""LangGraph orchestration: wires the agents into the ticket lifecycle.

    START -> router -+-> billing ---+
                     +-> technical -+-> critic -+-> action_gate -+-> finalize -> END
                     +-> account ---+     ^      |                +-> escalate -> END
                     |                    |      +-> (revise: back to specialist)
                     +--------------------+------+-> escalate ---> END
"""
from langgraph.graph import END, START, StateGraph

import config
from src.agents import run_critic, run_router, run_specialist
from src.console import checklist_line, detail, fail, ok, step, warn
from src.state import TicketState
from src.tools import ACTION_EXECUTORS, log_ticket_outcome


# ------------------------------------------------------------------ nodes ---

def router_node(state: TicketState) -> dict:
    result = run_router(state)
    route = result.category
    if result.confidence < config.ROUTER_CONFIDENCE_THRESHOLD and route != "escalate":
        warn(f"Router confidence {result.confidence:.2f} below threshold "
             f"{config.ROUTER_CONFIDENCE_THRESHOLD} -> escalating to human queue")
        route = "escalate"
    update = {"classification": result.model_dump(), "route": route, "revision_count": 0}
    if route == "escalate":
        update["escalation_reason"] = f"Router: {result.reasoning}"
    else:
        step("ORCHESTRATOR", f"Routed to {route.upper()} specialist")
    return update


def _specialist_node(route: str):
    def node(state: TicketState) -> dict:
        output, evidence = run_specialist(state, route)
        return {
            "draft_reply": output.draft_reply,
            "proposed_actions": [a.model_dump() for a in output.proposed_actions],
            "specialist_confidence": output.confidence,
            "evidence": evidence,
            "critic_feedback": None,
        }
    return node


def critic_node(state: TicketState) -> dict:
    verdict = run_critic(state)
    checks = [
        ("factual accuracy", verdict.factually_accurate),
        ("policy compliance", verdict.policy_compliant),
        ("tone", verdict.tone_appropriate),
        ("no over-promising", verdict.no_overpromising),
    ]
    step("CRITIC", "  |  ".join(checklist_line(label, passed) for label, passed in checks))
    update: dict = {"critic_verdict": verdict.model_dump()}
    if verdict.approved:
        ok(f"CRITIC APPROVED the draft. ({verdict.feedback})")
    else:
        revision = state.get("revision_count", 0) + 1
        update["revision_count"] = revision
        update["critic_feedback"] = verdict.feedback
        if revision <= config.MAX_REVISIONS:
            warn(f"CRITIC REJECTED the draft (revision {revision}/{config.MAX_REVISIONS}). "
                 f"Feedback: {verdict.feedback}")
        else:
            fail(f"CRITIC rejected {revision - 1} revision(s) - escalating to human. "
                 f"Last feedback: {verdict.feedback}")
            update["escalation_reason"] = (
                f"Critic rejected {revision - 1} revision(s): {verdict.feedback}")
    return update


def action_gate_node(state: TicketState) -> dict:
    """Graduated autonomy: policy decides which proposed actions run
    autonomously and which need a human. Interactive by default."""
    actions = state.get("proposed_actions", [])
    if not actions:
        step("POLICY-GATE", "No consequential actions proposed - reply only, gate open")
        return {"gate_decision": "proceed"}

    needs_human: list[str] = []
    for a in actions:
        label = f"{a['action_type']} target={a['target_id']} amount=INR {a.get('amount', 0):g}"
        if a["action_type"] == "refund" and float(a.get("amount") or 0) > config.REFUND_AUTO_APPROVE_LIMIT:
            step("POLICY-GATE", f"{label} -> exceeds INR {config.REFUND_AUTO_APPROVE_LIMIT:g} "
                                "auto-approve limit: HUMAN APPROVAL REQUIRED")
            needs_human.append(label)
        elif a["action_type"] == "cancel_subscription":
            step("POLICY-GATE", f"{label} -> cancellations always need HUMAN APPROVAL")
            needs_human.append(label)
        else:
            step("POLICY-GATE", f"{label} -> within autonomous policy, auto-approved")

    if not needs_human:
        return {"gate_decision": "proceed"}

    if state.get("_auto_approve"):
        step("HUMAN", "(--auto-approve flag set: simulating supervisor approval)")
        return {"gate_decision": "proceed"}

    step("HUMAN", "Supervisor approval needed for: " + "; ".join(needs_human))
    answer = input("  >> Approve these action(s)? [y/n]: ").strip().lower()
    if answer in ("y", "yes"):
        ok("Supervisor approved.")
        return {"gate_decision": "proceed"}
    fail("Supervisor denied - ticket escalates to human queue.")
    return {"gate_decision": "denied",
            "escalation_reason": "Supervisor denied proposed action(s): " + "; ".join(needs_human)}


def finalize_node(state: TicketState) -> dict:
    executed = []
    for a in state.get("proposed_actions", []):
        executor = ACTION_EXECUTORS.get(a["action_type"])
        if executor is None:
            warn(f"Unknown action type {a['action_type']} - skipped")
            continue
        result = executor(state["ticket_id"], a)
        step("ACTIONS", result)
        executed.append(result)
    step("ORCHESTRATOR", "Reply sent to customer:")
    detail("ORCHESTRATOR", state.get("draft_reply", ""), max_len=800)
    update = {"executed_actions": executed, "final_reply": state.get("draft_reply", ""),
              "status": "resolved"}
    log_ticket_outcome({**state, **update})
    step("ORCHESTRATOR", "Outcome recorded in tickets_log (audit trail)")
    return update


def escalate_node(state: TicketState) -> dict:
    reason = state.get("escalation_reason", "Unspecified")
    fail(f"TICKET ESCALATED TO HUMAN QUEUE. Reason: {reason}")
    step("ORCHESTRATOR", "Case file (classification, evidence, drafts) attached "
                         "for the human agent.")
    update = {"status": "escalated",
              "executed_actions": state.get("executed_actions", [])}
    log_ticket_outcome({**state, **update})
    step("ORCHESTRATOR", "Outcome recorded in tickets_log (audit trail)")
    return update


# ------------------------------------------------------------------ wiring --

def _after_router(state: TicketState) -> str:
    return state["route"]


def _after_critic(state: TicketState) -> str:
    if state["critic_verdict"]["approved"]:
        return "approved"
    if state.get("revision_count", 0) <= config.MAX_REVISIONS:
        return state["route"]          # loop back to the same specialist
    return "escalate"


def _after_gate(state: TicketState) -> str:
    return state["gate_decision"]


def build_graph():
    g = StateGraph(TicketState)
    g.add_node("router", router_node)
    g.add_node("billing", _specialist_node("billing"))
    g.add_node("technical", _specialist_node("technical"))
    g.add_node("account", _specialist_node("account"))
    g.add_node("critic", critic_node)
    g.add_node("action_gate", action_gate_node)
    g.add_node("finalize", finalize_node)
    g.add_node("escalate", escalate_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", _after_router, {
        "billing": "billing", "technical": "technical",
        "account": "account", "escalate": "escalate",
    })
    for specialist in ("billing", "technical", "account"):
        g.add_edge(specialist, "critic")
    g.add_conditional_edges("critic", _after_critic, {
        "approved": "action_gate",
        "billing": "billing", "technical": "technical", "account": "account",
        "escalate": "escalate",
    })
    g.add_conditional_edges("action_gate", _after_gate, {
        "proceed": "finalize", "denied": "escalate",
    })
    g.add_edge("finalize", END)
    g.add_edge("escalate", END)
    return g.compile()
