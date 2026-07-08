"""Multi-Agent Customer Support System - POC entry point.

Usage:
    python main.py                  # run ALL test tickets through the agent graph
    python main.py --ticket 2       # run a single ticket by id
    python main.py --list           # list the available test tickets
    python main.py --setup          # force-rebuild sqlite.db + chroma knowledge base
    python main.py --auto-approve   # skip the interactive human-approval prompt

Architecture: Router -> Specialist (billing/technical/account, RAG + CRM tools)
-> Critic (checklist QA gate) -> Policy gate (graduated autonomy) -> execute/send,
with escalation to a human queue at every stage. Built with LangGraph on
Azure OpenAI; knowledge base is ChromaDB (RAG), CRM is SQLite.
"""
import argparse
import json
import sys
import time

import config
from src.console import banner, fail, ok, step, sub_banner, warn


def ensure_environment(force: bool = False) -> None:
    missing = config.validate_azure_config()
    if missing:
        fail("Missing Azure OpenAI settings in .env: " + ", ".join(missing))
        fail("Copy .env.example to .env and fill in your keys, then re-run.")
        sys.exit(1)
    if force or not config.SQLITE_DB_PATH.exists() or not config.CHROMA_DB_PATH.exists():
        from setup_environment import run_setup
        run_setup()
    else:
        ok(f"Using existing {config.SQLITE_DB_PATH.name} and {config.CHROMA_DB_PATH.name}")


def load_tickets() -> list[dict]:
    return json.loads(config.TICKETS_PATH.read_text(encoding="utf-8"))


def print_ticket_header(t: dict) -> None:
    banner(f"TICKET #{t['id']}  |  From: {t['customer_email']}  |  {t['subject']}")
    step("ORCHESTRATOR", f"Scenario under test: {t.get('scenario', '-')}")
    step("ORCHESTRATOR", f'Customer message: "{t["body"]}"')


def run_ticket(graph, ticket: dict, auto_approve: bool) -> dict:
    print_ticket_header(ticket)
    initial_state = {
        "ticket_id": ticket["id"],
        "customer_email": ticket["customer_email"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "_auto_approve": auto_approve,
        "evidence": [],
    }
    t0 = time.time()
    final = graph.invoke(initial_state)
    elapsed = time.time() - t0

    sub_banner(f"TICKET #{ticket['id']} OUTCOME")
    status = final.get("status", "unknown")
    route = final.get("route", "-")
    if status == "resolved":
        ok(f"RESOLVED by {route.upper()} specialist in {elapsed:.1f}s "
           f"({len(final.get('executed_actions', []))} action(s) executed, "
           f"{final.get('revision_count', 0)} critic revision(s))")
    else:
        warn(f"ESCALATED to human queue in {elapsed:.1f}s - "
             f"{final.get('escalation_reason', '')}")

    expected = ticket.get("expected_route")
    actual = final.get("route", "-")
    routing_correct = expected is None or actual == expected
    if expected:
        (ok if routing_correct else fail)(
            f"Routing check: expected={expected} actual={actual}")

    return {
        "id": ticket["id"],
        "subject": ticket["subject"],
        "route": actual,
        "status": status,
        "revisions": final.get("revision_count", 0),
        "actions": len(final.get("executed_actions", []) or []),
        "routing_correct": routing_correct,
        "elapsed": elapsed,
    }


def print_metrics(results: list[dict]) -> None:
    banner("POC METRICS SUMMARY")
    total = len(results)
    resolved = sum(1 for r in results if r["status"] == "resolved")
    escalated = total - resolved
    routed_ok = sum(1 for r in results if r["routing_correct"])

    header = f"{'#':>2}  {'route':<10} {'status':<10} {'revs':>4} {'acts':>4} {'route-ok':>8}  subject"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['id']:>2}  {r['route']:<10} {r['status']:<10} "
              f"{r['revisions']:>4} {r['actions']:>4} "
              f"{('yes' if r['routing_correct'] else 'NO'):>8}  {r['subject'][:40]}")
    print()
    ok(f"Routing accuracy      : {routed_ok}/{total} ({100 * routed_ok / total:.0f}%)")
    ok(f"Autonomously resolved : {resolved}/{total} ({100 * resolved / total:.0f}%)")
    ok(f"Escalated to human    : {escalated}/{total} "
       f"(correct escalation is a SUCCESS, not a failure)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent customer support POC")
    parser.add_argument("--ticket", type=int, help="run a single ticket id")
    parser.add_argument("--list", action="store_true", help="list test tickets")
    parser.add_argument("--setup", action="store_true", help="force rebuild databases")
    parser.add_argument("--auto-approve", action="store_true",
                        help="simulate supervisor approval (non-interactive demo)")
    args = parser.parse_args()

    tickets = load_tickets()
    if args.list:
        banner("AVAILABLE TEST TICKETS")
        for t in tickets:
            print(f"  #{t['id']}: [{t.get('expected_route', '?'):<9}] "
                  f"{t['subject']}  -  {t.get('scenario', '')}")
        return

    banner("MULTI-AGENT CUSTOMER SUPPORT SYSTEM (LangGraph + Azure OpenAI + RAG)")
    step("ORCHESTRATOR", f"Chat model deployment      : {config.AZURE_OPENAI_CHAT_DEPLOYMENT}")
    step("ORCHESTRATOR", f"Embeddings deployment      : {config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT}")
    step("ORCHESTRATOR", f"RAG store                  : {config.CHROMA_DB_PATH.name} (top-{config.RAG_TOP_K})")
    step("ORCHESTRATOR", f"Refund auto-approve limit  : INR {config.REFUND_AUTO_APPROVE_LIMIT:g}")
    step("ORCHESTRATOR", f"Max critic revisions       : {config.MAX_REVISIONS}")

    ensure_environment(force=args.setup)

    from src.graph import build_graph
    step("ORCHESTRATOR", "Compiling LangGraph workflow ...")
    graph = build_graph()
    ok("Graph compiled: router -> {billing|technical|account} -> critic -> "
       "policy gate -> finalize/escalate")

    if args.ticket:
        tickets = [t for t in tickets if t["id"] == args.ticket]
        if not tickets:
            fail(f"No ticket with id {args.ticket}. Use --list to see options.")
            sys.exit(1)

    results = [run_ticket(graph, t, args.auto_approve) for t in tickets]
    if len(results) > 1:
        print_metrics(results)


if __name__ == "__main__":
    main()
