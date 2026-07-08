"""Tools available to the specialist agents.

Two kinds:
  1. READ-ONLY LangChain tools (bound to the LLM): CRM lookups on sqlite.db,
     RAG search over the ChromaDB knowledge base, system status.
  2. ACTION EXECUTORS (plain functions, never exposed to the LLM): refunds,
     password resets, cancellations. Specialists can only *propose* actions;
     execution happens after the critic + policy gate approve them.
"""
import json
import sqlite3
from functools import lru_cache
from typing import Any

from langchain_core.tools import tool

import config


# ------------------------------------------------------------- SQLite CRM --

def _query(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@tool
def lookup_customer(email: str) -> str:
    """Look up a customer record (name, plan, VIP status) by their email address."""
    rows = _query("SELECT * FROM customers WHERE email = ?", (email.strip().lower(),))
    if not rows:
        return f"No customer found with email {email}"
    return json.dumps(rows[0])


@tool
def get_orders(email: str) -> str:
    """Get all orders (id, item, amount in INR, status, order and delivery dates) for a customer email."""
    rows = _query(
        """SELECT o.* FROM orders o JOIN customers c ON o.customer_id = c.id
           WHERE c.email = ? ORDER BY o.order_date DESC""",
        (email.strip().lower(),),
    )
    if not rows:
        return f"No orders found for {email}"
    return json.dumps(rows)


@tool
def get_subscription(email: str) -> str:
    """Get the subscription plan, status and renewal date for a customer email."""
    rows = _query(
        """SELECT s.* FROM subscriptions s JOIN customers c ON s.customer_id = c.id
           WHERE c.email = ?""",
        (email.strip().lower(),),
    )
    if not rows:
        return f"No subscription found for {email}"
    return json.dumps(rows[0])


# ----------------------------------------------------------- RAG over KB ---

@lru_cache(maxsize=1)
def _vectorstore():
    from langchain_chroma import Chroma

    from src.llm import get_embeddings

    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(config.CHROMA_DB_PATH),
    )


@tool
def search_knowledge_base(query: str) -> str:
    """Search the company policy/FAQ knowledge base (refunds, shipping, passwords,
    subscriptions, billing, troubleshooting, escalation rules). Always check the
    knowledge base before stating any policy to a customer."""
    docs = _vectorstore().similarity_search(query, k=config.RAG_TOP_K)
    if not docs:
        return "No relevant knowledge base articles found."
    parts = []
    for d in docs:
        parts.append(f"[source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


# --------------------------------------------------------- System status ---

# Mock incident feed: the reports service currently has a known incident.
SYSTEM_STATUS = {
    "api": {"status": "operational"},
    "web-app": {"status": "operational"},
    "mobile-app": {"status": "operational"},
    "reports": {
        "status": "degraded",
        "incident": "INC-2093: Reports service crashing for some Pro users after "
                    "the v4.2 release. Fix is rolling out; expected resolution "
                    "within 24 hours. Workaround: use the web app Reports page.",
    },
    "payments": {"status": "operational"},
}


@tool
def check_system_status(service: str = "all") -> str:
    """Check the live status page for known incidents. Pass a service name
    ('api', 'web-app', 'mobile-app', 'reports', 'payments') or 'all'."""
    if service != "all" and service in SYSTEM_STATUS:
        return json.dumps({service: SYSTEM_STATUS[service]})
    return json.dumps(SYSTEM_STATUS)


# --------------------------------------------- Action executors (no LLM) ---
# These mutate sqlite.db and write an audit row. They are called by the
# orchestrator ONLY after the critic approved the draft and the policy gate
# cleared (or a human approved) the action.

def _log_action(ticket_id: int, action_type: str, target_id: str,
                amount: float, detail: str) -> None:
    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    conn.execute(
        "INSERT INTO actions_log (ticket_id, action_type, target_id, amount, detail) "
        "VALUES (?,?,?,?,?)",
        (ticket_id, action_type, target_id, amount, detail),
    )
    conn.commit()
    conn.close()


def execute_refund(ticket_id: int, order_id: str, amount: float, reason: str) -> str:
    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    row = conn.execute("SELECT amount FROM orders WHERE order_id = ?", (order_id,)).fetchone()
    if row is None:
        conn.close()
        return f"REFUND FAILED: order {order_id} not found"
    if amount > row[0]:
        conn.close()
        return f"REFUND BLOCKED: amount INR {amount} exceeds order value INR {row[0]}"
    conn.execute("UPDATE orders SET status = 'refunded' WHERE order_id = ?", (order_id,))
    conn.commit()
    conn.close()
    _log_action(ticket_id, "refund", order_id, amount, reason)
    return f"Refund of INR {amount} initiated for {order_id} (5-7 business days)"


def execute_password_reset(ticket_id: int, email: str, reason: str) -> str:
    rows = _query("SELECT id FROM customers WHERE email = ?", (email.strip().lower(),))
    if not rows:
        return f"PASSWORD RESET FAILED: no account for {email}"
    _log_action(ticket_id, "password_reset", email, 0.0, reason)
    return f"Password reset link sent to registered email {email}"


def execute_cancellation(ticket_id: int, email: str, reason: str) -> str:
    rows = _query(
        """SELECT s.customer_id FROM subscriptions s JOIN customers c
           ON s.customer_id = c.id WHERE c.email = ?""",
        (email.strip().lower(),),
    )
    if not rows:
        return f"CANCELLATION FAILED: no subscription for {email}"
    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    conn.execute(
        "UPDATE subscriptions SET status = 'cancelled' WHERE customer_id = ?",
        (rows[0]["customer_id"],),
    )
    conn.commit()
    conn.close()
    _log_action(ticket_id, "cancel_subscription", email, 0.0, reason)
    return f"Subscription for {email} will end at the current billing period"


def log_ticket_outcome(state: dict[str, Any]) -> None:
    """One audit row per ticket when it reaches a terminal state, so
    escalations and action-free resolutions are traceable too (actions_log
    only covers executed side effects)."""
    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS tickets_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER, customer_email TEXT, subject TEXT,
            route TEXT, status TEXT, revisions INTEGER,
            actions_executed INTEGER, escalation_reason TEXT,
            logged_at TEXT DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    conn.execute(
        "INSERT INTO tickets_log (ticket_id, customer_email, subject, route, "
        "status, revisions, actions_executed, escalation_reason) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (
            state.get("ticket_id"),
            state.get("customer_email", ""),
            state.get("subject", ""),
            state.get("route", "-"),
            state.get("status", "unknown"),
            state.get("revision_count", 0),
            len(state.get("executed_actions") or []),
            state.get("escalation_reason", ""),
        ),
    )
    conn.commit()
    conn.close()


ACTION_EXECUTORS = {
    "refund": lambda ticket_id, a: execute_refund(
        ticket_id, a.get("target_id", ""), float(a.get("amount") or 0), a.get("reason", "")),
    "password_reset": lambda ticket_id, a: execute_password_reset(
        ticket_id, a.get("target_id", ""), a.get("reason", "")),
    "cancel_subscription": lambda ticket_id, a: execute_cancellation(
        ticket_id, a.get("target_id", ""), a.get("reason", "")),
}


# Toolsets per specialist (READ-ONLY tools only)
BILLING_TOOLS = [lookup_customer, get_orders, search_knowledge_base]
TECHNICAL_TOOLS = [lookup_customer, get_subscription, search_knowledge_base, check_system_status]
ACCOUNT_TOOLS = [lookup_customer, get_orders, get_subscription, search_knowledge_base]
