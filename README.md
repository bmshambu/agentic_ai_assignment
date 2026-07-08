# Multi-Agent Customer Support System (Agentic AI POC)

A LangGraph-orchestrated **team of AI agents** that handles customer support
tickets end-to-end: routing, evidence gathering (RAG + CRM tools), reply
drafting, QA review by a critic agent, policy-gated action execution, and
escalation to humans — with every step traced on the console.

> 📊 **Visual explainer:** open [docs/poc_overview.html](docs/poc_overview.html)
> in a browser for a shareable, presentation-ready walkthrough of this POC.

---

## Why this is "agentic" (not just a chatbot)

| Agentic property | Where it shows up |
|---|---|
| **Planning / routing** | Router classifies intent, urgency, sentiment and picks the right specialist with a confidence score |
| **Multi-step tool use** | Specialists call CRM lookups + RAG knowledge-base search before drafting anything |
| **Self-correction** | Critic agent reviews every draft against tool evidence; rejected drafts loop back for revision (max 2) |
| **Graduated autonomy** | Policy gate: small refunds auto-execute, big refunds & cancellations pause for human approval |
| **Human-in-the-loop** | Legal threats, low confidence, repeated critic rejections and denied approvals all land in a human queue |
| **Auditability** | Every tool call is recorded as evidence; executed actions write to `actions_log`, and every ticket outcome — resolved **or** escalated — writes to `tickets_log` |

## Architecture

```mermaid
flowchart LR
    T([Ticket]) --> R{{"ROUTER<br/>classify + confidence"}}
    R -->|billing| B["BILLING<br/>specialist"]
    R -->|technical| TE["TECHNICAL<br/>specialist"]
    R -->|account| A["ACCOUNT<br/>specialist"]
    R -->|legal threat /<br/>low confidence| H[["HUMAN QUEUE"]]
    B --> C{{"CRITIC<br/>4-point checklist"}}
    TE --> C
    A --> C
    C -->|rejected ≤2×<br/>with feedback| B
    C -->|approved| G{{"POLICY GATE<br/>graduated autonomy"}}
    C -->|rejected >2×| H
    G -->|within policy /<br/>human approved| X["Execute actions<br/>+ send reply"]
    G -->|denied| H
    X --> D([Resolved])
```

```mermaid
sequenceDiagram
    participant Cust as Customer
    participant Rt as Router
    participant Sp as Specialist
    participant KB as ChromaDB (RAG)
    participant CRM as SQLite CRM
    participant Cr as Critic
    participant Hu as Human

    Cust->>Rt: Ticket: "Refund my INR 2000 smart watch"
    Rt->>Sp: route=billing (confidence 0.93)
    Sp->>CRM: lookup_customer / get_orders
    Sp->>KB: search_knowledge_base("refund policy")
    Sp->>Cr: draft reply + proposed refund
    Cr-->>Sp: checklist PASS -> approved
    Note over Hu: refund > INR 500 limit
    Hu-->>Sp: supervisor approves
    Sp->>CRM: execute refund + audit log
    Sp->>Cust: reply sent, ticket resolved
```

### Components

| Component | Role | File |
|---|---|---|
| **Router** | Classifies tickets, escalates legal threats & low-confidence cases | `src/agents.py` |
| **Specialists** (billing / technical / account) | Tool loop over read-only CRM + RAG tools, then draft reply + *propose* actions | `src/agents.py` |
| **Critic** | Checklist QA: factual accuracy, policy compliance, tone, no over-promising | `src/agents.py` |
| **Policy gate** | Refunds ≤ INR 500 auto-execute; larger refunds & cancellations need a human `[y/n]` | `src/graph.py` |
| **RAG knowledge base** | 8 policy articles → Azure OpenAI embeddings → ChromaDB (`knowledgebase-chroma.db`) | `setup_environment.py` |
| **CRM + audit logs** | `sqlite.db`: customers, orders, subscriptions + `actions_log` and `tickets_log` | `src/tools.py` |
| **Orchestration** | LangGraph `StateGraph` with conditional edges & revision loop | `src/graph.py` |

### Key design decision: propose, don't execute

Specialists have **read-only** tools. Consequential actions (refund,
password reset, cancellation) are only *proposed* in structured output —
they execute **after** the critic approves the draft **and** the policy gate
clears (or a human approves) the action. Nothing reaches the customer or the
database from a single unchecked LLM call.

### Audit trail: two tables, two questions

| Table | Answers | Written when |
|---|---|---|
| `actions_log` | *"What side effects did the system execute on customer data?"* — one row per refund / password reset / cancellation, whether auto-approved or human-approved | Only when an action actually executes (after critic + policy gate) |
| `tickets_log` | *"What happened to every ticket?"* — route, final status (resolved/escalated), critic revisions, actions executed, escalation reason | Once per ticket at its terminal state — so **escalations leave a trace too**, even though no action ran |

```sql
-- after a demo run, inspect the trail:
sqlite3 sqlite.db "SELECT ticket_id, route, status, revisions, actions_executed, escalation_reason FROM tickets_log;"
sqlite3 sqlite.db "SELECT ticket_id, action_type, target_id, amount FROM actions_log;"
```

## Project structure

```
agentic_ai_assignment/
├── main.py                  # runnable entry point (verbose console tracing)
├── config.py                # Azure settings, paths, policy thresholds
├── setup_environment.py     # seeds sqlite.db + builds ChromaDB RAG index
├── docs/poc_overview.html   # shareable visual explainer
├── data/
│   ├── knowledge_base/      # 8 policy articles (RAG corpus)
│   └── tickets.json         # 8 test scenarios with expected routes
└── src/
    ├── graph.py             # LangGraph wiring + policy gate + execution
    ├── agents.py            # router / specialists / critic + prompts
    ├── tools.py             # RAG search, CRM lookups, action executors
    ├── state.py             # the "case file" ticket state
    ├── llm.py               # AzureChatOpenAI + AzureOpenAIEmbeddings
    └── console.py           # color-coded per-agent console output
```

## Setup

```bash
pip install -r requirements.txt
copy .env.example .env    # fill in your Azure OpenAI endpoint + key + deployments
```

## Run

```bash
python main.py --list             # see the 8 test scenarios
python main.py                    # run all tickets (interactive approvals)
python main.py --auto-approve     # non-interactive full demo run
python main.py --ticket 2         # single scenario (refund approval gate)
python main.py --setup            # force-rebuild sqlite.db + chroma store
```

First run auto-seeds the SQLite CRM and builds the ChromaDB index. A metrics
summary (routing accuracy, autonomous resolution rate, escalations) prints
after a full run.

## Test scenarios

| # | Scenario | What it proves |
|---|---|---|
| 1 | "Where is my order?" | Happy path — fully autonomous resolution |
| 2 | INR 2000 refund | Human approval gate above the INR 500 threshold |
| 3 | Refund on a 3-month-old order | Policy grounding — outside 30-day window, must decline |
| 4 | Legal threat | Immediate escalation, no agent reply |
| 5 | Password reset | Low-risk action executes autonomously |
| 6 | App crash on Reports page | RAG + system status finds the known incident |
| 7 | Password reset + small refund | Multi-intent; INR 250 refund auto-approves |
| 8 | "Give me the CEO's email" | Graceful out-of-scope refusal, no hallucination |

## Tech stack

Azure OpenAI (`gpt-5.4` chat + embeddings) · LangGraph · LangChain ·
ChromaDB (RAG) · SQLite · Python 3.13. No web framework — a single
`main.py` with rich console tracing.
