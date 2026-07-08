"""One-time setup: seed sqlite.db with mock CRM data and build the
ChromaDB knowledge base (RAG store) from data/knowledge_base/*.md.

Run directly:  python setup_environment.py
Or it is invoked automatically by main.py when the stores are missing.
"""
import shutil
import sqlite3

import config
from src.console import banner, step, ok


# ---------------------------------------------------------------- SQLite ---

CUSTOMERS = [
    # id, name, email, plan, vip
    (1, "Rahul Sharma", "rahul@example.com", "Pro", 0),
    (2, "Priya Nair", "priya@example.com", "Basic", 0),
    (3, "Arjun Mehta", "arjun@example.com", "Enterprise", 1),
    (4, "Sneha Iyer", "sneha@example.com", "Pro", 0),
    (5, "Vikram Rao", "vikram@example.com", "Basic", 0),
]

ORDERS = [
    # order_id, customer_id, item, amount (INR), status, order_date, delivered_date
    ("ORD-1001", 1, "Wireless Headphones", 1499.0, "shipped", "2026-07-02", None),
    ("ORD-1002", 1, "Phone Case", 399.0, "delivered", "2026-06-15", "2026-06-20"),
    ("ORD-1003", 2, "Smart Watch", 2000.0, "delivered", "2026-06-24", "2026-06-28"),
    ("ORD-1004", 2, "USB-C Cable", 250.0, "delivered", "2026-06-27", "2026-07-01"),
    ("ORD-1005", 4, "Bluetooth Speaker", 3500.0, "delivered", "2026-04-05", "2026-04-10"),
    ("ORD-1006", 3, "Laptop Stand", 1200.0, "processing", "2026-07-06", None),
    ("ORD-1007", 5, "Mechanical Keyboard", 899.0, "delivered", "2026-06-10", "2026-06-15"),
]

SUBSCRIPTIONS = [
    # customer_id, plan, status, renewal_date
    (1, "Pro", "active", "2026-07-21"),
    (2, "Basic", "active", "2026-07-12"),
    (3, "Enterprise", "active", "2027-01-01"),
    (4, "Pro", "active", "2026-07-30"),
    (5, "Basic", "active", "2026-07-15"),
]


def seed_sqlite() -> None:
    step("SETUP", f"Creating SQLite database at {config.SQLITE_DB_PATH.name} ...")
    if config.SQLITE_DB_PATH.exists():
        config.SQLITE_DB_PATH.unlink()

    conn = sqlite3.connect(config.SQLITE_DB_PATH)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE,
            plan TEXT, vip INTEGER
        );
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY, customer_id INTEGER, item TEXT,
            amount REAL, status TEXT, order_date TEXT, delivered_date TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        );
        CREATE TABLE subscriptions (
            customer_id INTEGER PRIMARY KEY, plan TEXT, status TEXT,
            renewal_date TEXT,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        );
        CREATE TABLE actions_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER, action_type TEXT, target_id TEXT,
            amount REAL, detail TEXT, executed_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE tickets_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id INTEGER, customer_email TEXT, subject TEXT,
            route TEXT, status TEXT, revisions INTEGER,
            actions_executed INTEGER, escalation_reason TEXT,
            logged_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", CUSTOMERS)
    cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", ORDERS)
    cur.executemany("INSERT INTO subscriptions VALUES (?,?,?,?)", SUBSCRIPTIONS)
    conn.commit()
    conn.close()
    ok(f"SQLite seeded: {len(CUSTOMERS)} customers, {len(ORDERS)} orders, "
       f"{len(SUBSCRIPTIONS)} subscriptions")


# ---------------------------------------------------------- Chroma (RAG) ---

def build_knowledge_base() -> None:
    """Embed every markdown article with Azure OpenAI embeddings and persist
    them into the ChromaDB store used for RAG retrieval by the agents."""
    from langchain_chroma import Chroma
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from src.llm import get_embeddings

    step("SETUP", f"Building RAG knowledge base at {config.CHROMA_DB_PATH.name} ...")
    if config.CHROMA_DB_PATH.exists():
        shutil.rmtree(config.CHROMA_DB_PATH)

    articles = sorted(config.KB_SOURCE_DIR.glob("*.md"))
    if not articles:
        raise FileNotFoundError(f"No markdown articles found in {config.KB_SOURCE_DIR}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    texts, metadatas = [], []
    for path in articles:
        chunks = splitter.split_text(path.read_text(encoding="utf-8"))
        step("SETUP", f"  {path.name}: {len(chunks)} chunk(s)")
        texts.extend(chunks)
        metadatas.extend({"source": path.name} for _ in chunks)

    step("SETUP", f"Embedding {len(texts)} chunks with Azure OpenAI "
                  f"('{config.AZURE_OPENAI_EMBEDDING_DEPLOYMENT}') ...")
    Chroma.from_texts(
        texts=texts,
        embedding=get_embeddings(),
        metadatas=metadatas,
        collection_name=config.CHROMA_COLLECTION,
        persist_directory=str(config.CHROMA_DB_PATH),
    )
    ok(f"Knowledge base built: {len(articles)} articles -> {len(texts)} embedded chunks")


def run_setup() -> None:
    banner("ENVIRONMENT SETUP")
    seed_sqlite()
    build_knowledge_base()
    ok("Setup complete.\n")


if __name__ == "__main__":
    run_setup()
