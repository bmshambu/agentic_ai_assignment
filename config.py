"""Central configuration for the multi-agent customer support POC."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

# --- Azure OpenAI ---
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.4")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")

# --- Storage paths ---
SQLITE_DB_PATH = ROOT / "sqlite.db"
CHROMA_DB_PATH = ROOT / "knowledgebase-chroma.db"   # persistent Chroma dir (RAG store)
CHROMA_COLLECTION = "support_knowledge_base"
KB_SOURCE_DIR = ROOT / "data" / "knowledge_base"
TICKETS_PATH = ROOT / "data" / "tickets.json"

# --- RAG settings ---
RAG_TOP_K = 3
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# --- Agentic policy (graduated autonomy) ---
REFUND_AUTO_APPROVE_LIMIT = 500.0   # INR; refunds above this need human approval
MAX_REVISIONS = 2                   # critic rejections before escalating to human
ROUTER_CONFIDENCE_THRESHOLD = 0.6   # below this the router escalates to human queue


def validate_azure_config() -> list[str]:
    """Return a list of missing required settings (empty list = all good)."""
    missing = []
    if not AZURE_OPENAI_ENDPOINT:
        missing.append("AZURE_OPENAI_ENDPOINT")
    if not AZURE_OPENAI_API_KEY:
        missing.append("AZURE_OPENAI_API_KEY")
    return missing
