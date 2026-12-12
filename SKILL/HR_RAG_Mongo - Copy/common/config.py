

import json
import os
from pathlib import Path
from dotenv import load_dotenv

COMMON_DIR = Path(__file__).resolve().parent

load_dotenv(COMMON_DIR / ".env", override=True, encoding="utf-8-sig")

MONGODB_URI = os.getenv("MONGODB_URI") or "mongodb://localhost:27017"

DB_NAME = "hr_rag"
CHUNKS_COLLECTION = "chunks"
CONVERSATIONS_COLLECTION = "conversations"

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-2.5-flash").strip()

DOCS_DIR = COMMON_DIR / "documents"
CHROMA_DIR = COMMON_DIR / "chroma_db"
CHROMA_COLLECTION = "hr_chunks"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 4

DECISION_FILE = COMMON_DIR / "decision.json"

if DECISION_FILE.exists():
    _d = json.loads(DECISION_FILE.read_text(encoding="utf-8"))
    CHUNK_SIZE = _d.get("chunk_size", CHUNK_SIZE)
    CHUNK_OVERLAP = _d.get("chunk_overlap", CHUNK_OVERLAP)
    TOP_K = _d.get("k", TOP_K)

MIN_SCORE = 0.30


def get_db():
    from pymongo import MongoClient

    client = MongoClient(
        MONGODB_URI,
        serverSelectionTimeoutMS=8000
    )

    try:
        client.admin.command("ping")
    except Exception as e:
        raise SystemExit(
            f"\nCannot connect to MongoDB at: {MONGODB_URI.split('@')[-1]}\n"
            f"Reason: {e}\n"
            "Check MONGODB_URI in common/.env.\n"
        )

    return client[DB_NAME]
