
"""
Exp 17 - Gemini-powered RAG pipeline
Retrieval: Chroma
Storage: MongoDB
Answer generation: Google Gemini
"""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "common"))

import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CHUNKS_COLLECTION,
    CONVERSATIONS_COLLECTION,
    EMBED_MODEL,
    MIN_SCORE,
    TOP_K,
    get_db,
)

NOT_FOUND = "I'm not sure based on current HR policies."
MAX_CONTEXT_CHARS = 4000

# Load everything once when the server starts
if not GEMINI_API_KEY:
    raise SystemExit("GEMINI_API_KEY is empty. Check common/.env")

model = SentenceTransformer(EMBED_MODEL)

collection = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
).get_collection(CHROMA_COLLECTION)

db = get_db()
chunks_col = db[CHUNKS_COLLECTION]
conversations = db[CONVERSATIONS_COLLECTION]

client = genai.Client(api_key=GEMINI_API_KEY)


def retrieve(question, k=TOP_K):
    q_vec = model.encode(question, normalize_embeddings=True)

    res = collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=k
    )

    ids = res["ids"][0]
    distances = res["distances"][0]

    docs = {
        d["_id"]: d
        for d in chunks_col.find({"_id": {"$in": ids}})
    }

    retrieved = []

    for cid, dist in zip(ids, distances):
        if cid in docs:
            d = docs[cid]
            retrieved.append({
                "chunk_id": cid,
                "score": round(1 - dist, 3),
                "title": d["title"],
                "page": d["page"],
                "doc_id": d["doc_id"],
                "text": d["text"],
            })

    return retrieved


def build_context(retrieved):
    sources = []
    seen = set()
    used_chars = 0

    for r in retrieved:
        if r["text"] in seen:
            continue

        if used_chars + len(r["text"]) > MAX_CONTEXT_CHARS:
            break

        seen.add(r["text"])
        used_chars += len(r["text"])
        sources.append(r)

    context = "\n\n".join(
        f"[{n}] ({s['title']}, page {s['page']})\n{s['text']}"
        for n, s in enumerate(sources, start=1)
    )

    return context, sources


def answer(question, k=TOP_K, session_id="default"):
    retrieved = retrieve(question, k)

    if not retrieved or retrieved[0]["score"] < MIN_SCORE:
        reply = NOT_FOUND
        sources = []
        citations = []
        refused = True

    else:
        context, sources = build_context(retrieved)

        prompt = f"""
You are an HR Support Assistant for ABC Inc.

Answer ONLY using the numbered SOURCES below.
Do not use outside knowledge.
Cite every factual statement using source numbers such as [1] or [2].
If the sources do not contain the answer, reply exactly:
"{NOT_FOUND}"
Keep the answer clear and short, at most 5 sentences.

SOURCES:
{context}

QUESTION:
{question}
"""

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )

        reply = (response.text or "").strip()

        if not reply:
            reply = NOT_FOUND

        used = sorted({
            int(n)
            for n in re.findall(r"\[(\d+)\]", reply)
            if 0 < int(n) <= len(sources)
        })

        citations = [
            {
                "n": n,
                "title": sources[n - 1]["title"],
                "page": sources[n - 1]["page"],
                "chunk_id": sources[n - 1]["chunk_id"],
            }
            for n in used
        ]

        refused = NOT_FOUND in reply

    conversations.insert_one({
        "session_id": session_id,
        "question": question,
        "answer": reply,
        "refused": refused,
        "chunk_ids": [r["chunk_id"] for r in retrieved],
        "scores": [r["score"] for r in retrieved],
        "citations": citations,
        "created_at": datetime.now(timezone.utc),
    })

    return {
        "question": question,
        "answer": reply,
        "refused": refused,
        "citations": citations,
        "retrieved": retrieved,
    }
