from openai import OpenAI
from sqlalchemy.orm import Session
from database import Document
from embeddings import get_embedding   # if your file is embedding.py change to: from embedding import get_embedding
import os
import json
import numpy as np
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# -----------------------------
# TEXT CHUNKING
# -----------------------------
def split_text_into_chunks(
    text: str,
    chunk_size: int = 100,
    overlap: int = 30
):
    words = text.split()

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# -----------------------------
# COSINE SIMILARITY
# -----------------------------
def cosine_similarity(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)

    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0

    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


# -----------------------------
# STORE DOCUMENT
# -----------------------------
def store_document(
    text: str,
    filename: str,
    db: Session
):
    chunks = split_text_into_chunks(text)

    print("TOTAL CHUNKS:", len(chunks))

    for chunk in chunks:
        try:
            embedding = get_embedding(chunk)

            doc = Document(
                filename=filename,
                content=chunk,
                embedding=json.dumps(embedding)
            )

            db.add(doc)

        except Exception as e:
            print("EMBEDDING ERROR:", e)

    db.commit()

    return len(chunks)


# -----------------------------
# KEYWORD SCORE
# -----------------------------
def keyword_score(query: str, text: str):
    query_words = set(query.lower().split())
    text_words = set(text.lower().split())

    if not query_words:
        return 0

    matched = query_words.intersection(text_words)

    return len(matched) / len(query_words)


# -----------------------------
# SEARCH SIMILAR CHUNKS
# -----------------------------
def search_similar_chunks(
    query: str,
    db: Session,
    top_k: int = 8
):
    try:
        query_embedding = get_embedding(query)

    except Exception as e:
        print("QUERY EMBEDDING ERROR:", e)
        return []

    all_docs = db.query(Document).all()

    print("TOTAL DOCS:", len(all_docs))

    if not all_docs:
        return []

    scored = []

    for doc in all_docs:
        try:
            semantic = 0

            if doc.embedding:
                doc_embedding = json.loads(doc.embedding)

                semantic = cosine_similarity(
                    query_embedding,
                    doc_embedding
                )

            keyword = keyword_score(
                query,
                doc.content
            )

            # hybrid score
            final_score = (
                semantic * 0.75
            ) + (
                keyword * 0.25
            )

            scored.append(
                (
                    final_score,
                    semantic,
                    keyword,
                    doc.content
                )
            )

        except Exception as e:
            print("SEARCH ERROR:", e)

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    top_results = scored[:top_k]

    print("\n===== TOP RETRIEVED CHUNKS =====")

    for final, semantic, keyword, content in top_results:
        print(
            "FINAL:",
            round(final, 4),
            "SEMANTIC:",
            round(semantic, 4),
            "KEYWORD:",
            round(keyword, 4)
        )

        print(content[:250])
        print("-----------------------------------")

    return [
        content
        for final, semantic, keyword, content
        in top_results
    ]


# -----------------------------
# ASK QUESTION
# -----------------------------
def ask_question(
    query: str,
    db: Session
):
    relevant_chunks = search_similar_chunks(
        query,
        db
    )

    context = "\n\n---\n\n".join(
        relevant_chunks
    ) if relevant_chunks else ""

    print("\n===== CONTEXT SENT TO AI =====")
    print(context[:2000])
    print("================================\n")

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",

            messages=[
                {
                    "role": "system",
                    "content": """
You are a smart AI assistant.

You can:
- Answer normal AI chat questions
- Answer questions using uploaded document context

Rules:
- If document context is relevant, use it.
- If context is empty or unrelated, answer normally using your own knowledge.
- Be helpful, clear, and concise.
- Do NOT unnecessarily say "I don't have that information."
"""
                },

                {
                    "role": "user",
                    "content": f"""
DOCUMENT CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""
                }
            ],

            temperature=0.3
        )

        return response.choices[0].message.content

    except Exception as e:
        print("OPENAI CHAT ERROR:", e)

        return f"AI error: {str(e)}"