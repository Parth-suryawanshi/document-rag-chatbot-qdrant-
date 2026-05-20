import uuid
import hashlib
import logging
from typing import List, Dict, Optional

from qdrant_client import models

from rag_backend import (
    MAIN_COLLECTION,
    CACHE_COLLECTION,
    CACHE_THRESHOLD,
    TOP_K,
    MIN_DOC_SCORE,
    qdrant_client,
    init_qdrant,
    generate_answer,
    generate_free_answer,
    classify_question_route
)

from document_ingestion import (
    get_embedding,
    get_vector_size
)


logger = logging.getLogger(__name__)


# ---------------- HELPERS ----------------

def normalize_doc_ids(doc_ids: List[str]) -> List[str]:
    return sorted(list(set(doc_id for doc_id in doc_ids if doc_id)))


def create_doc_scope(doc_ids: List[str]) -> str:
    clean_ids = normalize_doc_ids(doc_ids)
    joined = ",".join(clean_ids)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def improve_query(question: str) -> str:
    q = question.lower().strip()

    if "methodology" in q or "method" in q:
        return (
            question
            + " methodology methodological approach keywords database Scopus "
              "screening retrieval eligibility extraction of features scope dimensions "
              "audience multimodality level of automation"
        )

    if "keyword" in q and "database" in q:
        return (
            question
            + " Keywords and Database search terms AI documentation data cards "
              "model cards system cards Scopus IEEE Xplore ACM Digital Library "
              "Elsevier ScienceDirect"
        )

    if "vector database" in q or "vectordatabase" in q:
        return (
            question
            + " vector database embeddings similarity search vector store Qdrant"
        )

    if len(question.split()) <= 4:
        return f"Explain this topic from the uploaded document: {question}"

    return question


def compact_sources(sources: List[Dict]) -> List[Dict]:
    compact = []

    for source in sources:
        compact.append({
            "file_name": source.get("file_name", ""),
            "doc_id": source.get("doc_id", ""),
            "chunk_id": source.get("chunk_id", ""),
            "score": source.get("score", 0)
        })

    return compact


def should_cache_answer(answer: str) -> bool:
    if not answer or not answer.strip():
        return False

    bad_phrases = [
        "i don't know",
        "i do not know",
        "could not find relevant information",
        "no relevant context",
        "not present in the uploaded document",
        "not found in the uploaded document",
        "please rephrase your question"
    ]

    answer_lower = answer.lower()
    return not any(phrase in answer_lower for phrase in bad_phrases)


# ---------------- MAIN DOCUMENT RETRIEVAL ----------------

def search_main_db(question: str, doc_ids: List[str]) -> List[Dict]:
    init_qdrant(get_vector_size())

    clean_doc_ids = normalize_doc_ids(doc_ids)
    search_question = improve_query(question)

    # If doc_ids exist, search only selected documents.
    # If doc_ids are empty, search all documents in Qdrant main collection.
    query_filter = None

    if clean_doc_ids:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchAny(any=clean_doc_ids)
                )
            ]
        )

    result = qdrant_client.query_points(
        collection_name=MAIN_COLLECTION,
        query=get_embedding(search_question),
        query_filter=query_filter,
        limit=TOP_K,
        with_payload=True
    )

    docs = []

    for point in result.points:
        payload = point.payload or {}

        if point.score < MIN_DOC_SCORE:
            continue

        docs.append({
            "text": payload.get("text", ""),
            "file_name": payload.get("file_name", ""),
            "doc_id": payload.get("doc_id", ""),
            "chunk_id": payload.get("chunk_id", ""),
            "score": point.score
        })

    return docs

# ---------------- CACHE ----------------

def search_cache(question: str, doc_scope: str) -> Optional[Dict]:
    init_qdrant(get_vector_size())

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="doc_scope",
                match=models.MatchValue(value=doc_scope)
            )
        ]
    )

    result = qdrant_client.query_points(
        collection_name=CACHE_COLLECTION,
        query=get_embedding(question),
        query_filter=query_filter,
        limit=1,
        with_payload=True
    )

    if not result.points:
        return None

    best = result.points[0]

    if best.score < CACHE_THRESHOLD:
        return None

    payload = best.payload or {}

    return {
        "question": payload.get("question", ""),
        "answer": payload.get("answer", ""),
        "sources": payload.get("sources", []),
        "score": best.score
    }


def save_cache(
    question: str,
    answer: str,
    doc_scope: str,
    sources: List[Dict]
) -> None:
    point_id = str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{doc_scope}-{question.lower().strip()}"
        )
    )

    payload = {
        "question": question,
        "answer": answer,
        "doc_scope": doc_scope,
        "sources": compact_sources(sources)
    }

    qdrant_client.upsert(
        collection_name=CACHE_COLLECTION,
        points=[
            models.PointStruct(
                id=point_id,
                vector=get_embedding(question),
                payload=payload
            )
        ],
        wait=True
    )


# ---------------- MAIN CHATBOT FUNCTION ----------------
# ---------------- MAIN CHATBOT FUNCTION ----------------

def ask_rag(question: str, doc_ids: List[str]) -> Dict:
    question = question.strip()

    if not question:
        return {
            "answer": "Please enter a valid question.",
            "mode": "error",
            "sources": []
        }

    clean_doc_ids = normalize_doc_ids(doc_ids)

    # First decide: normal chat or document question
    route = classify_question_route(
        question=question,
        has_documents=True
    )

    print("USING retrieval.py FILE")
    print("QUESTION:", question)
    print("ROUTE:", route)

    if route == "chat":
        answer = generate_free_answer(question)

        return {
            "answer": answer,
            "mode": "free_chat",
            "sources": []
        }

    try:
        # Create cache scope
        # If doc_ids exist → document-specific cache
        # If doc_ids are empty → global cache for all Qdrant documents
        if clean_doc_ids:
            doc_scope = create_doc_scope(clean_doc_ids)
        else:
            doc_scope = "global_main_collection_scope"

        # Search cache first
        cached = search_cache(question, doc_scope)

        if cached and should_cache_answer(cached["answer"]):
            return {
                "answer": cached["answer"],
                "mode": "cache",
                "score": cached["score"],
                "sources": cached["sources"]
            }

        # Search main vector DB
        # If doc_ids exist → search selected documents
        # If doc_ids are empty → search all documents in main Qdrant collection
        docs = search_main_db(question, clean_doc_ids)

        if not docs:
            return {
                "answer": "I don't know based on the uploaded document.",
                "mode": "no_context",
                "sources": []
            }

        # Generate answer from retrieved document chunks
        answer = generate_answer(question, docs)

        # Save good answer to cache
        if should_cache_answer(answer):
            save_cache(
                question=question,
                answer=answer,
                doc_scope=doc_scope,
                sources=docs
            )

        return {
            "answer": answer,
            "mode": "generated",
            "sources": compact_sources(docs)
        }

    except Exception as e:
        logger.exception("RAG pipeline failed.")

        return {
            "answer": f"Something went wrong: {str(e)}",
            "mode": "error",
            "sources": []
        }