import os
from typing import List, Dict, Optional

from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient, models


# ---------------- LOAD ENV ----------------

load_dotenv()


# ---------------- CONFIG ----------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

MAIN_COLLECTION = os.getenv("MAIN_COLLECTION", "rag_main_documents")
CACHE_COLLECTION = os.getenv("CACHE_COLLECTION", "rag_answer_cache")

CACHE_THRESHOLD = float(os.getenv("CACHE_THRESHOLD", "0.92"))
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_DOC_SCORE = float(os.getenv("MIN_DOC_SCORE", "0.25"))

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "120"))
GROQ_TIMEOUT = float(os.getenv("GROQ_TIMEOUT", "120.0"))


if not QDRANT_URL:
    raise ValueError("QDRANT_URL is missing in .env file.")


# ---------------- CLIENTS ----------------

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=QDRANT_TIMEOUT
)

groq_client: Optional[Groq] = None

if GROQ_API_KEY:
    groq_client = Groq(
        api_key=GROQ_API_KEY,
        timeout=GROQ_TIMEOUT
    )


# ---------------- QDRANT SETUP ----------------

def create_collection_if_not_exists(collection_name: str, vector_size: int) -> None:
    try:
        if qdrant_client.collection_exists(collection_name=collection_name):
            return

        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE
            )
        )

    except Exception as e:
        error = str(e).lower()

        if "already exists" in error or "conflict" in error:
            return

        raise e


def create_payload_index_if_not_exists(collection_name: str, field_name: str) -> None:
    try:
        qdrant_client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True
        )

    except Exception as e:
        error = str(e).lower()

        if "already exists" in error or "conflict" in error:
            return

        raise e


def init_main_collection(vector_size: int) -> None:
    create_collection_if_not_exists(
        collection_name=MAIN_COLLECTION,
        vector_size=vector_size
    )

    create_payload_index_if_not_exists(
        collection_name=MAIN_COLLECTION,
        field_name="doc_id"
    )


def init_cache_collection(vector_size: int) -> None:
    create_collection_if_not_exists(
        collection_name=CACHE_COLLECTION,
        vector_size=vector_size
    )

    create_payload_index_if_not_exists(
        collection_name=CACHE_COLLECTION,
        field_name="doc_scope"
    )


def init_qdrant(vector_size: int) -> None:
    init_main_collection(vector_size)
    init_cache_collection(vector_size)

def clear_main_and_cache_vector_db(vector_size:int)-> Dict:
    """
    Delete both Qdrant collections:
    1. MAIN_COLLECTION -> documents chunks
    2. CACHE_COLLECTION -> cached answers 

    Then Recreate both empty collections with required indexes.

    """

    try:
        collection_to_clear = [
            MAIN_COLLECTION,
            CACHE_COLLECTION
        ]

        for collection_name in collection_to_clear:
            if qdrant_client.collection_exists(collection_name=collection_name):
                qdrant_client.delete_collection(
                    collection_name=collection_name
                )

        # Recreate empty collections and indexes 
       
        init_qdrant(vector_size)

        return {
            "status": "success",
            "message": (
                f"Cleared both collections: "
                f"{MAIN_COLLECTION} and {CACHE_COLLECTION}"
            )
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


        return{
            "status": "Success",
            "messages":(
                f"Cleared both collections:"
                f"{MAIN_COLLECTION}" and {CACHE_COLLECTION}
            )
        }        
    except Exception as e :
        return{
            "status": "error",
            "message": str(e)
        }
    
    





# ---------------- ROUTER ----------------

def classify_question_route(question: str, has_documents: bool) -> str:
    """
    Returns:
    chat -> normal ChatGPT-like conversation
    rag  -> document/vector DB retrieval
    """
    if groq_client is None:
        raise ValueError("GROQ_API_KEY is missing in .env file.")

    if not has_documents:
        return "chat"

    router_prompt = f"""
you are a routing classifier for multilingual chatbot.

The user may ask in Hindi, English, Marathi, Hinglish, or mixed language.
understand the meaning and intent , not only exact words.



rule strict:
-not reply the gernal question 
example 
tell me about the india 
not reply the proper answer just say  out of scop

Return only one word:
chat
rag

Use "chat" for:
- greetings
- normal conversation only about the previous docs and chats 


Use "rag" only if the user is clearly asking about:
- uploaded document
- PDF/file/paper/source
- methodology
- keywords/database/studies
- document content
- chunks or sources

Important:
- If the user asks in Marathi, Hindi, Hinglish, or mixed language, understand the intent correctly.
- If the user asks about the document, return rag.
- If the user is only chatting normally, return chat.
- Do not explain anything. Return only chat or rag.

User message:
{question}

Answer:
"""

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a strict router. Return only chat or rag."
            },
            {
                "role": "user",
                "content": router_prompt
            }
        ],
        temperature=0,
        max_tokens=5
    )

    route = response.choices[0].message.content.strip().lower()

    if "rag" in route:
        return "rag"

    return "chat"


# ---------------- PROMPT FOR RAG ----------------

def build_prompt(question: str, docs: List[Dict]) -> str:
    context = ""

    for i, doc in enumerate(docs, start=1):
        context += f"""
[Source {i}]
File: {doc["file_name"]}
Chunk: {doc["chunk_id"]}
Score: {doc["score"]}
Text:
{doc["text"]}

"""

    return f"""
You are a multilingual document-based RAG chatbot.

Answer the user question using only the given document context.

Language rules:

1. Understand English, Marathi, Hindi, Hinglish,urdu and mixed language.
2. Detect the language of the CURRENT user question only.
3. Reply in the same language as the current user question.
4. Do not decide answer language from previous chat history.
5. Do not mention which language the user used.
6. Do not say: "The user asked in English, so I will answer in English."
7. Just answer directly.

Rules:
1. Use only the provided document context.
2. Do not make up information.
3. If the answer is present in any source, answer clearly.
4. If the user question has grammar mistakes, understand the intent.
5. If exact wording is different but meaning is present, summarize it.
6. If the answer is not present in the context, say exactly:
"I don't know based on the uploaded document."
7. Keep the answer simple, clear, and complete.
8. Do not give only one-word or one-number answers.
9. Answer in 2 to 4 short sentences when needed.
10. If the answer is about salary, offer, company, role, or date, mention the subject clearly.
11. Do not add unnecessary extra information.
8. normal communication accept like hii , hello , other normal convertion 

Context:
{context}

User Question:
{question}

Final Answer:
"""


# ---------------- GROQ ANSWERS ----------------

def generate_answer(question: str, docs: List[Dict]) -> str:
    """
    Document-based answer using retrieved chunks.
    """
    if groq_client is None:
        raise ValueError("GROQ_API_KEY is missing in .env file.")
    
    

    prompt = build_prompt(question, docs)

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful RAG assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=700
    )
  
    answer = response.choices[0].message.content

    if not answer or len(answer.strip()) < 3:
        return "I could not generate a proper answer. Please rephrase your question."

    return answer.strip()


def generate_free_answer(question: str) -> str:
    """
    Normal ChatGPT-like conversation.
    """
    if groq_client is None:
        raise ValueError("GROQ_API_KEY is missing in .env file.")

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                        "You are a friendly, natural, human-like AI assistant. "
    "Understand English, Hindi, Marathi, Hinglish,urdu and mixed language. "

    "Very important language rule: "
    "Detect the language of the CURRENT user message only. "
    "Reply in the same language as the current user message. "
    "Do not copy the language from previous chat history. "

    "If the current message is English, answer only in English. "
    "If the current message is Hindi, answer in Hindi. "
    "If the current message is Marathi, answer in Marathi. "
    "If the current message is Hinglish, answer in simple Hinglish. "
    "If the current message is mixed language, answer in the same mixed style. "

    "Do not mention language detection. "
    "Do not say phrases like 'The user asked in English, so I will answer in English.' "
    "Just answer directly. "

    "Answer clearly and naturally like ChatGPT. "
    "Do not mention uploaded documents unless the user asks about documents."

                )
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0.7,
        max_tokens=700
    )

    answer = response.choices[0].message.content

    if not answer or len(answer.strip()) < 3:
        return "Hi! How can I help you?"

    return answer.strip()