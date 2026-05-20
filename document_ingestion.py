import io
import uuid
import hashlib
from functools import lru_cache
from typing import List, Dict

from qdrant_client import models
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document

from rag_backend import (
    EMBEDDING_MODEL,
    MAIN_COLLECTION,
    qdrant_client,
    init_main_collection
)


DEFAULT_BATCH_SIZE = 64


# ---------------- EMBEDDINGS ----------------

@lru_cache(maxsize=1)
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def get_embedding(text: str) -> List[float]:
    model = get_embedding_model()
    return model.encode(text, normalize_embeddings=True).tolist()


def get_vector_size() -> int:
    model = get_embedding_model()
    return model.get_sentence_embedding_dimension()


# ---------------- DOCUMENT READING ----------------

def create_doc_id(file_name: str, file_bytes: bytes) -> str:
    raw = file_name.encode("utf-8") + file_bytes
    return hashlib.sha256(raw).hexdigest()


def read_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    text = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            text.append(page_text)

    return "\n".join(text)


def read_docx(file_bytes: bytes) -> str:
    doc = Document(io.BytesIO(file_bytes))
    text = []

    for para in doc.paragraphs:
        if para.text.strip():
            text.append(para.text)

    return "\n".join(text)


def read_text(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1")


def extract_text(file_name: str, file_bytes: bytes) -> str:
    name = file_name.lower()

    if name.endswith(".pdf"):
        return read_pdf(file_bytes)

    if name.endswith(".docx"):
        return read_docx(file_bytes)

    if name.endswith(".txt"):
        return read_text(file_bytes)

    raise ValueError("Only PDF, DOCX, and TXT files are supported.")


# ---------------- CHUNKING ----------------

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 250) -> List[str]:
    text = text.replace("\n\n", "\n").strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks


# ---------------- INGESTION HELPERS ----------------

def delete_existing_document_chunks(doc_id: str) -> None:
    try:
        qdrant_client.delete(
            collection_name=MAIN_COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id)
                        )
                    ]
                )
            ),
            wait=True
        )

    except Exception as e:
        error = str(e).lower()

        if "not found" in error or "doesn't exist" in error:
            return

        raise e


def build_points(
    doc_id: str,
    file_name: str,
    chunks: List[str]
) -> List[models.PointStruct]:
    points = []

    for index, chunk in enumerate(chunks):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}-{index}"))

        payload = {
            "doc_id": doc_id,
            "file_name": file_name,
            "chunk_id": index,
            "text": chunk
        }

        points.append(
            models.PointStruct(
                id=point_id,
                vector=get_embedding(chunk),
                payload=payload
            )
        )

    return points


def upsert_points_in_batches(
    points: List[models.PointStruct],
    batch_size: int = DEFAULT_BATCH_SIZE
) -> None:
    for start in range(0, len(points), batch_size):
        batch = points[start:start + batch_size]

        qdrant_client.upsert(
            collection_name=MAIN_COLLECTION,
            points=batch,
            wait=True
        )


# ---------------- DOCUMENT INGESTION ----------------

def process_document(
    file_name: str,
    file_bytes: bytes,
    replace_existing: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE
) -> Dict:
    """
    Document ingestion:
    1. Extract text
    2. Split text into chunks
    3. Convert chunks into embeddings
    4. Store chunks in Qdrant main collection
    """
    if not file_name or not file_name.strip():
        raise ValueError("File name is missing.")

    if not file_bytes:
        raise ValueError("File content is empty.")

    init_main_collection(get_vector_size())

    doc_id = create_doc_id(file_name, file_bytes)
    text = extract_text(file_name, file_bytes)

    if not text.strip():
        raise ValueError("No readable text found in this document.")

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No chunks created from this document.")

    if replace_existing:
        delete_existing_document_chunks(doc_id)

    points = build_points(
        doc_id=doc_id,
        file_name=file_name,
        chunks=chunks
    )

    upsert_points_in_batches(
        points=points,
        batch_size=batch_size
    )

    return {
        "doc_id": doc_id,
        "file_name": file_name,
        "total_chunks": len(chunks),
        "text_length": len(text),
        "status": "success"
    }