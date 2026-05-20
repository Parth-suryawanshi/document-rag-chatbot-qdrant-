import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
CACHE_COLLECTION = os.getenv("CACHE_COLLECTION", "rag_answer_cache")

if not QDRANT_URL:
    raise ValueError("QDRANT_URL is missing in .env file.")

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

if qdrant_client.collection_exists(CACHE_COLLECTION):
    qdrant_client.delete_collection(CACHE_COLLECTION)
    print(f"Deleted cache collection: {CACHE_COLLECTION}")
else:
    print(f"Cache collection not found: {CACHE_COLLECTION}")

print("Cache cleared successfully.")