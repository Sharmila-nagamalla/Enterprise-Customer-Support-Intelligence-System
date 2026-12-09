
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


def get(name, default=""):
    return os.getenv(name, default)


def get_int(name, default):
    try:
        return int(get(name, str(default)))
    except ValueError:
        return default


def get_float(name, default):
    try:
        return float(get(name, str(default)))
    except ValueError:
        return default


# Dataset paths
DATA = ROOT / "data"
RAW_DATA = DATA / "raw" / "tickets.jsonl"
PROCESSED = DATA / "processed"

# Knowledge base
KB = DATA / "knowledge_base"
EVAL = DATA / "evaluation"

# Embeddings
EMBEDDING_MODEL = get(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ChromaDB
CHROMA_DIR = ROOT / get(
    "CHROMA_DIR",
    "artifacts/chroma_db"
)

COLLECTION = get(
    "CHROMA_COLLECTION",
    "support_policies"
)

# Chunking
CHUNK_SIZE = get_int("CHUNK_SIZE", 700)
CHUNK_OVERLAP = get_int("CHUNK_OVERLAP", 100)

# Retrieval
SEMANTIC_TOP_K = get_int("SEMANTIC_TOP_K", 6)
BM25_TOP_K = get_int("BM25_TOP_K", 6)
RERANK_TOP_K = get_int("RERANK_TOP_K", 4)

USE_RERANKER = (
    get("USE_RERANKER", "false").lower() == "true"
)

RERANKER_MODEL = get(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Foundation LLM
LLM_MODEL_ID = get("LLM_MODEL_ID").strip()
ADAPTER_PATH = get("ADAPTER_PATH").strip()

MAX_NEW_TOKENS = get_int("MAX_NEW_TOKENS", 256)
TEMPERATURE = get_float("TEMPERATURE", 0.1)
TOP_P = get_float("TOP_P", 0.9)

# Fine-tuning
BASE_MODEL_ID = get(
    "BASE_MODEL_ID",
    "Qwen/Qwen2.5-1.5B-Instruct"
)

OUTPUT_DIR = ROOT / get(
    "OUTPUT_DIR",
    "artifacts/customer-support-lora"
)

MAX_SEQ_LENGTH = get_int("MAX_SEQ_LENGTH", 1024)
NUM_TRAIN_EPOCHS = get_int("NUM_TRAIN_EPOCHS", 2)

LEARNING_RATE = get_float("LEARNING_RATE", 0.0002)

TRAIN_BATCH_SIZE = get_int(
    "PER_DEVICE_TRAIN_BATCH_SIZE", 1
)

GRAD_ACCUM = get_int(
    "GRADIENT_ACCUMULATION_STEPS", 8
)

LORA_R = get_int("LORA_R", 16)
LORA_ALPHA = get_int("LORA_ALPHA", 32)

LORA_DROPOUT = get_float("LORA_DROPOUT", 0.05)

USE_4BIT = (
    get("USE_4BIT", "false").lower() == "true"
)
TOP_K = int(os.getenv("TOP_K", "6"))