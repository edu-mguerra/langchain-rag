import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))

OPENAI_API_BASE = os.getenv("OPENAI_API_BASE", "http://127.0.0.1:12346/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "lm-studio")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")
LLM_MODEL_NAME = os.getenv("LLM_MODEL", "qwen2.5-vl-7b-instruct")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
RETRIEVER_K = 6
TOP_K_RERANK = 4

PERSIST_DIR = os.path.join(BASE_DIR, "chroma_rh")
