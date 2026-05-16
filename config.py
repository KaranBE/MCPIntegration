"""
Configuration module for the Profile Matching Agent system.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ───────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
RESUMES_DIR = BASE_DIR / "data" / "resumes"
JD_DIR = BASE_DIR / "data" / "job_descriptions"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
# ── LLM (Ollama — local open-source models) ─────────────────────────────
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")



# ── RAG Settings ────────────────────────────────────────────────────────
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K_RESULTS = 10
COLLECTION_NAME = "resumes"

# ── Agent Settings ──────────────────────────────────────────────────────
MAX_SCREENING_ROUNDS = 3
INITIAL_SCREEN_COUNT = 10
FINAL_SCREEN_COUNT = 5
