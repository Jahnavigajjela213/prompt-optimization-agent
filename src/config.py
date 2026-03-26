import os
from dotenv import load_dotenv

from pathlib import Path

# Locate .env in the project root (one level up from src/)
env_path = (Path(__file__).parent.parent / ".env").resolve()
load_dotenv(dotenv_path=env_path)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")

# ── Model names (Groq) ─────────────────────────────────────────────────────────
PRIMARY_MODEL = "llama-3.1-8b-instant"   # Primary as per requirements
FALLBACK_MODEL = "llama-3.3-70b-versatile"      # Fallback on errors

# Kept for backwards compat if anything still imports OPENAI_API_KEY
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
