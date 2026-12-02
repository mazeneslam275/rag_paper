import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# المسارات الأساسية للمشروع
BASE_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = BASE_DIR / "paper"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHROMA_DB_DIR = PROCESSED_DIR / "chroma_db"
CHUNKS_FILE = PROCESSED_DIR / "chunks.json"

# التأكد من وجود الفولدرات
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# إعدادات الـ Chunking
CHUNK_SIZE = 800       # عدد الحروف في كل Chunk
CHUNK_OVERLAP = 150    # التداخل بين كل Chunk واللي بعده

# إعدادات الموديلات
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "research_papers"

# إعدادات Groq LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL_NAME = "llama-3.3-70b-versatile"