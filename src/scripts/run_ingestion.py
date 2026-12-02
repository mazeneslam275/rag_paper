from src.config import (
    PAPERS_DIR,
    CHROMA_DB_DIR,
    CHUNKS_FILE,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME,
    COLLECTION_NAME,
)
from src.ingestion.loader import load_and_chunk_pdfs
from src.ingestion.embedder import TextEmbedder
from src.ingestion.indexer import build_index

def main():
    print("=== Starting Ingestion Pipeline ===")
    
    # 1. قراءة وتقطيع ملفات الـ PDF
    chunks = load_and_chunk_pdfs(
        papers_dir=PAPERS_DIR,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )
    
    if not chunks:
        print("No chunks extracted. Exiting.")
        return

    # 2. عمل Embeddings للنصوص
    embedder = TextEmbedder(model_name=EMBEDDING_MODEL_NAME)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedder.embed_texts(texts)

    # 3. تخزينهم في ChromaDB + ملف JSON
    build_index(
        chunks=chunks,
        embeddings=embeddings,
        chroma_dir=CHROMA_DB_DIR,
        collection_name=COLLECTION_NAME,
        chunks_file=CHUNKS_FILE
    )
    
    print("=== Ingestion Completed Successfully! ===")

if __name__ == "__main__":
    main()
    