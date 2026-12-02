import json
import chromadb
from pathlib import Path
from typing import List, Dict, Any

def build_index(
    chunks: List[Dict[str, Any]],
    embeddings: List[List[float]],
    chroma_dir: Path,
    collection_name: str,
    chunks_file: Path
):
    """تخزين البيانات في ChromaDB وحفظ ملف chunks.json للبحث النصي (BM25)"""
    
    # 1. حفظ ملف chunks.json (مهم جداً للـ BM25 وللتجارب)
    print(f"Saving chunks to {chunks_file}...")
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    # 2. إنشاء أو الاتصال بقاعدة بيانات ChromaDB
    print(f"Initializing ChromaDB at {chroma_dir}...")
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # لو الـ Collection موجودة من قبل كده نمسحها عشان نبدأ على نظافة
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # استخدام Cosine Similarity للبحث الدلالي
    )

    # 3. تجهيز البيانات للإدخال في Chroma
    ids = [c["id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # الإدخال على دفعات (Batches) لتجنب أي ضغط على الذاكرة
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size]
        )

    print(f"Successfully indexed {len(ids)} chunks into ChromaDB collection '{collection_name}'!")

