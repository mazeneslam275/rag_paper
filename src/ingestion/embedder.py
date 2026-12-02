from sentence_transformers import SentenceTransformer
from typing import List

class TextEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """تحويل قائمة من النصوص إلى Vectors"""
        embeddings = self.model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """تحويل سؤال المستخدم إلى Vector"""
        embedding = self.model.encode(query, convert_to_numpy=True)
        return embedding.tolist()