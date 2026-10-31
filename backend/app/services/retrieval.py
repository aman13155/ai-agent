
import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


# Project root: F:/NexusAI
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Kaggle-generated artifacts
ARTIFACT_DIR = PROJECT_ROOT / "data" / "nexusai_artifacts"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class RetrievalService:

    def __init__(self):
        index_path = ARTIFACT_DIR / "vector_index.faiss"
        chunks_path = ARTIFACT_DIR / "chunks.json"

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")

        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

        print("Loading FAISS index...")

        self.index = faiss.read_index(str(index_path))

        with open(chunks_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        print("Loading embedding model...")

        self.embedding_model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                "FAISS index count does not match chunks count."
            )

        print("NexusAI Retrieval Service initialized!")

    def search(self, query: str, top_k: int = 3):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10.")

        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        scores, indices = self.index.search(
            query_embedding.astype("float32"),
            min(top_k, len(self.chunks))
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            chunk = self.chunks[int(idx)]

            results.append({
                "document_id": chunk["document_id"],
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "category": chunk["category"],
                "content": chunk["text"],
                "similarity": round(float(score), 4)
            })

        return results


# Initialize service
retrieval_service = RetrievalService()
