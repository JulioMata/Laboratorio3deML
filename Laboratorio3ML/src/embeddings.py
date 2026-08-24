# -*- coding: utf-8 -*-
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class VectorStoreManager:
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu"):
        self.device = device
        self.embedder = SentenceTransformer(model_name, device=self.device)
        self.index = None
        self.chunks = []

    def indexar_chunks(self, chunks):
        """Genera embeddings normalizados e índice FAISS (Inner Product)."""
        if not chunks:
            raise ValueError("Se necesita al menos un fragmento para indexar")

        self.chunks = chunks
        corpus_emb = self.embedder.encode(chunks, convert_to_numpy=True)
        faiss.normalize_L2(corpus_emb)

        dimension = corpus_emb.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(corpus_emb)

    def buscar(self, pregunta, top_k=2):
        """Busca los fragmentos más similares a la pregunta."""
        if self.index is None:
            raise RuntimeError("El índice FAISS aún no ha sido construido")
        if top_k <= 0:
            raise ValueError("top_k debe ser mayor que cero")

        q_emb = self.embedder.encode([pregunta], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))
        
        valid = [(idx, score) for idx, score in zip(indices[0], scores[0]) if idx >= 0]
        retrieved_chunks = [self.chunks[idx] for idx, _ in valid]
        retrieved_scores = np.array([score for _, score in valid], dtype=np.float32)
        return retrieved_chunks, retrieved_scores