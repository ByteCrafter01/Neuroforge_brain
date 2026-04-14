"""
NeuroForge — Concept Search Engine
====================================
FAISS-powered semantic search over 95 universal concepts.
Maps EEG embeddings to the closest concepts in CLIP space.

Features:
    - Fast inner-product search (cosine similarity on L2-normed vectors)
    - Base model confidence boosting
    - Configurable top-K retrieval
"""

import numpy as np
import torch
import faiss
import json
from .config import Config


class ConceptSearch:
    """
    Semantic concept matching using FAISS index.
    """

    def __init__(self, index_path=None, concepts_path=None):
        index_path = index_path or Config.FAISS_INDEX_PATH
        concepts_path = concepts_path or Config.CONCEPTS_PATH

        self.index = faiss.read_index(index_path)
        with open(concepts_path, "r") as f:
            self.concepts = json.load(f)

        print(f"  [SEARCH] {len(self.concepts)} concepts loaded "
              f"(dim={self.index.d})")

    @torch.no_grad()
    def search(self, embedding, model=None, logits=None, top_k=None):
        """
        Find the top-K closest concepts to an EEG embedding.

        Args:
            embedding: (1, 768) tensor or numpy array (L2-normalized)
            model: unused, kept for API compat
            logits: (1, 3) tensor of base classifier logits (optional)
            top_k: number of results to return

        Returns:
            List of (concept_name, score) tuples, sorted by score desc.
        """
        top_k = top_k or Config.TOP_K_CONCEPTS

        # Convert to numpy if needed
        if isinstance(embedding, torch.Tensor):
            emb_np = embedding.cpu().numpy().astype(np.float32)
        else:
            emb_np = np.asarray(embedding, dtype=np.float32)

        if emb_np.ndim == 1:
            emb_np = emb_np.reshape(1, -1)

        # FAISS search (inner product = cosine on normalized vectors)
        scores, indices = self.index.search(emb_np, min(top_k * 2, len(self.concepts)))

        results = [
            (self.concepts[idx], float(score))
            for score, idx in zip(scores[0], indices[0])
            if 0 <= idx < len(self.concepts)
        ]

        # Boost base model prediction if confident
        if logits is not None:
            probs = torch.softmax(logits, dim=-1)
            base_conf = probs.max().item()
            base_pred = probs.argmax().item()
            base_word = Config.CLASS_NAMES.get(base_pred, "")

            if base_conf > Config.BASE_BOOST_THRESHOLD and base_word:
                for i, (word, score) in enumerate(results):
                    if word == base_word:
                        results[i] = (word, min(score * Config.BASE_BOOST_FACTOR, 1.0))

                results.sort(key=lambda x: x[1], reverse=True)

        return results[:top_k]

    def get_concept_list(self):
        """Return the full list of available concepts."""
        return list(self.concepts)
