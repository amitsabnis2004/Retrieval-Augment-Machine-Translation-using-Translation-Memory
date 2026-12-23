"""LaBSE sentence encoder."""
import numpy as np


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/LaBSE", device: str = "cuda",
                 batch_size: int = 256):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        """float32 (n, 768), L2-normalized."""
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        )
        return vecs.astype(np.float32)

    def is_too_long(self, text: str) -> bool:
        """True when encode() would truncate the text."""
        return len(self.model.tokenizer(text)["input_ids"]) > self.model.max_seq_length
