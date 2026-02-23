import numpy as np
from sentence_transformers import SentenceTransformer
from Ingestion.config.settings import settings


class EmbeddingService:
    """Generate float32 embeddings, then quantize to binary + int8."""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self._model = None

    def _load_model(self):
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)

    def generate_embeddings(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Generate float32 embeddings for a list of texts."""
        self._load_model()
        return self._model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)

    def quantize_to_binary(self, embeddings: np.ndarray) -> np.ndarray:
        """Quantize float32 embeddings to packed binary (ubinary)."""
        return np.packbits(embeddings > 0, axis=-1)

    def quantize_to_int8(self, embeddings: np.ndarray) -> np.ndarray:
        """Quantize float32 embeddings to int8."""
        max_val = np.max(np.abs(embeddings), axis=-1, keepdims=True)
        max_val = np.where(max_val == 0, 1, max_val)  # avoid division by zero
        return (embeddings / max_val * 127).astype(np.int8)

    def embed_and_quantize(self, texts: list[str]) -> dict:
        """
        Full pipeline: generate float32 → quantize to binary + int8.

        Returns:
            dict with keys: float32, binary, int8
        """
        fp32 = self.generate_embeddings(texts)
        return {
            "float32": fp32,
            "binary": self.quantize_to_binary(fp32),
            "int8": self.quantize_to_int8(fp32),
        }
