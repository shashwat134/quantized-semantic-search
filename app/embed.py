from sentence_transformers import SentenceTransformer
import torch

class Embedder:
    def __init__(self, model_name="mixedbread-ai/mxbai-embed-large-v1"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)

    def encode(self, texts, batch_size=32, show_progress_bar=True):
        """Standard encode for documents."""
        return self.model.encode(
            texts, 
            batch_size=batch_size, 
            show_progress_bar=show_progress_bar, 
            convert_to_numpy=True
        )

    def encode_query(self, query):
        """Specific encode for queries (often with a prompt)."""
        # For mxbai, queries often need a prefix: "Represent this sentence for searching relevant passages: "
        if "mxbai" in self.model.model_card_data.model_name_or_path:
            query = f"Represent this sentence for searching relevant passages: {query}"
        return self.model.encode(query, convert_to_numpy=True)
