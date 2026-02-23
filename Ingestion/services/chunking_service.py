from Ingestion.config.settings import settings


class ChunkingService:
    """Split extracted text into overlapping chunks for embedding."""

    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    def chunk_text(self, text: str) -> list[str]:
        """
        Recursive character-based text splitter.
        Returns a list of text chunks with overlap.
        """
        if not text or len(text) <= self.chunk_size:
            return [text] if text else []

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at a sentence or paragraph boundary
            if end < len(text):
                # Look for natural break points (paragraph > sentence > word)
                for sep in ["\n\n", "\n", ". ", " "]:
                    last_sep = text.rfind(sep, start, end)
                    if last_sep > start:
                        end = last_sep + len(sep)
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move forward with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks

    def chunk_extracted(self, extracted: list[dict]) -> list[dict]:
        """
        Chunk a list of extracted {text, metadata} dicts.
        Returns new list with chunk_index added to metadata.
        """
        all_chunks = []
        global_index = 0

        for item in extracted:
            text = item.get("text", "")
            base_meta = item.get("metadata", {})

            chunks = self.chunk_text(text)
            for chunk in chunks:
                all_chunks.append({
                    "text": chunk,
                    "metadata": {
                        **base_meta,
                        "chunk_index": global_index,
                    }
                })
                global_index += 1

        return all_chunks
