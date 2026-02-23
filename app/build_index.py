import faiss
import numpy as np
import os
from app.utils import load_config

def build_binary_index(embeddings_binary, index_path):
    """
    Build a simple binary index using FAISS.
    
    Args:
        embeddings_binary: np.ndarray (N, d/8) of packed binary embeddings
        index_path: output path for the .faiss file
    """
    d = embeddings_binary.shape[1] * 8
    # IndexBinaryFlat is for exact search
    index = faiss.IndexBinaryFlat(d)
    index.add(embeddings_binary)
    faiss.write_index_binary(index, index_path)
    print(f"Binary index saved to {index_path}")

def build_ivf_binary_index(embeddings_binary, index_path, nlist=1024):
    """
    Build an IVF binary index for approximate search.
    """
    d = embeddings_binary.shape[1] * 8
    quantizer = faiss.IndexBinaryFlat(d)
    # nlist is the number of clusters
    index = faiss.IndexBinaryIVF(quantizer, d, nlist)
    index.train(embeddings_binary)
    index.add(embeddings_binary)
    faiss.write_index_binary(index, index_path)
    print(f"IVF Binary index saved to {index_path}")

if __name__ == "__main__":
    # Example usage (would be part of a pipeline)
    pass
