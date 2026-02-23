import numpy as np
import faiss
from app.embed import Embedder
from app.quantize import quantize_embeddings
from app.build_index import build_binary_index
from app.search import search_pipeline
from app.utils import load_config

def main():
    # 1. Load configuration
    config = load_config()
    
    # 2. Mock some data for demonstration
    # In a real scenario, you'd have millions of documents
    documents = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast runner won the marathon yesterday.",
        "Deep learning is a subset of machine learning.",
        "Natural language processing helps computers understand human text.",
        "Quantized search reduces memory usage significantly.",
        "FAISS is a library for efficient similarity search.",
        "Sentence transformers provide high-quality embeddings.",
        "Binary quantization is 32x smaller than float32.",
        "Int8 rescoring recovers most of the original quality.",
        "CPU-based retrieval can be extremely fast with quantization."
    ]
    
    print("Initializing embedder...")
    embedder = Embedder(config["model_name"])
    
    print("Generating embeddings...")
    embeddings_fp32 = embedder.encode(documents, show_progress_bar=False)
    
    print("Quantizing embeddings to Binary and Int8...")
    embeddings_binary = quantize_embeddings(embeddings_fp32, "ubinary")
    embeddings_int8 = quantize_embeddings(embeddings_fp32, "int8")
    
    # Save the binary index
    index_path = config["binary_index_path"]
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    build_binary_index(embeddings_binary, index_path)
    
    # Load binary index for search
    binary_index = faiss.read_index_binary(index_path)
    
    # Create a simple "dataset" for rescoring
    dataset = {i: {"embedding": embeddings_int8[i], "text": documents[i]} for i in range(len(documents))}
    
    # 3. Perform a query
    query = "How to make search faster with less memory?"
    print(f"\nQuery: {query}")
    
    # Run the pipeline
    ids, scores = search_pipeline(query, embedder, binary_index, dataset, config)
    
    print("\nTop Results:")
    for i, (idx, score) in enumerate(zip(ids, scores)):
        print(f"{i+1}. Score: {score:.4f} - Text: {dataset[idx]['text']}")

if __name__ == "__main__":
    import os
    main()
