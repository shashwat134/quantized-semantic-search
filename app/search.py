import faiss
import numpy as np
from app.quantize import quantize_embeddings
from app.utils import load_config

def search_pipeline(query, model, binary_index, dataset, config):
    top_k = config.get("top_k", 10)
    rescore_multiplier = config.get("rescore_multiplier", 100)
    
    # 1. Embed the query (Float32)
    query_embedding = model.encode_query(query)
    
    # 2. Quantize query to binary
    binary_query = quantize_embeddings(query_embedding.reshape(1, -1), "ubinary")
    
    # 3. Search Binary Index
    # top_k * rescore_multiplier candidates
    scores, binary_ids = binary_index.search(binary_query, top_k * rescore_multiplier)
    binary_ids = binary_ids[0]
    
    # 4. Load Int8 Embeddings for candidates
    # In a real app, this would be from a database or memory-mapped file
    # Here we assume dataset is a dict-like object or HuggingFace dataset
    int8_candidates = np.array(dataset[binary_ids]["embedding"], dtype=np.int8)
    
    # 5. Rescore with Float32 Query
    # Dot product between fp32 query and int8 docs
    rescores = query_embedding @ int8_candidates.T
    
    # 6. Final Sort
    indices = rescores.argsort()[::-1][:top_k]
    final_ids = binary_ids[indices]
    final_scores = rescores[indices]
    
    return final_ids, final_scores
