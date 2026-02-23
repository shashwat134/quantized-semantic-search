import os
import json
import numpy as np
import logging
from llama_index.core.tools import FunctionTool
from sentence_transformers import SentenceTransformer
from motor.motor_asyncio import AsyncIOMotorClient

logger = logging.getLogger(__name__)

# Global instances for the tool
_embedder = None
_mongo_client = None

def _get_embedder():
    global _embedder
    if _embedder is None:
        model_name = os.getenv("EMBEDDING_MODEL", "mixedbread-ai/mxbai-embed-large-v1")
        logger.info(f"Loading embedding model for search: {model_name}")
        _embedder = SentenceTransformer(model_name)
    return _embedder

def _get_mongo_collection():
    global _mongo_client
    if _mongo_client is None:
        uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
        _mongo_client = AsyncIOMotorClient(uri)
        
    db_name = os.getenv("DATABASE_NAME", "quantized_search")
    col_name = os.getenv("COLLECTION_NAME", "documents")
    return _mongo_client[db_name][col_name]

async def document_search(query: str, top_k: int = 5) -> str:
    """
    Search the document knowledge base using a query.
    Retrieves the most semantically relevant text chunks using Float32 vs Int8 dot-product rescoring.
    
    Args:
        query (str): The search query or question to look up.
        top_k (int): Number of top results to return.
        
    Returns:
        str: A string containing formatted retrieved context and source metadata.
    """
    try:
        logger.info(f"Executing semantic search for query: '{query}'")
        embedder = _get_embedder()
        collection = _get_mongo_collection()
        
        # 1. Embed query in fp32
        query_fp32 = embedder.encode(query, convert_to_numpy=True)
        
        # 2. Fetch documents containing int8 chunks
        # In this scaffold, we retrieve chunks stored in the DB.
        # Ideally, we would filter by a binary index (FAISS) first for large-scale.
        cursor = collection.find({}, {"chunks": 1, "filename": 1})
        docs = await cursor.to_list(length=100) # limit 100 docs for memory in this specific tool example
        
        results = []
        for doc in docs:
            filename = doc.get("filename", "Unknown File")
            
            for chunk in doc.get("chunks", []):
                if "embedding_int8" not in chunk:
                    continue
                    
                int8_emb = np.array(chunk["embedding_int8"], dtype=np.int8)
                
                # Rescore: FP32 Query dot Int8 Chunk
                score = np.dot(query_fp32, int8_emb.T)
                
                # We expect dict return representing individual result
                results.append({
                    "score": float(score),
                    "text": chunk.get("text", ""),
                    "source": f"{filename} (Page {chunk.get('source_page') or 'N/A'})"
                })
                
        # 3. Sort by descending score
        results.sort(key=lambda x: x["score"], reverse=True)
        top_results = results[:top_k]
        
        if not top_results:
            return "No relevant documents found in the database."
            
        # 4. Format into a readable context string for the LLM
        formatted_context = []
        for i, res in enumerate(top_results):
            formatted_context.append(
                f"[Source {i+1}: {res['source']}, Relevance Score: {res['score']:.2f}]\n"
                f"{res['text']}"
            )
            
        return "\n\n".join(formatted_context)
        
    except Exception as e:
        logger.error(f"Error during document search: {e}", exc_info=True)
        return f"Error occurred while searching the database: {str(e)}"

def get_document_context_tool() -> FunctionTool:
    """
    Returns the document search FunctionTool configured for the LlamaIndex Agent.
    """
    return FunctionTool.from_defaults(
        async_fn=document_search,
        name="document_search",
        description=(
            "Useful for searching a massive knowledge base of uploaded documents. "
            "Pass in a semantic query to retrieve the most relevant text chunks and their sources."
        )
    )
