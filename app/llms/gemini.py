import os
import logging
from llama_index.llms.gemini import Gemini

logger = logging.getLogger(__name__)

def gemini_model() -> Gemini:
    """
    Initialize and return the Gemini LLM for the AgentWorkflow.
    Uses the API key from the environment.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    # For a production app, do not proceed if the key is missing.
    # We will log a warning here if it's missing just for UX safely.
    if not api_key:
        logger.warning("GOOGLE_API_KEY environment variable is not set. LLM calls will fail.")
        
    model_name = os.getenv("GEMINI_MODEL", "models/gemini-1.5-flash")
    
    return Gemini(
        model=model_name,
        api_key=api_key,
        temperature=0.3
    )
