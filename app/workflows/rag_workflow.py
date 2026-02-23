import logging
from llama_index.core.workflow import Context
from llama_index.core.agent.workflow import AgentWorkflow

from app.tools.document_search import get_document_context_tool
from app.prompts.rag_agent_prompt import get_rag_agent_system_prompt
from app.llms.gemini import gemini_model

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

def create_workflow_instance():
    """
    Create a new AgentWorkflow instance for each request.
    This ensures state isolation between concurrent requests.
    
    Memory Consideration:
    - Each instance is lightweight (configuration only)
    - LLM clients and tools are shared internally
    - State is isolated per instance
    - For 1000 concurrent users: ~1000 instances, but memory overhead is minimal
    """
    try:
        llm = gemini_model()
        tool = get_document_context_tool()
        system_prompt = get_rag_agent_system_prompt()
        
        workflow = AgentWorkflow.from_tools_or_functions(
            [tool],
            llm=llm,
            system_prompt=system_prompt,
            initial_state={"sources": []}  # Initialize sources as empty list
        )
        logger.debug("AgentWorkflow instance created successfully")
        return workflow
    except Exception as e:
        logger.error(f"Failed to create workflow instance: {e}", exc_info=True)
        raise


class RAG_Workflow:
    """
    RAG Workflow wrapper using AgentWorkflow with built-in state management.
    The agent will use the get_document_context tool to search the knowledge base.
    Sources are stored in workflow state automatically.
    Each request gets its own workflow instance for proper state isolation.
    
    Scalability Note:
    - Creates a new workflow instance per request (ensures isolation)
    - Each instance is lightweight (~few KB of memory)
    - Can handle 1000+ concurrent users without significant memory issues
    - State is automatically cleaned up when request completes
    """
    
    def __init__(self, timeout=None, verbose=True):
        # Don't store a shared workflow instance - create new one per request
        self.timeout = timeout
        self.verbose = verbose
    
    async def process_message(
        self,
        conversation_id: str,
        user_message: str,
        conversation_history: list = None
    ) -> dict:
        """
        Process user message using AgentWorkflow with built-in state management.
        Sources are automatically retrieved by the tool.
        """
        logger.info(f"Processing message for conversation: {conversation_id}")
        
        workflow_instance = create_workflow_instance()
        
        # We don't necessarily need Context wrapper manually for passing state depending on llama-index version
        # but the wrapper `ctx = Context(workflow_instance)` was specified.
        # Using context within the workflow run is preferred:
        ctx = Context(workflow_instance)
        
        conversation_history = conversation_history or []
        
        # Build user message with conversation history
        history_text = "\n".join([
            f"{msg.get('role', 'unknown')}: {msg.get('content', '')}" 
            for msg in conversation_history
        ])
        
        full_user_msg = f"""Conversation History:
{history_text}

User Query: {user_message}""" if history_text else f"User Query: {user_message}"

        # Run the workflow agent
        try:
            handler = workflow_instance.run(user_msg=full_user_msg, ctx=ctx)
            response = await handler
            
            # Retrieve state if sources were added to it by the tool/agent.
            state = await ctx.get("sources", default=[])
            
            return {
                "answer": str(response),
                "sources": state,
                "conversation_id": conversation_id
            }
        except Exception as e:
            logger.error(f"Error during agent execution: {e}", exc_info=True)
            return {
                "answer": "An error occurred while trying to generate a response.",
                "sources": [],
                "error": str(e)
            }
