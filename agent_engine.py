import os
import json
import logging
from typing import List, Dict, Any, Optional, Generator
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_mistralai.chat_models import ChatMistralAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.callbacks.base import BaseCallbackHandler

from backend.config import settings
from backend.rag_engine import query_vector_db
from backend.llm_client import rerank_documents, expand_query

logger = logging.getLogger("chatbot.agent")

class AgentStreamingCallbackHandler(BaseCallbackHandler):
    """
    Callback handler to stream agent thoughts and tool calls via Server-Sent Events (SSE).
    """
    def __init__(self, sse_callback):
        super().__init__()
        self.sse_callback = sse_callback

    def on_agent_action(self, action, **kwargs):
        """Called when agent decides to run a tool."""
        tool_name = action.tool
        tool_input = action.tool_input
        logger.info(f"Agent executing tool: {tool_name} with input: {tool_input}")
        
        # Send SSE status update for tool execution
        status_msg = f"🔍 Agent is searching PDF index for: '{tool_input}'..."
        self.sse_callback(status_msg)

    def on_tool_end(self, output, **kwargs):
        """Called when a tool finishes executing."""
        logger.info(f"Tool executed successfully. Extracted context preview.")
        self.sse_callback("📑 Context retrieved. Processing and reasoning...")


def create_pdf_retriever_tool(api_key: str, top_k: int = 8, enable_reranking: bool = True):
    """
    Dynamically creates a retriever tool pre-configured with current search parameters.
    """
    @tool
    def retrieve_pdf_context(query: str) -> str:
        """
        Search the uploaded PDF documents for relevant text chunks. Use this tool when the query
        requires factual information, technical concepts, numbers, definitions, or references
        contained within the uploaded documents.
        """
        logger.info(f"Retriever tool called with query: {query}")
        try:
            # 1. Expand query to capture variants
            queries = expand_query(query, api_key=api_key)
            
            # 2. Vector search deduplication
            all_chunks = []
            seen_texts = set()
            for q in queries:
                results = query_vector_db(q, top_k=top_k, api_key=api_key)
                for chunk in results:
                    chunk_text = chunk["text"].strip()
                    if chunk_text not in seen_texts:
                        seen_texts.add(chunk_text)
                        all_chunks.append(chunk)

            # 3. Rerank
            if enable_reranking and all_chunks:
                reranked = rerank_documents(
                    query=query,
                    documents=all_chunks,
                    top_n=4,
                    api_key=api_key
                )
            else:
                reranked = all_chunks[:4]

            # 4. Format context block for Agent
            context_blocks = []
            for idx, chunk in enumerate(reranked):
                meta = chunk["metadata"]
                ref = f"Source: {meta['source']} (Page {meta['page']})"
                context_blocks.append(
                    f"--- DOCUMENT BLOCK {idx+1} ({ref}) ---\n{chunk['text']}\n"
                )
            
            if not context_blocks:
                return (
                    "CRITICAL: No matching or relevant text was found in the uploaded documents for this query. "
                    "Since the documents do not contain this information, you MUST respond exactly with: "
                    "\"I'm sorry, but the provided documents do not contain information regarding this topic.\" "
                    "Do not try to explain, apologize, or answer using your general knowledge."
                )
                
            return "\n".join(context_blocks)
        except Exception as e:
            logger.error(f"Error in retrieve_pdf_context tool: {e}")
            return f"Error executing search: {str(e)}"

    return retrieve_pdf_context


def get_agent_executor(
    api_key: str,
    system_prompt: Optional[str] = None,
    top_k: int = 8,
    enable_reranking: bool = True,
    model_name: str = "mistral-large-latest",
    temperature: float = 0.3
) -> AgentExecutor:
    """
    Constructs and returns a LangChain AgentExecutor configured with Mistral AI and ChromaDB tools.
    """
    # 1. Initialize LLM
    llm = ChatMistralAI(
        model=model_name,
        temperature=temperature,
        mistral_api_key=api_key
    )

    # 2. Initialize tools
    retriever_tool = create_pdf_retriever_tool(
        api_key=api_key,
        top_k=top_k,
        enable_reranking=enable_reranking
    )
    tools = [retriever_tool]

    # 3. Define prompt structure
    default_system = (
        "You are an intelligent, factual AI assistant specialized in answering questions about uploaded PDF documents.\n"
        "CRITICAL RULES:\n"
        "1. You MUST ALWAYS call the 'retrieve_pdf_context' tool first to search the documents before answering any question. Do not answer directly.\n"
        "2. You must answer questions strictly and only based on the retrieved context from the 'retrieve_pdf_context' tool.\n"
        "3. You are strictly forbidden from using any general knowledge, external information, or assumptions to answer the question.\n"
        "4. If the retrieved context does not contain the answer, or if the search returns no results, you MUST respond exactly with: "
        "\"I'm sorry, but the provided documents do not contain information regarding this topic.\"\n"
        "5. Every statement in your response must be supported by the retrieved context and have a citation.\n\n"
        "CITATIONS:\n"
        "- When facts are derived from retrieved context, you MUST cite the source filename and page using a clickable tag in this format: [filename.pdf (p. X)].\n"
        "- Example citation: 'The annual revenue grew by 15% in Q3 [report.pdf (p. 4)].'\n"
        "- Insert these citations inline at the end of relevant statements."
    )

    full_system = f"{default_system}\n\nCustom Instructions:\n{system_prompt}" if system_prompt else default_system

    prompt = ChatPromptTemplate.from_messages([
        ("system", full_system),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # 4. Construct Agent
    agent = create_tool_calling_agent(llm, tools, prompt)

    # 5. Return Executor
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True
    )
