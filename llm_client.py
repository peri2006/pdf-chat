import os
import json
import logging
from typing import List, Generator, Dict, Any, Optional
try:
    from mistralai.client import Mistral
except ImportError:
    from mistralai import Mistral
from backend.config import settings

logger = logging.getLogger("chatbot.llm")

def get_client(api_key: Optional[str] = None) -> Mistral:
    """
    Returns a Mistral client. Uses the provided key, or defaults to the environment settings.
    """
    key = api_key or settings.mistral_api_key
    if not key:
        raise ValueError("Mistral API Key is missing. Please configure it in Settings.")
    return Mistral(api_key=key)

def get_embeddings(texts: List[str], api_key: Optional[str] = None) -> List[List[float]]:
    """
    Generates semantic embeddings for a list of text strings using 'mistral-embed'.
    """
    if not texts:
        return []
    
    client = get_client(api_key)
    try:
        response = client.embeddings.create(
            model="mistral-embed",
            inputs=texts
        )
        # Handle response data safely
        return [data.embedding for data in response.data]
    except Exception as e:
        logger.error(f"Error generating embeddings with Mistral: {e}")
        raise e

def rerank_documents(
    query: str, 
    documents: List[Dict[str, Any]], 
    top_n: int = 5, 
    api_key: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Reranks documents using the Mistral Rerank API based on the search query.
    Input documents must contain a 'text' or 'content' field.
    Returns the top_n documents.
    """
    if not documents:
        return []
    
    # If there are fewer documents than top_n, adjust top_n
    top_n = min(top_n, len(documents))
    
    client = get_client(api_key)
    
    # Mistral Rerank expects a list of string contents or dictionaries
    doc_contents = [doc.get("text", doc.get("content", "")) for doc in documents]
    
    try:
        response = client.rerank(
            model="mistral-rerank",
            query=query,
            documents=doc_contents,
            top_n=top_n
        )
        
        reranked_docs = []
        for result in response.results:
            idx = result.index
            original_doc = documents[idx].copy()
            original_doc["rerank_score"] = float(result.relevance_score)
            reranked_docs.append(original_doc)
            
        return reranked_docs
    except Exception as e:
        logger.warning(f"Reranking failed ({e}). Falling back to original retrieval order.")
        # Fallback to returning top_n from original list with default scores
        fallback_docs = []
        for doc in documents[:top_n]:
            d = doc.copy()
            d["rerank_score"] = doc.get("score", 1.0)
            fallback_docs.append(d)
        return fallback_docs

def expand_query(query: str, api_key: Optional[str] = None) -> List[str]:
    """
    Generates 3 alternative search queries to improve RAG retrieval diversity.
    """
    client = get_client(api_key)
    system_prompt = (
        "You are an expert search assistant. Rewrite the user's search query to optimize vector retrieval. "
        "Generate exactly 3 alternative, diverse queries that focus on key technical terms or concepts. "
        "Output ONLY the three queries, one per line. Do not number them, and do not add any preamble or explanations."
    )
    
    try:
        response = client.chat.create(
            model="mistral-small-latest", # Fast and cheap model for processing tasks
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Original query: {query}"}
            ],
            temperature=0.3
        )
        
        content = response.choices[0].message.content.strip()
        queries = [q.strip() for q in content.split("\n") if q.strip()]
        # Filter out numbers if LLM outputted numbered list anyway
        cleaned_queries = []
        for q in queries:
            # strip "1. ", "2. ", etc.
            if q[0].isdigit() and (q[1] == '.' or q[2] == '.'):
                q = q.split(".", 1)[1].strip()
            cleaned_queries.append(q)
            
        # Ensure we always include the original query
        if query not in cleaned_queries:
            cleaned_queries.insert(0, query)
            
        return cleaned_queries[:4]
    except Exception as e:
        logger.warning(f"Query expansion failed ({e}). Using original query only.")
        return [query]

def stream_chat_completion(
    messages: List[Dict[str, str]],
    model: str = "mistral-large-latest",
    temperature: float = 0.3,
    system_prompt: Optional[str] = None,
    api_key: Optional[str] = None
) -> Generator[str, None, None]:
    """
    Streams the chat completion response token-by-token.
    """
    client = get_client(api_key)
    
    formatted_messages = []
    if system_prompt:
        formatted_messages.append({"role": "system", "content": system_prompt})
        
    formatted_messages.extend(messages)
    
    try:
        response_stream = client.chat.stream(
            model=model,
            messages=formatted_messages,
            temperature=temperature
        )
        
        for chunk in response_stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content
    except Exception as e:
        logger.error(f"Error in chat completion streaming: {e}")
        yield f"\n[Backend Error: {str(e)}]"
