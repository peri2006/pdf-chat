import os
import re
import json
import uuid
import logging
from typing import List, Dict, Any, Tuple, Optional
import pypdf
import chromadb
from backend.config import settings
from backend.llm_client import get_embeddings

logger = logging.getLogger("chatbot.rag")

# Initialize ChromaDB Local Client
chroma_client = chromadb.PersistentClient(path=settings.chroma_db_dir)

# Path to local metadata store for files
METADATA_FILE = os.path.join(settings.upload_dir, "document_registry.json")

def load_registry() -> Dict[str, Dict[str, Any]]:
    """Loads document registry from disk."""
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_registry(registry: Dict[str, Dict[str, Any]]) -> None:
    """Saves document registry to disk."""
    with open(METADATA_FILE, "w") as f:
        json.dump(registry, f, indent=2)

def get_or_create_collection(api_key: Optional[str] = None):
    """
    Returns the Chroma collection.
    We don't use default embeddings, since we generate them manually via Mistral API.
    """
    return chroma_client.get_or_create_collection(
        name="pdf_documents",
        metadata={"hnsw:space": "cosine"}
    )

def extract_pdf_content(file_path: str, filename: str) -> List[Dict[str, Any]]:
    """
    Extracts text page-by-page from a PDF file.
    Returns a list of dictionaries with text, page number, and source filename.
    """
    pages_data = []
    try:
        reader = pypdf.PdfReader(file_path)
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            # Clean basic page layout spacing issues
            text = re.sub(r'\s+', ' ', text).strip()
            if text:
                pages_data.append({
                    "text": text,
                    "page": page_idx + 1,
                    "source": filename
                })
    except Exception as e:
        logger.error(f"Error reading PDF {filename}: {e}")
        raise e
    return pages_data

def chunk_text(pages_data: List[Dict[str, Any]], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Dict[str, Any]]:
    """
    Splits page texts into overlapping chunks, maintaining page boundaries and metadata context.
    Each chunk is a dictionary: {"text": str, "metadata": {"source": str, "page": int}}
    """
    chunks = []
    for page in pages_data:
        text = page["text"]
        page_num = page["page"]
        source = page["source"]
        
        # If the page text is small, add it as a single chunk
        if len(text) <= chunk_size:
            chunks.append({
                "text": text,
                "metadata": {"source": source, "page": page_num}
            })
            continue
            
        # Recursive-style splitting by sentence boundaries or character chunks
        start = 0
        while start < len(text):
            end = start + chunk_size
            
            # Try to snap to the end of a sentence if within overlap range
            if end < len(text):
                # Search backwards for sentence endings (., !, ?) within the overlap window
                boundary = -1
                search_start = max(start, end - chunk_overlap)
                for i in range(end, search_start, -1):
                    if text[i-1] in ['.', '!', '?'] and (i == len(text) or text[i].isspace()):
                        boundary = i
                        break
                if boundary != -1:
                    end = boundary
            
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": {"source": source, "page": page_num}
                })
            
            # Advance starting point, factoring overlap
            start += (chunk_size - chunk_overlap)
            if start >= len(text) or (end >= len(text)):
                break
                
    return chunks

def index_pdf(file_path: str, filename: str, file_size: int, chunk_size: int = 1000, chunk_overlap: int = 200, api_key: Optional[str] = None) -> Tuple[int, int]:
    """
    Parses a PDF, generates embeddings using Mistral API, and stores chunks in ChromaDB.
    Updates the local document registry.
    """
    registry = load_registry()
    registry[filename] = {
        "filename": filename,
        "size": file_size,
        "status": "processing",
        "pages": 0,
        "chunks": 0
    }
    save_registry(registry)
    
    try:
        # 1. Extract
        pages_data = extract_pdf_content(file_path, filename)
        num_pages = len(pages_data)
        
        if num_pages == 0:
            raise ValueError("PDF contains no extractable text.")
            
        # 2. Chunk
        chunks = chunk_text(pages_data, chunk_size, chunk_overlap)
        num_chunks = len(chunks)
        
        # 3. Embed in batches (Mistral limit is 128 inputs per call)
        collection = get_or_create_collection(api_key)
        
        batch_size = 64
        all_embeddings = []
        chunk_texts = [c["text"] for c in chunks]
        
        for i in range(0, len(chunk_texts), batch_size):
            batch = chunk_texts[i:i + batch_size]
            embeddings = get_embeddings(batch, api_key)
            all_embeddings.extend(embeddings)
            
        # 4. Store in Chroma
        ids = [f"{filename}_{uuid.uuid4().hex[:8]}_{idx}" for idx in range(num_chunks)]
        metadatas = [c["metadata"] for c in chunks]
        
        # ChromaDB requires documents, embeddings, metadatas, and unique IDs
        collection.add(
            ids=ids,
            embeddings=all_embeddings,
            documents=chunk_texts,
            metadatas=metadatas
        )
        
        # Update status
        registry[filename] = {
            "filename": filename,
            "size": file_size,
            "status": "processed",
            "pages": num_pages,
            "chunks": num_chunks
        }
        save_registry(registry)
        return num_pages, num_chunks
        
    except Exception as e:
        logger.error(f"Failed to process PDF {filename}: {e}")
        registry[filename] = {
            "filename": filename,
            "size": file_size,
            "status": f"failed: {str(e)}",
            "pages": 0,
            "chunks": 0
        }
        save_registry(registry)
        raise e

def delete_pdf_index(filename: str) -> bool:
    """
    Deletes PDF index data from ChromaDB and the registry, and deletes the local file.
    """
    try:
        # Delete from Chroma
        collection = get_or_create_collection()
        collection.delete(where={"source": filename})
        
        # Delete local file if it exists
        local_file = os.path.join(settings.upload_dir, filename)
        if os.path.exists(local_file):
            os.remove(local_file)
            
        # Delete from registry
        registry = load_registry()
        if filename in registry:
            del registry[filename]
            save_registry(registry)
            return True
    except Exception as e:
        logger.error(f"Error deleting index for {filename}: {e}")
        
    return False

def query_vector_db(query: str, top_k: int = 10, api_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Queries ChromaDB using Mistral embeddings.
    Returns a list of matching chunks with document metadata and distance scores.
    """
    # 1. Embed query
    query_embeddings = get_embeddings([query], api_key)
    if not query_embeddings:
        return []
    
    query_vector = query_embeddings[0]
    
    # 2. Search
    collection = get_or_create_collection(api_key)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k
    )
    
    # 3. Format results
    retrieved_chunks = []
    if results and "documents" in results and results["documents"]:
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if "distances" in results else [0.0] * len(documents)
        
        for idx, doc in enumerate(documents):
            # Compute cosine similarity from distance if relevant (Chroma cosine distance = 1 - cosine_similarity)
            similarity = 1.0 - distances[idx]
            if similarity >= 0.3:  # Only keep chunks that are semantically relevant
                retrieved_chunks.append({
                    "text": doc,
                    "metadata": metadatas[idx],
                    "score": float(similarity)
                })
            
    return retrieved_chunks
