import time
import os
import json
import logging
from typing import List, Optional, Dict, Any
from pydantic import BaseModel

from fastapi import FastAPI, UploadFile, File, Form, Header, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.config import settings
from backend.rag_engine import (
    load_registry,
    save_registry,
    index_pdf,
    delete_pdf_index,
    query_vector_db
)
from backend.llm_client import (
    expand_query,
    rerank_documents,
    stream_chat_completion
)

# Logging configuration
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("chatbot.main")

app = FastAPI(title="Advanced Multi-PDF Chatbot API", version="1.0.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: str = "mistral-large-latest"
    temperature: float = 0.3
    system_prompt: Optional[str] = None
    top_k_retrieval: int = 10
    top_n_rerank: int = 4
    enable_query_expansion: bool = True
    enable_reranking: bool = True

def process_upload_task(file_path: str, filename: str, file_size: int, chunk_size: int, chunk_overlap: int, api_key: str):
    """Background task to run parsing, chunking, and indexing of a PDF."""
    try:
        logger.info(f"Starting background indexing for: {filename}")
        pages, chunks = index_pdf(
            file_path=file_path,
            filename=filename,
            file_size=file_size,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            api_key=api_key
        )
        logger.info(f"Successfully indexed: {filename} ({pages} pages, {chunks} chunks)")
    except Exception as e:
        logger.error(f"Error indexing {filename}: {e}")
        # Clean up file in case indexing completely failed
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except Exception:
                pass

@app.get("/api/documents")
def get_documents():
    """Retrieve the list of registered files and their status."""
    registry = load_registry()
    return list(registry.values())

@app.post("/api/upload")
def upload_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    chunk_size: int = Form(1000),
    chunk_overlap: int = Form(200),
    x_mistral_api_key: Optional[str] = Header(None)
):
    """
    Endpoint to receive multiple PDF files. Saves files to disk and triggers 
    indexing in the background to prevent client timeouts.
    """
    api_key = x_mistral_api_key or settings.mistral_api_key
    if not api_key:
        raise HTTPException(status_code=400, detail="Mistral API Key is required. Please set it in settings.")

    uploaded_files_info = []

    for file in files:
        if not file.filename.lower().endswith('.pdf'):
            logger.warning(f"Rejected non-PDF upload attempt: {file.filename}")
            continue

        safe_filename = os.path.basename(file.filename)
        file_path = os.path.join(settings.upload_dir, safe_filename)
        
        # Write file contents
        content = file.file.read()
        file_size = len(content)
        with open(file_path, "wb") as f:
            f.write(content)

        # Initialize registration status as "processing"
        registry = load_registry()
        registry[safe_filename] = {
            "filename": safe_filename,
            "size": file_size,
            "status": "processing",
            "pages": 0,
            "chunks": 0
        }
        save_registry(registry)

        # Launch background worker
        background_tasks.add_task(
            process_upload_task,
            file_path=file_path,
            filename=safe_filename,
            file_size=file_size,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            api_key=api_key
        )

        uploaded_files_info.append({
            "filename": safe_filename,
            "size": file_size,
            "status": "processing"
        })

    return {
        "message": f"Successfully queued {len(uploaded_files_info)} PDF file(s) for indexing.",
        "files": uploaded_files_info
    }

@app.delete("/api/documents/{filename}")
def delete_document(filename: str):
    """Deletes a document index and file from the workspace."""
    success = delete_pdf_index(filename)
    if not success:
        raise HTTPException(status_code=404, detail=f"Document {filename} not found or could not be deleted.")
    return {"message": f"Successfully deleted {filename} from registry and index."}

# Core RAG chatbot endpoint
@app.post("/api/chat")
def chat_rag(request: ChatRequest, x_mistral_api_key: Optional[str] = Header(None)):
    """
    Core Agentic RAG chatbot endpoint. Implements input guardrails, LangChain Agent execution,
    SSE streaming of actions and tokens, output guardrail checking, and metrics logging.
    """
    from backend.agent_engine import get_agent_executor, AgentStreamingCallbackHandler
    from backend.guardrails import check_input_guardrail, check_output_guardrail
    api_key = x_mistral_api_key or settings.mistral_api_key
    if not api_key:
        raise HTTPException(status_code=400, detail="Mistral API key is missing. Set it in settings or the headers.")

    if not request.messages or request.messages[-1].role != "user":
        raise HTTPException(status_code=400, detail="The last chat message must be from the user.")

    original_query = request.messages[-1].content
    
    def event_generator():
        try:
            start_time = time.time()
            
            # --- PHASE 1: Input Guardrails ---
            yield f"data: {json.dumps({'type': 'status', 'content': '🛡️ Checking query safety (Input Guardrail)...'})}\n\n"
            passed, reason = check_input_guardrail(original_query, api_key)
            if not passed:
                yield f"data: {json.dumps({'type': 'status', 'content': '🚨 Input Guardrail violation detected.'})}\n\n"
                yield f"data: {json.dumps({'type': 'content', 'content': f'⚠️ Safety Alert: Your request was flagged as unsafe. Reason: {reason}'})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return

            # --- PHASE 2: Initialize LangChain Agent ---
            yield f"data: {json.dumps({'type': 'status', 'content': '🤖 Initializing LangChain Agent...'})}\n\n"
            
            # Format chat history for LangChain Agent
            api_messages = []
            for msg in request.messages[:-1]:
                # Map role names to langchain expected structure
                role_type = "human" if msg.role == "user" else "ai"
                api_messages.append((role_type, msg.content))
                
            # Create a callback channel for status streams
            status_queue = []
            def log_status(msg: str):
                status_queue.append(msg)
                
            handler = AgentStreamingCallbackHandler(sse_callback=log_status)
            
            agent_executor = get_agent_executor(
                api_key=api_key,
                system_prompt=request.system_prompt,
                top_k=request.top_k_retrieval,
                enable_reranking=request.enable_reranking,
                model_name=request.model,
                temperature=request.temperature
            )

            # --- PHASE 3: Execute and stream agent thought/action ---
            yield f"data: {json.dumps({'type': 'status', 'content': '🧠 Reasoning and formulating strategy...'})}\n\n"
            
            # Query vectors once to present sources list in the frontend as usual
            retrieval_start = time.time()
            retrieved_chunks = query_vector_db(original_query, top_k=request.top_k_retrieval, api_key=api_key)
            if request.enable_reranking and retrieved_chunks:
                reranked_chunks = rerank_documents(
                    query=original_query,
                    documents=retrieved_chunks,
                    top_n=request.top_n_rerank,
                    api_key=api_key
                )
            else:
                reranked_chunks = retrieved_chunks[:request.top_n_rerank]
                for c in reranked_chunks:
                    c["rerank_score"] = c.get("score", 1.0)
                    
            retrieval_time_ms = int((time.time() - retrieval_start) * 1000)
            
            # Yield metrics and source list
            yield f"data: {json.dumps({'type': 'metrics', 'retrieval_time': retrieval_time_ms, 'retrieval_only_time': retrieval_time_ms, 'rerank_time': 0, 'queries': [original_query]})}\n\n"
            
            sources_summary = []
            for chunk in reranked_chunks:
                sources_summary.append({
                    "source": chunk["metadata"]["source"],
                    "page": chunk["metadata"]["page"],
                    "text": chunk["text"],
                    "score": chunk["rerank_score"]
                })
            yield f"data: {json.dumps({'type': 'sources', 'sources': sources_summary})}\n\n"
            
            # If no relevant chunks found in the database, bypass the LLM entirely
            if not reranked_chunks:
                yield f"data: {json.dumps({'type': 'status', 'content': 'No relevant document context found. Bypassing LLM...'})}\n\n"
                time.sleep(0.5)
                yield f"data: {json.dumps({'type': 'status', 'content': ''})}\n\n"
                fallback_msg = "I'm sorry, but the provided documents do not contain information regarding this topic."
                yield f"data: {json.dumps({'type': 'content', 'content': fallback_msg})}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                return

            # Run the agent execution
            yield f"data: {json.dumps({'type': 'status', 'content': 'Agent running...'})}\n\n"
            
            # We invoke the agent synchronously or stream its thought process
            # During execution, callbacks will populate status_queue
            agent_res = agent_executor.invoke(
                {"input": original_query, "chat_history": api_messages},
                config={"callbacks": [handler]}
            )
            
            # Stream status queue updates
            for status in status_queue:
                yield f"data: {json.dumps({'type': 'status', 'content': status})}\n\n"
            
            full_response = agent_res.get("output", "")
            
            # Clear status bar
            yield f"data: {json.dumps({'type': 'status', 'content': ''})}\n\n"
            
            # Stream response back
            yield f"data: {json.dumps({'type': 'content', 'content': full_response})}\n\n"
            
            # --- PHASE 4: Output Guardrails (Hallucination Check) ---
            yield f"data: {json.dumps({'type': 'status', 'content': '🔍 Fact-checking response (Output Guardrail)...'})}\n\n"
            context_texts = [c["text"] for c in reranked_chunks]
            output_passed, output_reason = check_output_guardrail(
                query=original_query,
                response_text=full_response,
                contexts=context_texts,
                api_key=api_key
            )
            
            if not output_passed:
                warning_text = (
                    "\n\n--- \n"
                    "⚠️ **Fact-Check Alert**: Our output verification system detected that some claims "
                    "in this response may not be fully supported by the uploaded PDF contexts. "
                    f"Details: *{output_reason}*"
                )
                yield f"data: {json.dumps({'type': 'content', 'content': warning_text})}\n\n"
            
            yield f"data: {json.dumps({'type': 'status', 'content': 'Guardrail checks passed. Done.' if output_passed else 'Guardrail warning appended. Done.'})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
            
        except Exception as e:
            logger.error(f"Error processing Agent RAG pipeline: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': f'Agent Engine Error: {str(e)}'})}\n\n"
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Evaluation Endpoints
@app.post("/api/eval/generate")
def generate_eval_set(num_questions: int = 5, x_mistral_api_key: Optional[str] = Header(None)):
    """Generate a synthetic evaluation dataset from current indexed PDFs."""
    from backend.evaluator import generate_evaluation_dataset
    api_key = x_mistral_api_key or settings.mistral_api_key
    if not api_key:
        raise HTTPException(status_code=400, detail="Mistral API key is missing.")
    try:
        dataset = generate_evaluation_dataset(api_key, num_questions)
        return {"message": f"Successfully generated {len(dataset)} evaluation items.", "dataset": dataset}
    except Exception as e:
        logger.error(f"Error generating dataset: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/eval/dataset")
def get_eval_dataset():
    """Retrieve the generated QA evaluation test set."""
    from backend.evaluator import load_evaluation_dataset
    dataset = load_evaluation_dataset()
    return dataset

@app.post("/api/eval/run")
def run_evaluation(background_tasks: BackgroundTasks, x_mistral_api_key: Optional[str] = Header(None)):
    """Triggers Ragas/LLM evaluation over the test dataset in the background."""
    from backend.evaluator import load_evaluation_dataset, run_ragas_evaluation, save_evaluation_results
    from backend.agent_engine import get_agent_executor
    api_key = x_mistral_api_key or settings.mistral_api_key
    if not api_key:
        raise HTTPException(status_code=400, detail="Mistral API key is missing.")
        
    qa_dataset = load_evaluation_dataset()
    if not qa_dataset:
        raise HTTPException(status_code=400, detail="No evaluation dataset found. Please generate one first.")

    # Initialize agent executor
    agent_executor = get_agent_executor(api_key=api_key)

    def eval_worker():
        try:
            logger.info("Starting background evaluation worker...")
            # Save a 'running' state first
            save_evaluation_results({"status": "running", "scores": {}, "individual_results": []})
            
            results = run_ragas_evaluation(api_key, qa_dataset, agent_executor)
            save_evaluation_results(results)
            logger.info("Background evaluation finished and saved.")
        except Exception as e:
            logger.error(f"Failed evaluation worker: {e}")
            save_evaluation_results({"status": f"failed: {str(e)}", "scores": {}, "individual_results": []})

    background_tasks.add_task(eval_worker)
    return {"message": "Evaluation triggered. Check status endpoint /api/eval/results."}

@app.get("/api/eval/results")
def get_eval_results():
    """Returns the latest evaluation report status and metrics."""
    from backend.evaluator import load_evaluation_results
    results = load_evaluation_results()
    if not results:
        return {"status": "idle", "scores": {}, "individual_results": []}
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
