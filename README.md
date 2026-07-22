# 🌀 Advanced Multi-PDF Chatbot

An enterprise-grade, high-performance Multi-PDF RAG (Retrieval-Augmented Generation) Chatbot. This project uses **FastAPI** for a lightweight async backend, **ChromaDB** for local vector indexing, **Mistral AI** for semantic embeddings, query rewriting, reranking, and generation, and a premium **React & Vite** dashboard with a glassmorphic dark-theme UI.

---

## 🛠️ Advanced RAG Pipeline Architecture

Standard RAG architectures often suffer from low retrieval precision and text redundancy. To elevate this project to an **advanced level**, we implement a multi-stage search and refinement pipeline:

```mermaid
graph TD
    UserQuery[User Input Query] --> QE[1. Query Expansion via Mistral]
    QE --> |Query Variations| VectorSearch[2. ChromaDB Vector Retrieval]
    VectorSearch --> Deduplicate[3. Cross-Query Deduplication]
    Deduplicate --> Rerank[4. Mistral Rerank API]
    Rerank --> ContextMerge[5. Structured Metadata Citation Context]
    ContextMerge --> LLM[6. Mistral Chat Completion]
    LLM --> Stream[7. Server-Sent Events SSE Streaming]
    Stream --> UI[8. Citations & Source Inspector UI]
```

1. **Query Expansion**: The user query is re-engineered by Mistral into 3 technical variants to capture documents using diverse vocabulary.
2. **Local Vector Search**: Custom embeddings are calculated using `mistral-embed`, and ChromaDB retrieves the top 10 relevant document chunks across all query variants.
3. **Mistral Reranking**: Retrieved chunks are passed to the official **Mistral Rerank API** (`mistral-rerank`). The Reranker calculates exact semantic relevance scores, reorganizing the collection and trimming it to the top 4 most pertinent contexts. This significantly reduces distraction noise for the generation model.
4. **Structured Citations**: The backend appends detailed page number and file name metadata to the context. The LLM is instructed to cite sources inline (e.g. `[document.pdf (p. 4)]`).
5. **Interactive Source Inspector**: The frontend parses these tags, replacing them with clickable, beautiful citation badges. Clicking them opens the Source Inspector to display the exact original text chunk and its reranking score.

---

## ✨ Features

- **Multi-File Uploads**: Drag and drop multiple PDF files simultaneously. Processing runs asynchronously in background tasks to prevent client timeouts.
- **SSE Streaming**: Responses stream character-by-character in real-time, accompanied by SSE status logs (e.g., *Expanding search query...*, *Reranking...*).
- **Latency Benchmarks**: Real-time performance indicators showing exact durations of database retrieval, reranking, and connection latency.
- **Glassmorphic UI**: Translucent styling with modern gradients, smooth sliding drawers, clean metrics, and status badges (indexing, processed, failed).
- **Dynamic Settings Panel**: Tweak chunk parameters, selector models (`mistral-large-latest`, `mistral-small-latest`), temperatures, search scope (`k`), and toggles for reranking or query expansion.

---

## 🚀 Getting Started

### Prerequisites

- **Python**: 3.8 or higher installed on your system.
- **Node.js & npm**: Installed to run the frontend server.
- **Mistral API Key**: Sign up and obtain one from the [Mistral Console](https://console.mistral.ai/).

---

### Run in One Command (Recommended)

A helper script is provided at the project root to install dependencies and run both servers concurrently:

1. Clone or navigate to the project directory:
   ```bash
   cd C:/Users/peri/.gemini/antigravity/scratch/multi-pdf-chatbot
   ```
2. Run the startup script:
   ```bash
   python run.py
   ```
3. Open your browser to [http://localhost:3000](http://localhost:3000).
4. Click **Settings** in the top right, enter your Mistral API Key, and start uploading your PDFs!

---

### Manual Setup (Alternative)

If you prefer to run the services separately:

#### 1. Setup Backend
> **Important:** the backend code uses absolute imports (e.g. `from backend.config import settings`),
> so all commands below must be run from the **project root** (`multi-pdf-chatbot/`), NOT from inside `backend/`.
> Running `python -m uvicorn main:app` from inside `backend/` will fail with `ModuleNotFoundError: No module named 'backend'`.
```bash
# Stay in the project root (do NOT cd into backend)
python -m venv venv
# On Windows:
venv\Scripts\activate
# Install requirements:
pip install -r backend/requirements.txt
# Run Uvicorn dev server (note the "backend." prefix on the module path):
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

#### 2. Setup Frontend
```bash
cd frontend
npm install
npm run dev
```
Navigate to [http://localhost:3000](http://localhost:3000).

---

## 📁 Project Directory Layout

```text
multi-pdf-chatbot/
│
├── backend/
│   ├── config.py              # Configuration & Environment loading
│   ├── llm_client.py          # Mistral API Client (Embeddings, Rerank, Chat)
│   ├── main.py                # FastAPI endpoints & Server routing
│   ├── rag_engine.py          # PDF parsing, Chunking, & ChromaDB database ops
│   └── requirements.txt       # Python package dependencies
│
├── frontend/
│   ├── index.html             # Main entry HTML
│   ├── package.json           # Frontend packages
│   ├── vite.config.js         # Port proxy-passing configurations
│   └── src/
│       ├── App.jsx            # Main React layout coordination
│       ├── index.css          # Premium theme styling tokens
│       ├── main.jsx           # React app mount
│       └── components/
│           ├── ChatInterface.jsx   # Citations & Streaming chat pane
│           ├── DocumentManager.jsx # PDF dropzone uploader & List dashboard
│           ├── SettingsPanel.jsx   # Parameter adjustments & API config
│           └── SourceInspector.jsx # Sliding block inspection drawer
│
├── run.py                     # Automagic concurrent launcher script
└── README.md                  # Documentation
```
