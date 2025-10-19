# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a RAG (Retrieval-Augmented Generation) system that processes local documents (PDF and TXT files) and answers questions about their content using LangChain and Google's Gemini model.

## Environment Setup

Before running any code, environment variables must be set:

```bash
source set_env.sh
```

Required environment variables:
- `GOOGLE_API_KEY` - For Google Gemini API access and embeddings
- `LANGSMITH_API_KEY` - For LangSmith tracing (optional but configured)
- `LANGSMITH_PROJECT` - LangSmith project name
- `SERPAPI_API_KEY` - For SerpAPI (used by other scripts in the project)

The main script `rag_system.py` will raise an exception if `GOOGLE_API_KEY` is not set.

## Common Commands

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the RAG system:
```bash
python rag_system.py
```

## Architecture

### Document Processing Pipeline

1. **Document Loading** (`load_documents()`): Loads all PDF and TXT files from the `docs/` directory using LangChain's `PyPDFLoader` and `TextLoader`

2. **Text Chunking** (`create_vector_store()`): Uses `RecursiveCharacterTextSplitter` with:
   - chunk_size: 1000 characters
   - chunk_overlap: 200 characters

3. **Embeddings & Vector Store**:
   - Embeddings: Google's `models/embedding-001` via `GoogleGenerativeAIEmbeddings`
   - Vector DB: ChromaDB with persistent storage in `./chroma_db/`

4. **Question Answering** (`setup_qa_chain()`):
   - LLM: `gemini-2.0-flash` via `init_chat_model()`
   - Chain type: "stuff" (concatenates all retrieved documents)
   - Retriever: Returns top 3 most relevant chunks (k=3)
   - Returns both answers and source document metadata

### Key Components

- **rag_system.py**: Main implementation containing the full RAG pipeline
  - `load_documents()` at line 17
  - `create_vector_store()` at line 30
  - `setup_qa_chain()` at line 47
  - `main()` interactive loop at line 78

### Data Flow

Documents (docs/) → Document Loaders → Text Splitter → Embeddings → ChromaDB → Retriever → LLM (Gemini) → Answer + Sources

### Persistent Storage

The ChromaDB vector store persists to `./chroma_db/`. On subsequent runs, if you want to reprocess documents, you may need to delete this directory first.
