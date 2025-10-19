# LangChain RAG

A document question-answering system using Retrieval-Augmented Generation (RAG) that processes local documents and answers questions about their content using LangChain and Google's Gemini model.

## Features

- 📄 **Multiple Document Formats**: Support for PDF and TXT documents
- 🔍 **Intelligent Chunking**: Recursive text splitting with configurable chunk size and overlap
- 🧠 **Vector-based Search**: Semantic search using ChromaDB for efficient retrieval
- 🤖 **AI-Powered Answers**: Question answering using Google's Gemini 2.0 Flash model
- 📚 **Source Attribution**: Provides source references for all answers
- 💾 **Persistent Storage**: ChromaDB vector store persists across sessions

## Project Structure

```
langchain-rag/
├── rag_system.py              # Main RAG implementation
├── requirements.txt           # Python dependencies
├── set_env.sh.template        # Environment variables template
├── docs/                      # Document storage directory
│   ├── sample.pdf
│   └── sample.txt
├── chroma_db/                 # ChromaDB persistent storage (auto-generated)
├── CLAUDE.md                  # Claude Code guidance
└── README.md                  # This file
```

## Setup

### 1. Clone the Repository
```bash
git clone git@github.com:roberto-delfiore/langchain-rag.git
cd langchain-rag
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys

Copy the environment template and add your API keys:

```bash
cp set_env.sh.template set_env.sh
```

Edit `set_env.sh` and add your API keys:

- **GOOGLE_API_KEY**: Get from [Google AI Studio](https://makersuite.google.com/app/apikey) (required)
- **LANGSMITH_API_KEY**: Optional - Get from [LangSmith](https://smith.langchain.com/) for tracing

### 5. Load Environment Variables
```bash
source set_env.sh
```

**Note**: The `set_env.sh` file contains your private API keys and is ignored by git. Never commit this file to version control.

### 6. Add Your Documents

Place your PDF or TXT files in the `docs/` directory:

```bash
cp your-document.pdf docs/
```

## Usage

Run the RAG system:
```bash
python rag_system.py
```

The system will:
1. Load all documents from the `docs/` directory
2. Split documents into chunks (1000 chars with 200 char overlap)
3. Generate embeddings using Google's `embedding-001` model
4. Store embeddings in ChromaDB for fast retrieval
5. Enter interactive Q&A mode

### Interactive Session Example

```
Loading documents...
Creating vector store...
Setting up QA chain...

Ready to answer questions! Type 'quit' to exit.

Your question: What is the main topic of the document?

Answer: The document discusses...

Sources:
- docs/sample.pdf
```

Type `quit` to exit the session.

## Architecture

The RAG pipeline consists of:

1. **Document Loading**: `PyPDFLoader` and `TextLoader` for PDF/TXT files
2. **Text Splitting**: `RecursiveCharacterTextSplitter` (chunk_size=1000, overlap=200)
3. **Embeddings**: Google's `models/embedding-001` via `GoogleGenerativeAIEmbeddings`
4. **Vector Store**: ChromaDB with persistent storage in `./chroma_db/`
5. **Retrieval**: Top-k similarity search (k=3)
6. **LLM**: Google's `gemini-2.0-flash` for answer generation
7. **QA Chain**: `RetrievalQA` with "stuff" chain type

For detailed architecture information, see [CLAUDE.md](CLAUDE.md).

## Dependencies

- `langchain==0.3.27` - LLM framework
- `langchain-community==0.3.27` - Community components
- `langchain-google-genai==2.1.5` - Google Gemini integration
- `pypdf==5.6.0` - PDF processing
- `chromadb==1.0.12` - Vector database

## Troubleshooting

### API Key Issues
If you see errors about missing API keys:
1. Ensure `set_env.sh` exists and contains your keys
2. Run `source set_env.sh` in your terminal
3. Verify keys are loaded: `echo $GOOGLE_API_KEY`

### ChromaDB Issues
If you want to reprocess documents from scratch:
```bash
rm -rf chroma_db/
python rag_system.py
```

### Document Loading Issues
- Ensure documents are in the `docs/` directory
- Supported formats: `.pdf`, `.txt`
- Check file permissions if loading fails

## License

MIT License - Feel free to use this project for personal or commercial purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.