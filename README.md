# AI-Powered Document Research Assistant

A local project demonstrating Retrieval-Augmented Generation (RAG), an LLM-based routing agent, LangChain, LangGraph, Ollama and ChromaDB.

## What the project does

1. Accepts PDF and TXT documents.
2. Extracts text and splits it into overlapping chunks.
3. Converts chunks into embeddings using a local Ollama embedding model.
4. Stores vectors in persistent ChromaDB.
5. Uses an LLM routing node to decide whether a question needs document retrieval.
6. Retrieves the most relevant chunks when required.
7. Generates an answer using the retrieved context.
8. Displays the answer and source filenames/pages in Streamlit.

## Architecture

```text
PDF / TXT files
      |
      v
Text extraction -> Chunking -> Ollama Embeddings
                                  |
                                  v
                            ChromaDB
                                  ^
                                  |
User question -> LangGraph decision/router
                     |
              +------+------+
              |             |
          RETRIEVE        DIRECT
              |             |
       Similarity search   No retrieval
              |             |
              +------+------+
                     |
              LangChain LLM
                     |
                Final answer
                     |
             Streamlit interface
```

## Requirements

- Python 3.10 or newer
- Ollama installed and running
- Recommended: at least 8 GB RAM for a small local model (requirements vary by model and operating system)

## Setup on Windows

Open Command Prompt or PowerShell in this project folder.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2. Install Python packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install Ollama and download models

Install Ollama from https://ollama.com/download

Then run:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

Ollama normally starts its local service automatically. If it is not running, open another terminal and run:

```powershell
ollama serve
```

### 4. Start the app

```powershell
streamlit run app.py
```

Streamlit will show a local URL, usually http://localhost:8501.

## How to test

1. Open the Streamlit URL.
2. Upload a text-based PDF or TXT file.
3. Click **Index uploaded documents**.
4. Ask a question that is answered in the uploaded file.
5. Check the agent decision and retrieved source list.
6. Ask a general question and observe that the router can choose DIRECT.

Try these questions:
- "Summarize the uploaded document."
- "What are the main points about data engineering?"
- "What does the document say about data quality?"
- "Explain what Python is." (may be routed to DIRECT)

## Project structure

```text
document_research_assistant/
|-- app.py              # Streamlit user interface
|-- rag_agent.py        # RAG ingestion and LangGraph workflow
|-- requirements.txt    # Python dependencies
|-- README.md           # Setup and usage instructions
|-- data/               # Optional place for sample documents
|-- chroma_db/          # Created automatically for vector storage
```

## Important notes

- The project runs locally; it does not require an OpenAI API key.
- Ollama model downloads require an internet connection initially.
- Use text-based PDFs. Scanned/image-only PDFs require OCR before indexing.
- If you add a revised document, upload and index it again. This starter version does not deduplicate old chunks.
- If a package upgrade changes an API, check the current LangChain/LangGraph documentation.

## Concepts demonstrated

- RAG: document ingestion, chunking, embeddings, vector search, grounded generation.
- LangChain: chat model, embeddings, prompts, output parser, text splitter, vector store.
- Agentic workflow: the LLM chooses between retrieval and direct response.
- LangGraph: state, nodes, conditional edges and workflow execution.
- ChromaDB: persistent local vector database.
- Ollama: local LLM and embedding model.
- Streamlit: simple application interface.

## Interview explanation

"I built a local AI-powered document research assistant using Python, LangChain, LangGraph, Ollama and ChromaDB. The application ingests PDF and TXT documents, splits them into chunks, generates embeddings and stores them in ChromaDB. At query time, a LangGraph routing node decides whether document retrieval is required. If required, the system retrieves relevant chunks and passes them to the LLM to generate a grounded response with source references. I used Streamlit to build the user interface and Ollama to run the models locally."
