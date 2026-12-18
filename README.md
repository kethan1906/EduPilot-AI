# EduPilot AI

A retrieval-augmented generation (RAG) research assistant. Upload research PDFs, ask questions in natural language, and get answers grounded in the uploaded documents together with the source file and page for each retrieved passage.

## Problem

A general-purpose LLM answers from its training data, so there is no guarantee an answer comes from the documents a student or researcher actually cares about. EduPilot adds a retrieval step: it finds the most relevant passages in the uploaded PDFs with vector search and asks the model to answer only from those passages, showing where each one came from.

## Features

- Upload PDFs; text is extracted page by page with PyMuPDF
- Text cleaning and word-based chunking (450 words, 75-word overlap), keeping the page number of every chunk
- Embeddings with Sentence Transformers (`BAAI/bge-small-en-v1.5`, 384 dimensions, normalised)
- Semantic retrieval with MongoDB Atlas Vector Search (top 5 of 50 candidates)
- Answers from a local Mistral model through Ollama, instructed to use only the retrieved context
- Source attribution (filename, page, similarity score) for every answer
- The LLM is not called when retrieval returns nothing; a fixed "could not find relevant information" answer is returned instead
- Query history stored in MongoDB
- Flask REST API and a small HTML/CSS/JavaScript interface
- Clear JSON errors for missing configuration, unreadable PDFs, database, retrieval and LLM failures

## Screenshots

| Document upload | Grounded answer |
| --- | --- |
| ![Document upload](screenshots/document-upload.png) | ![Grounded answer](screenshots/grounded-answer.png) |

RAG pipeline:

![RAG pipeline](screenshots/RAG.png)

## Tech Stack

| Area | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Backend | Flask (REST API) |
| LLM | Mistral, run locally with Ollama |
| Embeddings | Sentence Transformers, `BAAI/bge-small-en-v1.5` |
| Database / vector search | MongoDB Atlas, Atlas Vector Search |
| PDF processing | PyMuPDF |
| Frontend | HTML, CSS, JavaScript |
| Testing | pytest / unittest |

## How It Works

```text
Upload:  PDF -> PyMuPDF text per page -> clean -> 450-word chunks (75 overlap)
             -> bge-small embeddings (384-d) -> MongoDB "chunks" collection

Query:   question -> same embedding model -> Atlas $vectorSearch (top 5)
             -> context labelled [Source n | file | page] -> Mistral via Ollama
             -> answer + sources -> saved to "queries" collection
```

Ingestion is all-or-nothing: if any step fails, the chunks already written for that document are deleted and the document is marked `failed` with the reason.

## Project Structure

```text
EduPilot-AI/
├── app.py                      # Flask app factory and error handlers
├── config.py                   # RAG parameters and environment settings
├── exceptions.py               # application errors mapped to HTTP status codes
├── db/mongo.py                 # lazy MongoDB connection
├── routes/api.py               # REST endpoints
├── services/
│   ├── document_service.py     # PDF ingestion pipeline
│   ├── embedding_service.py    # Sentence Transformer model
│   └── rag_service.py          # retrieval, context building, LLM call, history
├── utils/
│   ├── pdf_utils.py            # page-level text extraction
│   └── text_utils.py           # cleaning and chunking
├── scripts/create_vector_index.py   # creates the Atlas vector index
├── templates/index.html
├── static/                     # css/style.css, js/app.js
├── screenshots/
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

## Setup

### 1. Install

```bash
git clone https://github.com/kethan1906/EduPilot-AI.git
cd EduPilot-AI
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The embedding model is downloaded automatically the first time a document or question is embedded.

### 2. Ollama

Install [Ollama](https://ollama.com), then pull the model:

```bash
ollama pull mistral
```

Ollama must be running at `http://localhost:11434` (the default).

### 3. MongoDB Atlas

Create an Atlas cluster (the free M0 tier is enough), then copy `.env.example` to `.env` and fill in the connection string:

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `MONGODB_URI` | yes | – | Atlas connection string |
| `MONGODB_DB` | no | `edupilot` | Database name |
| `OLLAMA_HOST` | no | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | no | `mistral:latest` | Model name |
| `MAX_UPLOAD_MB` | no | `25` | Upload size limit |
| `FLASK_DEBUG` | no | `0` | Set to `1` only for local debugging |

Create the vector search index (name `chunk_vector_index`, path `embedding`, 384 dimensions, cosine similarity):

```bash
python scripts/create_vector_index.py
```

Wait until Atlas shows the index as Active.

### 4. Run

```bash
python app.py
```

Open http://127.0.0.1:5000.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/documents` | Upload a PDF (multipart field `file`) and ingest it |
| `GET` | `/api/documents` | Uploaded documents with status and chunk count |
| `POST` | `/api/query` | Ask a question, body `{"question": "..."}` (max 2,000 characters) |
| `GET` | `/api/queries?limit=20` | Recent questions and answers (limit 1–100) |

`POST /api/documents` returns `201`:

```json
{ "document_id": "665f...", "filename": "paper.pdf", "chunk_count": 42 }
```

`POST /api/query` returns:

```json
{
  "answer": "...",
  "sources": [
    { "filename": "paper.pdf", "page": 3, "score": 0.87 }
  ]
}
```

Errors are returned as `{"error": "..."}`: `400` for invalid input, `413` for files over the size limit, `422` for PDFs that cannot be read (corrupt, password-protected or image-only), `502` if the LLM request fails, and `503` for missing configuration, an unreachable database or a missing vector index.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite has 40 tests covering the API, ingestion pipeline, real PDF extraction, chunking and the RAG service. MongoDB, the embedding model and the LLM are replaced with in-memory fakes, so the tests need neither Atlas nor Ollama.

## Development Status

**Completed.** PDF upload, chunking, embeddings, vector search, answers grounded in the retrieved passages with their sources, and query history are implemented. The automated tests replace MongoDB, the embedding model and the LLM with fakes, so a full end-to-end run needs your own MongoDB Atlas cluster (with the vector index) and a local Ollama installation.

## Limitations

- Only text-based PDFs are supported; scanned or image-only PDFs would need OCR.
- Requires a MongoDB Atlas cluster, because `$vectorSearch` is an Atlas feature.
- Local inference speed depends on the machine running Ollama.
- The model is instructed to answer only from the retrieved context, but answer quality still depends on the documents, chunking, retrieval and the model itself.
- There is no authentication; run it locally or behind your own access control.

## Author

**M. Srinikethan** – B.Tech, Data Science – GitHub: [@kethan1906](https://github.com/kethan1906)
