# EduPilot AI

**Live demo:** [edupilot-ai-kethan.onrender.com](https://edupilot-ai-kethan.onrender.com) · **Code:** [github.com/kethan1906/EduPilot-AI](https://github.com/kethan1906/EduPilot-AI)

Anyone can ask questions about the documents already in the demo; uploading PDFs needs a passcode. The demo uses Groq
as its LLM instead of Mistral (see the `deploy/render` branch). If nobody used it for 15 minutes, the first visit takes about a minute, because the
free server has to wake up.

## Overview

EduPilot AI is an academic research assistant. Upload a research PDF, ask a question, and get an answer that is generated **only** from the retrieved passages of your documents, with the filename and page of every source.

## Problem Statement

Finding one fact in a stack of research papers means searching each PDF by hand, and a general
chatbot may answer from memory with no way to check it. EduPilot AI answers from your own PDFs and
shows the file, page and passage behind each answer.

## Key Features

- Upload text PDFs (drag and drop) and index them automatically.
- Ask questions and get answers restricted to the retrieved passages, cited as `[Source N]`.
- See the file, page, similarity score and an excerpt for every source.
- Browse indexed documents and recent questions with their answers.
- Duplicate, empty, corrupt, password-protected and image-only PDFs are rejected with a clear message.
- Clear JSON errors for missing configuration, unavailable services and LLM timeouts.

## Technology Stack

| Purpose | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Web framework | Flask (REST API) |
| LLM | Mistral, through the Mistral API |
| Embeddings | Sentence Transformers (`BAAI/bge-small-en-v1.5`) |
| Database and vector search | MongoDB Atlas with Atlas Vector Search |
| PDF extraction | PyMuPDF |
| Frontend | HTML, CSS, JavaScript |
| Tests | pytest |

## Screenshots

| Dashboard | Choosing a PDF and typing a question |
| --- | --- |
| ![EduPilot AI dashboard](screenshots/dashboard.png) | ![PDF selected and question typed](screenshots/document-upload.png) |

**Answer with its sources**

The question is deliberately not covered by the PDF, so the app says so instead of guessing.

![Answer with sources](screenshots/grounded-answer.png)

*This result was recorded in an earlier run, with Mistral running locally, and is replayed here in the current page
design. A live answer also shows a short excerpt under each source.*

## System Architecture

```
Upload:  PDF -> extract text per page -> clean -> chunk (450 words, 75 overlap)
             -> embed each chunk -> store chunks + vectors in MongoDB

Ask:     question -> embed (same model) -> Atlas $vectorSearch (top 5 chunks)
             -> build labelled context -> Mistral (answer only from context)
             -> answer + sources -> saved in query history
```

### Processing steps

| Step | Module | What / why / data flow |
|---|---|---|
| Validate | `routes/api.py` | Rejects missing files, non-PDFs and empty questions with `400` *before* any work happens. Routes stay thin and delegate to services. |
| Extract | `utils/pdf_utils.py` | PyMuPDF reads the upload from memory, page by page. Page numbers are kept so answers can cite a page. Pages with no text are skipped. |
| Clean | `utils/text_utils.clean_text` | Collapses whitespace so PDF line breaks don't distort chunk boundaries. |
| Chunk | `utils/text_utils.chunk_text` | Word windows of 450 with 75 overlap, so an answer straddling a boundary appears whole in at least one chunk. |
| Embed | `services/embedding_service.py` | Same model for chunks and questions (required for comparable vectors), L2-normalised, converted to plain lists for BSON. The model loads once, on first use, behind a lock so concurrent first requests never load it twice. A load failure returns `503` with a clear message. |
| Store | `services/document_service.py` | `documents` (metadata, SHA-256 of the file, status), `chunks` (text, page, embedding). Status goes `processing` -> `ready` / `failed`. Empty uploads are rejected, and a byte-identical PDF that is already `ready` is rejected with `409` so duplicate passages never crowd the top-5. |
| Retrieve | `services/rag_service.retrieve_chunks` | Embeds the question and runs `$vectorSearch` (`numCandidates` 50, `limit` 5), returning each chunk's similarity score. Chunks below `MIN_SIMILARITY_SCORE` (off by default) are dropped. |
| Generate | `services/rag_service.generate_answer` | System prompt: answer only from the context, say so if the information is missing, never invent facts, cite passages as `[Source N]`. Temperature 0.2, request timeout `MISTRAL_TIMEOUT_SECONDS`. Empty or malformed model replies raise an error instead of being shown as an answer. |
| Log | `services/rag_service.answer_question` | Saves question, answer, and `{chunk_id, score}` for each retrieved chunk in `queries`. If retrieval is empty (or every chunk is below the threshold) the LLM is **not** called. Failed LLM calls are not logged as answers. |

## Project Structure

```text
EduPilot-AI/
├── app.py                           Flask app factory, error handlers, dashboard route
├── config.py                        RAG parameters and environment helpers
├── exceptions.py                    errors with HTTP status codes
├── requirements.txt                 runtime dependencies
├── requirements-dev.txt             test dependencies
├── .env.example                     template for local settings
├── routes/api.py                    REST endpoints (validation only)
├── services/document_service.py     ingestion pipeline, document listing
├── services/embedding_service.py    Sentence Transformer wrapper
├── services/rag_service.py          retrieval, context, Mistral call, query history
├── db/mongo.py                      lazy MongoDB connection
├── utils/pdf_utils.py               PDF text extraction
├── utils/text_utils.py              cleaning and chunking
├── scripts/create_vector_index.py   creates the Atlas vector index
├── templates/, static/              dashboard (HTML, CSS, JavaScript)
├── screenshots/                     images used in this README
└── tests/                           unit tests
```

## Getting Started

### Prerequisites

- Python 3.10 or newer
- A MongoDB Atlas cluster (the free M0 tier works)
- A Mistral API key
- Internet access on the first upload, which downloads the embedding model (~130 MB) from Hugging Face

### Installation

```bash
git clone https://github.com/kethan1906/EduPilot-AI.git
cd EduPilot-AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env   (then edit .env)
```

### Configuration

Settings are read from `.env`.

| Variable | Required | Meaning |
|---|---|---|
| `MONGODB_URI` | yes | Atlas connection string |
| `MONGODB_DB` | no (`edupilot`) | Database name |
| `MISTRAL_API_KEY` | yes | Mistral API key |
| `MISTRAL_MODEL` | no (`mistral-large-latest`) | Chat model |
| `MAX_UPLOAD_MB` | no (`25`) | Upload size limit |
| `MISTRAL_TIMEOUT_SECONDS` | no (`60`) | Seconds before a Mistral request is abandoned (`504`) |
| `MIN_SIMILARITY_SCORE` | no (`0`, off) | Ignore chunks whose Atlas score (0..1) is below this. No default threshold is set because none has been calibrated on real documents; tune it on your own data. |

Missing variables produce a clear `503` JSON error naming the variable; they never crash at import. Invalid numbers (for example `MAX_UPLOAD_MB=lots`) produce a `ConfigError` naming the variable.

### Database setup

1. Create a free cluster, add a database user, and under **Network Access** allow your IP.
2. Put the connection string in `MONGODB_URI`.
3. Create the Vector Search index **on the `chunks` collection**, either automatically:
   ```bash
   python scripts/create_vector_index.py
   ```
   or in the Atlas UI (**Atlas Search -> Create Search Index -> Atlas Vector Search -> JSON editor**,
   database `edupilot`, collection `chunks`, index name `chunk_vector_index`):
   ```json
   {
     "fields": [
       { "type": "vector", "path": "embedding", "numDimensions": 384, "similarity": "cosine" }
     ]
   }
   ```
   384 is the output size of `bge-small-en-v1.5`; if you change the model, change this number.
   Wait until the index shows **Active** before asking questions. A missing/building index is the most common
   reason for "could not find relevant information" or a `503` retrieval error.

### Running the application

```bash
python app.py
```

Open http://127.0.0.1:5000. Set `FLASK_DEBUG=1` for debug mode.

### Using the dashboard

1. **Library (left):** choose or drag a PDF onto the upload area and select **Upload and index**. Each document shows its status (`ready`, `failed`, `processing`), chunk count and upload time.
2. **Ask your library:** type a question and select **Ask** (or press Ctrl/Cmd + Enter).
3. **Answer:** shown in a speech bubble. Below it, each source is a numbered caption box with the file, page, similarity score and a short excerpt of the passage, so you can check the answer against the text. Numbers match the `[Source N]` citations in the answer.
4. **Recent questions:** your last 20 questions and answers.

The page uses the Bowlby One and Atkinson Hyperlegible web fonts when it has internet access, and falls back to system fonts offline.

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `POST` | `/api/documents` | Upload and index a PDF |
| `GET` | `/api/documents` | List documents with status and chunk count |
| `POST` | `/api/query` | Ask a question |
| `GET` | `/api/queries?limit=20` | Recent questions and answers (`limit` is clamped to 1..100) |

**`POST /api/documents`** (multipart form, field `file`)
```bash
curl -F "file=@paper.pdf" http://127.0.0.1:5000/api/documents
# 201 {"document_id":"<id>","filename":"paper.pdf","chunk_count":<n>}
# 400 {"error":"No file uploaded"} | {"error":"Only PDF files are supported"}
# 409 {"error":"This PDF is already in the library as 'paper.pdf'."}
# 413 file larger than MAX_UPLOAD_MB
# 422 {"error":"..."}  empty / corrupt / password-protected / no extractable text
# 503 embedding model could not be loaded / MongoDB unreachable / missing config
```

**`POST /api/query`** (JSON)
```bash
curl -X POST http://127.0.0.1:5000/api/query -H "Content-Type: application/json" \
     -d '{"question": "What method do the authors propose?"}'
# 200 {"answer":"...","sources":[{"filename":"paper.pdf","page":3,"score":0.87,"excerpt":"first ~300 characters of the passage"}, ...]}
# 400 {"error":"Question is required"}
# 502 LLM request failed or returned an empty/malformed reply
# 503 missing config / MongoDB unreachable / vector index unavailable / embedding model unavailable
# 504 LLM did not answer within MISTRAL_TIMEOUT_SECONDS
```

Error responses never include stack traces or raw upstream messages; details go to the server log.

## Implementation Details

- Mongo client, embedding model and Mistral client are created on first use instead of at import, so missing config gives a clear error rather than a startup crash.
- A PDF with no extractable text is marked `failed` (422) rather than `ready` with zero chunks; partial chunks are removed if ingestion fails.
- Empty retrieval is also written to query history.
- `chunk_text` rejects `overlap >= chunk_size` (it would loop forever).
- Mistral SDK import supports both the v1 (`from mistralai import Mistral`) and v2/v3 (`from mistralai.client import Mistral`) layouts; tested with `mistralai` 3.13.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest                 # 65 tests, no external services needed
python -m unittest -v            # same tests with the standard library runner
```
Unit tests replace only the *boundaries* (MongoDB, embedding model, Mistral) with in-memory fakes; chunking,
cleaning, validation, ingestion flow, pipeline construction, prompt building and error handling run for real.
The real-PDF extraction tests (including a password-protected PDF and a real PDF flowing through cleaning and
chunking) are skipped unless PyMuPDF and reportlab are installed. The tests cover malformed and empty LLM replies,
timeouts, the similarity threshold, duplicate and empty uploads, one-time model loading under concurrent requests,
and configuration validation.

**Not covered by automated tests:** a live MongoDB Atlas `$vectorSearch`, downloading and running the real
`bge-small-en-v1.5` model, and real Mistral calls. These need your Atlas cluster, internet access and an API key;
verify them once with the steps in [Getting Started](#getting-started).

## Limitations

- Text PDFs only: scanned/image PDFs have no OCR and are rejected.
- Retrieval searches **all** uploaded documents together; there are no per-document filters, users or authentication.
- Chunking is by words within each page, so a passage spanning a page break is split.
- The similarity threshold is off by default, so the top 5 chunks are sent to the LLM; the prompt is the main guard against irrelevant context until you set `MIN_SIMILARITY_SCORE`.
- Duplicate detection is byte-for-byte: the same paper saved as a different PDF file is indexed again.
- No document deletion endpoint; remove documents in MongoDB directly.
- Ingestion runs synchronously inside the upload request; large PDFs take a while.
- No retrieval-quality or answer-quality evaluation has been performed, so no accuracy claims are made.

## Future Improvements

These are **not implemented**.

- OCR for scanned PDFs.
- Per-document filters and a delete endpoint.
- Background ingestion for large PDFs.
- A labelled question set to measure retrieval quality and calibrate `MIN_SIMILARITY_SCORE`.
- User accounts and authentication.

## Author

**M. Srinikethan**  
B.Tech, Data Science  
VNR Vignana Jyothi Institute of Engineering and Technology (VNR VJIET)  
GitHub: [@kethan1906](https://github.com/kethan1906)
