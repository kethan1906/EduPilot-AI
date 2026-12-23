import logging
import re
import threading
from datetime import datetime, timezone

from config import (
    ConfigError, DEFAULT_HISTORY_LIMIT, LLM_MAX_ANSWER_TOKENS, LLM_TEMPERATURE,
    NUM_CANDIDATES, SOURCE_EXCERPT_CHARS, TOP_K, VECTOR_FIELD, VECTOR_INDEX_NAME,
    get_groq_model, get_groq_timeout_seconds, get_min_similarity_score, require_env,
)
from db.mongo import get_db
from exceptions import EduPilotError, LLMBusyError, LLMError, LLMTimeoutError, RetrievalError
from services.embedding_service import embed_texts

logger = logging.getLogger("edupilot")

NO_ANSWER = "I could not find relevant information."

SYSTEM_PROMPT = """You are an academic research assistant.
Answer only using the supplied research context.
If the context does not contain enough information,
say that the information is not available.
Do not invent facts.
Cite the passages you used as [Source N].
Write plain text only: no Markdown, asterisks, headings or tables."""

_llm_client = None
_llm_lock = threading.Lock()


def retrieve_chunks(question, limit=TOP_K):
    """Embed the question and run an Atlas $vectorSearch over stored chunks.

    Chunks scoring below MIN_SIMILARITY_SCORE (0 = keep all) are dropped.
    """
    query_vector = embed_texts([question])[0]
    pipeline = [
        {
            "$vectorSearch": {
                "index": VECTOR_INDEX_NAME,
                "path": VECTOR_FIELD,
                "queryVector": query_vector,
                "numCandidates": NUM_CANDIDATES,
                "limit": limit,
            }
        },
        {
            "$project": {
                "_id": 1, "document_id": 1, "filename": 1, "page": 1,
                "chunk_index": 1, "text": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    try:
        results = list(get_db().chunks.aggregate(pipeline))
    except (EduPilotError, ConfigError):
        raise
    except Exception as exc:
        logger.exception("Vector search failed")
        raise RetrievalError(
            f"Vector search failed. Make sure the Atlas index '{VECTOR_INDEX_NAME}' exists "
            "and is queryable (see README)."
        ) from exc

    min_score = get_min_similarity_score()
    return [r for r in results if r.get("score", 0) >= min_score]


def build_context(results):
    """Join retrieved chunks, each labelled with its filename and page."""
    return "\n\n".join(
        f"[Source {i} | {r['filename']} | page {r['page']}]\n{r['text']}"
        for i, r in enumerate(results, start=1)
    )


def get_llm_client():
    global _llm_client
    if _llm_client is None:
        with _llm_lock:
            if _llm_client is None:
                api_key = require_env("GROQ_API_KEY")
                from groq import Groq

                # No automatic retries: on the free plan they would only use up
                # more of the allowance while the visitor waits.
                _llm_client = Groq(
                    api_key=api_key, timeout=get_groq_timeout_seconds(), max_retries=0
                )
    return _llm_client


def _is_timeout(exc):
    """True for the Groq SDK's APITimeoutError, or any other *Timeout* error."""
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def _busy_message(exc):
    """A helpful message if the free Groq allowance was hit, otherwise None."""
    status = getattr(exc, "status_code", None)
    if status == 413:   # this one request is bigger than the per-minute allowance
        return "This question needs more text than the free AI plan allows. Try a more specific question."
    if status != 429:
        return None
    if "per day" in str(exc).lower():
        return "The free AI allowance for today is used up. Please try again later."
    return "The free AI service is busy. Please wait a minute and ask again."


def extract_answer_text(response):
    """Return the answer text from a chat completion, or raise LLMError.

    Models may return ``content`` as a string or as a list of chunks (text,
    reasoning, ...). Only text chunks form the answer. An empty or missing
    answer is an error: it must never be shown or logged as a real answer.
    """
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        content = None

    if isinstance(content, list):
        parts = []
        for chunk in content:
            text = chunk.get("text") if isinstance(chunk, dict) else getattr(chunk, "text", None)
            kind = chunk.get("type") if isinstance(chunk, dict) else getattr(chunk, "type", "text")
            if isinstance(text, str) and kind in (None, "text"):
                parts.append(text)
        content = "".join(parts)

    if not isinstance(content, str) or not content.strip():
        raise LLMError("The language model returned an empty or malformed response.")
    return content.strip()


def _reasoning_options(model):
    """GPT-OSS models think before answering: keep that short and leave it out of the reply."""
    if "gpt-oss" in model:
        return {"reasoning_effort": "low", "include_reasoning": False}
    return {}


def generate_answer(question, context):
    """Ask the Groq-hosted model to answer strictly from the supplied context."""
    client = get_llm_client()
    user_prompt = f"Research context:\n{context}\n\nQuestion:\n{question}"
    try:
        response = client.chat.completions.create(
            model=get_groq_model(),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=LLM_TEMPERATURE,
            max_completion_tokens=LLM_MAX_ANSWER_TOKENS,
            **_reasoning_options(get_groq_model()),
        )
    except Exception as exc:
        logger.exception("Groq request failed")
        if _is_timeout(exc):
            raise LLMTimeoutError(
                "The language model did not respond in time. Please try again."
            ) from exc
        busy = _busy_message(exc)
        if busy:
            raise LLMBusyError(busy) from exc
        raise LLMError("The language model request failed. Please try again later.") from exc
    return tidy_answer(extract_answer_text(response))


def tidy_answer(text):
    """The page shows plain text, so turn leftover Markdown and 【】 citations into it."""
    text = re.sub(r"\s*【\s*Source\s*(\d+)[^】]*】", r" [Source \1]", text)
    text = re.sub(r"(?m)^(\s*)\*\s+", r"\1- ", text)            # "* item" -> "- item"
    text = re.sub(r"(?<!\w)\*\*(\S(?:.*?\S)?)\*\*(?!\w)", r"\1", text)      # **bold** -> bold
    return re.sub(r"(?m)^#{1,6}\s+", "", text)


def _excerpt(text):
    text = " ".join((text or "").split())
    if len(text) <= SOURCE_EXCERPT_CHARS:
        return text
    return text[:SOURCE_EXCERPT_CHARS].rsplit(" ", 1)[0] + " ..."


def answer_question(question, visitor_id=None):
    """question -> embedding -> retrieval -> context -> LLM -> answer + sources."""
    db = get_db()
    results = retrieve_chunks(question)

    if not results:
        db.queries.insert_one({
            "question": question, "answer": NO_ANSWER, "visitor_id": visitor_id,
            "retrieved_chunks": [], "created_at": datetime.now(timezone.utc),
        })
        return {"answer": NO_ANSWER, "sources": []}   # LLM is never called without context

    answer = generate_answer(question, build_context(results))

    db.queries.insert_one({
        "question": question,
        "answer": answer,
        "visitor_id": visitor_id,
        "retrieved_chunks": [
            {"chunk_id": r["_id"], "score": r["score"]} for r in results
        ],
        "created_at": datetime.now(timezone.utc),
    })
    return {
        "answer": answer,
        "sources": [
            {
                "filename": r["filename"],
                "page": r["page"],
                "score": r["score"],
                "excerpt": _excerpt(r.get("text")),
            }
            for r in results
        ],
    }


def list_queries(limit=DEFAULT_HISTORY_LIMIT, visitor_id=None):
    """Query history, newest first; only one visitor's own questions if visitor_id is given."""
    query = {} if visitor_id is None else {"visitor_id": visitor_id}
    cursor = get_db().queries.find(query).sort("created_at", -1).limit(limit)
    return [
        {
            "question": q.get("question"),
            "answer": q.get("answer"),
            "created_at": q["created_at"].isoformat() if q.get("created_at") else None,
        }
        for q in cursor
    ]
