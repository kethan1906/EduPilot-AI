import hmac
import re
import uuid

from flask import Blueprint, g, jsonify, request

from config import DEFAULT_HISTORY_LIMIT, MAX_QUESTION_CHARS, get_upload_passcode, history_is_private
from services.document_service import ingest_document, list_documents
from services.rag_service import answer_question, list_queries

api = Blueprint("api", __name__)


def _error(message, status):
    return jsonify({"error": message}), status


VISITOR_COOKIE = "edupilot_visitor"


def _visitor_id():
    """Random, anonymous ID kept in the visitor's browser; None if history is shared."""
    if not history_is_private():
        return None
    visitor = request.cookies.get(VISITOR_COOKIE, "")
    if not re.fullmatch(r"[0-9a-f]{32}", visitor):
        visitor = g.new_visitor_id = uuid.uuid4().hex
    return visitor


@api.after_request
def _remember_visitor(response):
    if "new_visitor_id" in g:
        response.set_cookie(
            VISITOR_COOKIE, g.new_visitor_id, max_age=90 * 24 * 3600, httponly=True, samesite="Lax",
            secure=request.is_secure or request.headers.get("X-Forwarded-Proto") == "https",
        )
    return response


def _passcode_ok():
    """Only people with the passcode may upload. Asking questions stays open."""
    expected = get_upload_passcode()
    if not expected:
        return True
    given = request.form.get("passcode", "").strip()
    # compare_digest takes the same time for any wrong guess
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


@api.post("/documents")
def upload_document():
    if not _passcode_ok():
        return _error("Wrong or missing upload passcode", 401)
    file = request.files.get("file")
    if not file or not file.filename:
        return _error("No file uploaded", 400)
    if not file.filename.lower().endswith(".pdf"):
        return _error("Only PDF files are supported", 400)

    return jsonify(ingest_document(file)), 201


@api.post("/query")
def query():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    question = data.get("question")
    if not isinstance(question, str) or not question.strip():
        return _error("Question is required", 400)
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        return _error(f"Question must be at most {MAX_QUESTION_CHARS} characters", 400)

    return jsonify(answer_question(question, _visitor_id())), 200


@api.get("/documents")
def documents():
    return jsonify({"documents": list_documents()}), 200


@api.get("/queries")
def queries():
    limit = request.args.get("limit", default=DEFAULT_HISTORY_LIMIT, type=int)
    limit = max(1, min(limit, 100))
    return jsonify({"queries": list_queries(limit, _visitor_id())}), 200
