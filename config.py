"""Central configuration. Secrets come from environment variables only."""
import os

# --- RAG parameters (from the project specification) ---
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384          # output size of bge-small-en-v1.5
# Compressed (int8) ONNX copy of the same model, pinned to one exact version.
EMBEDDING_ONNX_REPO = "Xenova/bge-small-en-v1.5"
EMBEDDING_ONNX_REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"
EMBEDDING_ONNX_FILE = "onnx/model_quantized.onnx"
EMBEDDING_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_cache")
EMBEDDING_MAX_TOKENS = 512          # longest input the model accepts
CHUNK_SIZE = 450                    # words per chunk
CHUNK_OVERLAP = 75                  # words shared between consecutive chunks
TOP_K = 5                           # chunks passed to the LLM
NUM_CANDIDATES = 50                 # ANN candidates examined by $vectorSearch
VECTOR_INDEX_NAME = "chunk_vector_index"
VECTOR_FIELD = "embedding"

# --- LLM parameters ---
LLM_TEMPERATURE = 0.2               # low temperature keeps answers close to the context
SOURCE_EXCERPT_CHARS = 300          # length of the passage preview returned with each source

# --- API limits ---
MAX_QUESTION_CHARS = 2000
DEFAULT_HISTORY_LIMIT = 20


class ConfigError(Exception):
    """A required environment variable is missing or invalid."""


def require_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(
            f"Environment variable {name} is not set. Copy .env.example to .env and fill it in."
        )
    return value


def _number_env(name, default, cast, minimum):
    raw = os.environ.get(name, "").strip() or str(default)
    try:
        value = cast(raw)
    except ValueError:
        raise ConfigError(f"Environment variable {name} must be a number, got {raw!r}.") from None
    if value < minimum:
        raise ConfigError(f"Environment variable {name} must be at least {minimum}.")
    return value


def get_db_name():
    return os.environ.get("MONGODB_DB", "edupilot")


def get_mistral_model():
    return os.environ.get("MISTRAL_MODEL", "mistral-large-latest")


def get_mistral_timeout_ms():
    """How long one Mistral request may take before it is abandoned."""
    return int(_number_env("MISTRAL_TIMEOUT_SECONDS", 60, float, 1) * 1000)


def get_min_similarity_score():
    """Chunks scoring below this are ignored. 0 (the default) keeps every chunk.

    Atlas reports cosine similarity as (1 + cosine) / 2, so scores are 0..1.
    No threshold is set by default because none has been calibrated on real data.
    """
    value = _number_env("MIN_SIMILARITY_SCORE", 0, float, 0)
    if value > 1:
        raise ConfigError("Environment variable MIN_SIMILARITY_SCORE must be between 0 and 1.")
    return value


def get_upload_passcode():
    """Passcode needed to upload PDFs, or "" if uploads are open (local use).

    On a public server UPLOAD_PASSCODE_REQUIRED=1 makes a missing passcode an
    error, so uploads can never be left open by accident.
    """
    passcode = os.environ.get("UPLOAD_PASSCODE", "").strip()
    if not passcode and os.environ.get("UPLOAD_PASSCODE_REQUIRED") == "1":
        raise ConfigError("Uploads are disabled: UPLOAD_PASSCODE is not set on the server.")
    return passcode


def upload_needs_passcode():
    """True if the page should show the passcode box."""
    return bool(os.environ.get("UPLOAD_PASSCODE", "").strip()
                or os.environ.get("UPLOAD_PASSCODE_REQUIRED") == "1")


def get_max_upload_bytes():
    return int(_number_env("MAX_UPLOAD_MB", 25, float, 1) * 1024 * 1024)
