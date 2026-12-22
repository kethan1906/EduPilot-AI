import logging
import threading

from config import EMBEDDING_MODEL
from exceptions import EmbeddingError

logger = logging.getLogger("edupilot")

_model = None
_model_lock = threading.Lock()


def get_model():
    """Load the Sentence Transformer once (first use), then reuse it.

    The lock stops two simultaneous first requests (Flask serves requests in
    threads) from loading the ~130 MB model twice.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    _model = SentenceTransformer(EMBEDDING_MODEL)
                except Exception as exc:
                    logger.exception("Could not load embedding model %s", EMBEDDING_MODEL)
                    raise EmbeddingError(
                        "The embedding model could not be loaded. The first run needs "
                        "internet access to download it from Hugging Face."
                    ) from exc
    return _model


def embed_texts(texts):
    """Embed chunks and questions with the same model so vectors are comparable.

    Vectors are L2-normalised and returned as plain lists (BSON-storable).
    """
    if not texts:
        return []
    vectors = get_model().encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )
    if len(vectors) != len(texts):
        raise EmbeddingError("The embedding model returned an unexpected number of vectors.")
    return vectors.tolist()
