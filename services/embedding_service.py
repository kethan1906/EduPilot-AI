"""Text -> vectors with BAAI/bge-small-en-v1.5, using ONNX Runtime instead of PyTorch.

The model is a compressed (int8) copy of the same network. It needs roughly a
quarter of the memory, so the app fits a free 512 MB server.
"""
import logging
import threading

import numpy as np

from config import (
    EMBEDDING_CACHE_DIR, EMBEDDING_MAX_TOKENS, EMBEDDING_MODEL, EMBEDDING_ONNX_FILE,
    EMBEDDING_ONNX_REPO, EMBEDDING_ONNX_REVISION,
)
from exceptions import EmbeddingError

logger = logging.getLogger("edupilot")

_model = None
_model_lock = threading.Lock()


def download_model():
    """Return local paths of the tokenizer and model, downloading them if missing."""
    from huggingface_hub import hf_hub_download

    return tuple(
        hf_hub_download(
            EMBEDDING_ONNX_REPO, filename,
            revision=EMBEDDING_ONNX_REVISION, cache_dir=EMBEDDING_CACHE_DIR,
        )
        for filename in ("tokenizer.json", EMBEDDING_ONNX_FILE)
    )


class OnnxEmbedder:
    """Produces the same kind of vectors as SentenceTransformer(EMBEDDING_MODEL):
    text cut at 512 tokens, [CLS] pooling, L2-normalised, 384 numbers."""

    def __init__(self, tokenizer_path, model_path):
        import onnxruntime
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(EMBEDDING_MAX_TOKENS)

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False  # return memory between runs
        options.enable_mem_pattern = False
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {item.name for item in self._session.get_inputs()}
        self._run_lock = threading.Lock()

    def encode(self, texts):
        # One text at a time: slower than batches, but memory use stays flat.
        return np.stack([self._encode_one(text) for text in texts])

    def _encode_one(self, text):
        encoding = self._tokenizer.encode(text)
        length = sum(encoding.attention_mask)  # ignore padding, if the tokenizer adds any
        feed = {
            "input_ids": encoding.ids,
            "attention_mask": encoding.attention_mask,
            "token_type_ids": encoding.type_ids,
        }
        feed = {
            name: np.array([values[:length]], dtype=np.int64)
            for name, values in feed.items() if name in self._inputs
        }
        with self._run_lock:
            hidden = self._session.run(None, feed)[0]
        vector = hidden[0, 0]  # the [CLS] token, as bge-small-en-v1.5 expects
        return vector / max(float(np.linalg.norm(vector)), 1e-12)


def get_model():
    """Load the embedding model once (first use), then reuse it.

    The lock stops two simultaneous first requests (Flask serves requests in
    threads) from loading the model twice.
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    _model = OnnxEmbedder(*download_model())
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
    vectors = get_model().encode(texts)
    if len(vectors) != len(texts):
        raise EmbeddingError("The embedding model returned an unexpected number of vectors.")
    return vectors.tolist()
