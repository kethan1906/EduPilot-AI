"""OnnxEmbedder with a real tokenizer; only the neural network itself is faked."""
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from config import EMBEDDING_MAX_TOKENS
from services.embedding_service import OnnxEmbedder


class _Input:
    def __init__(self, name):
        self.name = name


class _FakeSession:
    def __init__(self, *_args, **_kwargs):
        self.lengths = []

    def get_inputs(self):
        return [_Input("input_ids"), _Input("attention_mask")]   # no token_type_ids

    def run(self, _outputs, feed):
        assert set(feed) == {"input_ids", "attention_mask"}
        length = feed["input_ids"].shape[1]
        self.lengths.append(length)
        hidden = np.ones((1, length, 2), dtype=np.float32)
        hidden[0, 0] = [3.0, 4.0]                                # the first ([CLS]) position
        return [hidden]


class OnnxEmbedderTests(unittest.TestCase):
    def test_uses_first_token_normalises_and_truncates_long_text(self):
        tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "tokenizer.json")
            tokenizer.save(path)
            with patch("onnxruntime.InferenceSession", _FakeSession):
                embedder = OnnxEmbedder(path, "unused.onnx")
        vectors = embedder.encode(["word word", "word " * 2000])
        np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.6, 0.8]], rtol=1e-6)
        self.assertEqual(embedder._session.lengths, [2, EMBEDDING_MAX_TOKENS])


if __name__ == "__main__":
    unittest.main()
