import os
import threading
import unittest
from unittest.mock import patch

import config
from config import ConfigError
from exceptions import EmbeddingError
from services import embedding_service


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(config.get_max_upload_bytes(), 25 * 1024 * 1024)
            self.assertEqual(config.get_mistral_timeout_ms(), 60000)
            self.assertEqual(config.get_min_similarity_score(), 0)

    def test_invalid_numbers_give_a_clear_config_error(self):
        cases = [
            ("MAX_UPLOAD_MB", "lots", config.get_max_upload_bytes),
            ("MAX_UPLOAD_MB", "0", config.get_max_upload_bytes),
            ("MISTRAL_TIMEOUT_SECONDS", "-5", config.get_mistral_timeout_ms),
            ("MIN_SIMILARITY_SCORE", "1.5", config.get_min_similarity_score),
        ]
        for name, value, getter in cases:
            with self.subTest(name=name, value=value), patch.dict(os.environ, {name: value}):
                with self.assertRaises(ConfigError) as ctx:
                    getter()
                self.assertIn(name, str(ctx.exception))


class EmbeddingModelLoadingTests(unittest.TestCase):
    def tearDown(self):
        embedding_service._model = None

    def test_model_is_loaded_only_once_even_with_concurrent_first_requests(self):
        loads = []

        class SlowModel:
            def __init__(self, name):
                loads.append(name)
                threading.Event().wait(0.05)   # widen the race window

        import sys
        import types
        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = SlowModel
        embedding_service._model = None
        with patch.dict(sys.modules, {"sentence_transformers": fake}):
            threads = [threading.Thread(target=embedding_service.get_model) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(loads, [config.EMBEDDING_MODEL])

    def test_model_load_failure_becomes_embedding_error_503(self):
        import sys
        import types

        def fail(name):
            raise OSError("cannot reach huggingface.co")

        fake = types.ModuleType("sentence_transformers")
        fake.SentenceTransformer = fail
        embedding_service._model = None
        with patch.dict(sys.modules, {"sentence_transformers": fake}):
            with self.assertRaises(EmbeddingError) as ctx:
                embedding_service.get_model()
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertIsNone(embedding_service._model)   # a later request can retry


if __name__ == "__main__":
    unittest.main()
