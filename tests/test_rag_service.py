import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from config import ConfigError
from exceptions import LLMBusyError, LLMError, LLMTimeoutError, RetrievalError
from services import rag_service
from tests.fakes import FakeDB

CHUNKS = [
    {"_id": "c1", "filename": "a.pdf", "page": 2, "text": "Alpha text.", "score": 0.91},
    {"_id": "c2", "filename": "b.pdf", "page": 7, "text": "Beta text.", "score": 0.84},
]


class FakeLLM:
    def __init__(self, reply="The answer.", fail=False):
        self.calls = []
        self.reply, self.fail = reply, fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._complete))

    def _complete(self, model, messages, **kwargs):
        if self.fail:
            raise self.fail if isinstance(self.fail, Exception) else RuntimeError("429 rate limited")
        self.calls.append({"model": model, "messages": messages, **kwargs})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class RetrievalTests(unittest.TestCase):
    def test_question_is_embedded_and_vector_search_pipeline_built(self):
        db = FakeDB(aggregate_result=CHUNKS)
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "embed_texts", return_value=[[0.5, 0.5]]) as embed:
            results = rag_service.retrieve_chunks("what is alpha?")
        embed.assert_called_once_with(["what is alpha?"])
        stage = db.chunks.last_pipeline[0]["$vectorSearch"]
        self.assertEqual(stage["index"], "chunk_vector_index")
        self.assertEqual(stage["path"], "embedding")
        self.assertEqual(stage["queryVector"], [0.5, 0.5])
        self.assertEqual((stage["numCandidates"], stage["limit"]), (50, 5))
        self.assertEqual(db.chunks.last_pipeline[1]["$project"]["score"], {"$meta": "vectorSearchScore"})
        self.assertEqual(results, CHUNKS)

    def test_vector_search_failure_becomes_retrieval_error(self):
        db = FakeDB()
        db.chunks.aggregate = lambda p: (_ for _ in ()).throw(RuntimeError("index not found"))
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "embed_texts", return_value=[[0.1]]):
            with self.assertRaises(RetrievalError) as ctx:
                rag_service.retrieve_chunks("q")
        self.assertIn("chunk_vector_index", str(ctx.exception))


class ExcerptTests(unittest.TestCase):
    def test_long_chunk_text_is_shortened_on_a_word_boundary(self):
        text = " ".join(["word"] * 200)
        excerpt = rag_service._excerpt(text)
        self.assertLessEqual(len(excerpt), 304)
        self.assertTrue(excerpt.endswith(" ..."))
        self.assertNotIn("wor ...", excerpt)


class ContextTests(unittest.TestCase):
    def test_context_labels_each_chunk_with_source_file_and_page(self):
        ctx = rag_service.build_context(CHUNKS)
        self.assertIn("[Source 1 | a.pdf | page 2]\nAlpha text.", ctx)
        self.assertIn("[Source 2 | b.pdf | page 7]\nBeta text.", ctx)
        self.assertLess(ctx.index("Source 1"), ctx.index("Source 2"))


class GenerationTests(unittest.TestCase):
    def test_prompt_is_grounded_and_contains_context_and_question(self):
        llm = FakeLLM()
        with patch.object(rag_service, "get_llm_client", return_value=llm):
            answer = rag_service.generate_answer("What is alpha?", "CTX-BLOCK")
        self.assertEqual(answer, "The answer.")
        system, user = llm.calls[0]["messages"]
        self.assertEqual(system["role"], "system")
        self.assertIn("Answer only using the supplied research context", system["content"])
        self.assertIn("Do not invent facts", system["content"])
        self.assertIn("CTX-BLOCK", user["content"])
        self.assertIn("What is alpha?", user["content"])

    def test_llm_api_failure_becomes_llm_error(self):
        with patch.object(rag_service, "get_llm_client", return_value=FakeLLM(fail=True)):
            with self.assertRaises(LLMError) as ctx:
                rag_service.generate_answer("q", "c")
        self.assertNotIn("429", str(ctx.exception))   # upstream details stay in the log

    def test_low_temperature_is_requested(self):
        llm = FakeLLM()
        with patch.object(rag_service, "get_llm_client", return_value=llm):
            rag_service.generate_answer("q", "c")
        self.assertEqual(llm.calls[0]["temperature"], 0.2)

    def test_prompt_asks_for_source_citations(self):
        self.assertIn("[Source N]", rag_service.SYSTEM_PROMPT)

    def test_llm_timeout_becomes_timeout_error_504(self):
        import groq
        import httpx
        request = httpx.Request("POST", "https://api.groq.com")
        llm = FakeLLM(fail=groq.APITimeoutError(request=request))
        with patch.object(rag_service, "get_llm_client", return_value=llm):
            with self.assertRaises(LLMTimeoutError) as ctx:
                rag_service.generate_answer("q", "c")
        self.assertEqual(ctx.exception.status_code, 504)

    def test_client_is_created_once_with_a_timeout(self):
        created = []

        def fake_groq(**kwargs):
            created.append(kwargs)
            return object()

        rag_service._llm_client = None
        try:
            with patch("groq.Groq", fake_groq), \
                 patch.dict(os.environ, {"GROQ_API_KEY": "test-key", "GROQ_TIMEOUT_SECONDS": "12"}):
                first = rag_service.get_llm_client()
                second = rag_service.get_llm_client()
        finally:
            rag_service._llm_client = None
        self.assertIs(first, second)
        self.assertEqual(created, [{"api_key": "test-key", "timeout": 12.0, "max_retries": 0}])


class TidyAnswerTests(unittest.TestCase):
    def test_markdown_and_odd_citations_become_plain_text(self):
        raw = "## Title\n* **Lack of skill** \u2013 text\u3010Source\u202f1\u3011.\n* two \u3010Source 2\u3011"
        self.assertEqual(rag_service.tidy_answer(raw),
                         "Title\n- Lack of skill \u2013 text [Source 1].\n- two [Source 2]")

    def test_ordinary_text_and_maths_are_unchanged(self):
        for text in ("Uses 450 words [Source 1].", "2 * 3 * 4 = 24", "a**2 + b**2", "- item"):
            self.assertEqual(rag_service.tidy_answer(text), text)


class RateLimitTests(unittest.TestCase):
    def _error(self, status, text):
        import groq
        import httpx
        response = httpx.Response(status, request=httpx.Request("POST", "https://api.groq.com"))
        cls = groq.RateLimitError if status == 429 else groq.APIStatusError
        return cls(text, response=response, body=None)

    def _message(self, error):
        with patch.object(rag_service, "get_llm_client", return_value=FakeLLM(fail=error)):
            with self.assertRaises(LLMBusyError) as ctx:
                rag_service.generate_answer("q", "c")
        self.assertEqual(ctx.exception.status_code, 429)
        return str(ctx.exception)

    def test_free_plan_limits_give_clear_messages_without_upstream_details(self):
        minute = self._message(self._error(429, "Limit reached for org_123 on tokens per minute (TPM)"))
        self.assertIn("wait a minute", minute)
        self.assertNotIn("org_123", minute)
        self.assertIn("today", self._message(self._error(429, "requests per day (RPD): Limit 100")))
        self.assertIn("more specific", self._message(self._error(413, "Request too large")))

    def test_reasoning_options_are_only_sent_to_gpt_oss(self):
        for model, expected in (("openai/gpt-oss-120b", True), ("qwen/qwen3.8-27b", False)):
            llm = FakeLLM()
            with patch.object(rag_service, "get_llm_client", return_value=llm), \
                 patch.dict(os.environ, {"GROQ_MODEL": model}):
                rag_service.generate_answer("q", "c")
            self.assertEqual("reasoning_effort" in llm.calls[0], expected)


class MalformedResponseTests(unittest.TestCase):
    def test_plain_string_content_is_returned(self):
        self.assertEqual(rag_service.extract_answer_text(completion("  Answer. ")), "Answer.")

    def test_text_chunks_are_joined_and_reasoning_chunks_ignored(self):
        content = [
            {"type": "thinking", "thinking": "hidden reasoning"},
            {"type": "text", "text": "Part one. "},
            SimpleNamespace(type="text", text="Part two."),
        ]
        self.assertEqual(rag_service.extract_answer_text(completion(content)), "Part one. Part two.")

    def test_empty_missing_or_malformed_content_raises(self):
        bad_responses = [
            completion(None),
            completion("   "),
            completion([]),
            completion([{"type": "thinking", "thinking": "only reasoning"}]),
            SimpleNamespace(choices=[]),
            SimpleNamespace(),
            None,
        ]
        for response in bad_responses:
            with self.subTest(response=response):
                with self.assertRaises(LLMError):
                    rag_service.extract_answer_text(response)

    def test_empty_llm_reply_is_not_logged_as_an_answer(self):
        db = FakeDB()
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "retrieve_chunks", return_value=CHUNKS), \
             patch.object(rag_service, "get_llm_client", return_value=FakeLLM(reply="")):
            with self.assertRaises(LLMError):
                rag_service.answer_question("q")
        self.assertEqual(db.queries.docs, [])


class SimilarityThresholdTests(unittest.TestCase):
    def _retrieve(self, threshold):
        db = FakeDB(aggregate_result=CHUNKS)
        env = {"MIN_SIMILARITY_SCORE": threshold} if threshold is not None else {}
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "embed_texts", return_value=[[0.5]]), \
             patch.dict(os.environ, env):
            return rag_service.retrieve_chunks("q")

    def test_default_keeps_every_chunk(self):
        os.environ.pop("MIN_SIMILARITY_SCORE", None)
        self.assertEqual(len(self._retrieve(None)), 2)

    def test_chunks_below_threshold_are_dropped(self):
        self.assertEqual([c["_id"] for c in self._retrieve("0.85")], ["c1"])

    def test_nothing_above_threshold_means_no_llm_call(self):
        db = FakeDB(aggregate_result=CHUNKS)
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "embed_texts", return_value=[[0.5]]), \
             patch.object(rag_service, "generate_answer") as gen, \
             patch.dict(os.environ, {"MIN_SIMILARITY_SCORE": "0.99"}):
            result = rag_service.answer_question("unrelated question")
        gen.assert_not_called()
        self.assertEqual(result["answer"], rag_service.NO_ANSWER)

    def test_missing_api_key_raises_config_error(self):
        rag_service._llm_client = None
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigError) as ctx:
                rag_service.get_llm_client()
        self.assertIn("GROQ_API_KEY", str(ctx.exception))


class AnswerQuestionTests(unittest.TestCase):
    def test_full_flow_retrieves_then_generates_logs_and_returns_sources(self):
        db = FakeDB()
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "retrieve_chunks", return_value=CHUNKS), \
             patch.object(rag_service, "generate_answer", return_value="Grounded.") as gen:
            result = rag_service.answer_question("q?")
        question, context = gen.call_args.args
        self.assertEqual(question, "q?")
        self.assertIn("Alpha text.", context)
        self.assertEqual(result["answer"], "Grounded.")
        self.assertEqual(
            result["sources"][0],
            {"filename": "a.pdf", "page": 2, "score": 0.91, "excerpt": "Alpha text."},
        )
        logged = db.queries.docs[0]
        self.assertEqual(logged["question"], "q?")
        self.assertEqual(logged["retrieved_chunks"][0], {"chunk_id": "c1", "score": 0.91})
        self.assertIn("created_at", logged)

    def test_no_retrieval_skips_llm_and_returns_fixed_answer(self):
        db = FakeDB()
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "retrieve_chunks", return_value=[]), \
             patch.object(rag_service, "generate_answer") as gen:
            result = rag_service.answer_question("anything")
        gen.assert_not_called()
        self.assertEqual(result, {"answer": "I could not find relevant information.", "sources": []})
        self.assertEqual(db.queries.docs[0]["retrieved_chunks"], [])

    def test_llm_failure_is_not_logged_as_a_successful_query(self):
        db = FakeDB()
        with patch.object(rag_service, "get_db", return_value=db), \
             patch.object(rag_service, "retrieve_chunks", return_value=CHUNKS), \
             patch.object(rag_service, "generate_answer", side_effect=LLMError("down")):
            with self.assertRaises(LLMError):
                rag_service.answer_question("q")
        self.assertEqual(db.queries.docs, [])


if __name__ == "__main__":
    unittest.main()
