import os
import unittest
from unittest.mock import MagicMock, patch

from app import create_app
from config import ConfigError, get_collection_prefix
from db.mongo import Collections
from services import rag_service

ANSWER = {"answer": "A", "sources": []}


class PrivateHistoryTests(unittest.TestCase):
    def test_each_browser_gets_its_own_history(self):
        app = create_app()
        with patch.dict(os.environ, {"PRIVATE_HISTORY": "1"}), \
             patch("routes.api.answer_question", return_value=ANSWER) as ask, \
             patch("routes.api.list_queries", return_value=[]) as history:
            first, second = app.test_client(), app.test_client()
            for client in (first, second):
                client.get("/api/queries")
                client.post("/api/query", json={"question": "Q?"})
                client.get("/api/queries")
        asked = [call.args[1] for call in ask.call_args_list]
        listed = [call.args[1] for call in history.call_args_list]
        self.assertNotEqual(asked[0], asked[1])
        self.assertEqual(listed, [asked[0], asked[0], asked[1], asked[1]])

    def test_a_forged_cookie_is_replaced(self):
        client = create_app().test_client()
        client.set_cookie("edupilot_visitor", "None")
        with patch.dict(os.environ, {"PRIVATE_HISTORY": "1"}), \
             patch("routes.api.list_queries", return_value=[]) as history:
            response = client.get("/api/queries", headers={"X-Forwarded-Proto": "https"})
        self.assertRegex(history.call_args.args[1], r"^[0-9a-f]{32}$")
        cookie = response.headers["Set-Cookie"]
        for flag in ("HttpOnly", "Secure", "SameSite=Lax"):
            self.assertIn(flag, cookie)

    def test_history_is_filtered_in_the_database(self):
        db = MagicMock()
        with patch.object(rag_service, "get_db", return_value=db):
            rag_service.list_queries(5, "abc")
            rag_service.list_queries(5)
        self.assertEqual([c.args[0] for c in db.queries.find.call_args_list],
                         [{"visitor_id": "abc"}, {}])


class CollectionPrefixTests(unittest.TestCase):
    def test_prefix_selects_separate_collections(self):
        names = {n: n for n in ("documents", "chunks", "queries",
                                "demo_documents", "demo_chunks", "demo_queries")}
        self.assertEqual(Collections(names).chunks, "chunks")
        self.assertEqual(Collections(names, "demo_").chunks, "demo_chunks")

    def test_invalid_prefix_is_rejected(self):
        with patch.dict(os.environ, {"COLLECTION_PREFIX": "bad.$name"}):
            with self.assertRaises(ConfigError):
                get_collection_prefix()


if __name__ == "__main__":
    unittest.main()
