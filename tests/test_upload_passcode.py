import io
import os
import unittest
from unittest.mock import patch

from app import create_app

RESULT = {"document_id": "1", "filename": "p.pdf", "chunk_count": 3}


def _env(**values):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("UPLOAD_PASSCODE")}
    return patch.dict(os.environ, {**clean, **values}, clear=True)


@patch("routes.api.ingest_document", return_value=RESULT)
class UploadPasscodeTests(unittest.TestCase):
    def upload(self, passcode=None):
        data = {"file": (io.BytesIO(b"%PDF"), "p.pdf")}
        if passcode is not None:
            data["passcode"] = passcode
        return create_app().test_client().post(
            "/api/documents", data=data, content_type="multipart/form-data")

    def test_wrong_or_missing_passcode_is_401_and_nothing_is_ingested(self, ingest):
        with _env(UPLOAD_PASSCODE="right-code"):
            for given in (None, "", "wrong", "right-cod", "पासकोड"):
                with self.subTest(given=given):
                    self.assertEqual(self.upload(given).status_code, 401)
        ingest.assert_not_called()

    def test_correct_passcode_uploads(self, ingest):
        with _env(UPLOAD_PASSCODE="right-code"):
            self.assertEqual(self.upload("right-code").status_code, 201)
        ingest.assert_called_once()

    def test_required_but_not_configured_blocks_uploads(self, ingest):
        with _env(UPLOAD_PASSCODE_REQUIRED="1"):
            self.assertEqual(self.upload("anything").status_code, 503)
        ingest.assert_not_called()

    @patch("routes.api.answer_question", return_value={"answer": "A", "sources": []})
    def test_questions_need_no_passcode(self, _answer, _ingest):
        with _env(UPLOAD_PASSCODE="right-code"):
            r = create_app().test_client().post("/api/query", json={"question": "Q?"})
        self.assertEqual(r.status_code, 200)

    def test_page_shows_the_box_only_when_needed_and_never_the_code(self, _):
        with _env():
            self.assertNotIn(b"passcodeInput", create_app().test_client().get("/").data)
        with _env(UPLOAD_PASSCODE="right-code"):
            page = create_app().test_client().get("/").data
        self.assertIn(b"passcodeInput", page)
        self.assertNotIn(b"right-code", page)


if __name__ == "__main__":
    unittest.main()
