import io
import unittest
from unittest.mock import patch

from config import ConfigError
from exceptions import DocumentError, DuplicateDocumentError, IngestionError
from services import document_service
from tests.fakes import FakeDB


class FakeUpload:
    def __init__(self, filename, data=b"%PDF-1.4 fake bytes"):
        self.filename = filename
        self._data = data

    def read(self):
        return self._data


def run_ingest(db, pages=None, embed=None, filename="paper.pdf", data=b"%PDF-1.4 fake bytes"):
    embed = embed or (lambda texts: [[0.1, 0.2]] * len(texts))
    with patch.object(document_service, "get_db", return_value=db), \
         patch.object(document_service, "extract_pdf_pages", return_value=pages), \
         patch.object(document_service, "embed_texts", side_effect=embed):
        return document_service.ingest_document(FakeUpload(filename, data))


class IngestTests(unittest.TestCase):
    def test_successful_ingestion_stores_chunks_with_page_and_embedding(self):
        db = FakeDB()
        words = " ".join(f"w{i}" for i in range(500))   # 450 + overlap -> 2 chunks on page 1
        pages = [{"page": 1, "text": words}, {"page": 3, "text": "short page text"}]
        result = run_ingest(db, pages=pages)

        self.assertEqual(result["chunk_count"], 3)
        self.assertEqual(result["filename"], "paper.pdf")
        doc = db.documents.docs[0]
        self.assertEqual(doc["status"], "ready")
        self.assertEqual(doc["chunk_count"], 3)
        self.assertEqual(result["document_id"], str(doc["_id"]))

        stored = db.chunks.docs
        self.assertEqual([c["page"] for c in stored], [1, 1, 3])
        self.assertEqual([c["chunk_index"] for c in stored], [0, 1, 0])
        self.assertTrue(all(c["document_id"] == doc["_id"] and c["embedding"] for c in stored))

    def test_text_is_cleaned_before_chunking(self):
        db = FakeDB()
        run_ingest(db, pages=[{"page": 1, "text": "line one\n\nline   two"}])
        self.assertEqual(db.chunks.docs[0]["text"], "line one line two")

    def test_filename_path_components_are_stripped(self):
        db = FakeDB()
        result = run_ingest(db, pages=[{"page": 1, "text": "x y"}], filename="../../etc/p.pdf")
        self.assertEqual(result["filename"], "p.pdf")

    def test_pdf_without_text_marks_document_failed(self):
        db = FakeDB()
        with self.assertRaises(DocumentError):
            run_ingest(db, pages=[])
        self.assertEqual(db.documents.docs[0]["status"], "failed")
        self.assertEqual(db.chunks.docs, [])

    def test_embedding_failure_marks_failed_and_wraps_error(self):
        db = FakeDB()
        def broken(_):
            raise RuntimeError("model unavailable")
        with self.assertRaises(IngestionError) as ctx:
            run_ingest(db, pages=[{"page": 1, "text": "some text"}], embed=broken)
        self.assertEqual(db.documents.docs[0]["status"], "failed")
        # Full reason is kept server-side, but not sent to the client.
        self.assertIn("model unavailable", db.documents.docs[0]["error"])
        self.assertNotIn("model unavailable", str(ctx.exception))

    def test_empty_upload_is_rejected_before_anything_is_stored(self):
        db = FakeDB()
        with self.assertRaises(DocumentError) as ctx:
            run_ingest(db, pages=[{"page": 1, "text": "x"}], data=b"")
        self.assertIn("empty", str(ctx.exception))
        self.assertEqual(db.documents.docs, [])

    def test_same_pdf_uploaded_twice_is_rejected_as_duplicate(self):
        db = FakeDB()
        pages = [{"page": 1, "text": "duplicate me"}]
        run_ingest(db, pages=pages, filename="first.pdf", data=b"%PDF same bytes")
        with self.assertRaises(DuplicateDocumentError) as ctx:
            run_ingest(db, pages=pages, filename="copy.pdf", data=b"%PDF same bytes")
        self.assertIn("first.pdf", str(ctx.exception))
        self.assertEqual(len(db.documents.docs), 1)
        self.assertEqual(len(db.chunks.docs), 1)

    def test_failed_earlier_upload_does_not_block_a_retry(self):
        db = FakeDB()
        with self.assertRaises(DocumentError):
            run_ingest(db, pages=[], data=b"%PDF retry bytes")
        result = run_ingest(db, pages=[{"page": 1, "text": "now it works"}], data=b"%PDF retry bytes")
        self.assertEqual(result["chunk_count"], 1)

    def test_different_pdfs_are_both_indexed(self):
        db = FakeDB()
        run_ingest(db, pages=[{"page": 1, "text": "a"}], data=b"%PDF one")
        run_ingest(db, pages=[{"page": 1, "text": "b"}], data=b"%PDF two")
        self.assertEqual([d["status"] for d in db.documents.docs], ["ready", "ready"])

    def test_database_write_failure_cleans_up_chunks(self):
        db = FakeDB(fail_insert_many=True)
        with self.assertRaises(IngestionError):
            run_ingest(db, pages=[{"page": 1, "text": "some text"}])
        self.assertEqual(db.chunks.docs, [])
        self.assertEqual(db.documents.docs[0]["status"], "failed")

    def test_missing_mongodb_uri_raises_config_error(self):
        import os
        from db import mongo
        mongo._client = None
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigError) as ctx:
                mongo.get_db()
        self.assertIn("MONGODB_URI", str(ctx.exception))


try:
    import pymupdf
    from reportlab.pdfgen import canvas
    HAVE_PDF_LIBS = True
except ImportError:
    pymupdf = None
    HAVE_PDF_LIBS = False


@unittest.skipUnless(HAVE_PDF_LIBS, "needs PyMuPDF and reportlab (pip install -r requirements-dev.txt)")
class RealPdfExtractionTests(unittest.TestCase):
    def _make_pdf(self, page_texts):
        buf = io.BytesIO()
        c = canvas.Canvas(buf)
        for text in page_texts:
            if text:
                c.drawString(72, 720, text)
            c.showPage()
        c.save()
        buf.seek(0)
        return buf

    def test_extracts_text_with_one_indexed_pages_and_skips_blank_pages(self):
        from utils.pdf_utils import extract_pdf_pages
        pages = extract_pdf_pages(self._make_pdf(["First page", "", "Third page"]))
        self.assertEqual([p["page"] for p in pages], [1, 3])
        self.assertIn("First page", pages[0]["text"])

    def test_corrupt_pdf_raises_document_error(self):
        from utils.pdf_utils import extract_pdf_pages
        with self.assertRaises(DocumentError):
            extract_pdf_pages(io.BytesIO(b"this is not a pdf"))

    def test_password_protected_pdf_raises_document_error(self):
        from utils.pdf_utils import extract_pdf_pages
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "secret")
        data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
        with self.assertRaises(DocumentError) as ctx:
            extract_pdf_pages(io.BytesIO(data))
        self.assertIn("password", str(ctx.exception))

    def test_real_pdf_flows_through_cleaning_and_chunking(self):
        """Real PyMuPDF extraction feeding the real chunker (only the DB and model are fake)."""
        from tests.fakes import FakeDB
        db = FakeDB()
        pdf = self._make_pdf(["Transformers use self attention.", "", "Results on page three."])
        upload = type("Upload", (), {"filename": "paper.pdf", "read": lambda self: pdf.getvalue()})()
        with patch.object(document_service, "get_db", return_value=db), \
             patch.object(document_service, "embed_texts", side_effect=lambda t: [[0.1]] * len(t)):
            result = document_service.ingest_document(upload)
        self.assertEqual(result["chunk_count"], 2)
        self.assertEqual([c["page"] for c in db.chunks.docs], [1, 3])
        self.assertEqual(db.chunks.docs[0]["text"], "Transformers use self attention.")


if __name__ == "__main__":
    unittest.main()
