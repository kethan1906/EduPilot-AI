"""MongoDB connection. The client is created lazily and cached."""
import threading

from config import get_collection_prefix, get_db_name, require_env
from exceptions import DatabaseUnavailable

_client = None
_client_lock = threading.Lock()


class Collections:
    """The app's three collections, with the optional COLLECTION_PREFIX applied."""

    def __init__(self, database, prefix=""):
        self.database = database
        self.documents = database[prefix + "documents"]
        self.chunks = database[prefix + "chunks"]
        self.queries = database[prefix + "queries"]


def get_db():
    """Return the application's collections, connecting on first use.

    Raises ConfigError if MONGODB_URI is missing and DatabaseUnavailable if
    the server cannot be reached. A failed attempt is not cached, so the next
    request tries again.
    """
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                uri = require_env("MONGODB_URI")
                from pymongo import MongoClient

                # tz_aware=True returns UTC datetimes with tzinfo, so isoformat()
                # in the API includes the offset.
                client = MongoClient(uri, serverSelectionTimeoutMS=5000, tz_aware=True)
                try:
                    client.admin.command("ping")
                except Exception as exc:
                    client.close()
                    raise DatabaseUnavailable(
                        "Could not connect to MongoDB. Check MONGODB_URI and Atlas network access."
                    ) from exc
                _client = client
    return Collections(_client[get_db_name()], get_collection_prefix())
