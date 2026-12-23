"""Download the embedding model and check that it works (run while building the server).

Usage (from the project root):  python scripts/download_model.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from config import EMBEDDING_DIMENSIONS  # noqa: E402
from services.embedding_service import embed_texts  # noqa: E402


def main():
    question, related, unrelated = np.array(embed_texts([
        "How do plants make food?",
        "Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar.",
        "The central bank raised interest rates to slow inflation.",
    ]))
    if question.shape != (EMBEDDING_DIMENSIONS,):
        raise SystemExit(f"Unexpected vector size {question.shape}")
    good, bad = float(question @ related), float(question @ unrelated)
    print(f"Embedding model ready. Related text {good:.3f}, unrelated text {bad:.3f}")
    if good <= bad:
        raise SystemExit("Embedding check failed: related text should score higher.")


if __name__ == "__main__":
    main()
