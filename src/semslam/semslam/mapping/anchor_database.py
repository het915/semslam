"""
Semantic anchor database using SQLite for metadata and FAISS for vector search.

Schema:
    anchors(id, x, y, theta, caption, timestamp, image_path)

Two FAISS indices (512-dim each, IndexFlatIP = cosine on L2-normalized vectors):
    - text_index:  CLIP text embeddings of Moondream2-generated captions
    - image_index: CLIP image embeddings of raw keyframe images

Usage:
    db = AnchorDatabase('/path/to/semantic_map.db')
    anchor_id = db.add_anchor(x, y, theta, caption, text_embed, image_embed, ts, img_path)
    results = db.search_by_text(query_embed, k=5)   # [(score, faiss_idx), ...]
    anchor = db.get_anchor(db.faiss_idx_to_db_id(faiss_idx))
    db.save()   # flush FAISS to disk
    db.close()  # save + close SQLite
"""

import os
import sqlite3
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss-cpu not installed. Install: pip install faiss-cpu")

EMBED_DIM = 512  # CLIP ViT-B/32 output dimension


@dataclass
class Anchor:
    id: int
    x: float
    y: float
    theta: float
    caption: str
    timestamp: float
    image_path: str


class AnchorDatabase:
    """
    Thread-safe semantic anchor storage.

    SQLite stores all metadata; FAISS stores floating-point embeddings for
    fast approximate nearest-neighbour search. FAISS indices are persisted to
    <db_path>_text.faiss and <db_path>_image.faiss alongside the SQLite file.

    IMPORTANT: FAISS internal indices (0-based) map 1-to-1 to SQLite insertion
    order. Call faiss_idx_to_db_id() to convert a FAISS result index to a
    stable SQLite anchor id.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

        if FAISS_AVAILABLE:
            self._text_index = faiss.IndexFlatIP(EMBED_DIM)
            self._image_index = faiss.IndexFlatIP(EMBED_DIM)
        else:
            self._text_index = None
            self._image_index = None

        self._load_faiss()

    # ── Schema ──────────────────────────────────────────────────────────────

    def _init_schema(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS anchors (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                x          REAL    NOT NULL,
                y          REAL    NOT NULL,
                theta      REAL    NOT NULL,
                caption    TEXT    NOT NULL,
                timestamp  REAL    NOT NULL,
                image_path TEXT    NOT NULL
            )
        """)
        self._conn.commit()

    # ── Persistence ─────────────────────────────────────────────────────────

    def _text_faiss_path(self) -> str:
        return self.db_path.replace('.db', '_text.faiss')

    def _image_faiss_path(self) -> str:
        return self.db_path.replace('.db', '_image.faiss')

    def _load_faiss(self):
        """Load FAISS indices from disk if they exist."""
        if not FAISS_AVAILABLE:
            return
        tp = self._text_faiss_path()
        ip = self._image_faiss_path()
        if os.path.exists(tp) and os.path.exists(ip):
            self._text_index = faiss.read_index(tp)
            self._image_index = faiss.read_index(ip)
            logger.info(f"Loaded FAISS indices: {self._text_index.ntotal} anchors")

    def save(self):
        """Flush FAISS indices to disk."""
        if not FAISS_AVAILABLE or self._text_index is None:
            return
        faiss.write_index(self._text_index, self._text_faiss_path())
        faiss.write_index(self._image_index, self._image_faiss_path())
        logger.debug(f"FAISS saved ({self._text_index.ntotal} anchors)")

    def close(self):
        """Save FAISS and close the SQLite connection."""
        self.save()
        self._conn.close()

    # ── Write ────────────────────────────────────────────────────────────────

    def add_anchor(
        self,
        x: float,
        y: float,
        theta: float,
        caption: str,
        text_embed: np.ndarray,   # (512,) float32, L2-normalized
        image_embed: np.ndarray,  # (512,) float32, L2-normalized
        timestamp: float,
        image_path: str,
    ) -> int:
        """
        Insert a new anchor. Returns the SQLite id of the new row.

        Both embed vectors must already be L2-normalised (unit norm) so that
        IndexFlatIP computes true cosine similarity.
        """
        cursor = self._conn.execute(
            "INSERT INTO anchors (x, y, theta, caption, timestamp, image_path)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (x, y, theta, caption, timestamp, image_path),
        )
        self._conn.commit()
        anchor_id = cursor.lastrowid

        if FAISS_AVAILABLE and self._text_index is not None:
            t = text_embed.astype(np.float32).reshape(1, EMBED_DIM)
            i = image_embed.astype(np.float32).reshape(1, EMBED_DIM)
            self._text_index.add(t)
            self._image_index.add(i)

        return anchor_id

    # ── Read ─────────────────────────────────────────────────────────────────

    def search_by_text(
        self, query_embed: np.ndarray, k: int = 5
    ) -> List[Tuple[float, int]]:
        """
        Search anchors by CLIP text embedding.
        Returns list of (score, faiss_idx) sorted by descending score.
        Convert faiss_idx to a stable anchor id via faiss_idx_to_db_id().
        """
        if not FAISS_AVAILABLE or self._text_index is None or self._text_index.ntotal == 0:
            return []
        q = query_embed.astype(np.float32).reshape(1, EMBED_DIM)
        k_clamped = min(k, self._text_index.ntotal)
        scores, indices = self._text_index.search(q, k_clamped)
        return list(zip(scores[0].tolist(), indices[0].tolist()))

    def search_by_image(
        self, query_embed: np.ndarray, k: int = 5
    ) -> List[Tuple[float, int]]:
        """
        Search anchors by CLIP image embedding.
        Returns list of (score, faiss_idx) sorted by descending score.
        """
        if not FAISS_AVAILABLE or self._image_index is None or self._image_index.ntotal == 0:
            return []
        q = query_embed.astype(np.float32).reshape(1, EMBED_DIM)
        k_clamped = min(k, self._image_index.ntotal)
        scores, indices = self._image_index.search(q, k_clamped)
        return list(zip(scores[0].tolist(), indices[0].tolist()))

    def faiss_idx_to_db_id(self, faiss_idx: int) -> Optional[int]:
        """
        Convert a FAISS result index (0-based insertion order) to a SQLite id.
        The mapping is stable as long as anchors are never deleted.
        """
        cursor = self._conn.execute(
            "SELECT id FROM anchors ORDER BY id LIMIT 1 OFFSET ?", (faiss_idx,)
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def get_anchor(self, anchor_id: int) -> Optional[Anchor]:
        cursor = self._conn.execute(
            "SELECT id, x, y, theta, caption, timestamp, image_path"
            " FROM anchors WHERE id = ?",
            (anchor_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return Anchor(
            id=row[0], x=row[1], y=row[2], theta=row[3],
            caption=row[4], timestamp=row[5], image_path=row[6],
        )

    def get_all_anchors(self) -> List[Anchor]:
        cursor = self._conn.execute(
            "SELECT id, x, y, theta, caption, timestamp, image_path"
            " FROM anchors ORDER BY id"
        )
        return [
            Anchor(id=r[0], x=r[1], y=r[2], theta=r[3],
                   caption=r[4], timestamp=r[5], image_path=r[6])
            for r in cursor.fetchall()
        ]

    def count(self) -> int:
        cursor = self._conn.execute("SELECT COUNT(*) FROM anchors")
        return cursor.fetchone()[0]
