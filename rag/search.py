import hashlib
import os
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import sqlite_vec
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from rag.chunks import CORPUS, chunks

EMBED = "sentence-transformers/all-MiniLM-L6-v2"
RERANK = "Xenova/ms-marco-MiniLM-L-6-v2"
CACHE = os.getenv("RAG_MODEL_CACHE", ".cache/models")
DEFAULT_INDEX = Path("indexes/section.sqlite")


def connect(path):
    db = sqlite3.connect(path)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.row_factory = sqlite3.Row
    return db


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Models:
    def __init__(self):
        self.encoder = TextEmbedding(EMBED, cache_dir=CACHE, threads=2, local_files_only=os.getenv("HF_HUB_OFFLINE") == "1")
        self._ranker = None

    def rerank(self, question, passages):
        if self._ranker is None:
            self._ranker = TextCrossEncoder(RERANK, cache_dir=CACHE, threads=2, local_files_only=os.getenv("HF_HUB_OFFLINE") == "1")
        return list(self._ranker.rerank(question, passages))


def fingerprint(strategy):
    return hashlib.sha256(CORPUS.read_bytes() + f"|v1|{strategy}|{EMBED}".encode()).hexdigest()


def build(path, strategy, models):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    version = fingerprint(strategy)
    if path.exists():
        with closing(sqlite3.connect(path)) as old:
            if old.execute("SELECT value FROM metadata WHERE name='digest'").fetchone() == (version,):
                return
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".sqlite", delete=False) as f:
        temporary = Path(f.name)
    try:
        db = connect(temporary)
        try:
            db.executescript("""
                CREATE TABLE chunks(id TEXT UNIQUE, heading TEXT, position INTEGER, text TEXT, url TEXT);
                CREATE VIRTUAL TABLE vectors USING vec0(embedding float[384] distance_metric=cosine);
                CREATE TABLE metadata(name TEXT PRIMARY KEY, value TEXT);
            """)
            rows = list(chunks(strategy))
            embeddings = models.encoder.embed([r[1] + ": " + r[3] for r in rows])
            for row, vector in zip(rows, embeddings, strict=True):
                key = db.execute("INSERT INTO chunks VALUES (?,?,?,?,?)", row).lastrowid
                db.execute("INSERT INTO vectors(rowid, embedding) VALUES (?,?)",
                           (key, np.asarray(vector, dtype="float32").tobytes()))
            db.execute("INSERT INTO metadata VALUES ('digest',?)", (version,))
            db.commit()
        finally:
            db.close()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Search:
    def __init__(self, path, models):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Build the index first: {path}")
        self.db = connect(path)
        self.models = models
        self.rows = {r["rowid"]: dict(r) for r in self.db.execute("SELECT rowid,* FROM chunks ORDER BY rowid")}
        self.ids = list(self.rows)
        self.bm25 = BM25Okapi([tokens(self.passage(i)) for i in self.ids])

    def passage(self, i):
        return self.rows[i]["heading"] + ": " + self.rows[i]["text"]

    def search(self, question, mode="reranked", k=3):
        n = min(max(12, k), len(self.ids))
        if mode != "vector":
            scores = self.bm25.get_scores(tokens(question))
            lexical = [self.ids[i] for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]
        if mode != "bm25":
            query = next(iter(self.models.encoder.query_embed(question))).astype("float32").tobytes()
            dense = [r[0] for r in self.db.execute(
                "SELECT rowid FROM vectors WHERE embedding MATCH ? AND k=? ORDER BY distance", (query, n))]
        if mode in ("bm25", "vector"):
            ranked = lexical if mode == "bm25" else dense
        else:
            fused = {}
            for order in (lexical, dense):
                for rank, i in enumerate(order, 1):
                    fused[i] = fused.get(i, 0) + 1 / (60 + rank)
            ranked = sorted(fused, key=lambda i: (-fused[i], i))[:n]
            if mode == "reranked":
                scores = self.models.rerank(question, [self.passage(i) for i in ranked])
                ranked = [i for _, i in sorted(zip(scores, ranked), key=lambda x: -x[0])]
        return [self.rows[i] for i in ranked[:k]]
