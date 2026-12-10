"""SQLite case records and a rebuildable local Chroma retrieval index."""

from functools import lru_cache
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
from threading import RLock

import chromadb
from .evaluator import GROUNDING_POLICY, contains_status_claim


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def encode(texts):
    return encoder().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
    )


class Store:
    def __init__(self, path=None):
        configured_index = (
            os.getenv("CHROMA_PATH", "data/chroma") if path is None else None
        )
        path = path or os.environ.get("DATABASE_PATH", "data/support.sqlite")
        if str(path) == ":memory:":
            self.client = chromadb.EphemeralClient()
            collection = "cases-" + uuid4().hex
            database = ":memory:"
        else:
            root = Path(path)
            database = (
                root if root.suffix and not root.is_dir() else root / "cases.sqlite3"
            )
            database.parent.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(configured_index or database.with_suffix(".chroma"))
            )
            collection = "cases-minilm-l6-v2"
        self.lock = RLock()
        self.db = sqlite3.connect(database, timeout=60, check_same_thread=False)
        self.index = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tickets(id TEXT PRIMARY KEY, customer TEXT NOT NULL,
                    ticket TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS customer_history ON tickets(customer);
                CREATE TABLE IF NOT EXISTS evidence(id TEXT PRIMARY KEY, record TEXT NOT NULL,
                    held INTEGER NOT NULL, dirty INTEGER NOT NULL);
            """)
            db.execute(
                "CREATE TABLE IF NOT EXISTS index_versions(name TEXT PRIMARY KEY)"
            )
            if db.execute(
                "INSERT OR IGNORE INTO index_versions VALUES ('minilm-l6-v2')"
            ).rowcount:
                db.execute("UPDATE evidence SET dirty=1 WHERE held=0")
            legacy = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cases'"
            ).fetchone()
            if legacy:
                for i, c, t, status, payload in db.execute(
                    "SELECT id,customer,ticket,status,payload FROM cases"
                ):
                    added = db.execute(
                        "INSERT OR IGNORE INTO tickets VALUES(?,?,?,?,?)",
                        (i, c, json.dumps(t), status, payload),
                    ).rowcount
                    if added and status == "accepted":
                        result = json.loads(payload).get("result", {})
                        if result.get("answer"):
                            record = self.record(
                                i, dict(result, subject=t.partition("\n")[0], body=t)
                            )
                            db.execute(
                                "INSERT OR IGNORE INTO evidence VALUES(?,?,0,1)",
                                (i, json.dumps(record)),
                            )
        self.sync()

    @contextmanager
    def connection(self):
        with self.lock, self.db as db:
            yield db

    def sync(self):
        while True:
            with self.connection() as db:
                db.execute("BEGIN IMMEDIATE")
                rows = db.execute(
                    "SELECT id,record,held FROM evidence WHERE dirty=1 LIMIT 128"
                ).fetchall()
                if not rows:
                    return
                active = [(i, json.loads(r)) for i, r, h in rows if not h]
                hidden = [i for i, r, h in rows if h]
                if hidden:
                    self.index.delete(ids=hidden)
                if active:
                    self.index.upsert(
                        ids=[i for i, r in active],
                        embeddings=encode(
                            [r["subject"] + " " + r["body"] for _, r in active]
                        ),
                    )
                db.executemany(
                    "UPDATE evidence SET dirty=0 WHERE id=?", [(i,) for i, r, h in rows]
                )

    def open(self, id, customer, ticket):
        with self.connection() as db:
            db.execute(
                "INSERT OR IGNORE INTO tickets VALUES(?,?,?,'open','{}')",
                (id, customer, json.dumps(ticket)),
            )
        return self.get(id)

    @staticmethod
    def ticket(row):
        if row:
            i, c, t, s, p = row
            return dict(
                id=i, customer=c, ticket=json.loads(t), status=s, payload=json.loads(p)
            )

    def get(self, id):
        with self.connection() as db:
            return self.ticket(
                db.execute("SELECT * FROM tickets WHERE id=?", (id,)).fetchone()
            )

    def history(self, customer):
        with self.connection() as db:
            return [
                dict(id=i, ticket=json.loads(t), status=s)
                for i, t, s in db.execute(
                    "SELECT id,ticket,status FROM tickets WHERE customer=? ORDER BY rowid DESC",
                    (customer,),
                )
            ]

    def memory(self, customer):
        with self.connection() as db:
            return [
                json.loads(payload)
                for (payload,) in db.execute(
                    "SELECT payload FROM tickets WHERE customer=? AND status='accepted' ORDER BY rowid DESC",
                    (customer,),
                )
            ]

    def save(self, id, status, payload):
        if status == "accepted":
            raise ValueError("Use accept() for trusted answers")
        with self.connection() as db:
            if not db.execute(
                "UPDATE tickets SET status=?,payload=? WHERE id=? AND status!='accepted'",
                (status, json.dumps(payload), id),
            ).rowcount:
                raise ValueError("Missing or already accepted ticket")
        return self.get(id)

    @staticmethod
    def record(id, data):
        r = {
            k: str(data.get(k) or "")
            for k in ("subject", "body", "answer", "queue", "type", "priority")
        }
        tags = data.get("tags") or []
        r.update(
            case_id=str(id),
            tags=tags
            if isinstance(tags, list)
            else [s.strip() for s in tags.split(",")],
            score=1.0,
        )
        if not r["answer"].strip():
            raise ValueError("Trusted evidence requires an answer")
        return r

    def accept(self, id):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = self.ticket(
                db.execute("SELECT * FROM tickets WHERE id=?", (id,)).fetchone()
            )
            if not row:
                raise KeyError(id)
            if row["status"] != "accepted":
                if row["status"] not in ("proposed_resolution", "ready_for_review"):
                    raise ValueError("Case has not passed evaluation")
                ticket = row["ticket"]
                if isinstance(ticket, str):
                    ticket = dict(subject=ticket.partition("\n")[0], body=ticket)
                payload = row["payload"]
                result = payload.get("result", payload)
                evaluation = payload.get("evaluation", {})
                if (evaluation.get("passed") is not True or evaluation.get("policy") != GROUNDING_POLICY
                        or result.get("escalation", {}).get("required") is not False
                        or not result.get("evidence") or contains_status_claim(result)):
                    raise ValueError("Case has not passed evaluation")
                r = self.record(
                    id,
                    {
                        **ticket,
                        **result,
                        **result.get("classification", {}),
                        "answer": result.get("resolution")
                        or result.get("answer")
                        or payload.get("answer"),
                    },
                )
                db.execute("INSERT INTO evidence VALUES(?,?,0,1)", (id, json.dumps(r)))
                db.execute("UPDATE tickets SET status='accepted' WHERE id=?", (id,))
        self.sync()
        return self.get(id)

    def ingest(self, records, heldout=False):
        with self.connection() as db:
            for data in records:
                i = str(data["case_id"])
                r = self.record(i, data)
                db.execute(
                    """INSERT INTO evidence VALUES(?,?,?,1) ON CONFLICT(id) DO UPDATE SET
                    record=excluded.record, held=max(evidence.held,excluded.held), dirty=1""",
                    (i, json.dumps(r), int(heldout)),
                )
        self.sync()

    def _samples(self, n, held):
        with self.connection() as db:
            return [
                json.loads(r)
                for (r,) in db.execute(
                    "SELECT record FROM evidence WHERE held=? ORDER BY id LIMIT ?",
                    (held, max(0, n)),
                )
            ]

    def samples(self, n):
        return self._samples(n, 0)

    def heldout(self, n):
        return self._samples(n, 1)

    def search(self, query, k=5, **filters):
        def matches(r):
            return all(
                v in r[key] if key == "tags" else r.get(key) == v
                for key, v in filters.items()
            )

        count = self.index.count()
        if k <= 0 or not count:
            return []
        query_vector = encode([query])
        limit = min(count, max(k, 16))
        with self.connection() as db:
            while True:
                hits = self.index.query(
                    query_embeddings=query_vector,
                    n_results=limit,
                    include=["distances"],
                )
                result = []
                for i, d in zip(hits["ids"][0], hits["distances"][0]):
                    row = db.execute(
                        "SELECT record FROM evidence WHERE id=? AND held=0", (i,)
                    ).fetchone()
                    if row and matches(r := json.loads(row[0])):
                        result.append(dict(r, score=1 - d))
                        if len(result) == k:
                            return result
                if limit == count:
                    return result
                limit = min(count, limit * 2)

    def stats(self):
        with self.connection() as db:
            return dict(
                db.execute("""SELECT 'tickets',count(*) FROM tickets UNION ALL
                SELECT 'indexed',count(*) FROM evidence WHERE held=0 UNION ALL
                SELECT 'heldout',count(*) FROM evidence WHERE held=1""")
            )
