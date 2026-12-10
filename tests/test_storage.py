import tempfile
import unittest
from unittest.mock import patch

from app.storage import Store, encode
from app.evaluator import GROUNDING_POLICY


class StorageTests(unittest.TestCase):
    def test_trust_and_memory(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            store = Store(path)
            store.open("t", "alice", {"subject": "payment"})
            store.save("t", "draft", {"answer": "Check receipt"})
            self.assertEqual(store.search("payment"), [])
            self.assertEqual(store.memory("alice"), [])
            with self.assertRaises(ValueError):
                store.accept("t")
            store.save("t", "ready_for_review", {"answer": "Check receipt"})
            with self.assertRaises(ValueError):
                store.accept("t")
            payload = {"result": {"resolution": "Check receipt", "escalation": {"required": False},
                                  "evidence": [{"case_id": "old", "summary": "Receipt verification"}]},
                       "evaluation": {"passed": True, "policy": GROUNDING_POLICY}}
            store.save("t", "proposed_resolution", payload)
            store.accept("t")
            store.accept("t")
            reopened = Store(path)
            self.assertEqual(reopened.search("payment")[0]["case_id"], "t")
            self.assertEqual(reopened.memory("alice"), [payload])
            self.assertEqual(reopened.history("bob"), [])

    def test_holdout_and_filter(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            store = Store(path)
            records = [
                dict(case_id=i, subject=s, answer="ok", queue=s)
                for i, s in enumerate(["network", "billing", "login"])
            ]
            with patch('app.storage.encode', wraps=encode) as batch_encode:
                store.ingest(records)
                batch_encode.assert_called_once()
                self.assertEqual(len(batch_encode.call_args.args[0]), len(records))
            vectors = store.index.get(include=['embeddings'])['embeddings']
            self.assertEqual(vectors.shape, (len(records), 384))
            store.ingest(records[:1], heldout=True)
            store.ingest(records)
            self.assertEqual(store.search("login", 1)[0]["subject"], "login")
            self.assertEqual(
                store.search("login", 1, queue="billing")[0]["subject"], "billing"
            )
            self.assertEqual(store.search("network", queue="network"), [])
            self.assertEqual(store.heldout(1)[0]["case_id"], "0")
            self.assertEqual(store.heldout(1)[0].keys(), store.samples(1)[0].keys())
            self.assertEqual(store.stats(), dict(tickets=0, indexed=2, heldout=1))
