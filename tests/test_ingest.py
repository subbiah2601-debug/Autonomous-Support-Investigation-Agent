import unittest
from unittest.mock import patch

from scripts import ingest


class IngestionTests(unittest.TestCase):
    def test_default_dataset_limit_and_full(self):
        ticket = dict(
            language="en",
            subject="Refund",
            body="Duplicate charge",
            answer="Refund issued",
            type="Request",
            queue="Billing",
            priority="high",
            tag_1="billing",
            tag_8="refund",
        )
        rows = [dict(ticket, language="de"), ticket, dict(ticket, subject="Invoice")]
        for options, expected in [(["--limit", "1"], 1), ([], 2)]:
            with (
                self.subTest(options=options),
                patch.object(ingest, "load_dataset", return_value=rows) as load,
                patch.object(ingest, "Store") as constructor,
            ):
                store = constructor.return_value
                store.stats.return_value = {}
                ingest.main(["--heldout-fraction", "0", *options])
                load.assert_called_once_with(
                    "Tobi-Bueck/customer-support-tickets", split="train", streaming=True
                )
                records = store.ingest.call_args.args[0]
                self.assertEqual(len(records), expected)
                self.assertEqual(records[0]["tags"], ["billing", "refund"])
                self.assertEqual(records[0]["case_id"], "hf-train-1")
