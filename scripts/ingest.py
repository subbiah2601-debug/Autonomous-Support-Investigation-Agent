"""Import trusted English support tickets, reserving a stable evaluation split."""

import argparse
import csv
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.storage import Store


def dataset_rows():
    rows = load_dataset(
        "Tobi-Bueck/customer-support-tickets", split="train", streaming=True
    )
    for index, row in enumerate(rows):
        if row["language"] != "en" or not (row["answer"] or "").strip():
            continue
        record = {
            key: row[key]
            for key in ("subject", "body", "answer", "type", "queue", "priority")
        }
        record["case_id"] = f"hf-train-{index}"
        record["tags"] = [
            tag.strip()
            for n in range(1, 9)
            if (tag := row.get(f"tag_{n}")) and tag.strip()
        ]
        yield record


def file_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(stream)
        else:
            yield from (json.loads(line) for line in stream if line.strip())


def main(argv=None):
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="Optional local CSV or JSONL instead of Hugging Face",
    )
    parser.add_argument(
        "--limit", type=int, help="Maximum eligible tickets, including held-out tickets"
    )
    parser.add_argument("--store")
    parser.add_argument("--heldout-fraction", type=float, default=0.1)
    args = parser.parse_args(argv)
    if not 0 <= args.heldout_fraction <= 1:
        parser.error("heldout fraction must be between zero and one")
    if args.limit is not None and args.limit < 0:
        parser.error("limit must be nonnegative")
    store = Store(args.store)
    rows = islice(file_rows(args.input) if args.input else dataset_rows(), args.limit)
    while batch := list(islice(rows, 256)):
        groups = [[], []]
        for row in batch:
            digest = hashlib.sha256(str(row["case_id"]).encode()).digest()
            held = int.from_bytes(digest[:8], "big") / 2**64 < args.heldout_fraction
            groups[held].append(row)
        for held, records in enumerate(groups):
            if records:
                store.ingest(records, heldout=bool(held))
    print(json.dumps(store.stats()))


if __name__ == "__main__":
    main()
