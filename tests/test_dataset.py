import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.evaluation.dataset import DatasetError, load_items


FIXTURES = Path(__file__).parent / "fixtures"


class DatasetSelectionTest(TestCase):
    def test_requested_ids_are_returned_in_requested_order(self) -> None:
        original = json.loads(
            (FIXTURES / "studybench.jsonl").read_text(encoding="utf-8")
        )
        first = {**original, "id": "first"}
        second = {**original, "id": "second"}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                "\n".join(json.dumps(row) for row in (first, second)) + "\n",
                encoding="utf-8",
            )
            items = load_items(path, item_ids=("second", "first"))
        self.assertEqual([item.id for item in items], ["second", "first"])

    def test_missing_requested_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(DatasetError, "not found: missing"):
            load_items(
                FIXTURES / "studybench.jsonl",
                item_ids=("fixture-1", "missing"),
            )

    def test_duplicate_requested_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(DatasetError, "must be unique"):
            load_items(
                FIXTURES / "studybench.jsonl",
                item_ids=("fixture-1", "fixture-1"),
            )
