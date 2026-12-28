"""The API shares one SQLite connection across FastAPI's worker threads; access must be serialized."""

from __future__ import annotations

import threading
import unittest
from pathlib import Path

from api import FirmDatabase

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestSharedConnectionUnderThreads(unittest.TestCase):
    def test_concurrent_reads_and_writes_do_not_corrupt_rows(self) -> None:
        db = FirmDatabase(":memory:")
        db.load_from_csv_dir(DATA_DIR)
        errors: list[str] = []

        def worker() -> None:
            try:
                for _ in range(100):
                    self.assertEqual(len(db.list_matters(include_description=False)), 220)
                    db.list_people()
                    db.list_intakes()
                    db.append_audit("test", "PING", "none", {})
            except Exception as exc:  # collected and asserted below
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(db.list_audit_logs()), 800)
        db.close()


if __name__ == "__main__":
    unittest.main()
