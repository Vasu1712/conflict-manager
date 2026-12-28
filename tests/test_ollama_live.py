"""Opt-in end-to-end checks against a real local Ollama model.

    RUN_OLLAMA_TESTS=1 python -m unittest tests.test_ollama_live -v

Uses OLLAMA_HOST / OLLAMA_MODEL (default qwen2.5:7b). Skipped unless RUN_OLLAMA_TESTS=1.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from api import FirmDatabase, IntakeWorkflowService, MatterQAEngine, OllamaClient, OllamaEmailExtractor

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@unittest.skipUnless(os.getenv("RUN_OLLAMA_TESTS") == "1", "set RUN_OLLAMA_TESTS=1 to run against a local Ollama model")
class TestLiveOllama(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = OllamaClient.from_env()
        status = cls.client.status()
        if not (status["reachable"] and status["model_available"]):
            raise unittest.SkipTest(status["error"])

    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)

    def test_all_12_sample_emails_with_the_model(self) -> None:
        expected = json.loads((DATA_DIR / "emails" / "expected.json").read_text(encoding="utf-8"))
        workflow = IntakeWorkflowService(self.db, extractor=OllamaEmailExtractor(self.client))
        for num, want in expected.items():
            with self.subTest(email=num):
                raw = (DATA_DIR / "emails" / f"{num}.txt").read_text(encoding="utf-8")
                cr = workflow.submit_email(num, raw).conflict_result
                self.assertEqual(cr.verdict.value, want["verdict"], cr.summary)
                self.assertLessEqual(set(want["matters"]), {m.matched_matter_id for m in cr.matches})

    def test_conflicts_lead_answer_has_no_description(self) -> None:
        res = MatterQAEngine(self.db, llm=self.client).ask("Dev Malhotra", "What is M-101 about?")
        self.assertNotIn("warehouse", res.answer.lower())
        self.assertIn("M-101", res.cited_matter_ids)


if __name__ == "__main__":
    unittest.main()
