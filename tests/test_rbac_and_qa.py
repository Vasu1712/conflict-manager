"""RBAC enforcement and zero-leakage tests for Matter Q&A and intake queue."""

from __future__ import annotations

import unittest
from pathlib import Path

from conflict_system import FirmDatabase, IntakeWorkflowService, MatterQAEngine, Role

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestRBACAndQA(unittest.TestCase):
    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)
        self.qa = MatterQAEngine(self.db)
        self.workflow = IntakeWorkflowService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_managing_partner_sees_all_matters_with_descriptions(self) -> None:
        actor, matters, redacted = self.qa.get_visible_matters("Nandini Rao")
        self.assertEqual(actor.role, Role.MANAGING_PARTNER)
        self.assertFalse(redacted)
        self.assertEqual(len(matters), 220)
        self.assertTrue(all(m.description is not None for m in matters))

    def test_conflicts_lead_never_receives_descriptions(self) -> None:
        actor, matters, redacted = self.qa.get_visible_matters("Dev Malhotra")
        self.assertEqual(actor.role, Role.CONFLICTS_LEAD)
        self.assertTrue(redacted)
        self.assertEqual(len(matters), 220)
        # Hard invariant: description must be None on every single Matter object
        self.assertTrue(all(m.description is None for m in matters))

        # Asking explicitly for a matter description must not leak the actual description text
        res = self.qa.ask("Dev Malhotra", "What is the description of M-101?")
        self.assertTrue(res.descriptions_redacted)
        self.assertNotIn("warehouse charges", res.answer.lower())
        self.assertIn("Orchid Retail", res.answer)

    def test_lawyer_sees_only_own_matters(self) -> None:
        actor, matters, redacted = self.qa.get_visible_matters("Arvind Menon")
        self.assertEqual(actor.role, Role.LAWYER)
        self.assertFalse(redacted)
        self.assertGreater(len(matters), 0)
        self.assertLess(len(matters), 220)
        for m in matters:
            self.assertIn("Arvind Menon", m.team)

        # M-101 belongs to Leela Thomas & Farah Khan — Arvind Menon must not see it
        res = self.qa.ask("Arvind Menon", "Tell me about M-101")
        self.assertNotIn("M-101", res.cited_matter_ids)
        self.assertNotIn("Orchid Retail", res.answer)

        # M-102 belongs to Arvind Menon & Karan Sethi — Arvind Menon should see it
        res2 = self.qa.ask("Arvind Menon", "Tell me about M-102")
        self.assertIn("M-102", res2.cited_matter_ids)
        self.assertIn("Halden Foods", res2.answer)

    def test_conflicts_lead_queue_redacts_raw_email_and_summary(self) -> None:
        raw = (DATA_DIR / "emails" / "05.txt").read_text(encoding="utf-8")
        self.workflow.submit_email("05", raw)
        queue = self.workflow.list_queue_for_actor("Dev Malhotra")
        self.assertEqual(len(queue), 1)
        self.assertIn("REDACTED", queue[0]["raw_email"])
        self.assertEqual(queue[0]["extracted"]["matter_summary"], "[REDACTED]")
        self.assertEqual(queue[0]["conflict_result"]["verdict"], "REAL_HIT")


if __name__ == "__main__":
    unittest.main()
