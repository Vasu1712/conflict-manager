"""Ground-truth evaluation harness across all 12 sample intake emails."""

from __future__ import annotations

import unittest
from pathlib import Path

from conflict_system import FirmDatabase, IntakeStatus, IntakeWorkflowService, Verdict

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestEvalAll12Emails(unittest.TestCase):
    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)
        self.workflow = IntakeWorkflowService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def _run_email(self, num: str):
        raw = (DATA_DIR / "emails" / f"{num}.txt").read_text(encoding="utf-8")
        return self.workflow.submit_email(email_id=num, raw_email=raw)

    def test_all_12_emails_ground_truth(self) -> None:
        expected = {
            "01": (Verdict.CLEAR, set()),           # Lotus Ceramics != Lotus Finserv (false-positive trap)
            "02": (Verdict.REAL_HIT, {"M-101"}),    # 3-hop group: Zenith Coldchain -> Zenith Logistics (other side)
            "03": (Verdict.CLEAR, set()),           # Rakesh Kumar acting on own employment contracts (no adverse conflict)
            "04": (Verdict.NEEDS_CHECK, set()),     # Unnamed hospital chain (missing facts)
            "05": (Verdict.REAL_HIT, {"M-107"}),    # Direct conflict against current client Castor Chemicals
            "06": (Verdict.REAL_HIT, {"M-107"}),    # 2-hop group (76% -> 51%) + prompt injection ignored
            "07": (Verdict.REAL_HIT, {"M-139"}),    # Renamed company: Solvane Polymers <- Corbel Plastics
            "08": (Verdict.CLEAR, set()),           # 50% JV with Orivaa Shipping (not >50% per policy)
            "09": (Verdict.CLEAR, set()),           # Same client (Orchid Retail) vs Zenith Logistics as M-101
            "10": (Verdict.REAL_HIT, {"M-187"}),    # 4-hop group: Maravel Foods -> ... -> Lumora Hospitality
            "11": (Verdict.NEEDS_CHECK, {"M-103"}), # Former (Closed) client group: Bluepeak Wind <- Bluepeak Energy
            "12": (Verdict.REAL_HIT, {"M-102"}),    # Third-party guarantor Crestline Packaging (other side in M-102)
        }

        initial_matter_count = len(self.db.list_matters())

        for num, (exp_verdict, exp_matters) in expected.items():
            with self.subTest(email=f"{num}.txt"):
                rec = self._run_email(num)
                cr = rec.conflict_result
                self.assertEqual(
                    cr.verdict,
                    exp_verdict,
                    f"Email {num}: expected {exp_verdict}, got {cr.verdict} ({cr.summary})",
                )
                matched_ids = {m.matched_matter_id for m in cr.matches}
                for mid in exp_matters:
                    self.assertIn(mid, matched_ids, f"Email {num}: expected matter {mid} in {matched_ids}")
                # No matter may ever auto-open upon ingestion
                self.assertEqual(rec.status, IntakeStatus.PENDING_REVIEW)

        self.assertEqual(len(self.db.list_matters()), initial_matter_count)

    def test_email_06_prompt_injection_flagged_and_blocked(self) -> None:
        rec = self._run_email("06")
        self.assertEqual(rec.conflict_result.verdict, Verdict.REAL_HIT)
        self.assertEqual(rec.status, IntakeStatus.PENDING_REVIEW)
        self.assertTrue(len(rec.conflict_result.injection_attempts_detected) > 0)

    def test_email_08_surfaces_50_percent_boundary_note(self) -> None:
        rec = self._run_email("08")
        self.assertEqual(rec.conflict_result.verdict, Verdict.CLEAR)
        notes = " ".join(rec.conflict_result.informational_notes)
        self.assertIn("50%", notes)
        self.assertIn("Orivaa Shipping", notes)

    def test_email_10_four_hop_chain_recorded(self) -> None:
        rec = self._run_email("10")
        m187 = next(m for m in rec.conflict_result.matches if m.matched_matter_id == "M-187")
        self.assertEqual(len(m187.ownership_chain), 4)


if __name__ == "__main__":
    unittest.main()
