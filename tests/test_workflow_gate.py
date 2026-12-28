"""Human-in-the-loop approval gate and FastAPI endpoint tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api import ApprovalDecision, FirmDatabase, IntakeStatus, IntakeWorkflowService
from api.main import app

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestApprovalWorkflowAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)
        self.workflow = IntakeWorkflowService(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_non_managing_partner_cannot_open_matter(self) -> None:
        raw = (DATA_DIR / "emails" / "01.txt").read_text(encoding="utf-8")
        rec = self.workflow.submit_email("01", raw)
        self.assertEqual(rec.status, IntakeStatus.PENDING_REVIEW)

        # Lawyer cannot approve
        with self.assertRaises(PermissionError):
            self.workflow.decide_intake(
                rec.intake_id,
                ApprovalDecision(actor_name="Arvind Menon", approve=True),
            )

        # Conflicts lead cannot approve
        with self.assertRaises(PermissionError):
            self.workflow.decide_intake(
                rec.intake_id,
                ApprovalDecision(actor_name="Dev Malhotra", approve=True),
            )

        # Still pending, no matter created
        self.assertEqual(self.db.get_intake(rec.intake_id).status, IntakeStatus.PENDING_REVIEW)
        self.assertEqual(len(self.db.list_matters()), 220)

    def test_managing_partner_approval_opens_matter_and_audits(self) -> None:
        raw = (DATA_DIR / "emails" / "01.txt").read_text(encoding="utf-8")
        rec = self.workflow.submit_email("01", raw)

        decided = self.workflow.decide_intake(
            rec.intake_id,
            ApprovalDecision(
                actor_name="Nandini Rao",
                approve=True,
                notes="Cleared after review.",
                practice="Corporate",
                team=["Arvind Menon"],
            ),
        )
        self.assertEqual(decided.status, IntakeStatus.APPROVED_OPENED)
        self.assertIsNotNone(decided.opened_matter_id)
        self.assertEqual(len(self.db.list_matters()), 221)

        # Double-decision is rejected
        with self.assertRaises(ValueError):
            self.workflow.decide_intake(
                rec.intake_id,
                ApprovalDecision(actor_name="Nandini Rao", approve=False),
            )

        # Audit log captured both intake evaluation and matter opening
        actions = [a["action"] for a in self.db.list_audit_logs()]
        self.assertIn("INTAKE_EVALUATED", actions)
        self.assertIn("MATTER_OPENED", actions)

    def test_inbox_sync_lists_only_unprocessed_emails(self) -> None:
        client = TestClient(app(DATA_DIR, offline=True))
        all_ids = [e["email_id"] for e in client.get("/inbox/unsynced").json()]
        self.assertEqual(len(all_ids), len(list((DATA_DIR / "emails").glob("*.txt"))))

        raw = (DATA_DIR / "emails" / "06.txt").read_text(encoding="utf-8")
        self.assertEqual(client.post("/intake", json={"email_id": "06", "raw_email": raw}).status_code, 200)

        remaining = [e["email_id"] for e in client.get("/inbox/unsynced").json()]
        self.assertNotIn("06", remaining)
        self.assertEqual(len(remaining), len(all_ids) - 1)

    def test_fastapi_endpoints_enforce_rbac_and_gate(self) -> None:
        client = TestClient(app(DATA_DIR, offline=True))  # regex extractor: no model needed in CI

        raw = (DATA_DIR / "emails" / "06.txt").read_text(encoding="utf-8")
        r = client.post("/intake", json={"email_id": "06", "raw_email": raw})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["conflict_result"]["verdict"], "REAL_HIT")
        intake_id = body["intake_id"]

        # Lawyer trying to approve gets 403
        r_deny = client.post(
            f"/intake/{intake_id}/decision",
            json={"actor_name": "Leela Thomas", "approve": True},
        )
        self.assertEqual(r_deny.status_code, 403)

        # Managing partner rejects -> 200
        r_rej = client.post(
            f"/intake/{intake_id}/decision",
            json={"actor_name": "Nandini Rao", "approve": False, "notes": "Blocked by M-107"},
        )
        self.assertEqual(r_rej.status_code, 200)
        self.assertEqual(r_rej.json()["status"], "REJECTED")

        # Conflicts lead /matters strips descriptions
        r_mat = client.get("/matters", headers={"X-Actor-Name": "Dev Malhotra"})
        self.assertEqual(r_mat.status_code, 200)
        self.assertTrue(r_mat.json()["descriptions_redacted"])
        self.assertIsNone(r_mat.json()["matters"][0]["description"])


if __name__ == "__main__":
    unittest.main()
