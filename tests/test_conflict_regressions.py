"""Regression tests for two ways a real conflict could slip through.

1. "(P) Ltd" (the Indian short form of "Pvt Ltd") was not treated as a legal suffix, so
   "Barorpur Holdings (P) Ltd" did not resolve to "Barorpur Holdings Pvt Ltd". Its ownership group,
   which includes current client Dorumpur Glass (M-219), was never reached: REAL_HIT became NEEDS_CHECK.
2. The conflict check ran once, when the email arrived. If a matter was opened for the adverse party
   while the intake waited, approving it opened a new matter on the stale CLEAR verdict.
"""

from __future__ import annotations

import csv
import re
import unittest
from collections import defaultdict
from pathlib import Path

from fastapi.testclient import TestClient

from api import (
    ApprovalDecision,
    ConflictPolicyEngine,
    ExtractedIntake,
    FirmDatabase,
    IntakeStatus,
    IntakeWorkflowService,
    StaleVerdictError,
    Verdict,
)
from api.graph import compact_key
from api.main import app

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MANAGING_PARTNER = "Nandini Rao"


def intake(email_id: str, client: str, adverse: list[str]) -> ExtractedIntake:
    return ExtractedIntake(
        email_id=email_id,
        recipient_lawyer="Arvind Menon",
        prospective_client=client,
        adverse_parties=adverse,
        matter_summary=f"{client} against {', '.join(adverse)}",
        extractor="stub",
    )


class StubExtractor:
    """Returns a fixed extraction per email_id, so the tests control exactly which parties are checked."""

    def __init__(self, by_email_id: dict[str, ExtractedIntake]) -> None:
        self.by_email_id = by_email_id

    def extract(self, email_id: str, raw_email: str) -> ExtractedIntake:
        return self.by_email_id[email_id].model_copy(deep=True)


# A new client (unknown to the firm) and a second client who wants to act against it.
NEW_CLIENT = "Novaquill Robotics Pvt Ltd"
STUBS = {
    "A": intake("A", NEW_CLIENT, ["Some Landlord"]),
    "B": intake("B", "Brightway Traders", [NEW_CLIENT]),
}
RAW = {
    "A": "To: Arvind Menon\nSubject: Lease\n\nWe are Novaquill Robotics Pvt Ltd and need help with a lease dispute.\n",
    "B": "To: Arvind Menon\nSubject: Claim\n\nBrightway Traders wants to sue Novaquill Robotics Pvt Ltd.\n",
}


class TestPrivateLimitedShortForm(unittest.TestCase):
    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)
        self.engine = ConflictPolicyEngine(self.db)

    def tearDown(self) -> None:
        self.db.close()

    def test_p_ltd_is_the_same_suffix_as_pvt_ltd(self) -> None:
        variants = [
            "Barorpur Holdings Pvt Ltd",
            "Barorpur Holdings (P) Ltd",
            "Barorpur Holdings (P) Limited",
            "Barorpur Holdings Pvt. Ltd.",
            "Barorpur Holdings Pvt Limited",
            "Barorpur Holdings Private Limited",
            "BARORPUR HOLDINGS (P) LTD",
        ]
        self.assertEqual({compact_key(v) for v in variants}, {"barorpurholdings"})

    def test_suffix_change_does_not_merge_different_companies(self) -> None:
        self.assertNotEqual(compact_key("Lotus Ceramics Pvt Ltd"), compact_key("Lotus Finserv Ltd"))
        self.assertNotEqual(compact_key("Barorpur Holdings P"), compact_key("Barorpur Holdings"))  # no "Ltd": a name

    def test_p_ltd_spelling_reaches_the_group_conflict(self) -> None:
        for spelling in ("Barorpur Holdings Pvt Ltd", "Barorpur Holdings (P) Ltd"):
            with self.subTest(spelling=spelling):
                result = self.engine.evaluate(intake("t", "Halden Foods Ltd", [spelling]))
                self.assertEqual(result.verdict, Verdict.REAL_HIT, result.summary)
                hits = {m.matched_matter_id for m in result.matches if m.severity == Verdict.REAL_HIT}
                self.assertIn("M-219", hits)  # current client Dorumpur Glass, in Barorpur's >50% group

    def test_every_spelling_of_a_company_in_the_data_resolves_to_one_key(self) -> None:
        """Guard against the next unhandled suffix: names equal apart from suffix, case and punctuation
        must share a compact key. (All 13 splits found before the fix were "(P) Ltd".)"""
        names: set[str] = set()
        sources = {
            "matters.csv": ("client", "other_side"),
            "companies.csv": ("name", "previous_name"),
            "ownership.csv": ("parent", "company"),
        }
        for filename, columns in sources.items():
            with (DATA_DIR / filename).open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    for column in columns:
                        names.update(n.strip() for n in (row[column] or "").split(";") if n.strip())

        def loose(name: str) -> str:
            text = re.sub(r"[^a-z0-9 ]", " ", name.lower())
            text = re.sub(r"\b(p|pvt|private|ltd|limited|llp|llc|inc|plc|corp|corporation)\b", " ", text)
            return re.sub(r"\s+", "", text)

        groups: dict[str, set[str]] = defaultdict(set)
        for name in names:
            groups[loose(name)].add(name)
        split = {k: sorted(v) for k, v in groups.items() if len({compact_key(n) for n in v}) > 1}
        self.assertEqual(split, {}, "Same company, different keys")


class TestRecheckBeforeApproval(unittest.TestCase):
    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)
        self.workflow = IntakeWorkflowService(self.db, extractor=StubExtractor(STUBS))

    def tearDown(self) -> None:
        self.db.close()

    def approve(self, intake_id: str, notes: str = "") -> object:
        return self.workflow.decide_intake(intake_id, ApprovalDecision(actor_name=MANAGING_PARTNER, approve=True, notes=notes))

    def queue_both_then_open_a(self):
        a = self.workflow.submit_email("A", RAW["A"])
        b = self.workflow.submit_email("B", RAW["B"])
        self.assertEqual(b.conflict_result.verdict, Verdict.CLEAR)  # the new client is not a client yet
        self.approve(a.intake_id)  # now it is: an open matter for Novaquill
        return a, b

    def test_approval_is_refused_when_a_conflict_appeared_while_waiting(self) -> None:
        _, b = self.queue_both_then_open_a()
        matters_before = len(self.db.list_matters())

        with self.assertRaises(StaleVerdictError) as ctx:
            self.approve(b.intake_id)
        self.assertIn("CLEAR → REAL_HIT", str(ctx.exception))

        stored = self.db.get_intake(b.intake_id)
        self.assertEqual(stored.status, IntakeStatus.PENDING_REVIEW)
        self.assertIsNone(stored.opened_matter_id)
        self.assertIsNone(stored.decided_by)
        self.assertEqual(stored.conflict_result.verdict, Verdict.REAL_HIT)  # the approver now sees the hit
        self.assertEqual(len(self.db.list_matters()), matters_before)  # nothing opened

        changed = [e for e in self.db.list_audit_logs() if e["action"] == "VERDICT_CHANGED"]
        self.assertEqual(len(changed), 1)
        self.assertEqual(changed[0]["target_id"], b.intake_id)

    def test_approving_again_after_seeing_the_new_verdict_is_a_deliberate_decision(self) -> None:
        _, b = self.queue_both_then_open_a()
        with self.assertRaises(StaleVerdictError):
            self.approve(b.intake_id)
        record = self.approve(b.intake_id, notes="Reviewed the new conflict; informed consent obtained.")
        self.assertEqual(record.status, IntakeStatus.APPROVED_OPENED)
        self.assertEqual(record.conflict_result.verdict, Verdict.REAL_HIT)  # opened knowing the verdict

    def test_unchanged_verdict_approves_on_the_first_attempt(self) -> None:
        a = self.workflow.submit_email("A", RAW["A"])
        record = self.approve(a.intake_id)
        self.assertEqual(record.status, IntakeStatus.APPROVED_OPENED)
        self.assertFalse([e for e in self.db.list_audit_logs() if e["action"] == "VERDICT_CHANGED"])

    def test_declining_never_needs_a_recheck(self) -> None:
        _, b = self.queue_both_then_open_a()
        record = self.workflow.decide_intake(b.intake_id, ApprovalDecision(actor_name=MANAGING_PARTNER, approve=False))
        self.assertEqual(record.status, IntakeStatus.REJECTED)

    def test_api_returns_409_with_the_new_verdict(self) -> None:
        client = TestClient(app(DATA_DIR, offline=True))
        client.app.state.services.workflow.extractor = StubExtractor(STUBS)
        ids = {}
        for email_id in ("A", "B"):
            r = client.post("/intake", json={"email_id": email_id, "raw_email": RAW[email_id]})
            self.assertEqual(r.status_code, 200, r.text)
            ids[email_id] = r.json()["intake_id"]

        decide = lambda i: client.post(f"/intake/{i}/decision", json={"actor_name": MANAGING_PARTNER, "approve": True})
        self.assertEqual(decide(ids["A"]).status_code, 200)
        r = decide(ids["B"])
        self.assertEqual(r.status_code, 409, r.text)
        self.assertIn("REAL_HIT", r.json()["detail"])

        queue = client.get("/queue", headers={"X-Actor-Name": MANAGING_PARTNER}).json()
        b = next(q for q in queue if q["intake_id"] == ids["B"])
        self.assertEqual(b["status"], "PENDING_REVIEW")
        self.assertEqual(b["conflict_result"]["verdict"], "REAL_HIT")


if __name__ == "__main__":
    unittest.main()
