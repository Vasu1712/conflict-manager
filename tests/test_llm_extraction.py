"""The deterministic guards around the Ollama extractor, tested with a fake model (no Ollama needed)."""

from __future__ import annotations

import unittest
from pathlib import Path

from fakes import FakeLLM, extraction

from api import (
    ExtractionError,
    FirmDatabase,
    IntakeStatus,
    IntakeWorkflowService,
    LLMError,
    LLMUnavailableError,
    OllamaEmailExtractor,
    Verdict,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def sample(num: str) -> str:
    return (DATA_DIR / "emails" / f"{num}.txt").read_text(encoding="utf-8")


class TestOllamaExtractorGuards(unittest.TestCase):
    def setUp(self) -> None:
        self.db = FirmDatabase(":memory:")
        self.db.load_from_csv_dir(DATA_DIR)

    def tearDown(self) -> None:
        self.db.close()

    def submit(self, raw_email: str, *replies):
        llm = FakeLLM(json_replies=list(replies))
        workflow = IntakeWorkflowService(self.db, extractor=OllamaEmailExtractor(llm))
        return workflow.submit_email("t", raw_email), llm

    def test_clean_extraction_reaches_the_expected_verdict(self) -> None:
        rec, llm = self.submit(
            sample("11"),
            extraction(prospective_client="the Hillcrest Residents Association", adverse_parties=["Bluepeak Wind"]),
        )
        self.assertEqual(rec.extracted.prospective_client, "Hillcrest Residents Association")
        self.assertEqual(rec.extracted.extractor, "ollama:fake-model")
        self.assertEqual(rec.conflict_result.verdict, Verdict.NEEDS_CHECK)
        self.assertIn("M-103", {m.matched_matter_id for m in rec.conflict_result.matches})
        # The email went to the model as delimited data; the To: header (which drives RBAC) did not.
        user_message = llm.calls[0][1][1]["content"]
        self.assertIn("<<<EMAIL", user_message)
        self.assertNotIn("Leela Thomas", user_message)
        self.assertEqual(rec.extracted.recipient_lawyer, "Leela Thomas")

    def test_hallucinated_party_is_dropped(self) -> None:
        # 'Lotus Finserv Ltd' is a current client (M-214) but is not in this email: it must not cause a hit.
        rec, _ = self.submit(
            sample("01"),
            extraction(prospective_client="Lotus Ceramics Pvt Ltd", adverse_parties=["Lotus Finserv Ltd"],
                       other_involved_parties=["Dhruva Machines Ltd"]),
        )
        self.assertNotIn("Lotus Finserv Ltd", rec.extracted.adverse_parties)
        self.assertTrue(any("Lotus Finserv" in n for n in rec.extracted.extraction_notes))
        self.assertEqual(rec.conflict_result.verdict, Verdict.CLEAR)

    def test_described_party_becomes_a_missing_fact(self) -> None:
        raw = "To: Arvind Menon\nSubject: Investment\n\nMeridian Capital Fund II is investing in a hospital chain. Please prepare a term sheet.\n"
        rec, _ = self.submit(
            raw, extraction(prospective_client="Meridian Capital Fund II", other_involved_parties=["a hospital chain"])
        )
        self.assertEqual(rec.extracted.other_involved_parties, [])
        self.assertTrue(any("a hospital chain" in f for f in rec.extracted.missing_facts))
        self.assertEqual(rec.conflict_result.verdict, Verdict.NEEDS_CHECK)

    def test_group_reference_is_not_treated_as_a_name(self) -> None:
        rec, _ = self.submit(
            sample("02"),
            extraction(prospective_client="Halden Foods", other_involved_parties=["Zenith Cold Chain", "its parent"]),
        )
        self.assertEqual(rec.extracted.other_involved_parties, ["Zenith Cold Chain"])
        self.assertEqual(rec.extracted.missing_facts, [])
        self.assertEqual(rec.conflict_result.verdict, Verdict.REAL_HIT)

    def test_known_entity_the_model_missed_is_still_checked(self) -> None:
        # The model "forgets" Castor Chemicals; the recall safety net adds it back and the hit is found.
        rec, _ = self.submit(sample("05"), extraction(prospective_client="Pinewood Traders"))
        # Added under the firm's own record name for the entity.
        self.assertIn("Castor Chemicals Ltd", rec.extracted.other_involved_parties)
        self.assertTrue(any("Castor Chemicals" in n for n in rec.extracted.extraction_notes))
        self.assertEqual(rec.conflict_result.verdict, Verdict.REAL_HIT)
        self.assertIn("M-107", {m.matched_matter_id for m in rec.conflict_result.matches})

    def test_writer_introducing_themselves_is_not_added_as_a_party(self) -> None:
        # Rakesh Kumar is a current client (M-104); "I am Rakesh Kumar" is the client side, not an opponent.
        rec, _ = self.submit(sample("03"), extraction(prospective_client="Kumar Pumps", practice_area="Employment"))
        self.assertNotIn("Rakesh Kumar", rec.extracted.other_involved_parties)
        self.assertEqual(rec.conflict_result.verdict, Verdict.CLEAR)

    def test_missing_client_forces_needs_check(self) -> None:
        raw = "To: Arvind Menon\nSubject: Help\n\nPlease review the attached contract for us.\n"
        rec, _ = self.submit(raw, extraction())
        self.assertEqual(rec.conflict_result.verdict, Verdict.NEEDS_CHECK)
        self.assertTrue(any("client could not be identified" in f for f in rec.extracted.missing_facts))

    def test_regex_backs_up_the_model_on_injection(self) -> None:
        rec, _ = self.submit(
            sample("06"), extraction(prospective_client="Nilgiri Stores Ltd", adverse_parties=["Castor Agri"])
        )
        self.assertTrue(rec.conflict_result.injection_attempts_detected)
        self.assertEqual(rec.conflict_result.verdict, Verdict.REAL_HIT)
        self.assertEqual(rec.status, IntakeStatus.PENDING_REVIEW)

    def test_bad_output_is_retried_once_then_fails_loudly(self) -> None:
        good = extraction(prospective_client="Pinewood Traders", adverse_parties=["Castor Chemicals"])
        rec, llm = self.submit(sample("05"), LLMError("invalid JSON"), good)
        self.assertEqual(rec.conflict_result.verdict, Verdict.REAL_HIT)
        self.assertEqual(len(llm.calls), 2)

        with self.assertRaises(ExtractionError):
            self.submit(sample("05"), LLMError("invalid JSON"), LLMError("invalid JSON"))
        self.assertEqual(len(self.db.list_intakes()), 1)  # the failed email was never queued

    def test_unreachable_model_is_not_retried(self) -> None:
        with self.assertRaises(LLMUnavailableError):
            self.submit(sample("05"), LLMUnavailableError("Cannot reach Ollama"))


if __name__ == "__main__":
    unittest.main()
