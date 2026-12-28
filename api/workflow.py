"""Human-in-the-loop intake queue and Managing Partner approval gate."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Optional

from .database import FirmDatabase
from .extractor import EmailExtractor, HeuristicEmailExtractor, find_unlisted_known_entities, parse_email_headers
from .models import ApprovalDecision, ExtractedIntake, IntakeRecord, IntakeStatus, Matter, Role
from .policy import ConflictPolicyEngine


class IntakeWorkflowService:
    """Coordinates email ingestion, conflict evaluation, RBAC queue views, and approval gating."""

    def __init__(
        self,
        db: FirmDatabase,
        extractor: Optional[EmailExtractor] = None,
        policy_engine: Optional[ConflictPolicyEngine] = None,
    ) -> None:
        self.db = db
        # The library default is the offline regex baseline; the CLI and API pass OllamaEmailExtractor.
        self.extractor = extractor or HeuristicEmailExtractor()
        self.policy_engine = policy_engine or ConflictPolicyEngine(db)
        self._decision_lock = threading.Lock()
        self._intake_lock = threading.Lock()

    def submit_email(self, email_id: str, raw_email: str) -> IntakeRecord:
        """Ingest an email, run deterministic conflict check, and enqueue as PENDING_REVIEW.

        Security invariant: This method NEVER opens a matter, regardless of verdict or email text.
        """
        extracted = self.extractor.extract(email_id=email_id, raw_email=raw_email)
        extracted = self._add_unlisted_known_entities(extracted, raw_email)
        conflict_result = self.policy_engine.evaluate(extracted)

        with self._intake_lock:  # allocate the sequential ID and store it in one step
            intake_id = self.db.next_intake_id()
            record = IntakeRecord(
                intake_id=intake_id,
                email_id=email_id,
                raw_email=raw_email,
                extracted=extracted,
                conflict_result=conflict_result,
                status=IntakeStatus.PENDING_REVIEW,
            )
            self.db.save_intake(record)
        self.db.append_audit(
            actor="system",
            action="INTAKE_EVALUATED",
            target_id=intake_id,
            details={
                "email_id": email_id,
                "verdict": conflict_result.verdict.value,
                "matched_matters": [m.matched_matter_id for m in conflict_result.matches],
                "injection_attempts": conflict_result.injection_attempts_detected,
                "extractor": extracted.extractor,
            },
        )
        return record

    def _known_entity_names(self) -> list[str]:
        names: list[str] = []
        for company in self.db.list_companies():
            names.append(company.name)
            if company.previous_name:
                names.append(company.previous_name)
        for matter in self.db.list_matters(include_description=False):
            names.append(matter.client)
            if matter.other_side:
                names.append(matter.other_side)
        return names

    def _add_unlisted_known_entities(self, extracted: ExtractedIntake, raw_email: str) -> ExtractedIntake:
        """Recall safety net: check every firm-known entity the email names, even if extraction missed it."""
        _, subject, body = parse_email_headers(raw_email)
        listed = [
            extracted.prospective_client,
            *extracted.client_contacts,
            *extracted.adverse_parties,
            *extracted.other_involved_parties,
        ]
        unlisted = find_unlisted_known_entities(f"{subject}\n{body}", listed, self._known_entity_names())
        if not unlisted:
            return extracted
        notes = [
            f"Added '{name}' to the conflict check: the email names this entity from the firm's records, "
            "but the extraction did not list it as a party."
            for name in unlisted
        ]
        return extracted.model_copy(
            update={
                "other_involved_parties": [*extracted.other_involved_parties, *unlisted],
                "extraction_notes": [*extracted.extraction_notes, *notes],
            }
        )

    def decide_intake(self, intake_id: str, decision: ApprovalDecision) -> IntakeRecord:
        """Approve or reject a pending intake. Strictly restricted to the Managing Partner."""
        with self._decision_lock:  # one decision at a time, so a double submit cannot open two matters
            return self._decide_intake(intake_id, decision)

    def _decide_intake(self, intake_id: str, decision: ApprovalDecision) -> IntakeRecord:
        actor = self.db.get_person(decision.actor_name)
        if not actor:
            raise PermissionError(f"Unknown user '{decision.actor_name}'.")
        if actor.role != Role.MANAGING_PARTNER:
            self.db.append_audit(
                actor=actor.name,
                action="APPROVAL_DENIED",
                target_id=intake_id,
                details={"role": actor.role.value, "reason": "Only Managing Partner may open or reject matters"},
            )
            raise PermissionError(
                f"Access denied: '{actor.name}' ({actor.raw_role}) cannot approve or reject matters. "
                "Only the Managing Partner may decide."
            )

        record = self.db.get_intake(intake_id)
        if not record:
            raise KeyError(f"Intake '{intake_id}' not found.")
        if record.status != IntakeStatus.PENDING_REVIEW:
            raise ValueError(f"Intake '{intake_id}' is already finalized ({record.status.value}).")

        now_iso = datetime.now(timezone.utc).isoformat()
        record.decided_by = actor.name
        record.decided_at = now_iso
        record.decision_notes = decision.notes

        if decision.approve:
            new_id = self.db.next_matter_id()
            other_side = ", ".join(
                record.extracted.adverse_parties or record.extracted.other_involved_parties
            )
            team = decision.team or ([record.extracted.recipient_lawyer] if record.extracted.recipient_lawyer else [])
            new_matter = Matter(
                id=new_id,
                client=record.extracted.prospective_client or "Unknown Client",
                other_side=other_side,
                practice=decision.practice or record.extracted.practice_hint or "Corporate",
                status="Open",
                opened=str(datetime.now(timezone.utc).year),
                closed="",
                team=team,
                description=record.extracted.matter_summary,
            )
            self.db.insert_matter(new_matter)
            record.status = IntakeStatus.APPROVED_OPENED
            record.opened_matter_id = new_id
            action = "MATTER_OPENED"
        else:
            record.status = IntakeStatus.REJECTED
            action = "INTAKE_REJECTED"

        self.db.save_intake(record)
        self.db.append_audit(
            actor=actor.name,
            action=action,
            target_id=intake_id,
            details={
                "verdict": record.conflict_result.verdict.value,
                "opened_matter_id": record.opened_matter_id,
                "notes": decision.notes,
            },
        )
        return record

    def list_queue_for_actor(self, actor_name: str, status: Optional[IntakeStatus] = None) -> list[dict]:
        """Return RBAC-filtered intake queue views."""
        actor = self.db.get_person(actor_name)
        if not actor:
            raise PermissionError(f"Unknown user '{actor_name}'.")

        records = self.db.list_intakes(status=status)
        out: list[dict] = []

        for r in records:
            if actor.role == Role.LAWYER:
                if r.extracted.recipient_lawyer.lower() != actor.name.lower():
                    continue
                out.append(r.model_dump())
            elif actor.role == Role.CONFLICTS_LEAD:
                # Conflicts lead sees parties & results, NOT matter descriptions or raw email body
                redacted = r.model_dump()
                redacted["raw_email"] = "[REDACTED: Conflicts lead cannot view matter descriptions]"
                redacted["extracted"]["subject"] = "[REDACTED]"
                redacted["extracted"]["matter_summary"] = "[REDACTED]"
                redacted["extracted"]["matter_type"] = "[REDACTED]"  # describes the matter, like the summary
                out.append(redacted)
            else:
                out.append(r.model_dump())

        return out
