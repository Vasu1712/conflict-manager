"""Domain models and schemas for the conflict-checking and matter-intake system."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class Role(str, Enum):
    MANAGING_PARTNER = "managing_partner"
    CONFLICTS_LEAD = "conflicts_lead"
    LAWYER = "lawyer"


class Verdict(str, Enum):
    REAL_HIT = "REAL_HIT"
    NEEDS_CHECK = "NEEDS_CHECK"
    CLEAR = "CLEAR"


class IntakeStatus(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED_OPENED = "APPROVED_OPENED"
    REJECTED = "REJECTED"


class Person(BaseModel):
    name: str
    raw_role: str
    role: Role


class Company(BaseModel):
    name: str
    previous_name: Optional[str] = None


class OwnershipEdge(BaseModel):
    parent: str
    company: str
    percent_owned: float


class Matter(BaseModel):
    id: str
    client: str
    other_side: str = ""
    practice: str = ""
    status: str = "Open"
    opened: str = ""
    closed: str = ""
    team: list[str] = Field(default_factory=list)
    description: Optional[str] = None


class OwnershipHop(BaseModel):
    from_entity: str
    relation: Literal["owns", "owned_by", "renamed_from", "renamed_to"]
    percent_owned: Optional[float] = None
    to_entity: str

    def format_short(self) -> str:
        if self.relation == "owns":
            return f"{self.from_entity} --({self.percent_owned:g}% owns)--> {self.to_entity}"
        if self.relation == "owned_by":
            return f"{self.from_entity} <--({self.percent_owned:g}% owned by)-- {self.to_entity}"
        if self.relation == "renamed_from":
            return f"{self.from_entity} (formerly {self.to_entity})"
        return f"{self.from_entity} (now {self.to_entity})"


class ExtractedParty(BaseModel):
    name: str
    party_role: Literal["prospective_client", "adverse_party", "other_involved"]


class ExtractedIntake(BaseModel):
    email_id: str
    recipient_lawyer: str = ""
    subject: str = ""
    prospective_client: str = ""
    # Individuals writing for the client (founder, in-house counsel...). Client side: never checked as adverse.
    client_contacts: list[str] = Field(default_factory=list)
    adverse_parties: list[str] = Field(default_factory=list)
    other_involved_parties: list[str] = Field(default_factory=list)
    matter_summary: str = ""
    # Short label for the kind of matter ("Supply Agreement Dispute"), used in queue titles.
    matter_type: str = ""
    practice_hint: str = ""
    deadline: Optional[str] = None
    missing_facts: list[str] = Field(default_factory=list)
    injection_attempts_detected: list[str] = Field(default_factory=list)
    # Provenance: which extractor produced this ("heuristic" or "ollama:<model>") and what the guards changed.
    extractor: str = ""
    extraction_notes: list[str] = Field(default_factory=list)
    extraction_seconds: Optional[float] = None


class ConflictMatch(BaseModel):
    severity: Verdict
    rule_triggered: str
    extracted_party: str
    party_role: str
    resolved_entity: str
    matched_matter_id: str
    matched_matter_status: str
    matched_matter_client: str
    matched_matter_other_side: str
    matched_entity: str
    ownership_chain: list[OwnershipHop] = Field(default_factory=list)
    explanation: str


class ConflictResult(BaseModel):
    email_id: str
    verdict: Verdict
    matches: list[ConflictMatch] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    informational_notes: list[str] = Field(default_factory=list)
    injection_attempts_detected: list[str] = Field(default_factory=list)
    summary: str
    # Each checked party name -> the firm's canonical name for it, when the resolver knows the entity.
    resolved_names: dict[str, str] = Field(default_factory=dict)


class IntakeRecord(BaseModel):
    intake_id: str
    email_id: str
    raw_email: str
    extracted: ExtractedIntake
    conflict_result: ConflictResult
    status: IntakeStatus = IntakeStatus.PENDING_REVIEW
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    decided_by: Optional[str] = None
    decided_at: Optional[str] = None
    decision_notes: Optional[str] = None
    opened_matter_id: Optional[str] = None


class ApprovalDecision(BaseModel):
    actor_name: str
    approve: bool
    notes: str = ""
    practice: str = "General"
    team: list[str] = Field(default_factory=list)


class QAResponse(BaseModel):
    actor_name: str
    actor_role: Role
    question: str
    answer: str
    cited_matter_ids: list[str] = Field(default_factory=list)
    visible_matter_count: int
    descriptions_redacted: bool
    # How the answer was produced: "deterministic" or the Ollama model name.
    answered_by: str = "deterministic"
    # Records retrieved from the actor's RBAC scope and shown to the model, and the filters that chose them.
    context_matter_ids: list[str] = Field(default_factory=list)
    search_filters: list[str] = Field(default_factory=list)
    matched_count: int = 0
    standalone_question: Optional[str] = None
