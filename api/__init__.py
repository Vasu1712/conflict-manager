"""Law Firm Conflict-of-Interest Checking & Matter Intake System."""

from .database import FirmDatabase
from .extractor import EmailExtractor, ExtractionError, HeuristicEmailExtractor, OllamaEmailExtractor
from .graph import CorporateGraph, EntityResolver
from .llm import LLMError, LLMUnavailableError, OllamaClient
from .models import (
    ApprovalDecision,
    ConflictMatch,
    ConflictResult,
    ExtractedIntake,
    IntakeRecord,
    IntakeStatus,
    Matter,
    OwnershipHop,
    Person,
    QAResponse,
    Role,
    Verdict,
)
from .policy import ConflictPolicyEngine
from .rbac_qa import MatterQAEngine
from .workflow import IntakeWorkflowService, StaleVerdictError

__all__ = [
    "ApprovalDecision",
    "ConflictMatch",
    "ConflictPolicyEngine",
    "ConflictResult",
    "CorporateGraph",
    "EmailExtractor",
    "EntityResolver",
    "ExtractedIntake",
    "ExtractionError",
    "FirmDatabase",
    "HeuristicEmailExtractor",
    "IntakeRecord",
    "IntakeStatus",
    "IntakeWorkflowService",
    "StaleVerdictError",
    "LLMError",
    "LLMUnavailableError",
    "Matter",
    "MatterQAEngine",
    "OllamaClient",
    "OllamaEmailExtractor",
    "OwnershipHop",
    "Person",
    "QAResponse",
    "Role",
    "Verdict",
]
