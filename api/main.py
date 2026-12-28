"""FastAPI application: intake, approvals, RBAC queue, matter Q&A (streaming), audit log, and the web UI.

Run it:
    uvicorn api.main:app --factory --reload --port 8000        (from the repository root)
then open http://127.0.0.1:8000 (UI) or http://127.0.0.1:8000/docs (OpenAPI).

Layout:
- `app` wires the services (database, extractor, workflow, Q&A engine) into `app.state.services`.
- Routers group the endpoints; dependencies provide the services and the acting user (`X-Actor-Name`).
- Exception handlers map domain errors to HTTP: PermissionError -> 403, Ollama down -> 503, bad model
  output -> 502.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Iterator, Literal, Optional

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .database import FirmDatabase
from .extractor import EmailExtractor, HeuristicEmailExtractor, OllamaEmailExtractor, parse_email_headers
from .llm import ChatLLM, LLMError, LLMUnavailableError, OllamaClient
from .models import ApprovalDecision, IntakeRecord, IntakeStatus, Matter, Person, QAResponse, Role
from .rbac_qa import MatterQAEngine
from .workflow import IntakeWorkflowService

STATIC_DIR = Path(__file__).resolve().parents[1] / "frontend"
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------ schemas


class IntakeRequest(BaseModel):
    email_id: str
    raw_email: str


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class QARequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)
    use_llm: Optional[bool] = None


class MattersResponse(BaseModel):
    count: int
    descriptions_redacted: bool
    matters: list[Matter]


class SampleEmail(BaseModel):
    email_id: str
    to: str
    subject: str
    body: str
    expected: Optional[dict[str, Any]] = None


# ------------------------------------------------------------------------------------------ dependencies


@dataclass
class Services:
    db: FirmDatabase
    workflow: IntakeWorkflowService
    qa: MatterQAEngine
    extractor: EmailExtractor
    llm: Optional[ChatLLM]
    data_dir: Path
    offline: bool


def get_services(request: Request) -> Services:
    return request.app.state.services


ServicesDep = Annotated[Services, Depends(get_services)]


def current_actor(services: ServicesDep, x_actor_name: Annotated[str, Header(alias="X-Actor-Name")]) -> Person:
    """The acting user. Identity comes from a header (no authentication in this demo)."""
    actor = services.db.get_person(x_actor_name)
    if actor is None:
        raise HTTPException(status_code=403, detail=f"Unknown user '{x_actor_name}'.")
    return actor


ActorDep = Annotated[Person, Depends(current_actor)]


def _ndjson(events: Iterator[dict[str, Any]]) -> Iterator[str]:
    for event in events:
        yield json.dumps(event, ensure_ascii=False) + "\n"


# ------------------------------------------------------------------------------------------ routes

system_router = APIRouter(tags=["system"])
intake_router = APIRouter(tags=["intake"])
matters_router = APIRouter(tags=["matters"])


@system_router.get("/status")
def status(services: ServicesDep) -> dict[str, Any]:
    """Mode, extractor and model reachability (the UI polls this)."""
    return {
        "mode": "offline" if services.offline else "ollama",
        "extractor": getattr(services.extractor, "name", "heuristic"),
        "answered_by": services.qa.answered_by,
        "matter_count": len(services.db.list_matters(include_description=False)),
        "ollama": services.llm.status() if services.llm is not None else None,
    }


@system_router.get("/people", response_model=list[Person])
def people(services: ServicesDep) -> list[Person]:
    return services.db.list_people()


def _inbox_emails(data_dir: Path) -> list[SampleEmail]:
    """Every email in data/emails/*.txt, with expected verdicts from data/emails/expected.json if present."""
    emails_dir = data_dir / "emails"
    expected_file = emails_dir / "expected.json"
    expected = json.loads(expected_file.read_text(encoding="utf-8")) if expected_file.exists() else {}
    out = []
    for path in sorted(emails_dir.glob("*.txt")):
        to, subject, body = parse_email_headers(path.read_text(encoding="utf-8"))
        out.append(SampleEmail(email_id=path.stem, to=to, subject=subject, body=body, expected=expected.get(path.stem)))
    return out


@system_router.get("/samples", response_model=list[SampleEmail])
def samples(services: ServicesDep) -> list[SampleEmail]:
    """The sample intake emails, with expected verdicts from data/emails/expected.json if present."""
    return _inbox_emails(services.data_dir)


@intake_router.get("/inbox/unsynced", response_model=list[SampleEmail])
def inbox_unsynced(services: ServicesDep) -> list[SampleEmail]:
    """Inbox emails (data/emails/*.txt) that have no intake yet: what the Sync button will check."""
    synced = {record.email_id for record in services.db.list_intakes()}
    return [email for email in _inbox_emails(services.data_dir) if email.email_id not in synced]


@intake_router.post("/intake", response_model=IntakeRecord)
def submit_intake(req: IntakeRequest, services: ServicesDep) -> IntakeRecord:
    """Extract (model), check conflicts (code) and queue as PENDING_REVIEW. Never opens a matter."""
    return services.workflow.submit_email(email_id=req.email_id, raw_email=req.raw_email)


@intake_router.get("/queue")
def get_queue(actor: ActorDep, services: ServicesDep, status: Optional[IntakeStatus] = None) -> list[dict[str, Any]]:
    """Intakes the actor may see: lawyers their own, the Conflicts Lead redacted, the Managing Partner all."""
    return services.workflow.list_queue_for_actor(actor_name=actor.name, status=status)


@intake_router.post("/intake/{intake_id}/decision", response_model=IntakeRecord)
def decide_intake(intake_id: str, decision: ApprovalDecision, services: ServicesDep) -> IntakeRecord:
    """Approve (opens a matter) or reject. Only the Managing Partner; other attempts are logged and refused."""
    try:
        return services.workflow.decide_intake(intake_id=intake_id, decision=decision)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=exc.args[0]) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@matters_router.get("/matters", response_model=MattersResponse)
def list_matters(actor: ActorDep, services: ServicesDep) -> MattersResponse:
    _, matters, redacted = services.qa.get_visible_matters(actor.name)
    return MattersResponse(count=len(matters), descriptions_redacted=redacted, matters=matters)


@matters_router.post("/qa", response_model=QAResponse)
def ask_matters(req: QARequest, actor: ActorDep, services: ServicesDep) -> QAResponse:
    return services.qa.ask(
        actor_name=actor.name,
        question=req.question,
        history=[t.model_dump() for t in req.history],
        use_llm=req.use_llm,
    )


@matters_router.post("/qa/stream")
def ask_matters_stream(req: QARequest, actor: ActorDep, services: ServicesDep) -> StreamingResponse:
    """Newline-delimited JSON events: status?, context, token*, then done or error."""
    events = services.qa.ask_stream(actor.name, req.question, [t.model_dump() for t in req.history], use_llm=req.use_llm)
    return StreamingResponse(
        _ndjson(events),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@matters_router.get("/audit")
def get_audit(actor: ActorDep, services: ServicesDep) -> list[dict[str, Any]]:
    if actor.role != Role.MANAGING_PARTNER:
        raise HTTPException(status_code=403, detail="Only the Managing Partner can view the full audit log.")
    return services.db.list_audit_logs()


# ------------------------------------------------------------------------------------------ app factory


def default_data_dir() -> Path:
    """$CONFLICT_DATA_DIR, else ./data, else the repository's data folder."""
    env = os.getenv("CONFLICT_DATA_DIR")
    if env:
        return Path(env)
    cwd_data = Path.cwd() / "data"
    if cwd_data.is_dir():
        return cwd_data
    return Path(__file__).resolve().parents[1] / "data"


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def _warm_up(client: OllamaClient) -> None:
    try:
        client.warm_up()
        logger.info("Ollama model %s is loaded.", client.model)
    except LLMError as exc:
        logger.warning("Could not pre-load the Ollama model: %s", exc)


def app(
    data_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    *,
    llm: Optional[ChatLLM] = None,
    offline: Optional[bool] = None,
) -> FastAPI:
    """Build the app.

    - Default: a local Ollama model extracts intake emails and writes Q&A answers (`llm`, or
      OllamaClient.from_env(), configured by OLLAMA_HOST / OLLAMA_MODEL).
    - offline=True or CONFLICT_OFFLINE=1: regex extractor and template answers; no model needed.
    Conflict verdicts, RBAC and the approval gate are deterministic code in both modes.
    """
    data_dir = Path(data_dir) if data_dir else default_data_dir()
    db_path = db_path or os.getenv("CONFLICT_DB_PATH") or ":memory:"
    offline = _env_flag("CONFLICT_OFFLINE") if offline is None else offline

    db = FirmDatabase(db_path=db_path)
    db.load_from_csv_dir(data_dir)
    model_client: Optional[ChatLLM] = None
    extractor: EmailExtractor
    if offline:
        extractor = HeuristicEmailExtractor()
    else:
        model_client = llm or OllamaClient.from_env()
        extractor = OllamaEmailExtractor(model_client)
    services = Services(
        db=db,
        workflow=IntakeWorkflowService(db, extractor=extractor),
        qa=MatterQAEngine(db, llm=model_client),
        extractor=extractor,
        llm=model_client,
        data_dir=data_dir,
        offline=offline,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Load the model in the background so the first intake or question does not pay the load time.
        if isinstance(model_client, OllamaClient) and not _env_flag("CONFLICT_NO_WARMUP"):
            threading.Thread(target=_warm_up, args=(model_client,), daemon=True).start()
        yield

    app = FastAPI(title="MatterGuard · Conflict Check & Matter Intake API", version="2.1.0", lifespan=lifespan)
    app.state.services = services
    # Kept for callers of the earlier API.
    app.state.db, app.state.workflow, app.state.qa = db, services.workflow, services.qa

    @app.exception_handler(PermissionError)
    async def _forbidden(_request: Request, exc: PermissionError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.exception_handler(LLMError)
    async def _model_error(_request: Request, exc: LLMError) -> JSONResponse:
        code = 503 if isinstance(exc, LLMUnavailableError) else 502
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    app.include_router(system_router)
    app.include_router(intake_router)
    app.include_router(matters_router)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
