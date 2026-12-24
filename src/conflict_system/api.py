"""FastAPI REST API for email conflict intake, approval gating, RBAC queue, and matter Q&A."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from .database import FirmDatabase
from .models import ApprovalDecision, IntakeStatus
from .rbac_qa import MatterQAEngine
from .workflow import IntakeWorkflowService


class IntakeRequest(BaseModel):
    email_id: str
    raw_email: str


class QARequest(BaseModel):
    question: str
    use_llm: bool = False


def create_app(data_dir: str | Path, db_path: str | Path = ":memory:") -> FastAPI:
    db = FirmDatabase(db_path=db_path)
    db.load_from_csv_dir(data_dir)
    workflow = IntakeWorkflowService(db)
    qa_engine = MatterQAEngine(db)

    app = FastAPI(title="Law Firm Conflict Check & Matter Intake API", version="1.0.0")
    app.state.db = db
    app.state.workflow = workflow
    app.state.qa = qa_engine

    @app.post("/intake")
    def submit_intake(req: IntakeRequest):
        record = workflow.submit_email(email_id=req.email_id, raw_email=req.raw_email)
        return record.model_dump()

    @app.get("/queue")
    def get_queue(
        x_actor_name: str = Header(..., alias="X-Actor-Name"),
        status: Optional[IntakeStatus] = None,
    ):
        try:
            return workflow.list_queue_for_actor(actor_name=x_actor_name, status=status)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/intake/{intake_id}/decision")
    def decide_intake(intake_id: str, decision: ApprovalDecision):
        try:
            record = workflow.decide_intake(intake_id=intake_id, decision=decision)
            return record.model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/matters")
    def list_matters(x_actor_name: str = Header(..., alias="X-Actor-Name")):
        try:
            _, matters, redacted = qa_engine.get_visible_matters(x_actor_name)
            return {
                "count": len(matters),
                "descriptions_redacted": redacted,
                "matters": [m.model_dump() for m in matters],
            }
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/qa")
    def ask_matters(req: QARequest, x_actor_name: str = Header(..., alias="X-Actor-Name")):
        try:
            res = qa_engine.ask(actor_name=x_actor_name, question=req.question, use_llm=req.use_llm)
            return res.model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/audit")
    def get_audit(x_actor_name: str = Header(..., alias="X-Actor-Name")):
        actor = db.get_person(x_actor_name)
        if not actor or actor.role.value != "managing_partner":
            raise HTTPException(status_code=403, detail="Only the Managing Partner can view the full audit log.")
        return db.list_audit_logs()

    return app
