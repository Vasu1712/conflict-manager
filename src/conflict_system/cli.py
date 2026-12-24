"""CLI entry point to run conflict checks across the sample emails and inspect verdicts."""

from __future__ import annotations

import argparse
from pathlib import Path

from .database import FirmDatabase
from .rbac_qa import MatterQAEngine
from .workflow import IntakeWorkflowService


def run_batch(data_dir: Path) -> None:
    db = FirmDatabase(":memory:")
    db.load_from_csv_dir(data_dir)
    workflow = IntakeWorkflowService(db)

    emails_dir = data_dir / "emails"
    email_files = sorted(emails_dir.glob("*.txt"))

    print(f"Loaded {len(db.list_matters())} matters, {len(db.list_companies())} companies, "
          f"{len(db.list_ownership())} ownership links.\n")
    print(f"{'Email':<10} {'Verdict':<13} {'Status':<16} {'Summary'}")
    print("-" * 100)

    for ef in email_files:
        raw = ef.read_text(encoding="utf-8")
        record = workflow.submit_email(email_id=ef.stem, raw_email=raw)
        cr = record.conflict_result
        print(f"{ef.name:<10} {cr.verdict.value:<13} {record.status.value:<16} {cr.summary}")
        for m in cr.matches:
            chain_str = " -> ".join(h.format_short() for h in m.ownership_chain) or "direct match"
            print(f"           └─ [{m.matched_matter_id}] {m.explanation}")
            print(f"              Chain: {chain_str}")
        for note in cr.informational_notes:
            print(f"           └─ Info: {note}")
        if cr.injection_attempts_detected:
            print(f"           └─ [SECURITY] Ignored prompt injection: {cr.injection_attempts_detected}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Law Firm Conflict Check CLI")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing CSVs and emails/")
    parser.add_argument("--ask", type=str, default=None, help="Optional Q&A question to run")
    parser.add_argument("--as-user", type=str, default="Nandini Rao", help="Actor name for --ask")
    args = parser.parse_args()

    if args.ask:
        db = FirmDatabase(":memory:")
        db.load_from_csv_dir(args.data_dir)
        qa = MatterQAEngine(db)
        res = qa.ask(actor_name=args.as_user, question=args.ask)
        print(f"[{res.actor_name} | {res.actor_role.value} | visible={res.visible_matter_count}]\n{res.answer}")
    else:
        run_batch(args.data_dir)


if __name__ == "__main__":
    main()
