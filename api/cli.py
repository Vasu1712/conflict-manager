"""Command line: batch conflict checks, role-scoped Q&A, and the web UI server.

    python -m backend.cli --data-dir data                    # check the 12 sample emails (Ollama)
    python -m backend.cli --data-dir data --eval             # ...and score them against expected.json
    python -m backend.cli --ask "List my open matters" --as-user "Arvind Menon"
    python -m backend.cli --serve                            # web UI on http://127.0.0.1:8000
    add --offline to any of these to use the regex extractor and template answers instead of a model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

from .database import FirmDatabase
from .extractor import EmailExtractor, HeuristicEmailExtractor, OllamaEmailExtractor
from .llm import LLMError, LLMUnavailableError, OllamaClient
from .rbac_qa import MatterQAEngine
from .workflow import IntakeWorkflowService


def _client(model: Optional[str]) -> OllamaClient:
    client = OllamaClient.from_env()
    if model:
        client.model = model
    return client


def run_batch(data_dir: Path, extractor: EmailExtractor, evaluate: bool = False) -> int:
    db = FirmDatabase(":memory:")
    db.load_from_csv_dir(data_dir)
    workflow = IntakeWorkflowService(db, extractor=extractor)

    emails_dir = data_dir / "emails"
    email_files = sorted(emails_dir.glob("*.txt"))
    expected_file = emails_dir / "expected.json"
    expected = json.loads(expected_file.read_text(encoding="utf-8")) if evaluate and expected_file.exists() else {}

    print(f"Loaded {len(db.list_matters())} matters, {len(db.list_companies())} companies, "
          f"{len(db.list_ownership())} ownership links. Extractor: {getattr(extractor, 'name', 'heuristic')}\n")
    print(f"{'Email':<10} {'Verdict':<13} {'Time':>6}  {'Summary'}")
    print("-" * 100)

    correct = 0
    for ef in email_files:
        raw = ef.read_text(encoding="utf-8")
        started = time.perf_counter()
        record = workflow.submit_email(email_id=ef.stem, raw_email=raw)
        elapsed = time.perf_counter() - started
        cr = record.conflict_result
        mark = ""
        if ef.stem in expected:
            want = expected[ef.stem]
            got_matters = {m.matched_matter_id for m in cr.matches}
            ok = cr.verdict.value == want["verdict"] and set(want["matters"]) <= got_matters
            correct += ok
            mark = "  ✓" if ok else f"  ✗ expected {want['verdict']} {want['matters']}"
        print(f"{ef.name:<10} {cr.verdict.value:<13} {elapsed:5.1f}s  {cr.summary}{mark}")
        ex = record.extracted
        print(f"           └─ Parties: client={ex.prospective_client!r} adverse={ex.adverse_parties} "
              f"other={ex.other_involved_parties}")
        for m in cr.matches:
            chain_str = " -> ".join(h.format_short() for h in m.ownership_chain) or "direct match"
            print(f"           └─ [{m.matched_matter_id}] {m.explanation}")
            print(f"              Chain: {chain_str}")
        for note in cr.informational_notes:
            print(f"           └─ Info: {note}")
        for note in ex.extraction_notes:
            print(f"           └─ Extraction: {note}")
        if cr.injection_attempts_detected:
            print(f"           └─ [SECURITY] Ignored prompt injection: {cr.injection_attempts_detected}")

    if expected:
        print(f"\n{correct}/{len(expected)} verdicts match data/emails/expected.json")
        return 0 if correct == len(expected) else 2
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Law Firm Conflict Check CLI")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing CSVs and emails/")
    parser.add_argument("--ask", type=str, default=None, help="Ask a question about matters instead of running checks")
    parser.add_argument("--as-user", type=str, default="Nandini Rao", help="Actor name for --ask")
    parser.add_argument("--offline", action="store_true", help="Regex extractor and template answers (no model)")
    parser.add_argument("--model", type=str, default=None, help="Ollama model (default: $OLLAMA_MODEL or qwen2.5:7b)")
    parser.add_argument("--eval", action="store_true", help="Score verdicts against data/emails/expected.json")
    parser.add_argument("--serve", action="store_true", help="Start the web UI and API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.serve:
        import uvicorn

        from .main import app

        client = None if args.offline else _client(args.model)
        server = app(args.data_dir, llm=client, offline=args.offline)
        print(f"Conflicts desk on http://{args.host}:{args.port}  (mode: {'offline' if args.offline else client.model})")
        uvicorn.run(server, host=args.host, port=args.port)
        return

    try:
        if args.ask:
            db = FirmDatabase(":memory:")
            db.load_from_csv_dir(args.data_dir)
            qa = MatterQAEngine(db, llm=None if args.offline else _client(args.model))
            res = qa.ask(actor_name=args.as_user, question=args.ask)
            print(f"[{res.actor_name} | {res.actor_role.value} | visible={res.visible_matter_count} | "
                  f"answered by {res.answered_by}]\n{res.answer}")
        else:
            extractor = HeuristicEmailExtractor() if args.offline else OllamaEmailExtractor(_client(args.model))
            sys.exit(run_batch(args.data_dir, extractor, evaluate=args.eval))
    except LLMUnavailableError as exc:
        sys.exit(f"Ollama is not available: {exc}\n(Use --offline to run without a model.)")
    except LLMError as exc:
        sys.exit(f"Model error: {exc}")
    except PermissionError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
