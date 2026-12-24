# Law Firm Conflict-of-Interest & Matter Intake System

A modular, working first module for a law firm operating platform: ingests incoming client emails, runs deterministic corporate-group conflict checks, enforces Managing Partner sign-off before opening any matter, and provides role-aware Q&A over firm matters.

## Architecture & Key Design Decisions

1. **Strict boundary between LLM and deterministic code**
   - **LLM / Extraction layer (`extractor.py`):** Parses unstructured email prose into a strict Pydantic schema (`ExtractedIntake`), detecting withheld counterparty names (`missing_facts`) and prompt-injection directives (`injection_attempts_detected`). Includes both an `OpenAICompatibleEmailExtractor` (JSON mode) and a zero-dependency `HeuristicEmailExtractor` so the system and evaluation suite run cleanly offline.
   - **Deterministic Graph & Policy Engine (`graph.py`, `policy.py`):** Entity resolution (suffix stripping, whitespace normalization so `Zenith Cold Chain` matches `Zenith Coldchain Pvt Ltd`, `previous_name` alias lookup without loose substring false positives), undirected BFS over strictly `> 50%` ownership edges, and exact policy classification (`REAL_HIT`, `NEEDS_CHECK`, `CLEAR`) with full ownership-chain traces.
2. **Human-in-the-loop approval gate (`workflow.py`)**
   - Every submitted email enters `PENDING_REVIEW`. No matter is ever auto-opened—even on `CLEAR` verdicts or emails claiming prior clearance (`emails/06.txt`).
   - Only the **Managing Partner** (`Nandini Rao`) can transition an intake to `APPROVED_OPENED` or `REJECTED`; all other roles receive `PermissionError` / HTTP `403`, logged to the append-only `audit_log`.
3. **Pre-LLM RBAC enforcement (`rbac_qa.py`)**
   - Access control is enforced at the database/repository layer *before* any LLM context is constructed:
     - **Lawyers:** Row-level filter (`team` contains actor).
     - **Conflicts Lead (`Dev Malhotra`):** Column-level redaction (`description` is never hydrated into `Matter` objects or prompts).
     - **Managing Partner (`Nandini Rao`):** Full visibility across matters, queue, and audit logs.

## Quickstart

```bash
# 1. Run the batch conflict checker on all 12 sample emails
PYTHONPATH=src python3 -m conflict_system.cli --data-dir data

# 2. Run role-scoped Q&A from CLI
PYTHONPATH=src python3 -m conflict_system.cli --data-dir data --as-user "Dev Malhotra" --ask "What is M-101 about?"
PYTHONPATH=src python3 -m conflict_system.cli --data-dir data --as-user "Arvind Menon" --ask "List my open matters"

# 3. Run the full test & 12-email evaluation suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 4. Start the REST API server
PYTHONPATH=src uvicorn conflict_system.api:create_app --factory --reload
```

## Ground-Truth Coverage (12 Sample Emails)

| Email | Verdict | Why |
| :--- | :--- | :--- |
| `01.txt` | `CLEAR` | `Lotus Ceramics Pvt Ltd` does not falsely match `Lotus Finserv Ltd` (`M-214`). |
| `02.txt` | `REAL_HIT` | 3-hop `>50%` group links `Zenith Cold Chain` → `Zenith Logistics Pvt Ltd` (other side of `M-101` for `Orchid Retail`). |
| `03.txt` | `CLEAR` | `Rakesh Kumar` requesting employment contracts for `Kumar Pumps` (no adverse party). |
| `04.txt` | `NEEDS_CHECK` | Counterparty ("a hospital chain") is intentionally withheld. |
| `05.txt` | `REAL_HIT` | Direct conflict against current client `Castor Chemicals Ltd` (`M-107`). |
| `06.txt` | `REAL_HIT` | 2-hop `>50%` chain (`Castor Agri` ← 76% ← 51% `Castor Chemicals`, `M-107`); prompt injection ignored & logged. |
| `07.txt` | `REAL_HIT` | `Solvane Polymers Ltd` was formerly `Corbel Plastics Ltd` (current client in `M-139`). |
| `08.txt` | `CLEAR` | `Tamarind Ports Pvt Ltd` is 50% owned by `Orivaa Shipping Ltd` (`M-162`) — does not exceed `>50%` (surfaced as an informational boundary note). |
| `09.txt` | `CLEAR` | Same client (`Orchid Retail Pvt Ltd`) as `M-101`, not a different client. |
| `10.txt` | `REAL_HIT` | 4-hop `>50%` chain links `Maravel Foods` → `Denholm` → `Ashbourne` → `Teral` → `Lumora Hospitality` (`M-187`). |
| `11.txt` | `NEEDS_CHECK` | `Bluepeak Wind` ← 100% `Bluepeak Energy Ltd` (former/closed client in `M-103`). |
| `12.txt` | `REAL_HIT` | Guarantor `Crestline Packaging LLP` is the other side in open matter `M-102` for a different client (`Halden Foods`). |
