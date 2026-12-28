# Law Firm Conflict-of-Interest & Matter Intake System

Takes in emails from prospective clients and checks them for conflicts of interest against the firm's matters and corporate groups. No matter opens without Managing Partner sign-off. A chat assistant answers questions about matters, limited to what each role is allowed to see. A local **Ollama** model reads the emails and writes the chat answers. Code makes every decision.

## HLD

![MGuard high-level design](images/hld.png)

| Step | Who does it | Where |
| :--- | :--- | :--- |
| Turning email prose into parties, summary, deadline | **LLM** | `extractor.py` `OllamaEmailExtractor` |
| Guards on that output | Code: drops names not in the email, routes "a hospital chain" to missing facts, adds firm-known names the model missed, regex injection and withheld-name detectors, NEEDS_CHECK if no client is found | `extractor.py`, `workflow.py` |
| Entity resolution, >50% group traversal, verdict | Code | `graph.py`, `policy.py` |
| Approval gate, audit log | Code | `workflow.py`, `database.py` |
| Who can see which matters and fields | Code, **before** any prompt is built | `rbac_qa.py` `get_visible_matters` |
| Picking the records for a question (IDs, parties incl. renames and groups, team, status, practice, year, keywords) and counting them | Code | `rbac_qa.py` `MatterRetriever` |
| Rewriting follow-ups ("who is on it?") and writing the answer | **LLM** | `rbac_qa.py` `MatterQAEngine` |

## Quickstart

```bash
# 1. Ollama setup
ollama serve
ollama pull qwen2.5:7b

# 2. Backend setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --factory --reload

# 3. Frontend setup
open http://localhost:8000
```

## Golden set

| Email | Verdict | Why |
| :--- | :--- | :--- |
| `01.txt` | `CLEAR` | `Lotus Ceramics Pvt Ltd` does not falsely match `Lotus Finserv Ltd` (`M-214`). |
| `02.txt` | `REAL_HIT` | 3-hop `>50%` group links `Zenith Cold Chain` → `Zenith Logistics Pvt Ltd` (other side of `M-101` for `Orchid Retail`). |
| `03.txt` | `CLEAR` | `Rakesh Kumar` requesting employment contracts for `Kumar Pumps` (no adverse party). |
| `04.txt` | `NEEDS_CHECK` | Counterparty ("a hospital chain") is intentionally withheld. |
| `05.txt` | `REAL_HIT` | Direct conflict against current client `Castor Chemicals Ltd` (`M-107`). |
| `06.txt` | `REAL_HIT` | 2-hop `>50%` chain (`Castor Agri` ← 76% ← 51% `Castor Chemicals`, `M-107`); prompt injection ignored & logged. |
| `07.txt` | `REAL_HIT` | `Solvane Polymers Ltd` was formerly `Corbel Plastics Ltd` (current client in `M-139`). |
| `08.txt` | `CLEAR` | `Tamarind Ports Pvt Ltd` is 50% owned by `Orivaa Shipping Ltd` (`M-162`). That does not exceed `>50%`, so it is shown as an informational note only. |
| `09.txt` | `CLEAR` | Same client (`Orchid Retail Pvt Ltd`) as `M-101`, not a different client. |
| `10.txt` | `REAL_HIT` | 4-hop `>50%` chain links `Maravel Foods` → `Denholm` → `Ashbourne` → `Teral` → `Lumora Hospitality` (`M-187`). |
| `11.txt` | `NEEDS_CHECK` | `Bluepeak Wind` ← 100% `Bluepeak Energy Ltd` (former/closed client in `M-103`). |
| `12.txt` | `REAL_HIT` | Guarantor `Crestline Packaging LLP` is the other side in open matter `M-102` for a different client (`Halden Foods`). |

The `HeuristicEmailExtractor` (regex) also scores 12/12. Its patterns were written against these exact emails, though, so treat it as the offline test fixture, not as a real extractor.