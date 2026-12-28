# Law Firm Conflict-of-Interest & Matter Intake System

Takes in emails from prospective clients and checks them for conflicts of interest against the firm's matters and corporate groups. No matter opens without Managing Partner sign-off. A chat assistant answers questions about matters, limited to what each role is allowed to see. A local **Ollama** model reads the emails and writes the chat answers. Code makes every decision.

## How it works

```
email ──► 1. EXTRACT (LLM) ──► 2. RESOLVE (code) ──► 3. POLICY (code) ──► 4. QUEUE ──► 5. SIGN-OFF (human)
          Ollama reads the       names, former names,   REAL_HIT /           always       only the Managing
          email into a JSON      >50% ownership graph   NEEDS_CHECK /        PENDING      Partner approves
          schema, inside code    (BFS)                  CLEAR + evidence     REVIEW       or rejects
          guards

question ──► RBAC scope (code) ──► search the user's matters (code) ──► answer from those records (LLM)
```

| Step | Who does it | Where |
| :--- | :--- | :--- |
| Turning email prose into parties, summary, deadline | **LLM** (`qwen2.5:7b` by default), JSON-schema constrained | `extractor.py` `OllamaEmailExtractor` |
| Guards on that output | Code: drops names not in the email, routes "a hospital chain" to missing facts, adds firm-known names the model missed, regex injection and withheld-name detectors, NEEDS_CHECK if no client is found | `extractor.py`, `workflow.py` |
| Entity resolution, >50% group traversal, verdict | Code | `graph.py`, `policy.py` |
| Approval gate, audit log | Code | `workflow.py`, `database.py` |
| Who can see which matters and fields | Code, **before** any prompt is built | `rbac_qa.py` `get_visible_matters` |
| Picking the records for a question (IDs, parties incl. renames and groups, team, status, practice, year, keywords) and counting them | Code | `rbac_qa.py` `MatterRetriever` |
| Rewriting follow-ups ("who is on it?") and writing the answer | **LLM** | `rbac_qa.py` `MatterQAEngine` |

The model never decides a verdict, never sees a record the user can't see, and can't open a matter.
- **Lawyers** see only matters they are on the team for, and only intakes addressed to them.
- **The Conflicts Lead** never gets matter descriptions. They are not loaded, not sent to the model and not searched.
- **The Managing Partner** sees everything and is the only one who can approve.

## Quickstart

```bash
# 1. Local model (once). Any Ollama model works; qwen2.5:7b is the default.
ollama serve            # or open the Ollama app
ollama pull qwen2.5:7b

# 2. Install
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -e .
#   (or: python3 -m venv .venv && .venv/bin/pip install -e .)

# 3. Web UI on http://127.0.0.1:8000
.venv/bin/python -m backend.cli --serve
#   or: .venv/bin/uvicorn backend.api:create_app --factory --port 8000
```

The UI (**MatterGuard**) has three panels: the **Intake Queue** on the left; the selected intake in the middle, showing the conflict evidence as an ownership-chain diagram, the extracted facts and the **Approve & Open Matter / Decline** sign-off bar (Managing Partner only); and **Ask Matters**, a streaming chat with cited matters, on the right. **Matters** and **Audit Log** (Managing Partner only) are in the top bar. On an empty queue, **Run the 12 sample emails** sends every sample through the model. Switch users from the name chip at the top right to see the role restrictions change. Identity is a demo switcher, not a login (see Limitations).

### API (FastAPI)

The backend is a FastAPI app (`backend/api.py`). Endpoints are grouped into routers. The acting user comes from the `X-Actor-Name` header through a dependency, and domain errors map to HTTP codes in one place: 403 for access, 503 when Ollama is down, 502 for unusable model output. The OpenAPI docs are at `/docs`.

| Endpoint | Purpose |
| :--- | :--- |
| `POST /intake` | Extract (model) and check conflicts (code), then queue as pending. Intake IDs look like `INT-2026-001` |
| `GET /queue` | Intakes the actor may see |
| `POST /intake/{id}/decision` | Approve (opens a matter) or decline. Managing Partner only |
| `GET /matters` | Matters the actor may see; descriptions withheld from the Conflicts Lead |
| `POST /qa/stream`, `POST /qa` | Ask Matters: newline-delimited JSON stream, or a single answer |
| `GET /audit` | Audit log (Managing Partner only) |
| `GET /status`, `/people`, `/samples` | Model status, users, and the sample emails |

### CLI

```bash
.venv/bin/python -m backend.cli --data-dir data --eval      # 12 sample emails vs expected verdicts
.venv/bin/python -m backend.cli --as-user "Dev Malhotra" --ask "What is M-101 about?"
.venv/bin/python -m backend.cli --as-user "Arvind Menon" --ask "List my open matters"
# add --offline to use the regex extractor and template answers (no model)
```

### Tests

```bash
.venv/bin/python -m unittest discover -s tests -v                    # offline: fake model, no Ollama needed
RUN_OLLAMA_TESTS=1 .venv/bin/python -m unittest tests.test_ollama_live -v   # against your local model
```

The offline suite uses a fake model that records every prompt. That lets it assert what a real model would have been shown: no descriptions for the Conflicts Lead, and only a lawyer's own matters in their prompts. It also covers each extraction guard, the streaming API, the 503 returned when Ollama is down, and concurrent database access.

## Configuration

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama server |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Model for extraction and answers (any model in `ollama list`) |
| `OLLAMA_NUM_CTX` | `8192` | Context window, the same for every request (Ollama reloads the model when it changes) |
| `OLLAMA_TIMEOUT` / `OLLAMA_KEEP_ALIVE` | `180` s / `30m` | Request timeout, and how long the model stays loaded |
| `CONFLICT_OFFLINE` | unset | `1` uses the regex extractor and template answers |
| `CONFLICT_DATA_DIR` / `CONFLICT_DB_PATH` | `./data` / in-memory | Data folder; set a file path to keep the queue and audit log between restarts |

If Ollama is down, intake returns **HTTP 503** and nothing is queued. The system never quietly falls back to regex. Each intake records which extractor produced it (`extracted.extractor`), along with the notes from any guards that fired.

## Ground truth (12 sample emails)

`data/emails/expected.json` holds these, used by `--eval`, the live tests and the UI's "sample answer key". With `qwen2.5:7b` on an M1 Pro, all 12 match at about 5 s per email.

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

## Limitations

- **No authentication.** The acting user is the `X-Actor-Name` header, or `actor_name` in the decision body. Anyone who can reach the API can claim to be the Managing Partner. Put real auth in front of it before using it with real data.
- **Extraction can still miss.** The guards stop invented names, and firm-known names are always checked. But if the model omits a party the firm has never seen, nothing flags it. That's harmless for conflicts, since only known entities can conflict, but the matter record will be incomplete. Every intake still goes to a human.
- **Search is keyword and entity based** (no embeddings). The model sees at most 12 records per question. The counts come from code, and the UI lists every matched matter under each answer.
- **Speed:** a 7B model on a laptop takes about 5 s per email and about 3–15 s per answer, streamed as it's written. A larger model will be more accurate but slower.
