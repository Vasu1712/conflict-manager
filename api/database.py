"""SQLite persistence layer and CSV bootstrapper for firm data, intake queue, and audit logs."""

from __future__ import annotations

import csv
import functools
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .models import (
    Company,
    ConflictResult,
    ExtractedIntake,
    IntakeRecord,
    IntakeStatus,
    Matter,
    OwnershipEdge,
    Person,
    Role,
)


def _synchronized(method):
    """Serialize use of the shared connection: FastAPI runs sync endpoints on a thread pool, and
    interleaved statements on one sqlite3 connection can return corrupted rows."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


def classify_role(raw_role: str) -> Role:
    rl = raw_role.strip().lower()
    if "managing partner" in rl:
        return Role.MANAGING_PARTNER
    if "conflicts lead" in rl:
        return Role.CONFLICTS_LEAD
    return Role.LAWYER


class FirmDatabase:
    """SQLite-backed store for people, companies, ownership, matters, intake queue, and audit logs."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    @_synchronized
    def close(self) -> None:
        self.conn.close()

    def __del__(self) -> None:
        # Close the connection if the owner never did (e.g. short-lived test apps), avoiding ResourceWarnings.
        try:
            self.conn.close()
        except Exception:
            pass

    @_synchronized
    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS people (
                name TEXT PRIMARY KEY,
                raw_role TEXT NOT NULL,
                role TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS companies (
                name TEXT PRIMARY KEY,
                previous_name TEXT
            );

            CREATE TABLE IF NOT EXISTS ownership (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                parent TEXT NOT NULL,
                company TEXT NOT NULL,
                percent_owned REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS matters (
                id TEXT PRIMARY KEY,
                client TEXT NOT NULL,
                other_side TEXT NOT NULL,
                practice TEXT NOT NULL,
                status TEXT NOT NULL,
                opened TEXT NOT NULL,
                closed TEXT NOT NULL,
                team TEXT NOT NULL,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS intake_queue (
                intake_id TEXT PRIMARY KEY,
                email_id TEXT NOT NULL,
                raw_email TEXT NOT NULL,
                extracted_json TEXT NOT NULL,
                conflict_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                decided_by TEXT,
                decided_at TEXT,
                decision_notes TEXT,
                opened_matter_id TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target_id TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    @_synchronized
    def load_from_csv_dir(self, data_dir: str | Path) -> None:
        base = Path(data_dir)
        cur = self.conn.cursor()

        with (base / "people.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["name"].strip()
                raw_role = row["role"].strip()
                cur.execute(
                    "INSERT OR REPLACE INTO people (name, raw_role, role) VALUES (?, ?, ?)",
                    (name, raw_role, classify_role(raw_role).value),
                )

        with (base / "companies.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["name"].strip()
                prev = row["previous_name"].strip() or None
                cur.execute(
                    "INSERT OR REPLACE INTO companies (name, previous_name) VALUES (?, ?)",
                    (name, prev),
                )

        cur.execute("DELETE FROM ownership")
        with (base / "ownership.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cur.execute(
                    "INSERT INTO ownership (parent, company, percent_owned) VALUES (?, ?, ?)",
                    (row["parent"].strip(), row["company"].strip(), float(row["percent_owned"])),
                )

        with (base / "matters.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cur.execute(
                    """
                    INSERT OR REPLACE INTO matters
                    (id, client, other_side, practice, status, opened, closed, team, description)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        row["id"].strip(),
                        row["client"].strip(),
                        row["other_side"].strip(),
                        row["practice"].strip(),
                        row["status"].strip(),
                        row["opened"].strip(),
                        row["closed"].strip(),
                        row["team"].strip(),
                        row["description"].strip(),
                    ),
                )

        self.conn.commit()

    @_synchronized
    def get_person(self, name: str) -> Optional[Person]:
        row = self.conn.execute(
            "SELECT name, raw_role, role FROM people WHERE LOWER(name) = LOWER(?)",
            (name.strip(),),
        ).fetchone()
        if not row:
            return None
        return Person(name=row["name"], raw_role=row["raw_role"], role=Role(row["role"]))

    @_synchronized
    def list_people(self) -> list[Person]:
        rows = self.conn.execute("SELECT name, raw_role, role FROM people ORDER BY name").fetchall()
        return [Person(name=r["name"], raw_role=r["raw_role"], role=Role(r["role"])) for r in rows]

    @_synchronized
    def list_companies(self) -> list[Company]:
        rows = self.conn.execute("SELECT name, previous_name FROM companies").fetchall()
        return [Company(name=r["name"], previous_name=r["previous_name"]) for r in rows]

    @_synchronized
    def list_ownership(self) -> list[OwnershipEdge]:
        rows = self.conn.execute("SELECT parent, company, percent_owned FROM ownership").fetchall()
        return [
            OwnershipEdge(parent=r["parent"], company=r["company"], percent_owned=r["percent_owned"])
            for r in rows
        ]

    @_synchronized
    def list_matters(self, include_description: bool = True) -> list[Matter]:
        rows = self.conn.execute("SELECT * FROM matters ORDER BY id").fetchall()
        result: list[Matter] = []
        for r in rows:
            team = [t.strip() for t in r["team"].split(";") if t.strip()]
            result.append(
                Matter(
                    id=r["id"],
                    client=r["client"],
                    other_side=r["other_side"],
                    practice=r["practice"],
                    status=r["status"],
                    opened=r["opened"],
                    closed=r["closed"],
                    team=team,
                    description=r["description"] if include_description else None,
                )
            )
        return result

    @_synchronized
    def next_matter_id(self) -> str:
        rows = self.conn.execute("SELECT id FROM matters").fetchall()
        max_num = 100
        for r in rows:
            raw = r["id"]
            if raw.startswith("M-") and raw[2:].isdigit():
                max_num = max(max_num, int(raw[2:]))
        return f"M-{max_num + 1}"

    @_synchronized
    def insert_matter(self, matter: Matter) -> None:
        self.conn.execute(
            """
            INSERT INTO matters (id, client, other_side, practice, status, opened, closed, team, description)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                matter.id,
                matter.client,
                matter.other_side,
                matter.practice,
                matter.status,
                matter.opened,
                matter.closed,
                "; ".join(matter.team),
                matter.description or "",
            ),
        )
        self.conn.commit()

    @_synchronized
    def next_intake_id(self, year: Optional[int] = None) -> str:
        """Next sequential intake ID for the year, e.g. INT-2026-007."""
        prefix = f"INT-{year or datetime.now(timezone.utc).year}-"
        rows = self.conn.execute(
            "SELECT intake_id FROM intake_queue WHERE intake_id LIKE ?", (prefix + "%",)
        ).fetchall()
        numbers = [int(r["intake_id"][len(prefix):]) for r in rows if r["intake_id"][len(prefix):].isdigit()]
        return f"{prefix}{max(numbers, default=0) + 1:03d}"

    @_synchronized
    def save_intake(self, record: IntakeRecord) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO intake_queue
            (intake_id, email_id, raw_email, extracted_json, conflict_json, status,
             created_at, decided_by, decided_at, decision_notes, opened_matter_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.intake_id,
                record.email_id,
                record.raw_email,
                record.extracted.model_dump_json(),
                record.conflict_result.model_dump_json(),
                record.status.value,
                record.created_at,
                record.decided_by,
                record.decided_at,
                record.decision_notes,
                record.opened_matter_id,
            ),
        )
        self.conn.commit()

    @_synchronized
    def get_intake(self, intake_id: str) -> Optional[IntakeRecord]:
        row = self.conn.execute(
            "SELECT * FROM intake_queue WHERE intake_id = ?",
            (intake_id,),
        ).fetchone()
        if not row:
            return None
        return self._row_to_intake(row)

    @_synchronized
    def list_intakes(self, status: Optional[IntakeStatus] = None) -> list[IntakeRecord]:
        if status:
            rows = self.conn.execute(
                "SELECT * FROM intake_queue WHERE status = ? ORDER BY created_at",
                (status.value,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM intake_queue ORDER BY created_at").fetchall()
        return [self._row_to_intake(r) for r in rows]

    @staticmethod
    def _row_to_intake(row: sqlite3.Row) -> IntakeRecord:
        return IntakeRecord(
            intake_id=row["intake_id"],
            email_id=row["email_id"],
            raw_email=row["raw_email"],
            extracted=ExtractedIntake.model_validate_json(row["extracted_json"]),
            conflict_result=ConflictResult.model_validate_json(row["conflict_json"]),
            status=IntakeStatus(row["status"]),
            created_at=row["created_at"],
            decided_by=row["decided_by"],
            decided_at=row["decided_at"],
            decision_notes=row["decision_notes"],
            opened_matter_id=row["opened_matter_id"],
        )

    @_synchronized
    def append_audit(self, actor: str, action: str, target_id: str, details: dict) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT INTO audit_log (timestamp, actor, action, target_id, details_json) VALUES (?, ?, ?, ?, ?)",
            (ts, actor, action, target_id, json.dumps(details, ensure_ascii=False)),
        )
        self.conn.commit()

    @_synchronized
    def list_audit_logs(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
        return [
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "actor": r["actor"],
                "action": r["action"],
                "target_id": r["target_id"],
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]
