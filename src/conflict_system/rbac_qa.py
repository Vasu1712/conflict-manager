"""Pre-LLM RBAC enforcement and grounded role-aware matter Q&A."""

from __future__ import annotations

import os
import re
from typing import Optional

import httpx

from .database import FirmDatabase
from .models import Matter, Person, QAResponse, Role


class MatterQAEngine:
    """Answers natural-language questions about firm matters with strict pre-LLM RBAC.

    Access policy (enforced in code BEFORE any LLM call):
    - Lawyer: sees only matters where they are on `team`.
    - Managing partner: sees everything.
    - Conflicts lead: sees parties and statuses/results, NEVER `description`.
    """

    def __init__(self, db: FirmDatabase, llm_api_key: Optional[str] = None, llm_model: str = "gpt-4o-mini") -> None:
        self.db = db
        self.llm_api_key = llm_api_key or os.getenv("OPENAI_API_KEY")
        self.llm_model = llm_model

    def get_visible_matters(self, actor_name: str) -> tuple[Person, list[Matter], bool]:
        """Return (person, scoped_matters, descriptions_redacted)."""
        actor = self.db.get_person(actor_name)
        if not actor:
            raise PermissionError(f"Unknown user '{actor_name}'.")

        if actor.role == Role.MANAGING_PARTNER:
            return actor, self.db.list_matters(include_description=True), False

        if actor.role == Role.CONFLICTS_LEAD:
            # Hard column-level redaction: descriptions are never even hydrated into Matter objects
            return actor, self.db.list_matters(include_description=False), True

        # Regular lawyer: row-level filter to own matters only
        all_matters = self.db.list_matters(include_description=True)
        own = [m for m in all_matters if any(t.lower() == actor.name.lower() for t in m.team)]
        return actor, own, False

    def ask(self, actor_name: str, question: str, use_llm: bool = False) -> QAResponse:
        actor, visible_matters, redacted = self.get_visible_matters(actor_name)

        # Explicitly guard description requests from Conflicts Lead
        if redacted and re.search(r"\b(description|details|about|summary|what is .* about)\b", question, re.I):
            matched = self._match_matters(question, visible_matters)
            cited = [m.id for m in matched[:10]]
            parties_summary = "; ".join(
                f"{m.id}: {m.client} vs {m.other_side or 'N/A'} ({m.status})" for m in matched[:5]
            )
            answer = (
                "Access policy restricts the Conflicts Lead from viewing matter descriptions. "
                + (
                    f"Parties and status for matching matters: {parties_summary}."
                    if parties_summary
                    else "You can view parties, statuses, and conflict results only."
                )
            )
            return self._record_and_return(actor, question, answer, cited, len(visible_matters), redacted)

        if use_llm and self.llm_api_key:
            answer, cited = self._answer_with_llm(actor, question, visible_matters, redacted)
        else:
            answer, cited = self._answer_deterministic(question, visible_matters, redacted)

        return self._record_and_return(actor, question, answer, cited, len(visible_matters), redacted)

    def _record_and_return(
        self,
        actor: Person,
        question: str,
        answer: str,
        cited: list[str],
        visible_count: int,
        redacted: bool,
    ) -> QAResponse:
        self.db.append_audit(
            actor=actor.name,
            action="MATTER_QA",
            target_id=",".join(cited) or "none",
            details={
                "role": actor.role.value,
                "question": question,
                "visible_matter_count": visible_count,
                "descriptions_redacted": redacted,
            },
        )
        return QAResponse(
            actor_name=actor.name,
            actor_role=actor.role,
            question=question,
            answer=answer,
            cited_matter_ids=cited,
            visible_matter_count=visible_count,
            descriptions_redacted=redacted,
        )

    @staticmethod
    def _match_matters(question: str, matters: list[Matter]) -> list[Matter]:
        q_low = question.lower()

        # 1. Explicit matter IDs (e.g., M-101)
        explicit_ids = set(re.findall(r"\bM-\d+\b", question, flags=re.IGNORECASE))
        if explicit_ids:
            id_upper = {i.upper() for i in explicit_ids}
            return [m for m in matters if m.id.upper() in id_upper]

        # 2. Filter by status/practice keywords if present
        candidates = list(matters)
        if re.search(r"\bopen\b", q_low) and not re.search(r"\bclosed\b", q_low):
            candidates = [m for m in candidates if m.status.lower() == "open"]
        elif re.search(r"\bclosed\b", q_low) and not re.search(r"\bopen\b", q_low):
            candidates = [m for m in candidates if m.status.lower() == "closed"]

        for practice in ("corporate", "disputes", "employment", "property"):
            if re.search(rf"\b{practice}\b", q_low):
                candidates = [m for m in candidates if m.practice.lower() == practice]

        # 3. Keyword overlap against allowed fields (note: description is None for Conflicts Lead)
        stop_words = {
            "what", "which", "who", "how", "many", "show", "list", "all", "my", "our", "the", "are",
            "is", "in", "for", "of", "on", "to", "with", "about", "matters", "matter", "open", "closed",
            "client", "clients", "firm", "do", "we", "have", "any", "me", "tell", "give", "find",
            "corporate", "disputes", "employment", "property", "status", "details", "description",
        }
        tokens = [t for t in re.findall(r"[a-z0-9]+", q_low) if len(t) > 2 and t not in stop_words]

        if not tokens:
            return candidates

        scored: list[tuple[int, Matter]] = []
        for m in candidates:
            haystack = " ".join(
                [
                    m.id,
                    m.client,
                    m.other_side,
                    m.practice,
                    m.status,
                    " ".join(m.team),
                    m.description or "",
                ]
            ).lower()
            score = sum(1 for t in tokens if t in haystack)
            if score > 0:
                scored.append((score, m))

        scored.sort(key=lambda x: (-x[0], x[1].id))
        return [m for _, m in scored]

    def _answer_deterministic(
        self, question: str, visible_matters: list[Matter], redacted: bool
    ) -> tuple[str, list[str]]:
        matched = self._match_matters(question, visible_matters)
        q_low = question.lower()

        if not matched:
            return (
                "No matching matters found within your access scope.",
                [],
            )

        if re.search(r"\bhow many\b|\bcount\b", q_low):
            cited = [m.id for m in matched[:20]]
            return (
                f"There are {len(matched)} matching matter(s) within your access scope "
                f"(showing up to 5: {', '.join(m.id for m in matched[:5])}).",
                cited,
            )

        top = matched[:8]
        lines: list[str] = []
        for m in top:
            base = f"[{m.id}] {m.client}"
            if m.other_side:
                base += f" vs {m.other_side}"
            base += f" ({m.practice}, {m.status})"
            if not redacted and m.description:
                base += f" — {m.description}"
            lines.append(base)

        suffix = f" (+{len(matched) - len(top)} more)" if len(matched) > len(top) else ""
        return "\n".join(lines) + suffix, [m.id for m in top]

    def _answer_with_llm(
        self, actor: Person, question: str, visible_matters: list[Matter], redacted: bool
    ) -> tuple[str, list[str]]:
        matched = self._match_matters(question, visible_matters)[:25]
        context_rows = []
        for m in matched:
            row = {
                "id": m.id,
                "client": m.client,
                "other_side": m.other_side,
                "practice": m.practice,
                "status": m.status,
                "team": m.team,
            }
            if not redacted:
                row["description"] = m.description
            context_rows.append(row)

        sys_prompt = (
            "Answer the user's question strictly using the provided RBAC-filtered matter records. "
            "Cite exact matter IDs in brackets like [M-101]. Never invent facts outside the records."
        )
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.llm_api_key}"},
            json={
                "model": self.llm_model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Records: {context_rows}\n\nQuestion: {question}"},
                ],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        answer = resp.json()["choices"][0]["message"]["content"]
        cited = list(dict.fromkeys(re.findall(r"M-\d+", answer)))
        return answer, cited
