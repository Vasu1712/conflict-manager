"""Deterministic firm conflict-of-interest policy engine."""

from __future__ import annotations

import threading

from .database import FirmDatabase
from .graph import CorporateGraph, EntityResolver, compact_key
from .models import ConflictMatch, ConflictResult, ExtractedIntake, Matter, OwnershipHop, Verdict


class ConflictPolicyEngine:
    """Evaluates extracted intake parties against the firm's deterministic conflict rules.

    Firm Policy:
    - Real hit:
        1. Work is against a current (Open) client or its >50% corporate group.
        2. Work involves the other side of an Open matter for a *different* client
           (or that other side's >50% corporate group).
    - Needs a check:
        1. Facts cannot settle it (missing or unnamed party / material ambiguity).
        2. Work is against a former (Closed) client or its >50% corporate group.
    - Clear:
        Neither applies.
    """

    def __init__(self, db: FirmDatabase) -> None:
        self.db = db
        # evaluate() rebuilds the indexes on self; intake and approval threads must not interleave.
        self._lock = threading.Lock()
        self._refresh_indexes()

    def _refresh_indexes(self) -> None:
        self.companies = self.db.list_companies()
        self.matters = self.db.list_matters(include_description=True)
        extra_entities: list[str] = []
        for m in self.matters:
            if m.client:
                extra_entities.append(m.client)
            if m.other_side:
                extra_entities.append(m.other_side)
        self.resolver = EntityResolver(self.companies, extra_entities=extra_entities)
        self.graph = CorporateGraph(self.db.list_ownership())

        # Index matters by canonical entity name of client and other_side
        self.open_by_client: dict[str, list[Matter]] = {}
        self.closed_by_client: dict[str, list[Matter]] = {}
        self.open_by_other_side: dict[str, list[Matter]] = {}

        for m in self.matters:
            c_res = self.resolver.resolve(m.client)
            c_key = compact_key(c_res.canonical_name)
            if m.status.lower() == "open":
                self.open_by_client.setdefault(c_key, []).append(m)
                if m.other_side:
                    o_res = self.resolver.resolve(m.other_side)
                    o_key = compact_key(o_res.canonical_name)
                    self.open_by_other_side.setdefault(o_key, []).append(m)
            else:
                self.closed_by_client.setdefault(c_key, []).append(m)

    def evaluate(self, intake: ExtractedIntake) -> ConflictResult:
        with self._lock:
            return self._evaluate(intake)

    def _evaluate(self, intake: ExtractedIntake) -> ConflictResult:
        self._refresh_indexes()

        matches: list[ConflictMatch] = []
        info_notes: list[str] = []

        # Resolve prospective client & its >50% group so we can distinguish same-client vs different-client
        client_group_keys: set[str] = set()
        if intake.prospective_client:
            pc_res = self.resolver.resolve(intake.prospective_client)
            pc_group = self.graph.expand_group(pc_res.canonical_name)
            client_group_keys = {compact_key(k) for k in pc_group.keys()}

        # Evaluate adverse parties and other involved parties (e.g., guarantors, acquisition targets)
        parties_to_check: list[tuple[str, str]] = []
        for p in intake.adverse_parties:
            parties_to_check.append((p, "adverse_party"))
        for p in intake.other_involved_parties:
            parties_to_check.append((p, "other_involved"))

        # Also check if the prospective client itself is the other side in an open matter for a different client
        if intake.prospective_client:
            parties_to_check.append((intake.prospective_client, "prospective_client"))

        seen_match_keys: set[tuple[str, str, str]] = set()
        resolved_names: dict[str, str] = {}

        for raw_party, party_role in parties_to_check:
            res = self.resolver.resolve(raw_party)
            if res.matched_known_entity:
                resolved_names[raw_party] = res.canonical_name
            group_paths = self.graph.expand_group(res.canonical_name)

            # Record <=50% boundary links (e.g., 50/50 joint ventures) as transparent informational notes
            for bhop in self.graph.boundary_links(res.canonical_name):
                b_key = compact_key(bhop.to_entity)
                related_open = self.open_by_client.get(b_key, [])
                if related_open:
                    m_ids = ", ".join(m.id for m in related_open)
                    info_notes.append(
                        f"Boundary note: {res.canonical_name} has a {bhop.percent_owned:g}% link to "
                        f"{bhop.to_entity} (open matter {m_ids}), which does NOT exceed the >50% group threshold."
                    )

            for member, hops in group_paths.items():
                member_key = compact_key(member)
                base_chain: list[OwnershipHop] = []
                if res.alias_hop:
                    base_chain.append(res.alias_hop)
                base_chain.extend(hops)

                # Rule 1: Work is against a current client (or its group)
                if party_role in ("adverse_party", "other_involved"):
                    for m in self.open_by_client.get(member_key, []):
                        m_client_res = self.resolver.resolve(m.client)
                        if compact_key(m_client_res.canonical_name) in client_group_keys:
                            continue
                        chain = list(base_chain)
                        if compact_key(m.client) != compact_key(member):
                            chain.append(
                                OwnershipHop(
                                    from_entity=member,
                                    relation="renamed_from",
                                    to_entity=m.client,
                                )
                            )
                        dedup = (m.id, "against_current_client", member)
                        if dedup not in seen_match_keys:
                            seen_match_keys.add(dedup)
                            matches.append(
                                ConflictMatch(
                                    severity=Verdict.REAL_HIT,
                                    rule_triggered="against_current_client",
                                    extracted_party=raw_party,
                                    party_role=party_role,
                                    resolved_entity=res.canonical_name,
                                    matched_matter_id=m.id,
                                    matched_matter_status=m.status,
                                    matched_matter_client=m.client,
                                    matched_matter_other_side=m.other_side,
                                    matched_entity=member,
                                    ownership_chain=chain,
                                    explanation=(
                                        f"Acting against {raw_party} conflicts with current client "
                                        f"{m.client} in open matter {m.id}."
                                    ),
                                )
                            )

                # Rule 2: Involves the other side in an open matter for a DIFFERENT client
                for m in self.open_by_other_side.get(member_key, []):
                    m_client_res = self.resolver.resolve(m.client)
                    m_client_key = compact_key(m_client_res.canonical_name)
                    if m_client_key in client_group_keys:
                        info_notes.append(
                            f"Same-client check: {raw_party} is the other side in open matter {m.id}, "
                            f"which is already for the same client ({m.client})."
                        )
                        continue
                    chain = list(base_chain)
                    if compact_key(m.other_side) != compact_key(member):
                        chain.append(
                            OwnershipHop(
                                from_entity=member,
                                relation="renamed_from",
                                to_entity=m.other_side,
                            )
                        )
                    dedup = (m.id, "involves_other_side_open_matter", member)
                    if dedup not in seen_match_keys:
                        seen_match_keys.add(dedup)
                        matches.append(
                            ConflictMatch(
                                severity=Verdict.REAL_HIT,
                                rule_triggered="involves_other_side_open_matter",
                                extracted_party=raw_party,
                                party_role=party_role,
                                resolved_entity=res.canonical_name,
                                matched_matter_id=m.id,
                                matched_matter_status=m.status,
                                matched_matter_client=m.client,
                                matched_matter_other_side=m.other_side,
                                matched_entity=member,
                                ownership_chain=chain,
                                explanation=(
                                    f"Party {raw_party} is linked to {m.other_side}, the other side in "
                                    f"open matter {m.id} for a different client ({m.client})."
                                ),
                            )
                        )

                # Rule 3: Work is against a former (Closed) client or its group
                if party_role in ("adverse_party", "other_involved"):
                    for m in self.closed_by_client.get(member_key, []):
                        m_client_res = self.resolver.resolve(m.client)
                        if compact_key(m_client_res.canonical_name) in client_group_keys:
                            continue
                        chain = list(base_chain)
                        dedup = (m.id, "against_former_client", member)
                        if dedup not in seen_match_keys:
                            seen_match_keys.add(dedup)
                            matches.append(
                                ConflictMatch(
                                    severity=Verdict.NEEDS_CHECK,
                                    rule_triggered="against_former_client",
                                    extracted_party=raw_party,
                                    party_role=party_role,
                                    resolved_entity=res.canonical_name,
                                    matched_matter_id=m.id,
                                    matched_matter_status=m.status,
                                    matched_matter_client=m.client,
                                    matched_matter_other_side=m.other_side,
                                    matched_entity=member,
                                    ownership_chain=chain,
                                    explanation=(
                                        f"Acting against {raw_party} touches former client {m.client} "
                                        f"(closed matter {m.id}); requires manual conflict review."
                                    ),
                                )
                            )

        # Aggregate verdict with strict precedence: REAL_HIT > NEEDS_CHECK > CLEAR
        if any(m.severity == Verdict.REAL_HIT for m in matches):
            verdict = Verdict.REAL_HIT
        elif any(m.severity == Verdict.NEEDS_CHECK for m in matches) or intake.missing_facts:
            verdict = Verdict.NEEDS_CHECK
        else:
            verdict = Verdict.CLEAR

        summary = self._build_summary(verdict, matches, intake.missing_facts, info_notes)
        return ConflictResult(
            email_id=intake.email_id,
            verdict=verdict,
            matches=matches,
            missing_facts=list(intake.missing_facts),
            informational_notes=info_notes,
            injection_attempts_detected=list(intake.injection_attempts_detected),
            summary=summary,
            resolved_names=resolved_names,
        )

    @staticmethod
    def _build_summary(
        verdict: Verdict,
        matches: list[ConflictMatch],
        missing_facts: list[str],
        info_notes: list[str],
    ) -> str:
        if verdict == Verdict.REAL_HIT:
            hits = [m for m in matches if m.severity == Verdict.REAL_HIT]
            details = "; ".join(f"{h.matched_matter_id} ({h.rule_triggered})" for h in hits)
            return f"REAL HIT: {len(hits)} blocking conflict(s) found — {details}."
        if verdict == Verdict.NEEDS_CHECK:
            reasons: list[str] = []
            if missing_facts:
                reasons.append("missing facts: " + "; ".join(missing_facts))
            former = [m for m in matches if m.severity == Verdict.NEEDS_CHECK]
            if former:
                reasons.append(
                    "former client link(s): " + ", ".join(f"{m.matched_matter_id} ({m.matched_matter_client})" for m in former)
                )
            return "NEEDS A CHECK: " + " | ".join(reasons) + "."
        note_suffix = f" ({len(info_notes)} informational note(s))" if info_notes else ""
        return f"CLEAR: No active or former client conflicts found under firm policy{note_suffix}."
