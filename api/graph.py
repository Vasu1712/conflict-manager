"""Deterministic entity resolution and >50% corporate ownership graph traversal."""

from __future__ import annotations

import re
from collections import defaultdict, deque
from dataclasses import dataclass

from .models import Company, OwnershipEdge, OwnershipHop

# Longer forms come before "ltd"/"limited": the first suffix that matches is removed.
LEGAL_SUFFIXES = (
    "pvt ltd",
    "pvt limited",
    "p ltd",  # "(P) Ltd", the Indian short form of Pvt Ltd, once punctuation is stripped
    "p limited",
    "private limited",
    "private ltd",
    "ltd",
    "limited",
    "llp",
    "llc",
    "inc",
    "corp",
    "corporation",
    "plc",
)


def normalize_name(name: str) -> str:
    """Lowercase, strip punctuation, and remove legal entity suffixes."""
    text = re.sub(r"[^a-z0-9\s]", " ", name.lower()).strip()
    text = re.sub(r"\s+", " ", text)
    changed = True
    while changed:
        changed = False
        for suffix in LEGAL_SUFFIXES:
            if text.endswith(" " + suffix):
                text = text[: -(len(suffix) + 1)].strip()
                changed = True
                break
    return text


def compact_key(name: str) -> str:
    """Remove whitespace after suffix normalization so 'Zenith Cold Chain' == 'Zenith Coldchain'."""
    return normalize_name(name).replace(" ", "")


def compact_text(text: str) -> str:
    """Lowercase alphanumerics only, for containment checks of compact keys within free text."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def token_text(text: str) -> str:
    """Free text as ' word word ' (lowercase, punctuation removed) for whole-word phrase matching."""
    return " " + re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]", " ", text.lower())).strip() + " "


@dataclass(frozen=True)
class ResolutionResult:
    canonical_name: str
    matched_known_entity: bool
    alias_hop: OwnershipHop | None = None


class EntityResolver:
    """Resolves raw party names to canonical company/entity names without substring false positives."""

    def __init__(self, companies: list[Company], extra_entities: list[str] | None = None) -> None:
        self.canonical_by_compact: dict[str, str] = {}
        self.previous_to_current: dict[str, tuple[str, str]] = {}
        self.current_to_previous: dict[str, str] = {}

        for comp in companies:
            ck = compact_key(comp.name)
            if ck:
                self.canonical_by_compact[ck] = comp.name
            if comp.previous_name:
                pk = compact_key(comp.previous_name)
                if pk:
                    self.previous_to_current[pk] = (comp.name, comp.previous_name)
                self.current_to_previous[comp.name] = comp.previous_name

        for ent in extra_entities or []:
            ck = compact_key(ent)
            if ck and ck not in self.canonical_by_compact and ck not in self.previous_to_current:
                self.canonical_by_compact[ck] = ent.strip()

    def resolve(self, raw_name: str) -> ResolutionResult:
        cleaned = raw_name.strip()
        ck = compact_key(cleaned)
        if not ck:
            return ResolutionResult(canonical_name=cleaned, matched_known_entity=False)

        # 1. Exact compact match on current canonical name
        if ck in self.canonical_by_compact:
            return ResolutionResult(canonical_name=self.canonical_by_compact[ck], matched_known_entity=True)

        # 2. Exact compact match on previous name
        if ck in self.previous_to_current:
            current_name, prev_name = self.previous_to_current[ck]
            return ResolutionResult(
                canonical_name=current_name,
                matched_known_entity=True,
                alias_hop=OwnershipHop(
                    from_entity=prev_name,
                    relation="renamed_to",
                    to_entity=current_name,
                ),
            )

        # No loose substring fallback (prevents 'Lotus Ceramics' matching 'Lotus Finserv')
        return ResolutionResult(canonical_name=cleaned, matched_known_entity=False)

    def all_known_names_for(self, canonical_name: str) -> list[tuple[str, OwnershipHop | None]]:
        """Return canonical name plus its previous name (if any) with an explicit hop."""
        out: list[tuple[str, OwnershipHop | None]] = [(canonical_name, None)]
        prev = self.current_to_previous.get(canonical_name)
        if prev:
            out.append(
                (
                    prev,
                    OwnershipHop(
                        from_entity=canonical_name,
                        relation="renamed_from",
                        to_entity=prev,
                    ),
                )
            )
        return out


class CorporateGraph:
    """Undirected >50% ownership graph for corporate group expansion and path tracing."""

    def __init__(self, edges: list[OwnershipEdge]) -> None:
        self.group_adj: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
        self.non_group_adj: dict[str, list[tuple[str, float, str]]] = defaultdict(list)

        for edge in edges:
            if edge.percent_owned > 50.0:
                self.group_adj[edge.parent].append((edge.company, edge.percent_owned, "owns"))
                self.group_adj[edge.company].append((edge.parent, edge.percent_owned, "owned_by"))
            else:
                self.non_group_adj[edge.parent].append((edge.company, edge.percent_owned, "owns"))
                self.non_group_adj[edge.company].append((edge.parent, edge.percent_owned, "owned_by"))

    def expand_group(self, canonical_name: str) -> dict[str, list[OwnershipHop]]:
        """BFS over strictly >50% ownership links returning shortest path to every group member."""
        paths: dict[str, list[OwnershipHop]] = {canonical_name: []}
        queue: deque[str] = deque([canonical_name])
        while queue:
            curr = queue.popleft()
            for nxt, pct, rel in self.group_adj.get(curr, []):
                if nxt not in paths:
                    hop = OwnershipHop(
                        from_entity=curr,
                        relation=rel,  # type: ignore[arg-type]
                        percent_owned=pct,
                        to_entity=nxt,
                    )
                    paths[nxt] = paths[curr] + [hop]
                    queue.append(nxt)
        return paths

    def boundary_links(self, canonical_name: str) -> list[OwnershipHop]:
        """Return direct <=50% links (e.g., 50/50 JVs) for transparent informational notes."""
        hops: list[OwnershipHop] = []
        for nxt, pct, rel in self.non_group_adj.get(canonical_name, []):
            hops.append(
                OwnershipHop(
                    from_entity=canonical_name,
                    relation=rel,  # type: ignore[arg-type]
                    percent_owned=pct,
                    to_entity=nxt,
                )
            )
        return hops
