"""
Stage 2: Memory — episodic + semantic store with simple retrieval.

- Episodic: an ordered log of (kind, text) events the agent saw/did.
- Semantic: key -> value facts the agent chose to remember.

Retrieval is deliberately simple (exact key for facts; keyword overlap for the
episodic log). Stage 2 shows that persisting information across turns raises
task success versus having no memory — not a sophisticated retriever yet.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\w]+", text.lower()))


@dataclass
class Memory:
    facts: dict[str, str] = field(default_factory=dict)
    episodic: list[tuple[str, str]] = field(default_factory=list)

    # --- semantic ---------------------------------------------------------
    def remember(self, key: str, value: str) -> None:
        self.facts[key.strip().lower()] = value
        self.episodic.append(("remember", f"{key} = {value}"))

    def recall(self, key: str) -> str | None:
        return self.facts.get(key.strip().lower())

    # --- episodic ---------------------------------------------------------
    def log(self, kind: str, text: str) -> None:
        self.episodic.append((kind, text))

    def search(self, query: str, k: int = 3) -> list[str]:
        q = _tokens(query)
        scored = []
        for _, text in self.episodic:
            overlap = len(q & _tokens(text))
            if overlap:
                scored.append((overlap, text))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [t for _, t in scored[:k]]
