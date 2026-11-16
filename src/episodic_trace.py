"""Structured episodic memory with provenance and verification state.

The existing Stage 2 Memory stores text events. This module stores complete
episodes so later retrieval can distinguish a verified experience from an
untrusted or incomplete one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from task_graph import StepResult, TaskGraph


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[\w]+", text.lower()))


@dataclass(frozen=True)
class Episode:
    episode_id: str
    goal: str
    graph: TaskGraph
    results: tuple[StepResult, ...]
    verified: bool
    provenance: tuple[str, ...] = ()


@dataclass
class EpisodicStore:
    episodes: list[Episode] = field(default_factory=list)

    def append(self, episode: Episode) -> None:
        if any(item.episode_id == episode.episode_id for item in self.episodes):
            raise ValueError(f"duplicate episode id: {episode.episode_id}")
        self.episodes.append(episode)

    def search(self, query: str, k: int = 3, verified_only: bool = True) -> list[Episode]:
        terms = _tokens(query)
        scored: list[tuple[int, int, Episode]] = []
        for index, episode in enumerate(self.episodes):
            if verified_only and not episode.verified:
                continue
            score = len(terms & _tokens(episode.goal))
            if score:
                scored.append((score, index, episode))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [episode for _, _, episode in scored[:k]]