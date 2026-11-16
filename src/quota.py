"""Explicit count/cost quota windows for live experiments."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QuotaWindow:
    name: str
    max_calls: int
    max_cost: float
    calls: int = 0
    cost: float = 0.0

    def acquire(self, estimated_cost: float = 0.0) -> bool:
        if self.calls >= self.max_calls:
            return False
        if self.cost + estimated_cost > self.max_cost:
            return False
        self.calls += 1
        return True

    def record_cost(self, value: float) -> None:
        if value < 0:
            raise ValueError("cost must be non-negative")
        self.cost += value


@dataclass
class QuotaController:
    windows: tuple[QuotaWindow, ...]
    current: int = 0

    def acquire(self, estimated_cost: float = 0.0) -> QuotaWindow | None:
        while self.current < len(self.windows):
            window = self.windows[self.current]
            if window.acquire(estimated_cost):
                return window
            self.current += 1
        return None

    def record_cost(self, window: QuotaWindow, value: float) -> None:
        window.record_cost(value)

    def report(self) -> list[dict[str, float | int | str]]:
        return [
            {
                "name": window.name,
                "calls": window.calls,
                "cost": window.cost,
                "max_calls": window.max_calls,
                "max_cost": window.max_cost,
            }
            for window in self.windows
        ]