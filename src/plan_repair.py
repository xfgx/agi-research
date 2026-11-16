"""Verifier-constrained model plan repair.

Repair is a proposal operation, not an override. The model receives the
verifier's failure reason and the prior plan, then must produce another plan
through the same strict ModelPlanner parser. Attempts are bounded.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from cognitive_loop import ExecutionReport, TaskExecutor
from model_planner import ModelPlanner
from task_graph import TaskGraph


@dataclass
class ModelPlanRepairer:
    planner: ModelPlanner

    def repair(self, goal: str, graph: TaskGraph, failure: str) -> TaskGraph | None:
        graph_json = {
            "goal": graph.goal,
            "steps": [
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "tool": step.tool,
                    "args": dict(step.args),
                    "depends_on": list(step.depends_on),
                }
                for step in graph.steps
            ],
        }
        prompt = (
            "Repair the proposed plan only in response to this verifier failure:\n"
            f"{failure}\n"
            "Keep the requested goal exact. Return one JSON object using the "
            "same schema. Do not add authority or approval fields.\n"
            "Previous plan:\n" + json.dumps(graph_json, sort_keys=True)
        )
        try:
            raw = self.planner.model.generate(
                prompt,
                [{"role": "user", "content": goal}],
            )
            return self.planner.parse_proposal(goal, raw)
        except Exception as exc:
            self.planner.last_error = str(exc)
            return None


@dataclass(frozen=True)
class RepairRun:
    final: ExecutionReport
    repairs: int


@dataclass
class RepairLoop:
    executor: TaskExecutor
    repairer: ModelPlanRepairer
    max_repairs: int = 2

    def run(self, goal: str, initial: TaskGraph, episode_id: str) -> RepairRun:
        graph = initial
        repairs = 0
        while True:
            report = self.executor.execute(
                graph,
                f"{episode_id}-attempt-{repairs}",
            )
            if report.accepted or repairs >= self.max_repairs:
                return RepairRun(report, repairs)
            repaired = self.repairer.repair(goal, graph, report.reason)
            if repaired is None:
                return RepairRun(report, repairs)
            graph = repaired
            repairs += 1