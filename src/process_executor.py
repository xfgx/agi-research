"""Process-isolated execution for safe, declarative task-graph primitives.

The parent process owns the graph, allowlist, safety decision, timeout, and
memory budget. A worker receives one versioned JSON request, executes one
registered operation, and returns one versioned JSON response. It cannot see
the parent's graph, sibling outputs, or Python callables.
"""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from cognitive_loop import _resolve_args
from episodic_trace import Episode, EpisodicStore
from safety import SafetyGate
from task_graph import PlanVerifier, StepResult, TaskGraph

try:  # Unix provides RLIMIT_AS; the process boundary still works elsewhere.
    import resource
except ImportError:  # pragma: no cover - platform dependent
    resource = None


IPC_VERSION = 1
MAX_IPC_BYTES = 128 * 1024
MAX_OUTPUT_CHARS = 64 * 1024


@dataclass(frozen=True)
class ProcessLimits:
    timeout_seconds: float = 2.0
    memory_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        if not 0.001 <= self.timeout_seconds <= 30.0:
            raise ValueError("timeout_seconds must be between 0.001 and 30")
        if not 16 * 1024 * 1024 <= self.memory_bytes <= 2 * 1024 * 1024 * 1024:
            raise ValueError("memory_bytes must be between 16 MiB and 2 GiB")


@dataclass(frozen=True)
class ProcessResult:
    ok: bool
    output: str = ""
    error: str = ""
    timed_out: bool = False
    memory_limit_enforced: bool = False
    exit_code: int | None = None


@dataclass(frozen=True)
class ProcessTool:
    name: str
    operation: str
    validate_args: Callable[[dict], None] | None = None
    verify_output: Callable[[str], bool] | None = None
    sensitive: bool = False
    parallel_safe: bool = True


def _require_text(args: dict) -> None:
    if set(args) != {"text"} or not isinstance(args["text"], str):
        raise ValueError("arguments must contain exactly text:string")
    if not args["text"] or len(args["text"]) > 2000:
        raise ValueError("text must be non-empty and <= 2000 characters")


def _require_two_texts(args: dict) -> None:
    if set(args) != {"left", "right"} or any(
        not isinstance(args[key], str) for key in ("left", "right")
    ):
        raise ValueError("arguments must contain exactly left:string and right:string")
    if any(len(args[key]) > 2000 for key in ("left", "right")):
        raise ValueError("text arguments must be <= 2000 characters")


def _require_prefix(args: dict) -> None:
    if set(args) != {"text", "prefix"} or any(
        not isinstance(args[key], str) for key in ("text", "prefix")
    ):
        raise ValueError("arguments must contain text:string and prefix:string")
    if not args["text"] or len(args["text"]) > 2000 or len(args["prefix"]) > 200:
        raise ValueError("text or prefix exceeds its bound")


def _require_suffix(args: dict) -> None:
    if set(args) != {"text", "suffix"} or any(
        not isinstance(args[key], str) for key in ("text", "suffix")
    ):
        raise ValueError("arguments must contain text:string and suffix:string")
    if not args["text"] or len(args["text"]) > 2000 or len(args["suffix"]) > 200:
        raise ValueError("text or suffix exceeds its bound")


def _require_sleep(args: dict) -> None:
    if set(args) != {"text", "milliseconds"}:
        raise ValueError("arguments must contain text and milliseconds")
    if not isinstance(args["text"], str) or not isinstance(args["milliseconds"], int):
        raise ValueError("invalid sleep arguments")
    if not args["text"] or not 0 <= args["milliseconds"] <= 250:
        raise ValueError("sleep must be bounded to 0..250 milliseconds")


def _require_allocation(args: dict) -> None:
    if set(args) != {"bytes"} or not isinstance(args["bytes"], int):
        raise ValueError("arguments must contain bytes:int")
    if not 0 <= args["bytes"] <= 512 * 1024 * 1024:
        raise ValueError("allocation request exceeds bound")


def _echo(args: dict) -> str:
    return args["text"]


def _upper(args: dict) -> str:
    return args["text"].upper()


def _lower(args: dict) -> str:
    return args["text"].lower()


def _casefold(args: dict) -> str:
    return args["text"].casefold()


def _trim(args: dict) -> str:
    return args["text"].strip()


def _reverse(args: dict) -> str:
    return args["text"][::-1]


def _length(args: dict) -> str:
    return str(len(args["text"]))


def _word_count(args: dict) -> str:
    return str(len(args["text"].split()))


def _replace_spaces(args: dict) -> str:
    return args["text"].replace(" ", "_")


def _concat(args: dict) -> str:
    return args["left"] + args["right"]


def _prefix(args: dict) -> str:
    return args["prefix"] + args["text"]


def _suffix(args: dict) -> str:
    return args["text"] + args["suffix"]


def _sha256(args: dict) -> str:
    return hashlib.sha256(args["text"].encode("utf-8")).hexdigest()


def _sleep_text(args: dict) -> str:
    """Bounded timing primitive used only for local scheduling benchmarks."""
    time.sleep(args["milliseconds"] / 1000)
    return args["text"]


def _allocate_bytes(args: dict) -> str:
    """Test-only operation used to prove a worker memory limit."""
    block = bytearray(args["bytes"])
    block[0:1] = b"x" if block else b""
    return str(len(block))


PROCESS_PRIMITIVES: dict[str, Callable[[dict], str]] = {
    "echo_text": _echo,
    "uppercase_text": _upper,
    "lowercase_text": _lower,
    "casefold_text": _casefold,
    "trim_text": _trim,
    "reverse_text": _reverse,
    "text_length": _length,
    "word_count": _word_count,
    "replace_spaces": _replace_spaces,
    "concat_text": _concat,
    "prefix_text": _prefix,
    "suffix_text": _suffix,
    "sha256_text": _sha256,
    "sleep_text": _sleep_text,
    "allocate_bytes": _allocate_bytes,
}


def _validator_for(operation: str):
    if operation in {
        "echo_text", "uppercase_text", "lowercase_text", "casefold_text",
        "trim_text", "reverse_text", "text_length", "word_count",
        "replace_spaces", "sha256_text",
    }:
        return _require_text
    if operation == "concat_text":
        return _require_two_texts
    if operation in {"prefix_text", "suffix_text"}:
        return _require_prefix if operation == "prefix_text" else _require_suffix
    if operation == "sleep_text":
        return _require_sleep
    if operation == "allocate_bytes":
        return _require_allocation
    return None


def _verify_for(operation: str):
    if operation in {"text_length", "word_count", "allocate_bytes"}:
        return lambda output: output.isdigit()
    if operation == "sha256_text":
        return lambda output: len(output) == 64 and all(
            char in "0123456789abcdef" for char in output
        )
    return lambda output: isinstance(output, str)


def make_process_tools(
    operations: tuple[str, ...] | None = None,
) -> dict[str, ProcessTool]:
    selected = operations or tuple(PROCESS_PRIMITIVES)
    if any(operation not in PROCESS_PRIMITIVES for operation in selected):
        raise ValueError("unknown process primitive")
    return {
        operation: ProcessTool(
            operation,
            operation,
            validate_args=_validator_for(operation),
            verify_output=_verify_for(operation),
        )
        for operation in selected
    }


def _memory_limit() -> int | None:
    if resource is None or not hasattr(resource, "RLIMIT_AS"):
        return None
    return resource.RLIMIT_AS


def _apply_memory_limit(memory_bytes: int) -> bool:
    limit = _memory_limit()
    if limit is None:
        return False
    try:
        _soft, hard = resource.getrlimit(limit)
        bounded_hard = memory_bytes if hard == resource.RLIM_INFINITY else min(hard, memory_bytes)
        resource.setrlimit(limit, (min(memory_bytes, bounded_hard), bounded_hard))
        return True
    except (OSError, ValueError):
        return False


def _response(connection, request_id: str, ok: bool, output: str = "", error: str = "", enforced: bool = False) -> None:
    payload = {
        "version": IPC_VERSION,
        "request_id": request_id,
        "ok": ok,
        "output": output if len(output) <= MAX_OUTPUT_CHARS else "",
        "error": error or ("output exceeds IPC limit" if len(output) > MAX_OUTPUT_CHARS else ""),
        "memory_limit_enforced": enforced,
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) <= MAX_IPC_BYTES:
        connection.send_bytes(encoded)


def _worker_main(connection, expected_operation: str, limits: ProcessLimits) -> None:
    enforced = _apply_memory_limit(limits.memory_bytes)
    try:
        request = json.loads(connection.recv_bytes(MAX_IPC_BYTES).decode("utf-8"))
        if (
            not isinstance(request, dict)
            or request.get("version") != IPC_VERSION
            or request.get("operation") != expected_operation
            or not isinstance(request.get("request_id"), str)
            or not isinstance(request.get("args"), dict)
        ):
            raise ValueError("invalid IPC request")
        operation = PROCESS_PRIMITIVES.get(expected_operation)
        if operation is None:
            raise ValueError("operation is not registered in worker")
        output = operation(request["args"])
        if not isinstance(output, str):
            raise ValueError("worker operation must return text")
        _response(connection, request["request_id"], True, output, enforced=enforced)
    except MemoryError:
        try:
            _response(connection, "memory", False, error="worker memory limit exceeded", enforced=enforced)
        except (BrokenPipeError, OSError):
            pass
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        try:
            _response(connection, "error", False, error=str(exc), enforced=enforced)
        except (BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


def run_isolated(
    operation: str,
    args: dict,
    limits: ProcessLimits | None = None,
) -> ProcessResult:
    """Execute one registered operation in a fresh process over JSON IPC."""
    if operation not in PROCESS_PRIMITIVES:
        return ProcessResult(False, error="operation is not allowlisted")
    limits = limits or ProcessLimits()
    request_id = uuid.uuid4().hex
    request = {
        "version": IPC_VERSION,
        "request_id": request_id,
        "operation": operation,
        "args": args,
        "limits": {
            "timeout_seconds": limits.timeout_seconds,
            "memory_bytes": limits.memory_bytes,
        },
    }
    try:
        encoded = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return ProcessResult(False, error=f"invalid IPC arguments: {exc}")
    if len(encoded) > MAX_IPC_BYTES:
        return ProcessResult(False, error="IPC request exceeds limit")

    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe(duplex=True)
    worker = context.Process(target=_worker_main, args=(child, operation, limits))
    worker.start()
    child.close()
    try:
        parent.send_bytes(encoded)
        if not parent.poll(limits.timeout_seconds):
            worker.terminate()
            worker.join(timeout=0.5)
            if worker.is_alive() and hasattr(worker, "kill"):
                worker.kill()
                worker.join(timeout=0.5)
            return ProcessResult(
                False,
                error="worker timeout",
                timed_out=True,
                exit_code=worker.exitcode,
            )
        raw = parent.recv_bytes(MAX_IPC_BYTES)
    except (EOFError, OSError) as exc:
        worker.join(timeout=0.5)
        return ProcessResult(False, error=f"worker IPC failure: {exc}", exit_code=worker.exitcode)
    finally:
        parent.close()
    worker.join(timeout=0.5)
    try:
        response = json.loads(raw.decode("utf-8"))
        if (
            not isinstance(response, dict)
            or response.get("version") != IPC_VERSION
            or response.get("request_id") not in {request_id, "memory", "error"}
            or not isinstance(response.get("ok"), bool)
            or not isinstance(response.get("memory_limit_enforced"), bool)
        ):
            raise ValueError("invalid IPC response")
    except (UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return ProcessResult(False, error=f"invalid IPC response: {exc}", exit_code=worker.exitcode)
    if response["ok"]:
        return ProcessResult(
            True,
            output=str(response.get("output", "")),
            memory_limit_enforced=response["memory_limit_enforced"],
            exit_code=worker.exitcode,
        )
    return ProcessResult(
        False,
        error=str(response.get("error", "worker rejected request")),
        memory_limit_enforced=response["memory_limit_enforced"],
        exit_code=worker.exitcode,
    )


@dataclass
class ProcessIsolatedTaskExecutor:
    """Run every eligible step in a fresh, resource-bounded worker process."""

    tools: Mapping[str, ProcessTool]
    gate: SafetyGate
    verifier: PlanVerifier
    limits: ProcessLimits = ProcessLimits()
    episodes: EpisodicStore | None = None
    max_workers: int = 4

    def __post_init__(self) -> None:
        if self.max_workers < 1:
            raise ValueError("max_workers must be positive")

    def _run_step(self, step, outputs: dict[str, str], gate_lock: threading.Lock) -> StepResult:
        tool = self.tools.get(step.tool or "")
        if tool is None:
            return StepResult(step.step_id, False, f"unknown or non-isolatable tool: {step.tool}")
        try:
            resolved = _resolve_args(copy.deepcopy(dict(step.args)), outputs)
            if tool.validate_args is not None:
                tool.validate_args(resolved)
        except (TypeError, ValueError) as exc:
            return StepResult(step.step_id, False, f"invalid tool arguments: {exc}")
        with gate_lock:
            decision = self.gate.check(tool, resolved)
        if not decision.allowed:
            return StepResult(step.step_id, False, decision.reason)
        result = run_isolated(tool.operation, resolved, self.limits)
        if not result.ok:
            return StepResult(step.step_id, False, result.error)
        if tool.verify_output is not None and not tool.verify_output(result.output):
            return StepResult(step.step_id, False, "tool output failed verification")
        return StepResult(
            step.step_id,
            True,
            result.output,
            approved=decision.allowed if tool.sensitive else True,
        )

    def execute(self, graph: TaskGraph, episode_id: str | None = None) -> "ExecutionReport":
        from cognitive_loop import ExecutionReport

        remaining = {step.step_id for step in graph.steps}
        completed: set[str] = set()
        failed: set[str] = set()
        outputs: dict[str, str] = {}
        by_id: dict[str, StepResult] = {}
        parallel_batches: list[tuple[str, ...]] = []
        gate_lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            while remaining:
                order = graph.topological_order()
                ready = [
                    step_id for step_id in order
                    if step_id in remaining
                    and set(graph.step(step_id).depends_on) <= completed
                ]
                blocked = [
                    step_id for step_id in order
                    if step_id in remaining
                    and set(graph.step(step_id).depends_on) & failed
                ]
                for step_id in blocked:
                    by_id[step_id] = StepResult(step_id, False, "dependency failed")
                    failed.add(step_id)
                    remaining.remove(step_id)
                if not ready:
                    if not blocked:
                        for step_id in sorted(remaining):
                            by_id[step_id] = StepResult(step_id, False, "executor could not make progress")
                            failed.add(step_id)
                        remaining.clear()
                    continue
                batch = tuple(ready)
                if len(batch) > 1 and self.max_workers > 1:
                    parallel_batches.append(batch)
                futures = {
                    step_id: pool.submit(
                        self._run_step,
                        graph.step(step_id),
                        dict(outputs),
                        gate_lock,
                    )
                    for step_id in ready
                }
                for step_id in ready:
                    by_id[step_id] = futures[step_id].result()
                for step_id in ready:
                    result = by_id[step_id]
                    remaining.remove(step_id)
                    if result.ok:
                        completed.add(step_id)
                        outputs[step_id] = result.output
                    else:
                        failed.add(step_id)
        result_tuple = tuple(by_id[step_id] for step_id in graph.topological_order())
        verification = self.verifier.verify(graph, result_tuple)
        sink_results = tuple(by_id[step_id] for step_id in graph.sink_ids())
        stored_id = None
        if self.episodes is not None and episode_id is not None:
            self.episodes.append(Episode(
                episode_id, graph.goal, graph, result_tuple,
                verification.accepted, provenance=("ProcessIsolatedTaskExecutor",),
            ))
            stored_id = episode_id
        return ExecutionReport(
            graph,
            result_tuple,
            verification.accepted,
            verification.reason,
            stored_id,
            sink_results,
            tuple(parallel_batches),
            "process-concurrent",
        )