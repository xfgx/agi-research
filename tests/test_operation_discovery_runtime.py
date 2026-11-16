from __future__ import annotations

from operation_discovery_runtime import DiscoveryTask, OperationDiscoveryRuntime
from open_world_synthesis import SynthesisExample


def _task() -> DiscoveryTask:
    training = (
        SynthesisExample((1, 4, 9), (3, 5)),
        SynthesisExample((2, 5, 10, 11), (3, 5, 1)),
    )
    held_out = (SynthesisExample((7, 8, 12), (1, 4)),)
    return DiscoveryTask("delta", training, held_out, (-2, 3, 9), (5, 6))


def test_only_held_out_verified_programs_reach_effect_boundary():
    runtime = OperationDiscoveryRuntime()
    task = _task()
    rejected = runtime.admit_and_apply(task, "reverse(input)")
    assert rejected.accepted is False
    assert runtime.admitted("delta") is False
    accepted = runtime.admit_and_apply(task, "map_sub(pairwise(input))")
    assert accepted.accepted is True
    assert accepted.output == (5, 6)
    assert runtime.run_admitted("delta", (5, 8, 10)) == (3, 2)


def test_unadmitted_operation_cannot_execute():
    runtime = OperationDiscoveryRuntime()
    try:
        runtime.run_admitted("missing", (1, 2))
    except PermissionError:
        pass
    else:
        raise AssertionError("unadmitted operation executed")
