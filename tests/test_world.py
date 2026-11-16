from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from phase0_world import run_audit
from world import Action, MajorityStateDecoder, RelationalWorld, run_random_episode


def test_world_returns_consequences_without_hidden_state():
    world = RelationalWorld(seed=7, latent_key=0x1234)
    observation = world.step(Action("inspect", "atrium"))
    assert observation.time == 1
    assert "latent_key" not in observation.payload
    assert "locations" not in observation.payload
    assert world.time == 1


def test_time_is_monotonic_and_world_has_no_reset_or_query_surface():
    world = RelationalWorld(seed=9)
    assert not hasattr(world, "reset")
    assert not hasattr(world, "query")
    first = world.step(Action("wait"))
    second = world.step(Action("wait"))
    assert (first.time, second.time) == (1, 2)


def test_random_episode_is_bounded_and_replayable():
    first = run_random_episode(RelationalWorld(seed=11), agent_seed=12, steps=8)
    second = run_random_episode(RelationalWorld(seed=11), agent_seed=12, steps=8)
    assert first.public_history() == second.public_history()
    assert len(first.actions) == len(first.observations) == 8
    assert first.hidden_state_digest == second.hidden_state_digest


def test_decoder_is_separate_from_world_and_traces_do_not_leak_state():
    train = tuple(
        run_random_episode(
            RelationalWorld(seed=100 + index),
            agent_seed=200 + index,
            steps=16,
        )
        for index in range(16)
    )
    test = tuple(
        run_random_episode(
            RelationalWorld(seed=300 + index),
            agent_seed=400 + index,
            steps=16,
        )
        for index in range(16)
    )
    decoder = MajorityStateDecoder()
    decoder.fit(train)
    exact = sum(
        decoder.predict_state_digest(trace.public_history())
        == trace.hidden_state_digest
        for trace in test
    )
    assert exact == 0


def test_phase0_transition_criterion_passes_for_bounded_audit():
    report = run_audit(train_count=16, test_count=32, steps=16)
    assert report["criterion"]["passed"] is True
    assert report["full_state_exact_accuracy"] < 0.10