from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forward_model import HistoryForwardModel, PersistenceBaseline, collect_phase1_data
from relative_acceptance import (
    FutureInputBatch,
    FutureObservationBatch,
    RelativeAcceptanceSession,
    RelativeStatus,
    future_batch_from_trajectory,
)


def _fixture():
    train, test = collect_phase1_data(train_count=16, test_count=4, steps=40)
    model = HistoryForwardModel().fit(train)
    baseline = PersistenceBaseline(model._vocabulary)
    inputs = []
    outputs = []
    for index, trajectory in enumerate(test[:2]):
        future_inputs, future_outputs = future_batch_from_trajectory(
            f"test-{index}", 1000 + index, trajectory.observations, trajectory.actions
        )
        inputs.append(future_inputs)
        outputs.append(future_outputs)
    return train, model, baseline, inputs, outputs


def test_relative_acceptance_is_verified_without_exact_match():
    train, model, baseline, inputs, outputs = _fixture()
    session = RelativeAcceptanceSession()
    commitment = session.freeze(
        model_version="test-model",
        candidate=model,
        alternative=baseline,
        batches=inputs,
    )
    result = session.reveal(outputs)
    assert commitment
    assert result.status == RelativeStatus.VERIFIED_RELATIVE
    assert result.accepted is True
    assert result.candidate.log_loss < result.alternative.log_loss
    assert result.events == ("freeze", "reveal")


def test_current_history_model_is_rejected_against_action_only():
    train, test = collect_phase1_data(
        train_count=64, test_count=8, steps=40
    )
    model = HistoryForwardModel().fit(train)
    action_only = HistoryForwardModel().fit(train, use_history=False)
    inputs = []
    outputs = []
    for index, trajectory in enumerate(test[:2]):
        future_inputs, future_outputs = future_batch_from_trajectory(
            f"gate-{index}", 5000 + index,
            trajectory.observations, trajectory.actions,
        )
        inputs.append(future_inputs)
        outputs.append(future_outputs)
    session = RelativeAcceptanceSession()
    session.freeze(
        model_version="history-v1",
        candidate=model,
        alternative=action_only,
        batches=inputs,
    )
    result = session.reveal(outputs)
    assert result.status == RelativeStatus.REJECTED
    assert result.accepted is False
    assert result.candidate.log_loss > result.alternative.log_loss


def test_reveal_before_freeze_is_invalid():
    session = RelativeAcceptanceSession()
    result = session.reveal(
        (FutureObservationBatch("missing", ()),)
    )
    assert result.status == RelativeStatus.INVALID_RUN
    assert result.accepted is False


def test_mismatch_closes_session_and_blocks_reselection():
    _, model, baseline, inputs, outputs = _fixture()
    session = RelativeAcceptanceSession()
    session.freeze(
        model_version="test-model",
        candidate=model,
        alternative=baseline,
        batches=inputs,
    )
    bad = tuple(
        FutureObservationBatch(
            future_input.batch_id,
            (future_input.history[-1],) * len(future_input.actions),
        )
        for future_input in inputs
    )
    result = session.reveal(bad)
    assert result.status == RelativeStatus.REJECTED
    assert result.accepted is False
    try:
        session.freeze(
            model_version="replacement",
            candidate=model,
            alternative=baseline,
            batches=inputs,
        )
    except RuntimeError:
        pass
    else:
        raise AssertionError("re-selection after reveal must be rejected")


def test_duplicate_and_training_overlap_are_rejected():
    train, model, baseline, inputs, _ = _fixture()
    duplicate = RelativeAcceptanceSession()
    try:
        duplicate.freeze(
            model_version="test-model",
            candidate=model,
            alternative=baseline,
            batches=(inputs[0], inputs[0]),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate future inputs must be rejected")

    overlap = RelativeAcceptanceSession(
        training_input_fingerprints=(inputs[0].fingerprint(),)
    )
    try:
        overlap.freeze(
            model_version="test-model",
            candidate=model,
            alternative=baseline,
            batches=(inputs[0],),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("training/future overlap must be rejected")