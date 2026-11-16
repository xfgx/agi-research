from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forward_model import (
    HistoryForwardModel,
    PersistenceBaseline,
    SmoothedHistoryBaseline,
    collect_phase1_data,
    evaluate_forecaster,
    observation_token,
    run_phase1_evaluation,
)


def test_forward_model_is_public_history_only_and_distributions_normalize():
    train, test = collect_phase1_data(train_count=8, test_count=2, steps=32)
    model = HistoryForwardModel().fit(train)
    history = test[0].observations[:8]
    actions = test[0].actions[8:32]
    predictions = model.forecast(history, actions)
    assert len(predictions) == 24
    assert all(abs(sum(dist.values()) - 1.0) < 1e-9 for dist in predictions)
    assert all(observation_token(obs) not in {"latent_key"} for obs in history)


def test_persistence_baseline_has_the_same_forecast_contract():
    train, test = collect_phase1_data(train_count=8, test_count=2, steps=32)
    model = HistoryForwardModel().fit(train)
    persistence = PersistenceBaseline(model._vocabulary)
    metrics = evaluate_forecaster(persistence, test, horizon=24)
    assert metrics.horizon == 24
    assert metrics.transitions == 48


def test_smoothed_history_baseline_has_normalized_predictions():
    train, test = collect_phase1_data(train_count=8, test_count=2, steps=32)
    model = SmoothedHistoryBaseline().fit(train)
    history = test[0].observations[:8]
    predictions = model.forecast(history, test[0].actions[8:32])
    assert len(predictions) == 24
    assert all(abs(sum(dist.values()) - 1.0) < 1e-9 for dist in predictions)


def test_phase1_criterion_compares_both_ablations():
    report = run_phase1_evaluation(train_count=32, test_count=16, steps=40)
    assert report["forecast_horizon"] == 24
    # The stronger action-only baseline is intentionally a visible negative
    # result; the earlier persistence/shuffled comparison was insufficient.
    assert report["criterion"]["passed"] is False
    history_loss = report["metrics"]["history_model"]["log_loss"]
    assert history_loss < report["metrics"]["persistence"]["log_loss"]
    assert "history_model_teacher_forced" in report["metrics"]
    assert history_loss < report["metrics"]["shuffled_history"]["log_loss"]