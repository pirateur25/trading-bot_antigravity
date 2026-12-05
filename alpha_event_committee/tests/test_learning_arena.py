"""Unit tests for Calibration Arena (Brier, BSS, ECE, Diebold-Mariano, DSR, Hedge, AdaMAST)."""

from __future__ import annotations

import pytest

from alpha_event_committee.learning.calibration_arena import (
    adamast_actionable_error_modes,
    brier_score,
    brier_skill_score,
    deflated_sharpe_ratio,
    diebold_mariano_brier_test,
    evaluate_challenger_promotion,
    evaluate_champion_demotion,
    evaluate_variant_hard_kill,
    expected_calibration_error,
    hedge_update_weights,
    log_loss,
)


def test_brier_log_loss_and_overconfidence_penalty() -> None:
    # Overconfident p=0.95 failing gives 0.9025 penalty vs 0.25 for p=0.50 (PDF p.13)
    assert brier_score([0.95], [0]) == pytest.approx(0.9025)
    assert brier_score([0.50], [0]) == pytest.approx(0.25)
    assert log_loss([0.95], [0]) > log_loss([0.50], [0])

    # Well-calibrated forecast has near-zero ECE
    probs = [0.8] * 8 + [0.8] * 2 + [0.2] * 2 + [0.2] * 8
    outcomes = [1] * 8 + [0] * 2 + [1] * 2 + [0] * 8
    assert expected_calibration_error(probs, outcomes, n_bins=10) == pytest.approx(0.0, abs=1e-9)


def test_diebold_mariano_and_challenger_promotion() -> None:
    # 60 paired resolutions where Challenger cleanly beats Champion & Base Rate (0.50)
    outcomes = ([1] * 30) + ([0] * 30)
    ref_probs = [0.50] * 60
    champ_probs = ([0.62] * 30) + ([0.38] * 30)
    chall_probs = ([0.80] * 24 + [0.55] * 6) + ([0.20] * 24 + [0.45] * 6)

    dm_stat, p_val = diebold_mariano_brier_test(chall_probs, champ_probs, outcomes)
    assert dm_stat > 2.0 and p_val < 0.025
    assert brier_skill_score(chall_probs, ref_probs, outcomes) > 0.30

    # Calibration check: adjust so ECE < 0.06 too
    cal_outcomes = ([1] * 24 + [0] * 6) + ([0] * 24 + [1] * 6)
    cal_chall = ([0.80] * 30) + ([0.20] * 30)
    cal_champ = ([0.60] * 30) + ([0.40] * 30)
    res = evaluate_challenger_promotion(
        challenger_probs=cal_chall,
        champion_probs=cal_champ,
        ref_probs=ref_probs,
        outcomes=cal_outcomes,
        hallucination_count=0,
    )
    assert res.action == "PROMOTE_CHALLENGER"


def test_deflated_sharpe_penalizes_multiple_testing() -> None:
    # DSR with K=1 must strictly exceed K=10 and K=50 (PDF p.19)
    dsr_k1 = deflated_sharpe_ratio(1.80, n_obs=60, k_trials=1, annualization_factor=60)
    dsr_k10 = deflated_sharpe_ratio(1.80, n_obs=60, k_trials=10, annualization_factor=60)
    dsr_k50 = deflated_sharpe_ratio(1.80, n_obs=60, k_trials=50, annualization_factor=60)
    assert dsr_k1 > dsr_k10 > dsr_k50
    assert dsr_k1 > 0.90


def test_hedge_weights_demotion_hard_kill_and_adamast_gate() -> None:
    w = {"champ": 0.5, "chall_a": 0.25, "chall_b": 0.25}
    w_next = hedge_update_weights(w, {"champ": 0.25, "chall_a": 0.04, "chall_b": 0.81}, eta=0.5)
    assert sum(w_next.values()) == pytest.approx(1.0, abs=1e-4)
    assert w_next["chall_a"] > w["chall_a"]
    assert w_next["chall_b"] < w["chall_b"]

    # Champion demotion when rolling BSS < 0
    dem = evaluate_champion_demotion(
        rolling_probs=[0.90] * 30,
        rolling_ref_probs=[0.50] * 30,
        rolling_outcomes=[0] * 30,
        citation_verified_rate=1.0,
    )
    assert dem.action == "DEMOTE_CHAMPION"

    # Hard kill on counterfactual memorization > 15%
    hk = evaluate_variant_hard_kill(
        n_resolutions=20,
        bss=0.05,
        consecutive_gepa_rollbacks=0,
        hallucination_rate=0.0,
        counterfactual_invariance_rate=0.22,
    )
    assert hk.action == "HARD_KILL"

    # AdaMAST / GEPA disabled while N < 50; ignores anecdotal error modes (< 10)
    err_counts = {"FINANCING_CONDITION_MISSED": 12, "DAO_WHALE_VETO": 3, "NO_ERROR": 40}
    assert adamast_actionable_error_modes(err_counts, total_clean_resolutions=49) == {}
    assert adamast_actionable_error_modes(err_counts, total_clean_resolutions=50) == {
        "FINANCING_CONDITION_MISSED": 12
    }

