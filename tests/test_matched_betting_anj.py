"""Tests unitaires pour tools/matched_betting_anj.py."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from tools.matched_betting_anj import (
    ANJ_OPERATORS,
    calc_cash_refund,
    calc_freebet_refund,
    calc_freebet_snr,
    calc_qualifying_doubled,
    compute_trj,
    format_operator_details,
    format_result,
    format_tracker_table,
    load_tracker,
    main,
    update_operator,
)


def test_trj_2way_and_3way() -> None:
    # 1/2.0 + 1/2.0 = 1.0 -> 100 %
    assert math.isclose(compute_trj([2.0, 2.0]), 100.0, rel_tol=1e-9)
    # 1/5.0 + 1/1.24 = 0.2 + 0.8064516 = 1.0064516 -> 99.359 %
    assert math.isclose(compute_trj([5.0, 1.24]), 100.0 / (1 / 5.0 + 1 / 1.24), rel_tol=1e-9)
    # 3-way 1X2
    assert math.isclose(
        compute_trj([5.0, 3.6, 1.9]),
        100.0 / (1 / 5.0 + 1 / 3.6 + 1 / 1.9),
        rel_tol=1e-9,
    )


def test_mode1_cash_refund_2way_invariance() -> None:
    """Winamax / PMU PLAY 100 EUR cash refund at O1=5.00, O2=1.24."""
    res = calc_cash_refund(stake1=100.0, odds1=5.00, hedge_odds=[1.24])
    assert res.hedge_stakes == [322.58]
    assert res.total_hedge_stake == 322.58
    assert res.total_capital_required == 422.58
    # Exact profit invariance across both outcomes (within 1 cent rounding)
    assert abs(res.outcome_profits[0] - res.outcome_profits[1]) <= 0.02
    assert math.isclose(res.guaranteed_profit, 77.42, abs_tol=0.02)
    assert res.warnings == []


def test_mode1_cash_refund_3way_invariance() -> None:
    """3-way 1X2 Dutching invariance for Type A cash refund."""
    res = calc_cash_refund(stake1=100.0, odds1=5.00, hedge_odds=[3.60, 1.90])
    assert len(res.hedge_stakes) == 2
    assert len(res.outcome_profits) == 3
    assert max(res.outcome_profits) - min(res.outcome_profits) <= 0.03
    assert res.guaranteed_profit > 75.0


def test_mode2_freebet_snr_high_odds_vs_low_odds_trap() -> None:
    """Freebet SNR 100 EUR : O1=5.50 vs O1=2.00 montre l'ecart de ~29 EUR."""
    good = calc_freebet_snr(freebet=100.0, odds1=5.50, hedge_odds=[1.21])
    assert good.hedge_stakes == [371.90]
    assert good.total_capital_required == 371.90  # Freebet ne consomme pas de cash
    assert abs(good.outcome_profits[0] - good.outcome_profits[1]) <= 0.02
    assert math.isclose(good.guaranteed_profit, 78.10, abs_tol=0.02)
    assert good.extra["conversion_rate_pct"] > 78.0

    bad = calc_freebet_snr(freebet=100.0, odds1=2.00, hedge_odds=[1.95])
    assert abs(bad.outcome_profits[0] - bad.outcome_profits[1]) <= 0.02
    assert math.isclose(bad.guaranteed_profit, 48.72, abs_tol=0.02)
    assert any("TROP BASSE" in w for w in bad.warnings)
    # Confirms ~25-30 EUR left on the table when betting low odds
    assert (good.guaranteed_profit - bad.guaranteed_profit) > 25.0


def test_mode2_freebet_snr_3way_invariance() -> None:
    res = calc_freebet_snr(freebet=100.0, odds1=6.00, hedge_odds=[3.80, 1.80])
    assert len(res.outcome_profits) == 3
    assert max(res.outcome_profits) - min(res.outcome_profits) <= 0.03
    assert res.guaranteed_profit > 65.0


def test_mode3_fb_refund_2way_and_sensitivity() -> None:
    """Type B (ex: Unibet 100 EUR FB si perdant, tau=0.70)."""
    res = calc_freebet_refund(stake1=100.0, odds1=5.00, hedge_odds=[1.24], tau=0.70)
    # P_hedge = 500 - 70 = 430 -> S2 = 430 / 1.24 = 346.77
    assert res.hedge_stakes == [346.77]
    assert res.total_capital_required == 446.77
    assert abs(res.outcome_profits[0] - res.outcome_profits[1]) <= 0.02
    assert math.isclose(res.guaranteed_profit, 53.23, abs_tol=0.02)
    sens = res.extra["sensitivity"]
    assert sens["tau_68"] < sens["tau_70"] < sens["tau_74"]


def test_mode4_qualifying_doubled_dazn_bet() -> None:
    """Type C (DAZN Bet 50 EUR double win/lose) sur cote serree >= 1.70."""
    res = calc_qualifying_doubled(
        stake1=50.0,
        odds1=1.90,
        hedge_odds=[2.02],
        freebet_awarded=50.0,
        tau=0.70,
    )
    assert res.hedge_stakes == [47.03]
    qual = res.extra["qualifying_outcomes"]
    assert abs(qual[0] - qual[1]) <= 0.02
    assert math.isclose(res.extra["qualifying_pnl"], -2.03, abs_tol=0.02)
    assert math.isclose(res.guaranteed_profit, 32.97, abs_tol=0.02)


def test_round_step_whole_euro() -> None:
    res = calc_cash_refund(stake1=100.0, odds1=5.00, hedge_odds=[1.24], round_step=1.0)
    assert res.hedge_stakes == [323.0]
    assert res.outcome_profits[0] == 77.0
    assert res.outcome_profits[1] == 77.52
    assert res.guaranteed_profit == 77.0


def test_low_trj_warning_and_validation() -> None:
    low = calc_cash_refund(stake1=100.0, odds1=4.50, hedge_odds=[1.18])
    assert low.trj_pct < 95.5
    assert any("TRJ TROP BAS" in w for w in low.warnings)

    with pytest.raises(ValueError):
        calc_cash_refund(stake1=100.0, odds1=1.0, hedge_odds=[2.0])
    with pytest.raises(ValueError):
        calc_freebet_snr(freebet=-10.0, odds1=5.0, hedge_odds=[1.25])
    with pytest.raises(ValueError):
        calc_freebet_refund(stake1=100.0, odds1=5.0, hedge_odds=[1.25], tau=0.99)


def test_tracker_13_operators_and_persistence(tmp_path: Path) -> None:
    state_file = tmp_path / "tracker.json"
    assert len(ANJ_OPERATORS) == 13
    total_min = sum(op.expected_min_eur for op in ANJ_OPERATORS)
    total_max = sum(op.expected_max_eur for op in ANJ_OPERATORS)
    assert 530.0 <= total_min <= 550.0
    assert 655.0 <= total_max <= 670.0

    # Initial load without file
    data = load_tracker(state_file)
    assert len(data["operators"]) == 13
    assert data["operators"]["winamax"]["status"] == "TODO"

    # Update winamax and verify persistence
    update_operator(
        "winamax",
        state_path=state_file,
        status="DONE",
        realized_eur=77.42,
        kyc_sent=True,
        notes="Match NBA, cash encaisse",
    )
    reloaded = load_tracker(state_file)
    assert reloaded["operators"]["winamax"]["status"] == "DONE"
    assert reloaded["operators"]["winamax"]["kyc_sent"] is True
    assert reloaded["operators"]["winamax"]["realized_eur"] == 77.42

    table = format_tracker_table(reloaded, state_file)
    assert "1/13 termines" in table
    assert "+77.42 EUR" in table

    detail = format_operator_details("bet365", reloaded)
    assert "EXPIRATION 7 JOURS" in detail


def test_cli_subcommands_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state_file = tmp_path / "cli_tracker.json"
    assert main(["cash", "--s1", "100", "--o1", "5.0", "--o2", "1.24"]) == 0
    out = capsys.readouterr().out
    assert "322.58 EUR" in out
    assert "+77.42 EUR" in out

    assert main(["freebet", "--fb", "100", "--o1", "5.5", "--o2", "1.21"]) == 0
    out = capsys.readouterr().out
    assert "371.90 EUR" in out

    assert main(["fb-refund", "--s1", "100", "--o1", "5.0", "--o2", "1.24", "--tau", "0.70"]) == 0
    out = capsys.readouterr().out
    assert "346.77 EUR" in out

    assert main(["qualify", "--s1", "50", "--o1", "1.90", "--o2", "2.02"]) == 0
    out = capsys.readouterr().out
    assert "47.03 EUR" in out

    assert main(["--state", str(state_file), "tracker", "list"]) == 0
    out = capsys.readouterr().out
    assert "13 OPERATEURS" in out

    assert main(
        ["--state", str(state_file), "tracker", "set", "winamax", "--status", "DONE", "--realized", "76.50", "--kyc", "yes"]
    ) == 0
    out = capsys.readouterr().out
    assert "+76.50 EUR" in out

    # Format check ensures clean output on all modes
    res = calc_cash_refund(100.0, 5.0, [1.24])
    formatted = format_result(res)
    assert "ZERO Cash Out" in formatted
