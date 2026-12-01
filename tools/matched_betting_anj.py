#!/usr/bin/env python3
"""
Calculateur & Tracker Matched Betting ANJ (France — 13 opérateurs régulés).

Outil 100 % autonome (Python stdlib uniquement, zéro dépendance) pour extraire
sans erreur de calcul les offres de bienvenue des bookmakers ANJ par Dutching
inter-bookmakers (sans Betfair Exchange).

Modes disponibles :
  1. cash      — Type A : 1er pari remboursé EN CASH (Winamax, PMU PLAY)
  2. freebet   — Conversion d'un Freebet SNR (Stake Not Returned) en cash garanti
  3. fb-refund — Type B : 1er pari remboursé EN FREEBET si perdant (10 opérateurs)
  4. qualify   — Type C : Pari qualifiant / 1er pari doublé win/lose (DAZN Bet)
  5. tracker   — Suivi persistant du cycle des 13 opérateurs ANJ (statuts & gains)
  (sans argument ou --interactive : menu interactif guidé)

Règles d'or anti-erreur :
  - ZÉRO Cash Out (annule quasi systématiquement le bonus).
  - Envoyer CNI + RIB (KYC) dès le Jour 1 sur chaque site.
  - Vérifier des règles IDENTIQUES sur les 2 bookmakers (prolongations NBA,
    abandon Tennis, 90 min Football).
  - Supprimer toutes les applis dès le 13e opérateur encaissé.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_STATE_PATH = Path.home() / ".config" / "matched_betting_anj" / "tracker.json"

SAFETY_REMINDERS = (
    "1. ZERO CASH OUT : ne jamais utiliser le Cash Out (annule le bonus).",
    "2. KYC JOUR 1 : envoyer CNI + RIB des l'inscription (retrait bloque sinon).",
    "3. REGLES IDENTIQUES : verifier prolongations (NBA) / abandon (Tennis) / 90 min (Foot) sur les 2 sites.",
    "4. DISCIPLINE : desinstaller toutes les applis des le 13e bookmaker encaisse (ne jamais rejouer).",
)


@dataclass(frozen=True)
class OperatorSpec:
    slug: str
    name: str
    wave: int
    offer_type: str  # "A_CASH", "B_FREEBET", "C_DOUBLED"
    bonus_label: str
    nominal_eur: float
    promo_code: str
    min_odds: float | None
    expiry_days: int | None
    expected_min_eur: float
    expected_max_eur: float
    trap_note: str


ANJ_OPERATORS: tuple[OperatorSpec, ...] = (
    OperatorSpec(
        slug="winamax",
        name="Winamax",
        wave=1,
        offer_type="A_CASH",
        bonus_label="1er pari rembourse 100 EUR EN CASH",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=None,
        expiry_days=None,
        expected_min_eur=68.0,
        expected_max_eur=79.0,
        trap_note="Le plus propre : cash retirable direct si perdant (Mode 1).",
    ),
    OperatorSpec(
        slug="pmu",
        name="PMU PLAY (Sport)",
        wave=1,
        offer_type="A_CASH",
        bonus_label="1er pari rembourse 100 EUR EN CASH",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=None,
        expiry_days=None,
        expected_min_eur=68.0,
        expected_max_eur=79.0,
        trap_note="Bien choisir l'offre SPORT a l'inscription (pas Turf/Poker).",
    ),
    OperatorSpec(
        slug="unibet",
        name="Unibet",
        wave=1,
        offer_type="B_FREEBET",
        bonus_label="100 EUR FB si perdant + 15 EUR sans depot",
        nominal_eur=115.0,
        promo_code="FLASH15 ou EURO15",
        min_odds=None,
        expiry_days=30,
        expected_min_eur=54.0,
        expected_max_eur=66.0,
        trap_note="Inclut 15 EUR FB sans depot : convertir en Mode 2 en plus du pari 100 EUR.",
    ),
    OperatorSpec(
        slug="betsson",
        name="Betsson",
        wave=2,
        offer_type="B_FREEBET",
        bonus_label="100 EUR FB si perdant + 10 EUR sans depot",
        nominal_eur=110.0,
        promo_code="VERIF10",
        min_odds=None,
        expiry_days=30,
        expected_min_eur=50.0,
        expected_max_eur=62.0,
        trap_note="Code VERIF10 requis pour les 10 EUR apres validation KYC.",
    ),
    OperatorSpec(
        slug="betclic",
        name="Betclic",
        wave=2,
        offer_type="B_FREEBET",
        bonus_label="100 EUR FB si perdant",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=None,
        expiry_days=30,
        expected_min_eur=45.0,
        expected_max_eur=56.0,
        trap_note="Tres fluide ; retrait rapide apres validation KYC.",
    ),
    OperatorSpec(
        slug="bet365",
        name="Bet365",
        wave=2,
        offer_type="B_FREEBET",
        bonus_label="100 EUR Bet Credits",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=1.20,
        expiry_days=7,
        expected_min_eur=44.0,
        expected_max_eur=56.0,
        trap_note="EXPIRATION 7 JOURS ! Convertir les Bet Credits immediatement.",
    ),
    OperatorSpec(
        slug="bwin",
        name="Bwin",
        wave=3,
        offer_type="B_FREEBET",
        bonus_label="100 EUR FB si perdant",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=1.70,
        expiry_days=7,
        expected_min_eur=42.0,
        expected_max_eur=54.0,
        trap_note="EXPIRATION 7 JOURS + cote min 1.70 + Freebet NON FRACTIONNABLE (1 bloc).",
    ),
    OperatorSpec(
        slug="pokerstars",
        name="PokerStars Sports",
        wave=3,
        offer_type="B_FREEBET",
        bonus_label="2 x 50 EUR FB si perdant",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=1.50,
        expiry_days=7,
        expected_min_eur=41.0,
        expected_max_eur=53.0,
        trap_note="EXPIRATION 7 JOURS + cote min 1.50 ; 2 tranches de 50 EUR a convertir.",
    ),
    OperatorSpec(
        slug="vbet",
        name="Vbet",
        wave=3,
        offer_type="B_FREEBET",
        bonus_label="2 x 50 EUR FB si perdant",
        nominal_eur=100.0,
        promo_code="Aucun",
        min_odds=None,
        expiry_days=30,
        expected_min_eur=40.0,
        expected_max_eur=52.0,
        trap_note="2e tranche de 50 EUR debloquee uniquement apres KYC + 1er pari regle.",
    ),
    OperatorSpec(
        slug="daznbet",
        name="DAZN Bet",
        wave=4,
        offer_type="C_DOUBLED",
        bonus_label="1er pari double 50 EUR FB (gagnant OU perdant)",
        nominal_eur=50.0,
        promo_code="Aucun",
        min_odds=1.70,
        expiry_days=7,
        expected_min_eur=29.0,
        expected_max_eur=35.0,
        trap_note="Utiliser Mode 4 (qualify) sur cote serree >= 1.70, puis Mode 2 sur le FB.",
    ),
    OperatorSpec(
        slug="genybet",
        name="Genybet",
        wave=4,
        offer_type="B_FREEBET",
        bonus_label="50 EUR FB pre-match + 5 EUR sans depot",
        nominal_eur=55.0,
        promo_code="TIRAGEGAGNANT5",
        min_odds=None,
        expiry_days=30,
        expected_min_eur=21.0,
        expected_max_eur=27.0,
        trap_note="PRE-MATCH UNIQUEMENT (pas de pari live !). Code TIRAGEGAGNANT5 pour +5 EUR.",
    ),
    OperatorSpec(
        slug="olybet",
        name="Olybet",
        wave=4,
        offer_type="B_FREEBET",
        bonus_label="50 EUR FB si perdant",
        nominal_eur=50.0,
        promo_code="Aucun",
        min_odds=1.50,
        expiry_days=15,
        expected_min_eur=17.0,
        expected_max_eur=21.0,
        trap_note="Cote min 1.50 ; verifier delais de validation KYC.",
    ),
    OperatorSpec(
        slug="feelingbet",
        name="Feelingbet",
        wave=4,
        offer_type="B_FREEBET",
        bonus_label="50 EUR FB si perdant",
        nominal_eur=50.0,
        promo_code="Aucun",
        min_odds=1.10,
        expiry_days=30,
        expected_min_eur=17.0,
        expected_max_eur=21.0,
        trap_note="Cote min 1.10 ; verifier si versement en 1 ou 2 tranches au moment du depot.",
    ),
)

OPERATORS_BY_SLUG: dict[str, OperatorSpec] = {op.slug: op for op in ANJ_OPERATORS}


@dataclass
class DutchResult:
    mode: str
    stake1: float
    odds1: float
    hedge_odds: list[float]
    hedge_stakes: list[float]
    total_hedge_stake: float
    total_capital_required: float
    trj_pct: float
    guaranteed_profit: float
    outcome_profits: list[float]
    warnings: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _validate_positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} doit etre strictement positif (recu : {value}).")


def _validate_odds(name: str, odds: float) -> None:
    if not math.isfinite(odds) or odds <= 1.0:
        raise ValueError(f"{name} doit etre strictement superieure a 1.00 (recu : {odds}).")


def _round_stake(amount: float, step: float) -> float:
    if step <= 0.0:
        return round(amount, 2)
    return round(round(amount / step) * step, 2)


def compute_trj(all_odds: list[float]) -> float:
    """Calcule le TRJ inter-bookmakers en % : 100 / sum(1 / O_i)."""
    for idx, odd in enumerate(all_odds, start=1):
        _validate_odds(f"Cote O{idx}", odd)
    overround = sum(1.0 / odd for odd in all_odds)
    return (1.0 / overround) * 100.0


def _trj_warnings(trj_pct: float) -> list[str]:
    warnings: list[str] = []
    if trj_pct < 95.5:
        warnings.append(
            f"TRJ TROP BAS ({trj_pct:.2f} % < 95.5 %) : marge excessive, cherchez un autre match (cible >= 97 %)."
        )
    elif trj_pct < 97.0:
        warnings.append(
            f"TRJ moyen ({trj_pct:.2f} %) : acceptable si delai court, mais viser >= 97 % optimise le gain."
        )
    elif trj_pct > 100.05:
        warnings.append(
            f"TRJ > 100 % ({trj_pct:.2f} % — surebet detecte) : verifier que les cotes n'ont pas bouge "
            "et que les regles (prolongations / abandon) sont strictement identiques."
        )
    return warnings


def _build_hedge_stakes(
    payout_hedge: float,
    hedge_odds: list[float],
    round_step: float,
) -> list[float]:
    if payout_hedge <= 0.0:
        raise ValueError(
            "Le gain potentiel sur le pari 1 est inferieur ou egal au remboursement effectif : "
            "choisissez une cote O1 plus elevee."
        )
    return [_round_stake(payout_hedge / odd, round_step) for odd in hedge_odds]


def calc_cash_refund(
    stake1: float,
    odds1: float,
    hedge_odds: list[float],
    refund: float | None = None,
    round_step: float = 0.01,
) -> DutchResult:
    """
    Mode 1 — Offre Type A : 1er pari rembourse EN CASH (Winamax, PMU PLAY).

    Formule (2 issues ou 3 issues 1X2) :
      P_hedge = S1 * O1 - R
      S_i     = P_hedge / O_i   (pour i = 2..N)
      G_net   = S1 * (O1 - 1) - sum(S_i)
    """
    _validate_positive("Mise S1", stake1)
    _validate_odds("Cote O1", odds1)
    if not hedge_odds:
        raise ValueError("Il faut au moins une cote de couverture (O2).")
    for idx, odd in enumerate(hedge_odds, start=2):
        _validate_odds(f"Cote O{idx}", odd)

    r_cash = stake1 if refund is None else refund
    _validate_positive("Remboursement cash R", r_cash)

    trj_pct = compute_trj([odds1, *hedge_odds])
    payout_hedge = stake1 * odds1 - r_cash
    hedge_stakes = _build_hedge_stakes(payout_hedge, hedge_odds, round_step)
    total_hedge = round(sum(hedge_stakes), 2)

    profit_if_o1_wins = round(stake1 * (odds1 - 1.0) - total_hedge, 2)
    profits_if_hedge_wins = [
        round((r_cash - stake1) + s_i * o_i - total_hedge, 2)
        for s_i, o_i in zip(hedge_stakes, hedge_odds)
    ]
    outcome_profits = [profit_if_o1_wins, *profits_if_hedge_wins]
    guaranteed = min(outcome_profits)

    warnings = _trj_warnings(trj_pct)
    if odds1 < 4.0:
        # Compare vs ideal O1=5.50 at same TRJ
        o_h_ref = 1.0 / (100.0 / trj_pct - 1.0 / 5.5) if (100.0 / trj_pct - 1.0 / 5.5) > 0 else 0.0
        extra_hint = ""
        if o_h_ref > 1.0:
            ref_s2 = (stake1 * 5.5 - r_cash) / o_h_ref
            ref_g = stake1 * 4.5 - ref_s2
            lost = max(0.0, ref_g - guaranteed)
            extra_hint = f" (~{lost:.2f} EUR laisses sur la table vs O1 = 5.50 a meme TRJ)"
        warnings.append(
            f"Cote O1 faible ({odds1:.2f} < 4.00) : viser 4.50-6.00 pour extraire 70-79 % du bonus{extra_hint}."
        )
    if guaranteed <= 0.0:
        warnings.append("ALERTE : gain garanti negatif ou nul — NE PAS PLACER CE PARI !")

    return DutchResult(
        mode="cash",
        stake1=round(stake1, 2),
        odds1=odds1,
        hedge_odds=list(hedge_odds),
        hedge_stakes=hedge_stakes,
        total_hedge_stake=total_hedge,
        total_capital_required=round(stake1 + total_hedge, 2),
        trj_pct=trj_pct,
        guaranteed_profit=guaranteed,
        outcome_profits=outcome_profits,
        warnings=warnings,
        extra={
            "refund_cash": round(r_cash, 2),
            "extraction_rate_pct": (guaranteed / r_cash) * 100.0,
        },
    )


def calc_freebet_snr(
    freebet: float,
    odds1: float,
    hedge_odds: list[float],
    round_step: float = 0.01,
) -> DutchResult:
    """
    Mode 2 — Conversion d'un Freebet SNR (Stake Not Returned) de valeur F.

    Formule (2 issues ou 3 issues 1X2) :
      P_hedge = F * (O1 - 1)
      S_i     = P_hedge / O_i   (pour i = 2..N)
      G_net   = F * (O1 - 1) - sum(S_i)
      tau     = G_net / F
    """
    _validate_positive("Freebet F", freebet)
    _validate_odds("Cote O1", odds1)
    if not hedge_odds:
        raise ValueError("Il faut au moins une cote de couverture (O2).")
    for idx, odd in enumerate(hedge_odds, start=2):
        _validate_odds(f"Cote O{idx}", odd)

    trj_pct = compute_trj([odds1, *hedge_odds])
    payout_hedge = freebet * (odds1 - 1.0)
    hedge_stakes = _build_hedge_stakes(payout_hedge, hedge_odds, round_step)
    total_hedge = round(sum(hedge_stakes), 2)

    profit_if_o1_wins = round(freebet * (odds1 - 1.0) - total_hedge, 2)
    profits_if_hedge_wins = [
        round(s_i * o_i - total_hedge, 2)
        for s_i, o_i in zip(hedge_stakes, hedge_odds)
    ]
    outcome_profits = [profit_if_o1_wins, *profits_if_hedge_wins]
    guaranteed = min(outcome_profits)
    conv_rate = (guaranteed / freebet) * 100.0

    warnings = _trj_warnings(trj_pct)
    if odds1 < 4.5:
        ref_o1 = 5.5
        denom = 100.0 / trj_pct - 1.0 / ref_o1
        loss_msg = ""
        if denom > 0.0:
            ref_o2 = 1.0 / denom
            if ref_o2 > 1.0:
                ref_s2 = freebet * (ref_o1 - 1.0) / ref_o2
                ref_g = freebet * (ref_o1 - 1.0) - ref_s2
                lost = max(0.0, ref_g - guaranteed)
                loss_msg = (
                    f" Vous perdez ~{lost:.2f} EUR par rapport a une cote O1 = {ref_o1:.2f} "
                    f"au meme TRJ ({ref_g / freebet * 100:.1f} % vs {conv_rate:.1f} %) !"
                )
        warnings.append(
            f"COTE O1 TROP BASSE POUR UN FREEBET SNR ({odds1:.2f} < 4.50) !{loss_msg}"
        )
    if total_hedge > 550.0:
        warnings.append(
            f"Capital de couverture eleve ({total_hedge:.2f} EUR) : verifiez votre solde disponible "
            "sur le bookmaker de couverture avant de valider le Freebet."
        )
    if guaranteed <= 0.0:
        warnings.append("ALERTE : gain garanti negatif ou nul — NE PAS PLACER CE PARI !")

    return DutchResult(
        mode="freebet",
        stake1=round(freebet, 2),
        odds1=odds1,
        hedge_odds=list(hedge_odds),
        hedge_stakes=hedge_stakes,
        total_hedge_stake=total_hedge,
        # Freebet does not consume real cash on Bookmaker 1
        total_capital_required=total_hedge,
        trj_pct=trj_pct,
        guaranteed_profit=guaranteed,
        outcome_profits=outcome_profits,
        warnings=warnings,
        extra={
            "freebet_nominal": round(freebet, 2),
            "conversion_rate_pct": conv_rate,
        },
    )


def calc_freebet_refund(
    stake1: float,
    odds1: float,
    hedge_odds: list[float],
    freebet_refund: float | None = None,
    tau: float = 0.70,
    round_step: float = 0.01,
) -> DutchResult:
    """
    Mode 3 — Offre Type B : 1er pari rembourse EN FREEBET SI PERDANT.
    (Unibet, Betsson, Betclic, Bet365, Bwin, PokerStars, Vbet, Genybet, Olybet, Feelingbet)

    On valorise le Freebet de remboursement F a son taux de conversion garanti tau (defaut 0.70) :
      R_eff   = F * tau
      P_hedge = S1 * O1 - R_eff
      S_i     = P_hedge / O_i
    """
    _validate_positive("Mise S1", stake1)
    _validate_odds("Cote O1", odds1)
    if not hedge_odds:
        raise ValueError("Il faut au moins une cote de couverture (O2).")
    for idx, odd in enumerate(hedge_odds, start=2):
        _validate_odds(f"Cote O{idx}", odd)
    if not math.isfinite(tau) or not (0.30 <= tau <= 0.90):
        raise ValueError(f"Taux de conversion tau doit etre compris entre 0.30 et 0.90 (recu : {tau}).")

    fb_nominal = stake1 if freebet_refund is None else freebet_refund
    _validate_positive("Freebet de remboursement F", fb_nominal)

    r_eff = fb_nominal * tau
    trj_pct = compute_trj([odds1, *hedge_odds])
    payout_hedge = stake1 * odds1 - r_eff
    hedge_stakes = _build_hedge_stakes(payout_hedge, hedge_odds, round_step)
    total_hedge = round(sum(hedge_stakes), 2)

    # Scenario A : Bet 1 wins -> cycle done immediately in cash!
    profit_if_o1_wins = round(stake1 * (odds1 - 1.0) - total_hedge, 2)

    # Scenario B : Bet 1 loses -> Step 1 cash + Step 2 freebet conversion (F * tau)
    step1_cash_if_hedge_wins = [
        round(-stake1 + s_i * o_i - total_hedge, 2)
        for s_i, o_i in zip(hedge_stakes, hedge_odds)
    ]
    final_profit_if_hedge_wins = [
        round(c1 + r_eff, 2) for c1 in step1_cash_if_hedge_wins
    ]
    outcome_profits = [profit_if_o1_wins, *final_profit_if_hedge_wins]
    guaranteed = min(outcome_profits)

    warnings = _trj_warnings(trj_pct)
    if odds1 < 4.0:
        warnings.append(
            f"Cote O1 faible ({odds1:.2f} < 4.00) : sur une offre Type B, viser 4.50-6.00 "
            "pour maximiser la valeur du remboursement."
        )
    if (stake1 + total_hedge) > 600.0:
        warnings.append(
            f"Capital total mobilise eleve ({stake1 + total_hedge:.2f} EUR > 600 EUR) : "
            "baissez legerement O1 (ex. 4.50-5.00) si votre fonds de roulement est limite."
        )
    if guaranteed <= 0.0:
        warnings.append("ALERTE : gain garanti negatif ou nul — NE PAS PLACER CE PARI !")

    return DutchResult(
        mode="fb-refund",
        stake1=round(stake1, 2),
        odds1=odds1,
        hedge_odds=list(hedge_odds),
        hedge_stakes=hedge_stakes,
        total_hedge_stake=total_hedge,
        total_capital_required=round(stake1 + total_hedge, 2),
        trj_pct=trj_pct,
        guaranteed_profit=guaranteed,
        outcome_profits=outcome_profits,
        warnings=warnings,
        extra={
            "freebet_nominal": round(fb_nominal, 2),
            "tau": tau,
            "r_eff": round(r_eff, 2),
            "step1_cash_if_lose": step1_cash_if_hedge_wins,
            "sensitivity": {
                "tau_68": round(min(step1_cash_if_hedge_wins) + fb_nominal * 0.68, 2),
                "tau_70": round(min(step1_cash_if_hedge_wins) + fb_nominal * 0.70, 2),
                "tau_74": round(min(step1_cash_if_hedge_wins) + fb_nominal * 0.74, 2),
            },
        },
    )


def calc_qualifying_doubled(
    stake1: float,
    odds1: float,
    hedge_odds: list[float],
    freebet_awarded: float | None = None,
    tau: float = 0.70,
    round_step: float = 0.01,
) -> DutchResult:
    """
    Mode 4 — Offre Type C : 1er pari double en Freebet GAGNANT OU PERDANT (DAZN Bet 50 EUR)
    ou tout pari qualifiant standard.

    Formule :
      P_hedge = S1 * O1
      S_i     = P_hedge / O_i
      L_qual  = S1 * (O1 - 1) - sum(S_i)   (perte qualifiante cible < 3-4 EUR)
      G_final = L_qual + F * tau
    """
    _validate_positive("Mise S1", stake1)
    _validate_odds("Cote O1", odds1)
    if not hedge_odds:
        raise ValueError("Il faut au moins une cote de couverture (O2).")
    for idx, odd in enumerate(hedge_odds, start=2):
        _validate_odds(f"Cote O{idx}", odd)
    if not math.isfinite(tau) or not (0.30 <= tau <= 0.90):
        raise ValueError(f"Taux de conversion tau doit etre compris entre 0.30 et 0.90 (recu : {tau}).")

    fb_awarded = stake1 if freebet_awarded is None else freebet_awarded
    if not math.isfinite(fb_awarded) or fb_awarded < 0.0:
        raise ValueError(f"Freebet recu F doit etre >= 0 (recu : {fb_awarded}).")

    trj_pct = compute_trj([odds1, *hedge_odds])
    payout_hedge = stake1 * odds1
    hedge_stakes = _build_hedge_stakes(payout_hedge, hedge_odds, round_step)
    total_hedge = round(sum(hedge_stakes), 2)

    qual_if_o1_wins = round(stake1 * (odds1 - 1.0) - total_hedge, 2)
    qual_if_hedge_wins = [
        round(-stake1 + s_i * o_i - total_hedge, 2)
        for s_i, o_i in zip(hedge_stakes, hedge_odds)
    ]
    qual_outcomes = [qual_if_o1_wins, *qual_if_hedge_wins]
    worst_qual_pnl = min(qual_outcomes)
    fb_cash_value = round(fb_awarded * tau, 2)
    expected_final = round(worst_qual_pnl + fb_cash_value, 2)

    warnings = _trj_warnings(trj_pct)
    if odds1 > 2.50:
        warnings.append(
            f"Cote O1 elevee ({odds1:.2f}) pour un pari qualifiant : preferez des cotes serrees "
            "(1.75-2.10) pour limiter la mise de couverture et la perte qualifiante."
        )
    if worst_qual_pnl < -0.08 * stake1:
        warnings.append(
            f"Perte qualifiante elevee ({worst_qual_pnl:+.2f} EUR) : cherchez un meilleur TRJ (>= 97 %)."
        )

    return DutchResult(
        mode="qualify",
        stake1=round(stake1, 2),
        odds1=odds1,
        hedge_odds=list(hedge_odds),
        hedge_stakes=hedge_stakes,
        total_hedge_stake=total_hedge,
        total_capital_required=round(stake1 + total_hedge, 2),
        trj_pct=trj_pct,
        guaranteed_profit=expected_final,
        outcome_profits=[round(q + fb_cash_value, 2) for q in qual_outcomes],
        warnings=warnings,
        extra={
            "qualifying_outcomes": qual_outcomes,
            "qualifying_pnl": worst_qual_pnl,
            "freebet_awarded": round(fb_awarded, 2),
            "tau": tau,
            "freebet_cash_value": fb_cash_value,
        },
    )


# ---------------------------------------------------------------------------
# Affichage CLI propre et anti-erreur
# ---------------------------------------------------------------------------

def _fmt_eur(value: float, signed: bool = False) -> str:
    if signed:
        return f"{value:+.2f} EUR"
    return f"{value:.2f} EUR"


def format_result(res: DutchResult) -> str:
    lines: list[str] = []
    sep = "=" * 72
    lines.append(sep)
    titles = {
        "cash": "MODE 1 — TYPE A : 1er PARI REMBOURSE EN CASH (Winamax / PMU PLAY)",
        "freebet": "MODE 2 — CONVERSION FREEBET SNR (Stake Not Returned)",
        "fb-refund": "MODE 3 — TYPE B : 1er PARI REMBOURSE EN FREEBET SI PERDANT",
        "qualify": "MODE 4 — TYPE C : PARI QUALIFIANT / 1er PARI DOUBLE (DAZN Bet)",
    }
    lines.append(titles[res.mode])
    lines.append(sep)

    market_label = "2 issues" if len(res.hedge_odds) == 1 else f"{1 + len(res.hedge_odds)} issues (1X2)"
    lines.append(f"Marche               : {market_label} | TRJ inter-bookmakers = {res.trj_pct:.2f} %")
    lines.append("")
    lines.append("MISES A PLACER :")
    if res.mode == "freebet":
        lines.append(f"  - Bookmaker 1 (FREEBET SNR) : {_fmt_eur(res.stake1)} @ {res.odds1:.2f}")
    else:
        lines.append(f"  - Bookmaker 1 (CASH)        : {_fmt_eur(res.stake1)} @ {res.odds1:.2f}")

    for idx, (s_i, o_i) in enumerate(zip(res.hedge_stakes, res.hedge_odds), start=2):
        lines.append(f"  - Couverture #{idx - 1} (CASH)      : {_fmt_eur(s_i)} @ {o_i:.2f}")

    lines.append("")
    lines.append(f"Total couverture (cash)  : {_fmt_eur(res.total_hedge_stake)}")
    lines.append(f"Capital total immobilise : {_fmt_eur(res.total_capital_required)}")
    lines.append("")
    lines.append("VERIFICATION ISSUE PAR ISSUE (NET) :")

    if res.mode == "cash":
        lines.append(f"  - Si Pari 1 GAGNE         : {_fmt_eur(res.outcome_profits[0], signed=True)} (immediat)")
        for idx, pnl in enumerate(res.outcome_profits[1:], start=2):
            lines.append(
                f"  - Si Couverture #{idx - 1} GAGNE : {_fmt_eur(pnl, signed=True)} "
                f"(avec remboursement cash {_fmt_eur(res.extra['refund_cash'])})"
            )
        lines.append("")
        lines.append(
            f">>> GAIN NET GARANTI : {_fmt_eur(res.guaranteed_profit, signed=True)} "
            f"({res.extra['extraction_rate_pct']:.1f} % du bonus)"
        )

    elif res.mode == "freebet":
        lines.append(f"  - Si Pari 1 (FB) GAGNE    : {_fmt_eur(res.outcome_profits[0], signed=True)}")
        for idx, pnl in enumerate(res.outcome_profits[1:], start=2):
            lines.append(f"  - Si Couverture #{idx - 1} GAGNE : {_fmt_eur(pnl, signed=True)}")
        lines.append("")
        lines.append(
            f">>> CASH NET GARANTI : {_fmt_eur(res.guaranteed_profit, signed=True)} "
            f"(taux de conversion SNR = {res.extra['conversion_rate_pct']:.1f} %)"
        )

    elif res.mode == "fb-refund":
        tau_pct = res.extra["tau"] * 100.0
        fb_nom = res.extra["freebet_nominal"]
        r_eff = res.extra["r_eff"]
        lines.append(
            f"  - Si Pari 1 GAGNE         : {_fmt_eur(res.outcome_profits[0], signed=True)} "
            "(cycle TERMINE des l'etape 1 !)"
        )
        for idx, (c1, final_p) in enumerate(
            zip(res.extra["step1_cash_if_lose"], res.outcome_profits[1:]), start=2
        ):
            lines.append(
                f"  - Si Couverture #{idx - 1} GAGNE : etape 1 = {_fmt_eur(c1, signed=True)} + "
                f"FB {_fmt_eur(fb_nom)} (~{_fmt_eur(r_eff)} a {tau_pct:.0f}%) "
                f"=> FINAL = {_fmt_eur(final_p, signed=True)}"
            )
        sens = res.extra["sensitivity"]
        lines.append(
            f"    Sensibilite conversion etape 2 : "
            f"68% -> {_fmt_eur(sens['tau_68'], signed=True)} | "
            f"70% -> {_fmt_eur(sens['tau_70'], signed=True)} | "
            f"74% -> {_fmt_eur(sens['tau_74'], signed=True)}"
        )
        lines.append("")
        lines.append(f">>> GAIN NET LOCK-IN (a tau={tau_pct:.0f}%) : {_fmt_eur(res.guaranteed_profit, signed=True)}")

    elif res.mode == "qualify":
        qual_outcomes = res.extra["qualifying_outcomes"]
        tau_pct = res.extra["tau"] * 100.0
        lines.append(f"  - Etape 1 (si Pari 1 gagne)         : {_fmt_eur(qual_outcomes[0], signed=True)}")
        for idx, q_p in enumerate(qual_outcomes[1:], start=2):
            lines.append(f"  - Etape 1 (si Couverture #{idx - 1} gagne) : {_fmt_eur(q_p, signed=True)}")
        lines.append(
            f"  - Etape 2 (FB garanti {_fmt_eur(res.extra['freebet_awarded'])} a {tau_pct:.0f}%) "
            f": {_fmt_eur(res.extra['freebet_cash_value'], signed=True)}"
        )
        lines.append("")
        lines.append(
            f">>> GAIN NET ESTIME FINAL : {_fmt_eur(res.guaranteed_profit, signed=True)} "
            f"(cout qualifiant : {_fmt_eur(res.extra['qualifying_pnl'], signed=True)})"
        )

    if res.warnings:
        lines.append("")
        lines.append("ALERTES :")
        for w in res.warnings:
            lines.append(f"  [!] {w}")

    lines.append("")
    lines.append("RAPPEL ANTI-ERREUR : ZERO Cash Out | KYC Jour 1 | Regles identiques sur les 2 sites.")
    lines.append(sep)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tracker persistant des 13 operateurs ANJ
# ---------------------------------------------------------------------------

VALID_STATUSES = ("TODO", "IN_PROGRESS", "DONE", "SKIPPED")


def _default_tracker_state() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "operators": {
            op.slug: {
                "status": "TODO",
                "kyc_sent": False,
                "realized_eur": 0.0,
                "notes": "",
                "updated_at": None,
            }
            for op in ANJ_OPERATORS
        },
    }


def load_tracker(state_path: Path = DEFAULT_STATE_PATH) -> dict[str, Any]:
    if not state_path.exists():
        return _default_tracker_state()
    with state_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    # Ensure all 13 operators exist even if upgraded
    ops = data.setdefault("operators", {})
    for op in ANJ_OPERATORS:
        ops.setdefault(
            op.slug,
            {
                "status": "TODO",
                "kyc_sent": False,
                "realized_eur": 0.0,
                "notes": "",
                "updated_at": None,
            },
        )
    return data


def save_tracker(data: dict[str, Any], state_path: Path = DEFAULT_STATE_PATH) -> None:
    data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp_path, state_path)


def update_operator(
    slug: str,
    state_path: Path = DEFAULT_STATE_PATH,
    status: str | None = None,
    realized_eur: float | None = None,
    kyc_sent: bool | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    key = slug.strip().lower()
    if key not in OPERATORS_BY_SLUG:
        valid = ", ".join(OPERATORS_BY_SLUG.keys())
        raise ValueError(f"Operateur inconnu '{slug}'. Slugs valides : {valid}")
    if status is not None:
        status = status.strip().upper()
        if status not in VALID_STATUSES:
            raise ValueError(f"Statut invalide '{status}'. Valides : {', '.join(VALID_STATUSES)}")

    data = load_tracker(state_path)
    rec = data["operators"][key]
    if status is not None:
        rec["status"] = status
    if realized_eur is not None:
        if not math.isfinite(realized_eur):
            raise ValueError("Le montant realise doit etre un nombre fini.")
        rec["realized_eur"] = round(float(realized_eur), 2)
    if kyc_sent is not None:
        rec["kyc_sent"] = bool(kyc_sent)
    if notes is not None:
        rec["notes"] = notes.strip()
    rec["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    save_tracker(data, state_path)
    return data


def format_tracker_table(data: dict[str, Any], state_path: Path = DEFAULT_STATE_PATH) -> str:
    lines: list[str] = []
    sep = "=" * 108
    lines.append(sep)
    lines.append("TRACKER CYCLE MATCHED BETTING ANJ (13 OPERATEURS — 0 % IR EN FRANCE)")
    lines.append(sep)
    header = (
        f"{'V':<2} {'Slug':<11} {'Operateur':<18} {'Type':<9} {'Statut':<11} "
        f"{'KYC':<3} {'Estime (EUR)':<12} {'Reel (EUR)':<10} {'Code / Exp'}"
    )
    lines.append(header)
    lines.append("-" * 108)

    total_realized = 0.0
    rem_min = 0.0
    rem_max = 0.0
    done_count = 0
    in_prog_count = 0

    for op in ANJ_OPERATORS:
        rec = data["operators"][op.slug]
        status = rec["status"]
        kyc = "OUI" if rec["kyc_sent"] else "NON"
        realized = float(rec["realized_eur"])
        total_realized += realized

        if status == "DONE":
            done_count += 1
        elif status in ("TODO", "IN_PROGRESS"):
            if status == "IN_PROGRESS":
                in_prog_count += 1
            rem_min += op.expected_min_eur
            rem_max += op.expected_max_eur

        est_str = f"{op.expected_min_eur:.0f}-{op.expected_max_eur:.0f}"
        real_str = f"{realized:+.2f}" if (status == "DONE" or realized != 0.0) else "-"
        exp_str = f"{op.expiry_days}j!" if (op.expiry_days is not None and op.expiry_days <= 7) else (
            f"{op.expiry_days}j" if op.expiry_days is not None else "Cash"
        )
        code_exp = f"{op.promo_code} | {exp_str}"
        lines.append(
            f"V{op.wave} {op.slug:<11} {op.name:<18} {op.offer_type:<9} {status:<11} "
            f"{kyc:<3} {est_str:<12} {real_str:<10} {code_exp}"
        )

    lines.append("-" * 108)
    lines.append(
        f"Progression : {done_count}/13 termines ({in_prog_count} en cours) | "
        f"Encaisse reel : {total_realized:+.2f} EUR | "
        f"Reste estime : +{rem_min:.0f} a +{rem_max:.0f} EUR"
    )
    lines.append(
        f"Projection totale cycle : +{total_realized + rem_min:.0f} a +{total_realized + rem_max:.0f} EUR "
        "(impot : 0 EUR — gains de jeux occasionnels exoneres)"
    )
    lines.append(f"Fichier d'etat : {state_path}")
    lines.append("")
    lines.append("RAPPELS CLES :")
    for tip in SAFETY_REMINDERS:
        lines.append(f"  {tip}")
    lines.append(sep)
    return "\n".join(lines)


def format_operator_details(slug: str, data: dict[str, Any]) -> str:
    key = slug.strip().lower()
    if key not in OPERATORS_BY_SLUG:
        valid = ", ".join(OPERATORS_BY_SLUG.keys())
        raise ValueError(f"Operateur inconnu '{slug}'. Slugs valides : {valid}")
    op = OPERATORS_BY_SLUG[key]
    rec = data["operators"][key]
    mode_hint = {
        "A_CASH": "Mode 1 (cash)",
        "B_FREEBET": "Mode 3 (fb-refund), puis Mode 2 (freebet) si perdant",
        "C_DOUBLED": "Mode 4 (qualify), puis Mode 2 (freebet)",
    }[op.offer_type]
    min_odds_str = f"{op.min_odds:.2f}" if op.min_odds is not None else "Aucune"
    exp_str = f"{op.expiry_days} jours" if op.expiry_days is not None else "Aucune (cash)"
    lines = [
        "=" * 72,
        f"FICHE OPERATEUR : {op.name} (slug: {op.slug}, Vague {op.wave})",
        "=" * 72,
        f"Offre           : {op.bonus_label}",
        f"Mode conseille  : {mode_hint}",
        f"Code promo      : {op.promo_code}",
        f"Cote minimale   : {min_odds_str}",
        f"Expiration FB   : {exp_str}",
        f"Gain net estime : +{op.expected_min_eur:.0f} a +{op.expected_max_eur:.0f} EUR",
        f"Point de vigilance : {op.trap_note}",
        "-" * 72,
        f"Statut actuel   : {rec['status']} | KYC envoye : {'OUI' if rec['kyc_sent'] else 'NON'} "
        f"| Reel : {rec['realized_eur']:+.2f} EUR",
    ]
    if rec.get("notes"):
        lines.append(f"Notes           : {rec['notes']}")
    lines.append("=" * 72)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mode interactif (guide pas a pas)
# ---------------------------------------------------------------------------

def _prompt_float(label: str, default: float | None = None) -> float:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"{label}{suffix} : ").strip().replace(",", ".")
        if not raw and default is not None:
            return default
        try:
            return float(raw)
        except ValueError:
            print("  -> Veuillez saisir un nombre valide (ex: 5.20).")


def _prompt_optional_float(label: str) -> float | None:
    while True:
        raw = input(f"{label} (Entree pour ignorer / 2 issues) : ").strip().replace(",", ".")
        if not raw:
            return None
        try:
            return float(raw)
        except ValueError:
            print("  -> Veuillez saisir un nombre valide ou Entree.")


def run_interactive(state_path: Path = DEFAULT_STATE_PATH) -> int:
    print("\n=== CALCULATEUR & TRACKER MATCHED BETTING ANJ (FRANCE) ===")
    while True:
        print(
            "\nChoisissez une action :\n"
            "  [1] Mode 1 — Type A : 1er pari rembourse EN CASH (Winamax, PMU PLAY)\n"
            "  [2] Mode 2 — Conversion Freebet SNR (Stake Not Returned)\n"
            "  [3] Mode 3 — Type B : 1er pari rembourse EN FREEBET si perdant (Unibet, Betclic...)\n"
            "  [4] Mode 4 — Type C : Pari qualifiant / 1er pari double (DAZN Bet)\n"
            "  [5] Tracker — Voir les 13 operateurs ANJ et votre progression\n"
            "  [6] Tracker — Mettre a jour un operateur (statut / KYC / gain reel)\n"
            "  [7] Fiche detaillee d'un operateur (pieges, code promo, expiration)\n"
            "  [0] Quitter"
        )
        choice = input("\nVotre choix : ").strip()
        try:
            if choice == "0":
                print("Bon cycle ANJ — discipline absolue, zero Cash Out !")
                return 0
            elif choice == "1":
                s1 = _prompt_float("Mise S1 sur Bookmaker bonus (EUR)", 100.0)
                r_cash = _prompt_float("Remboursement cash R si perdant (EUR)", s1)
                o1 = _prompt_float("Cote O1 sur Bookmaker bonus (viser 4.50-6.00)")
                o2 = _prompt_float("Cote O2 de couverture (Bookmaker 2)")
                o3 = _prompt_optional_float("Cote O3 (uniquement si 1X2 3 issues)")
                hedge = [o2, o3] if o3 is not None else [o2]
                res = calc_cash_refund(s1, o1, hedge, refund=r_cash)
                print("\n" + format_result(res))
            elif choice == "2":
                fb = _prompt_float("Montant du Freebet SNR (EUR)", 100.0)
                o1 = _prompt_float("Cote O1 sur le Freebet (viser >= 5.00)")
                o2 = _prompt_float("Cote O2 de couverture")
                o3 = _prompt_optional_float("Cote O3 (uniquement si 1X2 3 issues)")
                hedge = [o2, o3] if o3 is not None else [o2]
                res = calc_freebet_snr(fb, o1, hedge)
                print("\n" + format_result(res))
            elif choice == "3":
                s1 = _prompt_float("Mise S1 sur Bookmaker bonus (EUR)", 100.0)
                fb = _prompt_float("Freebet recu F si perdant (EUR)", s1)
                tau = _prompt_float("Taux de conversion cible tau (0.70 = 70%)", 0.70)
                o1 = _prompt_float("Cote O1 sur Bookmaker bonus (viser 4.50-6.00)")
                o2 = _prompt_float("Cote O2 de couverture")
                o3 = _prompt_optional_float("Cote O3 (uniquement si 1X2 3 issues)")
                hedge = [o2, o3] if o3 is not None else [o2]
                res = calc_freebet_refund(s1, o1, hedge, freebet_refund=fb, tau=tau)
                print("\n" + format_result(res))
            elif choice == "4":
                s1 = _prompt_float("Mise qualifiante S1 (EUR)", 50.0)
                fb = _prompt_float("Freebet garanti recu F (EUR)", s1)
                tau = _prompt_float("Taux de conversion cible tau (0.70 = 70%)", 0.70)
                o1 = _prompt_float("Cote O1 serree (ex: 1.85-2.10, >= 1.70 sur DAZN)")
                o2 = _prompt_float("Cote O2 de couverture")
                o3 = _prompt_optional_float("Cote O3 (uniquement si 1X2 3 issues)")
                hedge = [o2, o3] if o3 is not None else [o2]
                res = calc_qualifying_doubled(s1, o1, hedge, freebet_awarded=fb, tau=tau)
                print("\n" + format_result(res))
            elif choice == "5":
                data = load_tracker(state_path)
                print("\n" + format_tracker_table(data, state_path))
            elif choice == "6":
                print("Slugs disponibles :", ", ".join(OPERATORS_BY_SLUG.keys()))
                slug = input("Slug operateur : ").strip().lower()
                status_raw = input("Nouveau statut (TODO / IN_PROGRESS / DONE / SKIPPED, Entree=inchange) : ").strip()
                kyc_raw = input("KYC envoye ? (o/n, Entree=inchange) : ").strip().lower()
                real_raw = input("Gain net reel encaisse en EUR (Entree=inchange) : ").strip().replace(",", ".")
                notes_raw = input("Note optionnelle (Entree=inchange) : ").strip()
                data = update_operator(
                    slug=slug,
                    state_path=state_path,
                    status=status_raw or None,
                    kyc_sent=True if kyc_raw in ("o", "oui", "y", "yes", "1") else (
                        False if kyc_raw in ("n", "non", "no", "0") else None
                    ),
                    realized_eur=float(real_raw) if real_raw else None,
                    notes=notes_raw if notes_raw else None,
                )
                print("\nMise a jour enregistree !")
                print(format_operator_details(slug, data))
            elif choice == "7":
                print("Slugs disponibles :", ", ".join(OPERATORS_BY_SLUG.keys()))
                slug = input("Slug operateur : ").strip().lower()
                data = load_tracker(state_path)
                print("\n" + format_operator_details(slug, data))
            else:
                print("Choix invalide, tapez un chiffre entre 0 et 7.")
        except (ValueError, KeyError) as exc:
            print(f"\n[ERREUR] {exc}")
        except (EOFError, KeyboardInterrupt):
            print("\nInterruption recue, sortie.")
            return 0


# ---------------------------------------------------------------------------
# Interface ligne de commande (argparse)
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matched_betting_anj.py",
        description="Calculateur & Tracker Matched Betting ANJ (France — 13 operateurs).",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help=f"Chemin du fichier JSON du tracker (defaut: {DEFAULT_STATE_PATH})",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Lancer le menu interactif guide.",
    )

    sub = parser.add_subparsers(dest="command")

    # Mode 1: cash
    p_cash = sub.add_parser("cash", help="Mode 1 (Type A) : 1er pari rembourse EN CASH (Winamax, PMU).")
    p_cash.add_argument("--s1", type=float, default=100.0, help="Mise S1 en EUR (defaut: 100).")
    p_cash.add_argument("--o1", type=float, required=True, help="Cote O1 sur le site bonus.")
    p_cash.add_argument("--o2", type=float, required=True, help="Cote O2 de couverture.")
    p_cash.add_argument("--o3", type=float, default=None, help="Cote O3 optionnelle (3 issues 1X2).")
    p_cash.add_argument("--refund", type=float, default=None, help="Remboursement cash R (defaut: S1).")
    p_cash.add_argument("--round", dest="round_step", type=float, default=0.01, help="Arrondi des mises (ex: 0.01 ou 1).")

    # Mode 2: freebet
    p_fb = sub.add_parser("freebet", help="Mode 2 : Conversion d'un Freebet SNR en cash.")
    p_fb.add_argument("--fb", type=float, required=True, help="Valeur du Freebet SNR en EUR.")
    p_fb.add_argument("--o1", type=float, required=True, help="Cote O1 sur le Freebet (viser >= 5.00).")
    p_fb.add_argument("--o2", type=float, required=True, help="Cote O2 de couverture.")
    p_fb.add_argument("--o3", type=float, default=None, help="Cote O3 optionnelle (3 issues 1X2).")
    p_fb.add_argument("--round", dest="round_step", type=float, default=0.01, help="Arrondi des mises (ex: 0.01 ou 1).")

    # Mode 3: fb-refund
    p_fbr = sub.add_parser("fb-refund", help="Mode 3 (Type B) : 1er pari rembourse EN FREEBET si perdant.")
    p_fbr.add_argument("--s1", type=float, default=100.0, help="Mise S1 en EUR (defaut: 100).")
    p_fbr.add_argument("--o1", type=float, required=True, help="Cote O1 sur le site bonus.")
    p_fbr.add_argument("--o2", type=float, required=True, help="Cote O2 de couverture.")
    p_fbr.add_argument("--o3", type=float, default=None, help="Cote O3 optionnelle (3 issues 1X2).")
    p_fbr.add_argument("--fb", type=float, default=None, help="Freebet recu si perdant (defaut: S1).")
    p_fbr.add_argument("--tau", type=float, default=0.70, help="Taux conversion FB estime (defaut: 0.70).")
    p_fbr.add_argument("--round", dest="round_step", type=float, default=0.01, help="Arrondi des mises (ex: 0.01 ou 1).")

    # Mode 4: qualify
    p_qual = sub.add_parser("qualify", help="Mode 4 (Type C) : Pari qualifiant / 1er pari double (DAZN Bet).")
    p_qual.add_argument("--s1", type=float, default=50.0, help="Mise qualifiante S1 (defaut: 50).")
    p_qual.add_argument("--o1", type=float, required=True, help="Cote O1 serree (>= 1.70 sur DAZN Bet).")
    p_qual.add_argument("--o2", type=float, required=True, help="Cote O2 de couverture.")
    p_qual.add_argument("--o3", type=float, default=None, help="Cote O3 optionnelle (3 issues 1X2).")
    p_qual.add_argument("--fb", type=float, default=None, help="Freebet garanti recu (defaut: S1).")
    p_qual.add_argument("--tau", type=float, default=0.70, help="Taux conversion FB estime (defaut: 0.70).")
    p_qual.add_argument("--round", dest="round_step", type=float, default=0.01, help="Arrondi des mises (ex: 0.01 ou 1).")

    # Mode 5: tracker
    p_tr = sub.add_parser("tracker", help="Afficher ou mettre a jour le suivi des 13 operateurs ANJ.")
    tr_sub = p_tr.add_subparsers(dest="tracker_action")

    tr_sub.add_parser("list", help="Afficher le tableau complet des 13 operateurs.")
    p_info = tr_sub.add_parser("info", help="Afficher la fiche detaillee d'un operateur.")
    p_info.add_argument("slug", help="Identifiant de l'operateur (ex: winamax, unibet, bet365).")

    p_set = tr_sub.add_parser("set", help="Mettre a jour un operateur.")
    p_set.add_argument("slug", help="Identifiant de l'operateur (ex: winamax).")
    p_set.add_argument("--status", choices=VALID_STATUSES, default=None, help="Nouveau statut.")
    p_set.add_argument("--realized", type=float, default=None, help="Gain net reel encaisse en EUR.")
    p_set.add_argument("--kyc", choices=("yes", "no"), default=None, help="KYC envoye (yes/no).")
    p_set.add_argument("--notes", type=str, default=None, help="Note libre.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.interactive or args.command is None:
        return run_interactive(state_path=args.state)

    try:
        if args.command == "cash":
            hedge = [args.o2, args.o3] if args.o3 is not None else [args.o2]
            res = calc_cash_refund(
                stake1=args.s1,
                odds1=args.o1,
                hedge_odds=hedge,
                refund=args.refund,
                round_step=args.round_step,
            )
            print(format_result(res))
            return 0

        if args.command == "freebet":
            hedge = [args.o2, args.o3] if args.o3 is not None else [args.o2]
            res = calc_freebet_snr(
                freebet=args.fb,
                odds1=args.o1,
                hedge_odds=hedge,
                round_step=args.round_step,
            )
            print(format_result(res))
            return 0

        if args.command == "fb-refund":
            hedge = [args.o2, args.o3] if args.o3 is not None else [args.o2]
            res = calc_freebet_refund(
                stake1=args.s1,
                odds1=args.o1,
                hedge_odds=hedge,
                freebet_refund=args.fb,
                tau=args.tau,
                round_step=args.round_step,
            )
            print(format_result(res))
            return 0

        if args.command == "qualify":
            hedge = [args.o2, args.o3] if args.o3 is not None else [args.o2]
            res = calc_qualifying_doubled(
                stake1=args.s1,
                odds1=args.o1,
                hedge_odds=hedge,
                freebet_awarded=args.fb,
                tau=args.tau,
                round_step=args.round_step,
            )
            print(format_result(res))
            return 0

        if args.command == "tracker":
            action = args.tracker_action or "list"
            if action == "list":
                data = load_tracker(args.state)
                print(format_tracker_table(data, args.state))
                return 0
            if action == "info":
                data = load_tracker(args.state)
                print(format_operator_details(args.slug, data))
                return 0
            if action == "set":
                kyc_val = None if args.kyc is None else (args.kyc == "yes")
                data = update_operator(
                    slug=args.slug,
                    state_path=args.state,
                    status=args.status,
                    realized_eur=args.realized,
                    kyc_sent=kyc_val,
                    notes=args.notes,
                )
                print(format_operator_details(args.slug, data))
                return 0

    except ValueError as exc:
        print(f"[ERREUR] {exc}", file=sys.stderr)
        return 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
