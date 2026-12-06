# Pré-enregistrement — Porte 3 : Audit Empirique HyroTrader v3 (Truncated-Browne HJB + CPPI Grossman-Zhou + BloFin 4 bps)

- **Date :** 2026-12-06
- **Statut :** GELÉ AVANT EXÉCUTION (SHA-256 vérifié avant lancement de `run_hyrotrader_v3_control_audit.py`)
- **Dataset empirique réel (zéro donnée synthétique) :**
  - Panel PIT Binance Futures 26 actifs (2020-01-01 → 2025-06-30) + Panel OOS Pur Hyperliquid 30 actifs (2025-07-01 → 2026-11-21), soit `N = 2 517` jours réels continus avec vrais cours OHLCV, vrais fundings, vraies mèches intraday (`0.65x` simultané cross-actifs) et vrai `regime_scaler`.
  - Univers audité : **Top-20** (exact miroir du bot `hyro_acrypto3_bot`), aux deux grilles de coûts BloFin :
    1. **8.0 bps AR** (baseline conservatrice / Rapport 43)
    2. **4.0 bps AR** (exécution BloFin `post_only` + `amend-batch-orders` au niveau Regular 2.0 bps/côté)
  - Ancre de contrôle : **Top-14 à 8.0 bps AR** pour vérification à l'identique du Rapport 43.
- **Moteur d'évaluation :** Circular Block Bootstrap vectorisé, `N_sims = 10 000` trajectoires, blocs `L = 15` jours, sous 3 régimes :
  1. **Réaliste Live (`-25%` décote Sharpe sur pool continu 2020–2026)** — régime de décision principal.
  2. **Stress Bear OOS Pur (`2025-07-01 → 2026-11-21`, 0% haircut)** — stress directionnel récent.
  3. **Contrôle Hall (2026) à Drift Nul (`mu = 0`)** — quantifie la part de `P(pass)` due au design de contrôle seul vs alpha réel.

## 1. Lois de Contrôle Pré-Enregistrées (Zéro Optimisation sur Grille)

### A. Évaluation Two-Step (`D_day = 5%`, `D_max = 10%`, P1 `T = 10%`, P2 `T = 5%`, `q_min = 4j + 4j`, consistance `40%/j`)
- **Baseline (Rapport 43) :** `hjb_twosided`, `sigma_base = 34%` (P1) / `29%` (P2), profit cap `32%/37%` de `T`, Watchdog M15 `55%/75% D_day`, `gross_cap = 1.85x`.
- **Candidat v3 (Truncated-Browne HJB) :**
  - `sigma_max = 21%` (P1) / `16%` (P2), `eta = 0.70`, `lambda_rem = 1.25`, plancher `0.28`, plafond `1.15`, cap global `1.10 * sigma_max`, modulation `m_reg in [0.65, 1.15]` (plafonnée à `1.0` si `eq_rel < 0`).
  - Profit cap anti-consistance relevé à **35.0% soft / 39.0% hard** de `T` (`+3.90%` P1, `+1.95%` P2).
  - **Endgame Qualifying Micro-Trade :** dès que `counted_rel >= T` et `qual_days < q_min`, coupe le moteur principal et exécute un micro-trade quotidien `0.055 * E_0` sur BTCUSDT avec bracket symétrique `±1.15%` du notionnel (risque max `0.063%/jour`, probabilité de qualification `>= 90%`/jour sur BTC réel).
  - **Watchdog :** `-48% D_day` Soft-Trim 50% / `-68% D_day` Hard-Stop Flatten (testé en mode M15 polling avec dépassement `1.15x D_day` ET en mode WebSocket temps réel `< 2s` avec SL serveur BloFin plafonnant le gap sous `-78% D_day`).
  - **Test de plateau de robustesse (`±3%` vol) :** `(18%/13%)`, `(21%/16%)`, `(24%/19%)`.

### B. Compte Financé Two-Step (`10k USD` et `100k USD`, 24 mois, `D_day = 5%`, `D_max = 10%`, `Gross <= 1.75x`, split `80%`)
- Règle contractuelle exacte HyroTrader fin 2026 : retrait max `5.0% E_0`, confiscation de tout surplus `> 5.0%`, reset obligatoire à `E_0`.
- **Baseline (Rapport 43) :** `funded_cppi` (`sigma_base = 14%`, frein linéaire sous `-1.5%`, `b* = +4.85%`, `gross_cap = 1.85x`).
- **Candidat v3 (Grossman-Zhou CPPI + Payout Express Cycle 1) :**
  - $\sigma_{\text{funded}}(E_t) = \sigma_0 \cdot \text{clip}\!\left(\left(\frac{E_t + D_{\max}}{D_{\max}}\right)^\gamma,\; 0.25,\; 1.15\right) \cdot m_{\text{reg}}$
  - Grille figée pré-spécifiée : $\sigma_0 \in \{13\%, 14\%, 15\%\}$, $\gamma \in \{0.85, 1.00\}$, $m_{\min} = 0.25$, $m_{\max} = 1.15$, `gross_cap = 1.75x`.
  - **Cycle 1 Express Deposit Recovery :** $b_1^* = +0.50\%$ (récupération immédiate du dépôt `119 USD` sur 10k / `579 USD` sur 100k).
  - **Cycles $k \ge 2$ :** $b^* = +4.85\%$ (aplatissement intraday à `+4.92%`).

## 2. Critères Go / No-Go Pré-Enregistrés (Porte 3)

| Métrique (Réaliste Live `-25%` Sharpe) | Critère GO Porte 3 |
|---|---|
| `P(pass)` Two-Step (Truncated-Browne 21%/16%) | `>= 48.0%` |
| Wipeout 3 cartouches `10k USD` (`3 × 119 = 357 USD` sur budget `400 USD`) | `< 15.0%` |
| Brèches Daily Drawdown en M15 (et en WS temps réel) | `< 5.0%` M15 (`< 1.0%` WS) |
| Robustesse plateau `±3%` vol | Pas d'effondrement (`P(pass) >= 44%` sur les 3 points) |
| `P(ruine 12m)` Compte Financé CPPI Grossman-Zhou | `< 10.0%` |
| `P(ruine 24m)` Compte Financé CPPI Grossman-Zhou | `< 18.0%` |
| Payout net mensuel moyen (80% split) | Mesuré honnêtement vs seuil `0.95%/mois` (baseline sans P4/P5 attendu ~`0.77–0.95%/mois`) |
| ROI net 2 ans (sur frais attendus `10k` et `100k`) | `>= 10.0×` (ou vérifié par palier `10k` vs `100k`) |
| Contrôle Hall (2026) `mu = 0` | `P(pass | alpha) - P(pass | mu=0)` clairement positif (`>= +15 pts`) |

