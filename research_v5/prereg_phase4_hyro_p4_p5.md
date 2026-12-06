# Pré-enregistrement — Portes 1 & 2 : Audit Empirique des Briques Orthogonales `P4_GoodBadVol_RSJ` & `P5_PCA_OU_StatArb`

- **Date :** 2026-12-06
- **Statut :** GELÉ AVANT EXÉCUTION (SHA-256 calculé avant lancement de `run_hyrotrader_p4_p5_audit.py`)
- **Zéro recherche sur grille / Zéro bricolage post-hoc :** toutes les formules Catégorie A sont figées verbatim d'après le cahier des charges (pages 10, 11 et 14).
- **Données réelles PIT & OOS (100 % locales, zéro donnée synthétique) :**
  - **DEV PIT (`2020-02-01 → 2025-06-30`) :** 26 perpétuels Binance USD-M Futures H1 (`research_v5/data/wave1_1h_vwap/*.csv.gz`, incluant délistés `LUNA, FTT, MATIC, EOS, WAVES`) + funding journalier réel (`daily/fund_*_1d.csv.gz` + `wave1_funding/*.csv.gz`).
  - **OOS Pur Binance (`2025-07-01 → 2026-10-31`) :** même panel PIT continu 26 perpétuels H1/H4 + funding réel.
  - **OOS Pur Hyperliquid (`2025-07-01 → 2026-11-21`) :** 30 perpétuels Hyperliquid H4 (`wave1_hl_h4/hl_*_4h.csv.gz`) + H1 (`wave1_hl_h1/hl_*_1h.csv.gz` sur `2026-05 → 2026-11`) + funding réel (`hyperliquid_oos/hl_*_fund1d.csv.gz`).
  - **Baseline de référence :** `A_Crypto3_H4 Top-20` exact (Rapport 65) aux mêmes coûts (`4 / 8 / 16 bps` AR) sur les mêmes dates exactes.

## 1. Spécifications Figées (Catégorie A)

### Brique #1 — `P4_GoodBadVol_RSJ` (1 paramètre fixe : `W = 7j = 168` barres H1)
- Semivariances H1 réalisées sur les 168 dernières barres horaires closes :
  $$RV_{i,t}^{(+)} = \sum_{h=1}^{168} r_{i,h}^2 \mathbf{1}_{\{r_{i,h} > 0\}}, \quad RV_{i,t}^{(-)} = \sum_{h=1}^{168} r_{i,h}^2 \mathbf{1}_{\{r_{i,h} < 0\}}, \quad \text{RSJ}_{i,t} = \frac{RV_{i,t}^{(+)} - RV_{i,t}^{(-)}}{RV_{i,t}^{(+)} + RV_{i,t}^{(-)}}$$
- Lissage **EMA-5j** de $\text{RSJ}_{i,t}$, rebalancement **D1 à 00:00 UTC** (signal strictement causal au close `t`, exécuté à l'open `t+1`), pondération $-\text{zscore}_{\text{XS}}(\text{EMA}_{5\text{j}}(\text{RSJ}_{i,t})) / \hat{\sigma}_{20,i}$.
- Double projection **dollar-neutre + bêta-neutre** vs BTC + **orthogonalisation cross-sectionnelle contre `P2_ResMom_DM`**, normalisation `sum(|w|) = 1`, cap par jambe `<= 15 %`, funding réel déduit, buffer `15 %`.

### Brique #2 — `P5_PCA_OU_StatArb` (2 paramètres fixes : `K = 2`, `L = 180` barres H4 = 30 j, `z_0 = 1,25`)
- Matrice de corrélation **Ledoit-Wolf** sur les `L = 180` dernières barres H4 closes (actifs éligibles sans NaN).
- Extraction des `K = 2` premiers vecteurs propres $v^{(1)}, v^{(2)}$, facteurs eigenportfolios $F_{k,\tau} = \sum_j (v_j^{(k)}/\hat{\sigma}_j) r_{j,\tau}$.
- Régression MCO causale $r_{i,\tau} = \alpha_i + \sum_{k=1}^2 \beta_{i,k} F_{k,\tau} + \varepsilon_{i,\tau}$, résidu cumulé $X_{i,\tau} = \sum \varepsilon_{i,u}$.
- AR(1) causal $X_{i,\tau} = a_i + b_i X_{i,\tau-1} + \eta_{i,\tau}$, actif éligible uniquement si $0 < b_i < 0.985$ et demi-vie $\tau_{1/2,i} = -\ln(2)/\ln(b_i) \in [6, 72]$ barres H4 (`1` à `12` jours).
- Score $s_{i,t}^{\text{OU}} = (X_{i,t} - \mu_{\text{OU},i}) / \sigma_{\text{eq},i}$, poids brut $-\text{sgn}(s_{i,t}^{\text{OU}}) \max(|s_{i,t}^{\text{OU}}| - 1.25, 0) / \hat{\sigma}_{i,t}$.
- Projection **dollar-neutre + neutre aux 2 eigenportfolios**, cap `|w_i| <= 10 %`, rebalancement H4 causal (`t -> t+1`) avec buffer `15 %` et funding réel (`1/6` du funding journalier par barre H4).

## 2. Grilles de Coûts & Critères d'Élimination Stricts (Portes 1 & 2)

- **Grilles de coûts AR :** `4,0 bps` (BloFin maker `post_only`), `8,0 bps` (baseline), **`16,0 bps` (stress `2×` frais — éliminatoire)**.
- **Porte 1 (Critères Go/No-Go individuels & incrémentaux sur OOS `2025–2026`) :**
  1. Sharpe net individuel à `8 bps` AR **`>= 0,65`**
  2. Sharpe net individuel à `16 bps` AR **`>= 0,35`** (KILL définitif sinon)
  3. Corrélation journalière avec `A_Crypto3_H4` dans **`[-0,25 ; +0,20]`**
  4. Combinaison à poids risque fixe (`80/20` et `75/25`, vol-matched) : **`ΔSharpe OOS >= +0,12` à `16 bps` AR** ET **réduction du MaxDD OOS**
- **Porte 2 (Audit Anti-Overfitting) :**
  1. **DSR (Bailey & López de Prado 2014)** avec `N_trials = 10` (toutes variantes testées y compris rejetées) et skewness/kurtosis empiriques : **`DSR OOS >= 92 %`** (`SR_OOS >= 1,85`) et **`DSR PIT 2020–2026 >= 98 %`**
  2. **CSCV-PBO (`16` blocs symétriques)** : **`PBO < 25 %`**

