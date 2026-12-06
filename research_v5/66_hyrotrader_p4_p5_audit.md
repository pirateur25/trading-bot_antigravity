# Rapport 66 — Audit Empirique Portes 1 & 2 : `P4_GoodBadVol_RSJ` & `P5_PCA_OU_StatArb` (`HARD KILL`)

- **Pré-enregistrement gelé (avant exécution) :** [prereg_phase4_hyro_p4_p5.md](file:///home/pirateur25/Documents/Trading/trading-bot_antigravity/research_v5/prereg_phase4_hyro_p4_p5.md)
  - **SHA-256 :** `1c09f0599d450b5d368194df5ccd7278697dedd005f2890246b8e82f33f6fd7c`
- **Script reproductible :** [run_hyrotrader_p4_p5_audit.py](file:///home/pirateur25/Documents/Trading/trading-bot_antigravity/research_v5/run_hyrotrader_p4_p5_audit.py)
- **Sortie JSON complète :** [hyrotrader_p4_p5_results.json](file:///home/pirateur25/Documents/Trading/trading-bot_antigravity/research_v5/outputs/hyrotrader_p4_p5_results.json)
- **Données réelles 100 % locales (zéro donnée synthétique) :**
  - **DEV PIT (`2020-02-01 → 2025-06-30`, `1 977 j`)** & **OOS Pur Binance (`2025-07-01 → 2026-10-31`, `488 j`)** : 26 perpétuels Binance Futures H1/H4 (incluant délistés `LUNA, FTT, MATIC, EOS, WAVES`) + funding journalier réel.
  - **OOS Pur Hyperliquid (`2025-07-01 → 2026-11-21`, `509 j` H4 ; `2026-05-15 → 2026-11-21`, `192 j` H1)** : 30 perpétuels liquides + funding réel.

---

## 1. Verdict Exécutif — Double `HARD KILL` (Porte 1 Échouée)

Les deux briques orthogonales proposées dans l'étude théorique (**`P4_GoodBadVol_RSJ`** et **`P5_PCA_OU_StatArb`**) **échouent massivement à la Porte 1** sur nos vraies données PIT et OOS : **les deux détruisent du Sharpe et aggravent le MaxDD lorsqu'on les ajoute à `A_Crypto3_H4 Top-20`**, même au plancher maker BloFin de `4 bps` AR.

| Brique (Catégorie A figée) | Turnover réel | Coût AR | DEV `2020–2025` Sharpe | **OOS Binance `25–26`** | **OOS Hyperliquid `25–26`** | Corrélation `A_Crypto3` | Verdict Porte 1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A_Crypto3_H4 Top-20` (Baseline)** | — | `4 / 8 / 16 bps` | **`+2,19 / +2,13 / +2,01`** | **`+1,33 / +1,23 / +1,03`** | **`+1,62 / +1,51 / +1,30`** | `1,00` | **CHAMPION INCONTESTÉ** |
| **`P4_GoodBadVol_RSJ`** (H1 7j, D1) | `66,0 AR/an` | `4 bps` | `+0,12` (`DD -39,4 %`) | **`-0,08`** (`DD -24,4 %`) | **`-0,95`** (`192 j`) | `-0,09 / -0,16` | **HARD KILL** |
| **`P4_GoodBadVol_RSJ`** (H1 7j, D1) | `66,0 AR/an` | `8 bps` | `-0,00` (`DD -41,4 %`) | **`-0,25`** (`DD -25,2 %`) | **`-1,05`** | `-0,09 / -0,16` | **HARD KILL** (seuil `≥ +0,65`) |
| **`P4_GoodBadVol_RSJ`** (H1 7j, D1) | `66,0 AR/an` | `16 bps` (`2×`) | `-0,25` (`DD -52,8 %`) | **`-0,60`** (`DD -26,9 %`) | **`-1,25`** | `-0,09 / -0,16` | **HARD KILL** (seuil `≥ +0,35`) |
| **`P5_PCA_OU_StatArb`** (H4 K=2) | **`504 AR/an`** | `4 bps` | `-0,75` (`DD -74,7 %`) | **`-2,04`** (`DD -35,8 %`) | **`-2,54`** (`DD -48,1 %`) | `-0,08 / -0,02` | **HARD KILL** |
| **`P5_PCA_OU_StatArb`** (H4 K=2) | **`504 AR/an`** | `8 bps` | `-1,65` (`DD -90,7 %`) | **`-3,49`** (`DD -49,8 %`) | **`-3,85`** (`DD -58,4 %`) | `-0,08 / -0,02` | **HARD KILL** (seuil `≥ +0,65`) |
| **`P5_PCA_OU_StatArb`** (H4 K=2) | **`504 AR/an`** | `16 bps` (`2×`) | `-3,43` (`DD -98,9 %`) | **`-6,38`** (`DD -70,5 %`) | **`-6,46`** (`DD -75,6 %`) | `-0,07 / -0,02` | **HARD KILL** (seuil `≥ +0,35`) |

---

## 2. Test Incrémental sur Portefeuille Combiné (`80/20`, `75/25`, `60/20/20`)

| Portefeuille (`Binance PIT 2020–2026`, poids risque fixes) | Coût `4 bps` OOS (`Δ`) | Coût `8 bps` OOS (`Δ`) | Coût `16 bps` OOS (`Δ`) | MaxDD OOS (`16 bps`) | `DSR(N=10)` Full |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`BASE A_Crypto3_H4 Top-20`** | **`+1,33`** (`0,00`) | **`+1,23`** (`0,00`) | **`+1,03`** (`0,00`) | **`-10,5 %`** | **`100,0 %`** |
| `BASE + P4 (80/20)` | `+1,25` (`-0,07`) | `+1,11` (`-0,12`) | `+0,81` (`-0,22`) | `-10,9 %` | `99,9 %` |
| `BASE + P4 (75/25)` | `+1,20` (`-0,13`) | `+1,04` (`-0,19`) | `+0,72` (`-0,31`) | `-11,6 %` | `99,8 %` |
| `BASE + P5 (80/20)` | `+0,81` (`-0,52`) | `+0,36` (`-0,87`) | `-0,55` (`-1,57`) | `-17,6 %` | `67,1 %` |
| `BASE + P4 + P5 (60/20/20)` | `+0,50` (`-0,82`) | `-0,10` (`-1,33`) | `-1,30` (`-2,33`) | `-21,1 %` | `18,1 %` |

Sur **Hyperliquid OOS Pur (`2025–2026`)**, ajouter `20 %` de `P5_PCA_OU` fait chuter `A_Crypto3_H4` de **`+1,62 → +0,92`** à `4 bps` et de **`+1,30 → -0,33`** à `16 bps` (`MaxDD -11,7 % → -21,6 %`).

---

## 3. Audit Porte 2 : `CSCV-PBO` (`16` Blocs = `12 870` Splits)

| Grille de coûts (`M = 8` modèles : Baseline + P4/P5 + combos) | `PBO` (`12 870` splits) | Logit médian | Interprétation |
| :--- | :---: | :---: | :--- |
| `4,0 bps` AR | **`3,0 %`** | `+0,693` | `BASE_A_Crypto3` gagne IS et reste en tête OOS dans `97,0 %` des splits |
| `8,0 bps` AR | **`0,9 %`** | `+1,253` | `BASE_A_Crypto3` domine `99,1 %` des splits |
| `16,0 bps` AR (`2×` stress) | **`0,5 %`** | `+2,079` | `BASE_A_Crypto3` domine `99,5 %` des splits |

---

## 4. Diagnostic Économique & Décision Finale

1. **Pourquoi `P4_GoodBadVol_RSJ` échoue sur Top-20 :** cohérent avec notre audit antérieur `S06` (Rapport 45), l'anomalie de skewness/loterie vit dans les **small-caps illiquides** (interdites `≤ 5 %` sur HyroTrader). Sur le Top-20 liquide, `RSJ` H1 7j affiche un Sharpe brut quasi nul (`+0,12` DEV, `-0,08` OOS à `4 bps`) et **négatif dès `8 bps`**.
2. **Pourquoi `P5_PCA_OU_StatArb` s'effondre :** le turnover réel en H4 atteint **`504 AR/an`** (6× supérieur aux `50–90 AR/an` estimés sur papier) à cause de la rotation continue des eigenportfolios PCA et des filtrages de demi-vie AR(1). Même à `4 bps` maker, les frais + le drift directionnel des résidus crypto détruisent le capital (`Sharpe -0,75` DEV, `-2,54` OOS HL).
3. **Décision stricte :**
   - **`P4_GoodBadVol_RSJ` = HARD KILL DÉFINITIF** (ne pas re-tester).
   - **`P5_PCA_OU_StatArb` = HARD KILL DÉFINITIF** (ne pas re-tester).
   - **Conserver `A_Crypto3_H4 Top-20` pur (`P1 + P2 + P3`)**, qui affiche `DEV +2,19`, `OOS HL +1,62` à `4 bps` (`+1,30` même en stress `16 bps`), `DSR Full = 100 %`, `CSCV-PBO = 0,5 %–3,0 %`.
   - **Capitaliser à 100 % sur l'Étape 1 validée (Rapport 65) :** `Truncated-Browne HJB (21 %/16 %)` + `CPPI Grossman-Zhou (γ = 1,00)` + `1er payout express (+0,50 %)` + `post_only (4 bps)` + **Watchdog temps réel WebSocket + SL catastrophique serveur BloFin** — qui délivre déjà **`P(pass) = 56,1 %`**, **`Wipeout 3×10k = 8,4 %`**, **`Ruine 12m = 1,1–2,3 %`** et **`0,91–0,95 %/mois`** (`ROI 100k = 18,7–19,1×`) sans ajouter aucun risque d'overfitting.

