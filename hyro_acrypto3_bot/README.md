# HyroTrader `A_Crypto3_H4 Top-20` Bot v3 (BloFin Demo / Mainnet — `0 €/mois`)

Implémentation de production isolée intégrant les audits [43_hyrotrader_v2_audit.md](file:///home/pirateur25/Documents/Trading/trading-bot_antigravity/research_v5/43_hyrotrader_v2_audit.md) et [65_hyrotrader_v3_control_audit.md](file:///home/pirateur25/Documents/Trading/trading-bot_antigravity/research_v5/65_hyrotrader_v3_control_audit.md) (`10 000` trajectoires Block Bootstrap sur données réelles PIT 2020–2026).

## Correctifs & Upgrades v3 (HyroTrader Fin 2026)
- **Conformité Compte Financé (CRITIQUE) :**
  - Levier BloFin **`15×` majeures (`BTC, ETH, SOL, XRP, BNB`) / `10×` altcoins** → maintient la marge isolée sous **`12–18 % E₀`** (sous le plafond financé HyroTrader **`≤ 25 % E₀`**).
  - Hard cap d'envoi d'ordres **`Gross ≤ 1,75× E₀`** + auto-débouclage Watchdog dès **`1,85× E₀`** (marge de sécurité sous le plafond financé **`2,0× E₀`**).
  - **Mode One-way obligatoire (`positionSide="net"`)** : BloFin ignore `reduceOnly` en Hedge Mode.
- **Contrôle Stochastique v3 :**
  - Évaluation Two-Step : **`CFG_V3_2STEP_P1` (`21 %`) / `CFG_V3_2STEP_P2` (`16 %`)**, loi **Truncated-Browne HJB**, cap profit anti-consistance **`35 % / 39 %`** de `T`, micro-trade **Endgame BTC** (`0,055 × E₀`, `±1,15 %` TP/SL) dès que la cible est atteinte mais qu'il manque des jours qualifiants.
  - Compte Financé Two-Step : **`CFG_V3_FUNDED_2STEP_CPPI`** (**CPPI Grossman-Zhou** `σ₀ = 14 %`, `γ = 1,00`, `m_min = 0,25`, `m_max = 1,15` — ou `CFG_V3_FUNDED_2STEP_CPPI_15` à `15 %` avec Watchdog WebSocket) + **Cycle 1 Express Deposit Recovery à `+0,50 %`** (remboursement immédiat du dépôt `119 $`), puis **`b* = +4,85 %`** (aplatissement intraday `+4,92 %` sous la confiscation `> 5 %`).
  - **Veto Rouge Anti-Catastrophe** (au démarrage initial uniquement) : diffère l'ouverture `48–72 h` si `RV7_BTC/RV60_BTC > 1,80` ou (`ER30_BTC < 0,15` et dispersion funding Top-20 `< 10 %`).
- **Exécution Microstructure BloFin (`8 → 4 bps` AR) & Défense en Profondeur (3 Couches) :**
  1. **Couche 1 — Exécution H4 `post_only` + Maker-Chasing + SL Catastrophique Serveur :** `run_bot.py --cycle h4` envoie le portefeuille Top-20 en un lot **`POST /api/v1/trade/batch-orders`** (`orderType="post_only"`), poursuit les reliquats toutes les 15 s (jusqu'à 120 s via **`amend-batch-orders`**, annule les augmentations de risque si le marché fuit `> 15 bps`, bascule en `market` pour les réductions de risque), et place automatiquement un **Stop-Loss catastrophique côté serveur BloFin (`order-algo`)** sur chaque position ouverte (calibré pour qu'un choc simultané `-3,5σ` reste borné sous `-78 % D_day` même en cas de panne totale). Horodatage H4 recommandé à **`HH:04 UTC`**.
  2. **Couche 2 — Watchdog WebSocket Temps Réel (`< 2 s`) :** `ws_watchdog.py` se connecte au flux privé BloFin (`wss://.../ws/private`), surveille `account` + `positions` en continu (heartbeat `20 s`, synchro REST secours `30 s`), et exécute en `< 2 s` Soft-Trim **`-48 % D_day`**, Hard-Stop **`-68 % D_day`**, Auto-Deleverage financé `≥ 1,85×`, Profit Cap `39 %`, ou Payout Express `+0,50 % / +4,85 %`.
  3. **Couche 3 — Redondance Polling M15 (`0 €/mois`) :** `run_bot.py --cycle watchdog` continue de tourner sur GitHub Actions + `cron-job.org` toutes les 15 min comme filet de sécurité si le PC/VPS s'éteint.

## Étape 3 Gratuite (`0 $`) — Rodage 7–14 jours sur le Free Trial HyroTrader (BloFin Demo)
1. Ouvre un **Free Trial gratuit** sur HyroTrader en choisissant **BloFin** et vérifie que le compte est en **One-way Mode**.
2. Crée une clé API sur **BloFin Demo** (droits *Trade* uniquement, **zéro droit de retrait**) et ajoute les 3 secrets GitHub (`BLOFIN_API_KEY`, `BLOFIN_API_SECRET`, `BLOFIN_PASSPHRASE`).
3. Configure 2 crons gratuits sur `cron-job.org` vers `.github/workflows/hyro_acrypto3_blofin.yml` :
   - **Watchdog M15 redondant (toutes les 15 min) :** `{"ref":"main","inputs":{"cycle":"watchdog","preset":"CFG_V3_2STEP_P1","env":"demo","execution_mode":"post_only","initial_balance":"10000"}}`
   - **Rebalance H4 + SL serveur (`00:04, 04:04, 08:04, 12:04, 16:04, 20:04 UTC`) :** `{"ref":"main","inputs":{"cycle":"h4","preset":"CFG_V3_2STEP_P1","env":"demo","execution_mode":"post_only","initial_balance":"10000"}}`
4. **(Recommandé pour verrouiller `1,1 %` de ruine 12m et `56 %` de `P(pass)`)** Lance le daemon **Watchdog WebSocket temps réel (`< 2 s`)** sur ton PC ou un petit VPS :
   ```bash
   export BLOFIN_API_KEY=... BLOFIN_API_SECRET=... BLOFIN_PASSPHRASE=...
   python -m hyro_acrypto3_bot.ws_watchdog \
     --preset CFG_V3_2STEP_P1 --env demo --initial-balance 10000 \
     --state-path hyro_acrypto3_bot/data/state_hyro_acrypto3.json --notify-telegram
   ```
5. En compte financé, bascule `preset` sur **`CFG_V3_FUNDED_2STEP_CPPI`** (`σ₀ = 14 %`, `γ = 1,00`, ou `CFG_V3_FUNDED_2STEP_CPPI_15` à `15 %` avec WS) et `env` sur `mainnet` (après le 1er payout express `+0,50 %`, passer `first_payout_done: true` et `payout_locked: false` dans `state_hyro_acrypto3.json` pour les cycles suivants à `+4,85 %`).

## Test local (`0 $`, zéro clé API)
```bash
pytest hyro_acrypto3_bot/tests -v
python -m hyro_acrypto3_bot.run_bot --cycle h4 --preset CFG_V3_2STEP_P1 --env demo --execution-mode post_only --initial-balance 10000 --dry-run
```
