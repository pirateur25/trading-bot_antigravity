# Alpha Event Committee (`alpha_event_committee/`)

Système modulaire multi-agents orienté événements pour micro-capital (`1 000–25 000 USD`), strictement isolé de `A_Crypto3_H4 V3`, `S-02b` et `S9` (`research_v5/hl_crypto3_repo/`).

## Invariants de Sécurité (Non-Négociables)
- **Zéro dépendance externe lourde** sur le cœur (Python 3.11+ stdlib + SQLite WAL).
- **Pré-enregistrement scellé SHA-256** (`config/preregistration.json` + `config/preregistration.sha256`).
- **Moindre privilège cognitif :** `agents/committee.py` n'importe jamais `risk/` ni `execution/`.
- **Anti-Hoax Gate (Couche 1) :** Domaines primaires officiels uniquement (`sec.gov`, `snapshot.org`, `tally.xyz`, etc.), exclusion explicite des `odd-lots` `S9`.
- **Zero-Hallucination Gate (Couche 2) :** Vérification Python déterministe `>= 95 %` de chaque citation verbatim + isolation stricte `2A // 2B` + anonymisation randomisée avant `3A // 3B`.
- **Moteur Quant & Watchdog 100 % hors-LLM (Couche 3) :** Agrégation log-odds, shrinkage, veto épistémique `|p1 - p2| > 0.15`, EV `2×` frais > hurdle, Quart-Kelly plafonné, garde GFV `T+1` IBKR Cash, stop-loss natif obligatoire Hyperliquid, coupe-circuits `-3 % / -6 % / -12 %`.
- **Mode `SHADOW` par défaut** (`LIVE` protégé par double verrou + Watchdog) et plafond budgétaire API dur à **`8 USD/mois`**.

## Commandes CLI
```bash
# Vérifier le sceau SHA-256 de pré-enregistrement
python -m alpha_event_committee.cli verify-prereg

# Lancer une passe de collecte Point-in-Time (0 $ d'API LLM) -> JSONL + SQLite WAL + health
python -m alpha_event_committee.cli collect-once

# Suivre l'avancement du Gate Phase 0 (14 jours sans perte)
python -m alpha_event_committee.cli phase0-report

# Reconstruire/synchroniser la base SQLite locale depuis l'archive JSONL
python -m alpha_event_committee.cli sync-db

# Lancer toute la suite de tests unitaires (100 % offline)
pytest alpha_event_committee/tests -v
```

## Automatisation Phase 0 (`0 €/mois`, `0 $` LLM)
- **Option Cloud (`0 €/mois`, PC éteint) :** workflow `.github/workflows/alpha_event_phase0_collect.yml` en `workflow_dispatch` pur, déclenché par `cron-job.org` toutes les `2h` ou `4h` :
  - URL : `https://api.github.com/repos/pirateur25/trading-bot_antigravity/actions/workflows/alpha_event_phase0_collect.yml/dispatches`
  - Body JSON : `{"ref":"main","inputs":{"notify_telegram":true}}` (adapter `"ref"` à la branche poussée).
  - Zéro spam Telegram : alerte uniquement en cas d'erreur fatale ou à la validation du **Jour 14**.
- **Option Locale Linux (`systemd --user`, toutes les 2h) :** `bash alpha_event_committee/scripts/install_local_timer.sh`.

