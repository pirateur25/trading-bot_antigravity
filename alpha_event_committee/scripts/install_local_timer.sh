#!/usr/bin/env bash
# Optional local Linux systemd --user timer (0 EUR/month) for Phase 0 PiT collection every 2 hours.
# Usage: bash alpha_event_committee/scripts/install_local_timer.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/pirateur25/Documents/Trading/gemini_strat/.venv/bin/python3}"
SYSTEMD_DIR="${HOME}/.config/systemd/user"

mkdir -p "${SYSTEMD_DIR}"

cat > "${SYSTEMD_DIR}/alpha-event-phase0.service" <<EOF
[Unit]
Description=Alpha Event Committee Phase 0 Point-in-Time Collector (0 USD LLM)
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory=${REPO_ROOT}
ExecStart=${PYTHON_BIN} -m alpha_event_committee.cli collect-once --archive-dir ${REPO_ROOT}/alpha_event_committee/data
EOF

cat > "${SYSTEMD_DIR}/alpha-event-phase0.timer" <<EOF
[Unit]
Description=Run Alpha Event Committee Phase 0 Collector every 2 hours

[Timer]
OnBootSec=5min
OnUnitActiveSec=2h
Persistent=true

[Install]
WantedBy=timers.target
EOF

echo "Created:"
echo "  ${SYSTEMD_DIR}/alpha-event-phase0.service"
echo "  ${SYSTEMD_DIR}/alpha-event-phase0.timer"
echo ""
echo "To enable & start locally:"
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now alpha-event-phase0.timer"
echo "  systemctl --user list-timers alpha-event-phase0.timer"

