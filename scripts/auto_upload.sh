#!/bin/bash
# ============================================================
# QRT Academy — Smart Auto-Upload Script
# ============================================================
# Runs every weekday at 6:00 PM IST (12:30 UTC).
# Checks recent P&L via circuit breaker BEFORE uploading.
# If the strategy has been losing too much, it sits out.
#
# CIRCUIT BREAKER RULES (edit in smart_upload.py):
#   - Yesterday loss  > -3%  → skip today
#   - 5-day cumulative < -7% → skip today
#   - 3+ consecutive losses  → skip 1 day
#
# CRON SETUP — run "crontab -e" and add:
# ─────────────────────────────────────────
#   30 12 * * 1-5 /Users/vaideheedongre/Desktop/qrtproject/qrtphase2/phase2_qrt_challenge/scripts/auto_upload.sh
#
# ============================================================

REPO="/Users/vaideheedongre/Desktop/qrtproject/qrtphase2/phase2_qrt_challenge"
PYTHON="$REPO/.venv/bin/python"
LOG="$REPO/outputs/auto_upload.log"

echo "======================================" >> "$LOG"
echo "$(date '+%Y-%m-%d %H:%M:%S IST')  Starting smart auto-upload" >> "$LOG"

cd "$REPO" || exit 1

# Run smart upload (checks circuit breaker, then uploads if OK)
"$PYTHON" scripts/smart_upload.py --upload --tickers 50 >> "$LOG" 2>&1
EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "$(date '+%Y-%m-%d %H:%M:%S IST')  ✓ Done (check log above for skip/upload decision)" >> "$LOG"
else
    echo "$(date '+%Y-%m-%d %H:%M:%S IST')  ✗ Script FAILED (exit $EXIT_CODE)" >> "$LOG"
fi

echo "======================================" >> "$LOG"
