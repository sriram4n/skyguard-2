#!/usr/bin/env bash
# SkyGuard launcher for macOS and Linux.
#
# macOS: double-click this file in Finder.
# Linux: double-click (choose "Run") or run ./SkyGuard.command from a terminal.

set -uo pipefail

# Always work from the folder this file lives in, not wherever it was launched from.
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}" 2>/dev/null || echo "${BASH_SOURCE[0]}")")" || exit 1

echo "Starting SkyGuard..."
echo

# --- find a usable Python ---------------------------------------------------
PY_CMD=""
for candidate in python3.13 python3.12 python3.11 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
        PY_CMD="$candidate"
        break
    fi
done

if [ -z "$PY_CMD" ]; then
    cat <<'EOF'
============================================================
  Python 3.9 or newer was not found on this computer.

  macOS:  brew install python
          (or download from https://www.python.org/downloads/)
  Ubuntu: sudo apt install python3 python3-venv
============================================================
EOF
    read -r -p "Press Enter to close..." _ || true
    exit 1
fi

# --- hand over to the launcher ---------------------------------------------
# This script does its own pause below, so the launcher should not add one.
export SKYGUARD_NO_PAUSE=1
"$PY_CMD" ./launcher.py "$@"
EXIT_CODE=$?

if [ "$EXIT_CODE" -ne 0 ]; then
    echo
    echo "SkyGuard exited with code $EXIT_CODE."
    read -r -p "Press Enter to close..." _ || true
fi

exit "$EXIT_CODE"
