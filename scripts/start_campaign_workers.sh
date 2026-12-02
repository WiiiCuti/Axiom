#!/usr/bin/env bash
set -euo pipefail
WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON_BIN:-python3}" "$WORKSPACE_DIR/scripts/campaign_workers.py" start
