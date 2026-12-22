#!/bin/bash
# Check every sweep cell without loading models or starting training.
set -uo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${FLOWREC_REPO_ROOT:-$(cd "$PACKAGE_DIR/../.." && pwd)}"
cd "$PACKAGE_DIR"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON="$PYTHON_BIN"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
else
    PYTHON="python3"
fi

status=0
count="$(PYTHONPATH="$PACKAGE_DIR:$REPO_ROOT" "$PYTHON" -c 'import json, run; print(len(run.expand_sweep_spec(json.load(open("sweep.json")))))')"
series_name="$(PYTHONPATH="$PACKAGE_DIR:$REPO_ROOT" "$PYTHON" -c 'import json, run; print(run.sweep_series_name(json.load(open("sweep.json"))))')"
mkdir -p "$PACKAGE_DIR/logs/$series_name"
for ((index = 0; index < count; index++)); do
    echo "=== sweep index ${index} ==="
    if ! "$PYTHON" "$PACKAGE_DIR/run.py" --index "$index" --mode preflight; then
        status=1
    fi
done
exit "$status"
