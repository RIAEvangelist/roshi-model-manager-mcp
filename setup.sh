#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_PLUGIN=0
START_DAEMON=0
INSTALL_AUTOSTART=0
SCAN_SYSTEM=0
SKIP_DEFAULT_RUNNERS=0

for arg in "$@"; do
  case "$arg" in
    --install-plugin) INSTALL_PLUGIN=1 ;;
    --start-daemon) START_DAEMON=1 ;;
    --install-autostart) INSTALL_AUTOSTART=1 ;;
    --scan) SCAN_SYSTEM=1 ;;
    --skip-default-runners) SKIP_DEFAULT_RUNNERS=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

PYTHON_BIN="$(command -v python3 || command -v python)"
echo "==> Found Python: $PYTHON_BIN"

if [[ "$INSTALL_PLUGIN" -eq 1 ]]; then
  TARGET="$HOME/.gemini/config/plugins/roshi-model-manager-mcp"
  echo "==> Installing plugin to $TARGET ..."
  mkdir -p "$TARGET"
  for item in plugin.json mcp_config.json pyproject.toml README.md LICENSE bootstrap_mcp.py run_mcp.py setup.ps1 setup.sh model-manager-tool.ps1 assets rules skills model_manager_mcp; do
    if [[ -e "$REPO_ROOT/$item" ]]; then
      rm -rf "$TARGET/$item"
      cp -R "$REPO_ROOT/$item" "$TARGET/$item"
    fi
  done
  find "$TARGET" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
  echo "    Plugin installed!"
fi

VENV_DIR="${MODEL_MANAGER_MCP_VENV_DIR:-$HOME/.cache/roshi-model-manager-mcp/venv}"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip
"$VENV_DIR/bin/python" -m pip install --quiet "mcp>=2.0.0" "psutil>=5.9.0" "httpx>=0.27.0"
printf "ok\n" > "$VENV_DIR/.deps_ready_v1"

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$SKIP_DEFAULT_RUNNERS" -eq 0 ]]; then
  echo "==> Ensuring core local runners (llama.cpp + onnxruntime) are installed..."
  "$VENV_DIR/bin/python" -m model_manager_mcp.cli install-default-runners --execute
fi

if [[ "$SCAN_SYSTEM" -eq 1 ]]; then
  "$VENV_DIR/bin/python" -m model_manager_mcp.cli scan
fi
if [[ "$START_DAEMON" -eq 1 ]]; then
  "$VENV_DIR/bin/python" -m model_manager_mcp.cli daemon start
fi
if [[ "$INSTALL_AUTOSTART" -eq 1 ]]; then
  "$VENV_DIR/bin/python" -m model_manager_mcp.cli daemon install-autostart
fi

echo "All set! Run: PYTHONPATH=$REPO_ROOT $VENV_DIR/bin/python -m model_manager_mcp.cli doctor"
