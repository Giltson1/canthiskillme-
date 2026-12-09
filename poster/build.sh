#!/usr/bin/env bash
# Rebuild the poster PDF: figures from runs/, then print poster.html with headless Chrome.
# For Git Bash on Windows (not WSL). From PowerShell, use poster/build.ps1 instead:
#   powershell -ExecutionPolicy Bypass -File poster\build.ps1
set -e
cd "$(dirname "$0")/.."

if ! command -v cygpath >/dev/null 2>&1; then
  echo "This script needs Git Bash (typing 'bash' in PowerShell usually opens WSL)." >&2
  echo "Use instead:  powershell -ExecutionPolicy Bypass -File poster\\build.ps1" >&2
  exit 1
fi

PY=""
for c in python python3 py; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "Python not found on PATH." >&2; exit 1; }

"$PY" src/make_poster_figures.py --runs_dir runs --out poster/figs >/dev/null
rm -rf poster/figs/_tables
CHROME="${CHROME:-/c/Program Files/Google/Chrome/Application/chrome.exe}"
"$CHROME" --headless=new --disable-gpu --no-pdf-header-footer --allow-file-access-from-files \
  --print-to-pdf="$(cygpath -w "$PWD/poster/poster.pdf")" \
  "file:///$(cygpath -m "$PWD/poster/poster.html" | sed 's/ /%20/g')"
