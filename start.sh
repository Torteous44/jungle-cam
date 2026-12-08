#!/bin/bash
# Light Theremin v3 launcher (Torch + Nature/Wildlife CV for JIANT FM)
cd "$(dirname "$0")"

PY_BIN=""
for cand in /opt/homebrew/bin/python3.12 python3.12 /opt/homebrew/bin/python3.13 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY_BIN="$(command -v "$cand")"
    break
  fi
done
if [ -z "$PY_BIN" ]; then
  echo "Python 3 isn't installed. Run:  xcode-select --install   (or brew install python@3.12), then try again."
  exit 1
fi

if [ ! -d .venv ]; then
  echo "First run: setting up virtual environment with $PY_BIN..."
  "$PY_BIN" -m venv .venv || exit 1
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements.txt || exit 1
  else
    .venv/bin/pip install -q --upgrade pip
    .venv/bin/pip install -q -r requirements.txt || exit 1
  fi
fi

if [ "$1" = "--setup-wildlife" ]; then
  shift
  echo "Installing wildlife CV dependencies & caching offline MegaDetector v6 models..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements.txt -r requirements-wildlife.txt || exit 1
  else
    .venv/bin/pip install -r requirements.txt -r requirements-wildlife.txt || exit 1
  fi
  exec .venv/bin/python setup_wildlife.py "$@"
fi

exec .venv/bin/python server.py "$@"
