#!/usr/bin/env bash
# Run a command in the CPU dev container on the box, e.g.  scripts/dev.sh 'pytest -q'
# The image is built on first use. Raw import sources live in ~/bexdata (mounted read-only at /bexdata).
set -euo pipefail
cd "$(dirname "$0")/.."
IMG=bexdev:py3.12-node22
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -q -t "$IMG" -f containers/dev.Dockerfile containers >/dev/null
mkdir -p "$HOME/.cache/bex/venv" "$HOME/.cache/bex/uv" "$HOME/.cache/bex/npm" "$HOME/bexdata"
tty=(); [ -t 0 ] && tty=(-it)
exec docker run --rm "${tty[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD:/work" -v "$HOME/.cache/bex/venv:/venv" -v "$HOME/.cache/bex/uv:/uv-cache" \
  -v "$HOME/.cache/bex/npm:/npm-cache" -v "$HOME/bexdata:/bexdata:ro" \
  -w /work "$IMG" bash -lc "if [ -f uv.lock ]; then uv sync --frozen -q; fi; export PATH=/venv/bin:\$PATH; $*"
