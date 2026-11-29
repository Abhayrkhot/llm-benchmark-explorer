#!/usr/bin/env bash
# Run the Playwright suites on the box in Microsoft's Playwright image (headless Chromium,
# software WebGL), against the built app in web/dist.   Usage: scripts/e2e.sh [playwright args]
set -euo pipefail
cd "$(dirname "$0")/.."
exec docker run --rm --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp -e CI=1 \
  -v "$PWD:/work" -w /work/web mcr.microsoft.com/playwright:v1.65.1-noble \
  npx playwright test --project=chromium "$@"
