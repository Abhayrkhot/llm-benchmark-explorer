# CPU dev container for the box: Python (uv) and Node for lint, tests, codegen and builds.
# The venv, uv cache and npm cache are bind mounts (see scripts/dev.sh) so they survive restarts.
FROM node:22.22.1-bookworm-slim AS node
FROM python:3.12-slim-bookworm
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
 && apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir uv==0.13.9
ENV UV_PROJECT_ENVIRONMENT=/venv UV_CACHE_DIR=/uv-cache UV_LINK_MODE=copy npm_config_cache=/npm-cache \
    npm_config_update_notifier=false
WORKDIR /work
