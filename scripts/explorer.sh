#!/usr/bin/env bash
# Drive a campaign on Northeastern Explorer from the Mac. Git lives on the box; jobs run from an
# exported commit, so every result names the exact code that produced it.
#
#   scripts/explorer.sh push                 export box HEAD to /scratch/$USER/bex/code/<sha>
#   scripts/explorer.sh setup                build the client venv (benchx + llmbench) in a CPU job
#   scripts/explorer.sh submit <scenario> [--variants a,b] [--repeats 1] [--rates 1,16]
#   scripts/explorer.sh drip                 submit rendered jobs the queue refused, until all are in
#   scripts/explorer.sh status               queue and per-run markers
#   scripts/explorer.sh pull                 copy raw results to the box (~/bexdata/campaign)
#
# Connection settings come from .explorer.env (untracked): EXPLORER=user@host, EXPLORER_KEY=path.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .explorer.env
: "${EXPLORER:?set EXPLORER in .explorer.env}" "${EXPLORER_KEY:?set EXPLORER_KEY in .explorer.env}"
R=/scratch/\$USER/bex
xs() { ssh -o ConnectTimeout=60 -i "$EXPLORER_KEY" "$EXPLORER" "$@"; }
sha() { ssh box 'cd ~/Projects/llm-benchmark-explorer && git rev-parse --short=12 HEAD'; }

case ${1:-} in
  push)
    s=$(sha)
    if [ -n "$(ssh box 'cd ~/Projects/llm-benchmark-explorer && git status --porcelain -- src scenarios sites pyproject.toml uv.lock')" ]; then
      echo "uncommitted changes on the box; commit first" >&2; exit 1
    fi
    ssh box "cd ~/Projects/llm-benchmark-explorer && git archive HEAD src scenarios sites pyproject.toml uv.lock README.md LICENSE datasets.yaml" \
      | xs "mkdir -p $R/code/$s && tar xf - -C $R/code/$s && echo $s > $R/code/$s/GIT_SHA && ln -sfn $s $R/code/current && echo pushed $s"
    ;;
  setup)
    xs "mkdir -p $R/logs && cat > $R/setup.sbatch" <<SB
#!/bin/bash
#SBATCH --job-name=bx-setup
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch/%u/bex/logs/%x-%j.out
set -euo pipefail
module load python/3.13.5
export PATH=/scratch/\$USER/uvtool/bin:\$PATH UV_CACHE_DIR=/scratch/\$USER/uvcache
cd $R/code/current
rm -rf $R/env && uv venv -q --python \$(which python3) $R/env
uv export -q --frozen --no-dev --no-emit-project > /tmp/req-\$SLURM_JOB_ID.txt
VIRTUAL_ENV=$R/env uv pip install -q -r /tmp/req-\$SLURM_JOB_ID.txt
VIRTUAL_ENV=$R/env uv pip install -q --no-deps .
$R/env/bin/benchx scenarios | tail -1 && $R/env/bin/llmbench --version
SB
    xs "sbatch $R/setup.sbatch"
    ;;
  submit)
    shift; scen=$1; shift
    s=$(sha)
    # Job scripts need literal cluster paths: resolve the cluster user here, not on the box.
    C=/scratch/$(xs whoami)/bex
    ssh box "rm -rf ~/Projects/llm-benchmark-explorer/build/sbatch && cd ~/Projects/llm-benchmark-explorer && scripts/dev.sh 'benchx sbatch scenarios/$scen.yaml --site sites/explorer.yaml $* \
      --dest /work/build/sbatch --out $C/raw --logs /scratch/%u/bex/logs --code-dir $C/code/$s \
      --scenario-path $C/code/$s/scenarios/$scen.yaml --site-path $C/code/$s/sites/explorer.yaml' >&2 \
      && tar cf - -C build sbatch" | xs "mkdir -p $C/jobs/$s && tar xf - -C $C/jobs/$s && for f in $C/jobs/$s/sbatch/$scen.*.sbatch; do grep -q '/scratch//' \$f && { echo bad path in \$f; exit 1; }; out=\$(sbatch \$f 2>&1) && echo \$out > \$f.submitted; echo \$out; done"
    ;;
  drip)
    # The gpu QOS caps queued jobs per user (8); submit refused job scripts as slots free up.
    # A job script is done once a .submitted marker sits next to it.
    while :; do
      left=$(xs "cd /scratch/\$USER/bex/jobs && n=0; for f in */sbatch/*.sbatch; do [ -e \$f.submitted ] && continue; if out=\$(sbatch \$f 2>&1); then echo \$out > \$f.submitted; echo \"\$f: \$out\" >&2; else n=\$((n+1)); fi; done; echo \$n")
      echo "$(date +%T) $left job scripts waiting"
      [ "$left" = 0 ] && break
      sleep 600
    done
    ;;
  status)
    xs "squeue -u \$USER -o '%.10i %.40j %.8T %.10M %.9l %R'; cd $R/raw 2>/dev/null && for d in */*/r*; do printf '%-60s %s\n' \$d \"\$(ls \$d | grep -E '^(DONE|FAILED)$' || echo running)\"; done"
    ;;
  pull)
    ssh box 'mkdir -p ~/bexdata/campaign'
    xs "tar cf - -C $R raw" | ssh box 'tar xf - -C ~/bexdata/campaign && du -sh ~/bexdata/campaign/raw'
    ;;
  *) sed -n 2,12p "$0"; exit 2 ;;
esac
