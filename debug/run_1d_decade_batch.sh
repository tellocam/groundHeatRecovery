#!/usr/bin/env bash
# Overnight decade batch for the section 3.1 1D seasonal column.
#
# Produces the four .npz artifacts consumed by the two figure scripts:
#   generate_fig_seasonal.py           -> needs labels "pc", "nopc"
#   generate_fig_seasonal_showcase.py  -> needs labels "mixed" (+duty), "pc"
#
# Decade window = 10 yr measured + 1 yr discarded spin-up (11 yr ~ 4018 d).
# Each PC run is a few hours of wall time; run overnight. Logs go to debug/logs/.
#
# Usage:  bash debug/run_1d_decade_batch.sh
# Resume: comment out the runs already completed (each writes its own .npz).

set -uo pipefail
cd "$(dirname "$0")/.."          # repo root (worktree)
mkdir -p debug/logs
# Mirror debug/_paths.py resolve_figdir: GHR_OUTDIR wins, else latex/ tree if
# present (paper checkout), else debug/output (standalone clone).
if [ -n "${GHR_OUTDIR:-}" ]; then OUTDIR="$GHR_OUTDIR"
elif [ -d latex ]; then OUTDIR="latex/paper/figures"
else OUTDIR="debug/output"; fi
# Parallel overnight layout: the 3 jobs run concurrently at 4 threads each (12
# cores), leaving 8 cores free for a concurrent 2D run on the same 20-core box.
# Cap NGSolve, OpenMP and MKL so no single job oversubscribes past its share.
export NGS_THREADS="${NGS_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

DAYS=4018            # 11 yr total
SPIN=365            # 1 yr spin-up discarded
DUTY=5.0           # seasonal duty amplitude [W/m^2]; tune if the collector freeze-locks

run () {            # run <label> <extra args...>  -- launches in the background
  local label="$1"; shift
  echo "[$(date '+%F %T')] START $label : $*"
  ( uv run python debug/run_1d_seasonal.py --days "$DAYS" --spinup_days "$SPIN" \
        --label "$label" "$@" > "debug/logs/decade_${label}.log" 2>&1 \
    && echo "[$(date '+%F %T')] DONE  $label -> ${OUTDIR}/fig_seasonal_data_${label}.npz" \
    || echo "[$(date '+%F %T')] FAIL  $label (see debug/logs/decade_${label}.log)" ) &
}

# Role 1 (passive, primal): fields + signature, with vs without phase change.
run pc    --scheme primal
run nopc  --scheme primal --no_pc

# Role 2 + 3 (dual-mixed + active duty): conservation showcase + storage budget.
run mixed --scheme mixed  --duty_Wm2 "$DUTY"

# Optional strict eps_M contrast at identical (+duty) config; uncomment if a
# reviewer wants apples-to-apples instead of the passive "pc" primal curve.
# run primal_duty --scheme primal --duty_Wm2 "$DUTY"

wait                # block until all parallel jobs finish
echo "[$(date '+%F %T')] ALL DONE. Artifacts in ${OUTDIR}/."
if [ -d latex ]; then
  echo "Regenerate figures:"
  echo "  uv run python latex/paper/figures/generate_fig_seasonal.py"
  echo "  uv run python latex/paper/figures/generate_fig_seasonal_showcase.py"
fi
