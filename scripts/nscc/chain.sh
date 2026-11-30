#!/usr/bin/env bash
# Submit a training job followed by N-1 dependent restarts (each starts when the
# previous one ends, for any reason, and resumes from last.pt; a finished run
# exits immediately).
#   bash scripts/nscc/chain.sh <n_jobs> <config> [extra qsub args...]
# Optional environment:
#   AFTER=<job id>         the first job waits for that job to end (to queue one run behind another);
#                          AFTER=afterok:<job id> waits for it to succeed (e.g. the job that builds the data)
#   QSUB_VARS=A=1,B=2      more variables for the jobs (a second -v would replace CONFIG)
# The last line printed is the id of the last job, for the AFTER of the next chain.
set -euo pipefail
n=${1:?n_jobs}; config=${2:?config}; shift 2
cd "$(dirname "$0")/../.."
. scripts/nscc/env.sh
vars="CONFIG=$config${QSUB_VARS:+,$QSUB_VARS}"
case "${AFTER:-}" in "") dep=() ;; *:*) dep=(-W "depend=$AFTER") ;; *) dep=(-W "depend=afterany:$AFTER") ;; esac
prev=$(qsub -P "$NSCC_PROJECT" "${dep[@]}" -v "$vars" "$@" scripts/nscc/train_8gpu.pbs)
echo "submitted $prev${AFTER:+ (after $AFTER)}"
for _ in $(seq 2 "$n"); do
    prev=$(qsub -P "$NSCC_PROJECT" -W depend=afterany:"$prev" -v "$vars" "$@" scripts/nscc/train_8gpu.pbs)
    echo "submitted $prev (after previous)"
done
echo "$prev"
