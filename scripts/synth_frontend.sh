#!/usr/bin/env bash
# synth_frontend.sh — re-synthesize the CV-Wally core at a realistic clock and add per-unit timing reports
# usage (on ic30, in the repo root):  bash scripts/synth_frontend.sh <FREQ_MHz> <config> [<config> ...]
#   e.g.  bash scripts/synth_frontend.sh 80 syn_sram_rv64imc syn_sram_rv64imc_xqmac syn_sram_rv64imc_xqmac_xrqnt
# runs the configs one after another (one DC license at a time); results go to results/synth_fe/<freq>MHz/<tag>/
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
FREQ=${1:?FREQ in MHz}; shift
: "${WALLY:?set WALLY}"
for CFG in "$@"; do
  cd "$WALLY/synthDC"
  before=$(ls -d runs/wallypipelinedcore_${CFG}_orig_saed32psynnm_${FREQ}_MHz_* 2>/dev/null | wc -l)
  echo "=== synth $CFG @ $FREQ MHz  start $(date '+%F %T')"
  make synth DESIGN=wallypipelinedcore CONFIG="$CFG" TECH=saed32psyn FREQ="$FREQ" USESRAM=1 MAXOPT=0 SAIFPOWER=0 TOPO= > /dev/null
  RUN=$(ls -dt runs/wallypipelinedcore_${CFG}_orig_saed32psynnm_${FREQ}_MHz_* | head -1)
  TAG=${CFG#syn_sram_}
  OUT="$REPO/results/synth_fe/${FREQ}MHz/$TAG"
  mkdir -p "$OUT"
  cp "$RUN"/reports/{area.rep,qor.rep,timing.rep} "$OUT"/ 2>/dev/null || cp "$RUN"/reports/*.rep "$OUT"/
  dc_shell-xg-t -64bit -x "set DDC $RUN/mapped/wallypipelinedcore.ddc; set OUT $OUT" -f "$REPO/scripts/frontend_reports.tcl" > "$OUT/frontend_reports.log" 2>&1
  echo "=== done $CFG  $(date '+%F %T')  -> $OUT"
  cat "$OUT/through_summary.txt"
  grep -E "Critical Path Length|Critical Path Slack|Critical Path Clk Period" "$OUT/qor.rep" || true
done
