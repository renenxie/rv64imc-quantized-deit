#!/usr/bin/env bash
# run_wally.sh — 期末 P3：在 NTHUCAD（ic30）上用 CV-Wally RTL 模擬（VCS）執行 FC 測試
#
# 用法（在 repo 根目錄）：
#   bash scripts/run_wally.sh                       # qfc_b0，案例 small relu
#   bash scripts/run_wally.sh qfc_b1                # 換 kernel
#   bash scripts/run_wally.sh qfc_b0 deit_fc1       # 指定案例（deit_fc1 / deit_qkv 指令數上千萬，較久）
#
# 需要：$WALLY 指向 CVW（已有 rv64imc 設定）、PATH 中有 riscv-none-elf-gcc、wsim、vcs，
#       並已啟用 CVW 的 Python venv（wsim 需要 uv）。
# 輸出：results/wally_fc_<kernel>.txt（RESULT 行）與 .log（模擬完整輸出）
set -euo pipefail
cd "$(dirname "$0")/.."

KERNEL=${1:-qfc_b0}
shift || true
CASES=${*:-"small relu"}
CONFIG=${WALLY_CONFIG:-rv64imc}
: "${WALLY:?請先設定 WALLY（CVW 的路徑）}"

ELFS=()
for c in $CASES; do
  make --no-print-directory "build/wally/test_fc_${c}_${KERNEL}.elf" KERNEL="$KERNEL"
  ELFS+=("$PWD/build/wally/test_fc_${c}_${KERNEL}.elf")
done

mkdir -p results
OUT="results/wally_fc_${KERNEL}.txt"
echo "# CV-Wally RTL（config=$CONFIG, VCS）$(date '+%F %T')  cases: $CASES" > "$OUT"
start=$(date +%s)
wsim "$CONFIG" "${ELFS[@]}" -s vcs 2>&1 | tee "$OUT.log" \
  | grep -E 'RESULT|mismatch|TRAP|succeeded|Error' | tee -a "$OUT" || true
echo "# 模擬總時間 $(( $(date +%s) - start )) 秒" | tee -a "$OUT"
