#!/usr/bin/env bash
# run_wally_xrqnt.sh — 期末 P5：在 CV-Wally RTL 上驗證自訂指令 rqd / rqs / rqdm / rqsm
#
# 用法（在 repo 根目錄，ic30 上）：
#   bash scripts/run_wally_xrqnt.sh                   # rv64imc_xqmac_xrqnt：directed + hazard + 20000 組 random，應該 PASS
#   bash scripts/run_wally_xrqnt.sh rv64imc_xqmac     # 沒有 Xrqnt 的 X1：第一條 rqd 應該觸發 illegal instruction
#
# 需要：$WALLY（已套用 eda/cvw_patches/0004 並重跑 derivgen）、riscv-none-elf-gcc、wsim、vcs，
#       並已啟用 CVW 的 Python venv。模擬器可用 SIM=vcs（預設）或 SIM=verilator。
# 輸出：results/wally_xrqnt_<config>.txt
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${1:-rv64imc_xqmac_xrqnt}
SIM=${SIM:-vcs}
: "${WALLY:?請先設定 WALLY（CVW 的路徑）}"

mkdir -p build/wally results
ELF=build/wally/test_xrqnt_rtl.elf
riscv-none-elf-gcc -march=rv64imc_zicsr -mabi=lp64 -mcmodel=medany -O2 -Wall -ffreestanding -fno-builtin \
  -fno-tree-loop-distribute-patterns -Isrc/common -Isrc/kernels -Isrc/tests -DWALLY \
  src/common/crt0.S src/common/syscalls.c src/tests/test_xrqnt_rtl.c \
  -nostdlib -nostartfiles -T src/common/link.ld -lgcc -Wl,--no-warn-rwx-segments -o "$ELF"

OUT="results/wally_xrqnt_${CONFIG}.txt"
echo "# CV-Wally RTL Xrqnt 驗證（config=$CONFIG, sim=$SIM）$(date '+%F %T')" > "$OUT"
wsim "$CONFIG" "$PWD/$ELF" -s "$SIM" 2>&1 | tee "$OUT.log" \
  | grep -a -E 'directed|hazards|random|timing|RESULT|TRAP|succeeded|Error' | tee -a "$OUT" || true
