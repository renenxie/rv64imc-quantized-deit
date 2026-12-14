#!/usr/bin/env bash
# run_wally_full.sh — 期末：在 CV-Wally RTL 上執行完整 DeiT-Tiny 推論（runtime/，LiteRT Micro）
#
# 用法（在 repo 根目錄）：
#   bash scripts/run_wally_full.sh smoke b0    # 冒煙測試：跳過推論（DO_INVOKE=0），只跑開機、
#                                              # 初始化、印字與結束，確認流程正確（幾分鐘到幾十分鐘）
#   bash scripts/run_wally_full.sh full  b0    # 完整推論（B0 約 126 億條指令，需要數天）
#
# 環境變數：
#   SIM=verilator | vcs        模擬器（預設 verilator，不佔 license）
#   PROGRESS=100000000         每幾個 cycle 印一次進度（需要 CVW 套用 eda/cvw_patches/0002 的 patch；0 = 不印）
#   WALLY_CONFIG=rv64imc       Wally 設定
#   JOBS=16                    編譯平行數
#
# 需要：$WALLY、riscv-none-elf-gcc、wsim 在 PATH，並已啟用 CVW 的 Python venv。
#       runtime/build/offline_params.bin 不在 git 裡，第一次需從 Mac 複製（見 docs 說明）。
# 輸出：results/wally_full_<版本>_<模式>_<模擬器>.log（模擬完整輸出，含進度與 RESULT）
set -euo pipefail
cd "$(dirname "$0")/../runtime"

MODE=${1:?第一個參數要是 smoke 或 full}
VARIANT=${2:-b0}
SIM=${SIM:-verilator}
PROGRESS=${PROGRESS:-100000000}
CONFIG=${WALLY_CONFIG:-rv64imc}
JOBS=${JOBS:-16}
: "${WALLY:?請先設定 WALLY（CVW 的路徑）}"

case "$VARIANT" in
  b0) TAG= ;; b1) TAG=_b1 ;; x1) TAG=_x1 ;; x2) TAG=_x2 ;;
  *) echo "VARIANT 只能是 b0 / b1 / x1 / x2"; exit 1 ;;
esac
case "$MODE" in
  smoke) ELF=build/deit${TAG}_wally_noinvoke.elf ;;
  full)  ELF=build/deit${TAG}_wally.elf ;;
  *) echo "第一個參數要是 smoke 或 full"; exit 1 ;;
esac

if [ ! -f build/offline_params.bin ]; then
  echo "缺少 runtime/build/offline_params.bin（不在 git 裡）。請從 Mac 的專案資料夾複製到 ic30 的同一位置。"
  exit 1
fi

# -o：離線參數表視為已是最新，不在 ic30 上重新產生（避免用不同的主機編譯器）
make -o build/offline_params.bin -j"$JOBS" VARIANT="$VARIANT" WALLY=1 "$ELF"
riscv-none-elf-size "$ELF"

mkdir -p ../results
LOG="../results/wally_full_${VARIANT}_${MODE}_${SIM}.log"
echo "# CV-Wally RTL：$ELF  config=$CONFIG  sim=$SIM  開始 $(date '+%F %T')" | tee "$LOG"
ARGS=""
[ "$PROGRESS" != 0 ] && ARGS="+PROGRESS=$PROGRESS"
# [progress] 行後面加上當下時間，方便估算模擬速度與剩餘時間
wsim "$CONFIG" "$PWD/$ELF" -s "$SIM" --args "$ARGS" 2>&1 \
  | while IFS= read -r line; do
      case "$line" in
        "[progress]"*) echo "$line  $(date '+%F %T')" ;;
        *) echo "$line" ;;
      esac
    done | tee -a "$LOG"
echo "# 結束 $(date '+%F %T')" | tee -a "$LOG"
