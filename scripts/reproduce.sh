#!/usr/bin/env bash
# reproduce.sh — 一個指令重現期中所有主要結果（在 rv64-dev 容器內執行）
#
#   git clone https://github.com/renenxie/rv64imc-quantized-deit.git
#   cd rv64imc-quantized-deit
#   docker build -t rv64-dev .
#   docker run --rm -it -v "$PWD":/work rv64-dev bash
#   bash /work/scripts/reproduce.sh            # 約 15～25 分鐘（第一次要編 Spike）
#   bash /work/scripts/reproduce.sh --quick    # 只跑四個版本的完整模型（跳過微基準與 15 張圖驗證）
#
# 做的事：
#   1. 編譯專案內的 Spike（含自訂指令 libcustomext.so）
#   2. 自訂指令驗證測試（qmac8 / requant）、微基準（FC 四個版本 + 其他運算）
#   3. 完整模型 B0 / B1 / X1 / X2：編譯、在 Spike 上執行、與參考答案逐位元比對
#   4. （非 --quick）X2 用 15 張圖驗證
# 最後印出摘要表，並把每個版本的指令數與預期值比對（預期值就是 README 的數字）。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-$( (nproc 2>/dev/null || echo 4) )}"
QUICK=0; [ "${1:-}" = "--quick" ] && QUICK=1
LOG="$ROOT/build/reproduce_log.txt"
mkdir -p "$ROOT/build"
: > "$LOG"

# 預設圖片（評估集第 0 張）的預期推論指令數
declare -A EXPECT=([b0]=12617764559 [b1]=4360280610 [x1]=996356423 [x2]=655046648)

fail=0
step() { echo; echo "==> $*"; echo "==> $*" >> "$LOG"; }
ok()   { echo "    OK   $*"; echo "OK   $*" >> "$LOG"; }
bad()  { echo "    FAIL $*"; echo "FAIL $*" >> "$LOG"; fail=1; }

step "1/4 編譯專案內的 Spike（自訂指令 Xqmac、Xrqnt）"
if bash "$ROOT/scripts/build_spike.sh" >> "$LOG" 2>&1 && [ -f "$ROOT/spike/build/libcustomext.so" ]; then
  ok "spike/build/spike、libcustomext.so"
else
  bad "Spike 編譯失敗（見 $LOG）"
fi

if [ "$QUICK" = 0 ]; then
  step "2/4 自訂指令驗證與微基準"
  cd "$ROOT"
  for t in test-xqmac test-xrqnt; do
    out=$(make -s "$t" 2>&1); echo "$out" >> "$LOG"
    if echo "$out" | grep -q "status=PASS" && echo "$out" | grep -q "非法指令"; then ok "make $t"; else bad "make $t"; fi
  done
  out=$(make -s test 2>&1); echo "$out" >> "$LOG"
  n_pass=$(echo "$out" | grep -c "status=PASS"); n_fail=$(echo "$out" | grep -c "status=FAIL")
  [ "$n_fail" = 0 ] && [ "$n_pass" -gt 0 ] && ok "make test（B0 微基準 $n_pass 項）" || bad "make test（PASS $n_pass、FAIL $n_fail）"
  for k in qfc_b1 qfc_x1 qfc_x2; do
    out=$(make -s test-fc KERNEL=$k 2>&1); echo "$out" >> "$LOG"
    n_fail=$(echo "$out" | grep -c "status=FAIL"); n_pass=$(echo "$out" | grep -c "status=PASS")
    [ "$n_fail" = 0 ] && [ "$n_pass" -gt 0 ] && ok "make test-fc KERNEL=$k（$n_pass 項）" || bad "make test-fc KERNEL=$k"
  done
else
  step "2/4 跳過（--quick）"
fi

step "3/4 完整模型 B0 / B1 / X1 / X2"
cd "$ROOT/runtime"
declare -A GOT
for v in b0 b1 x1 x2; do
  if ! make -j"$JOBS" VARIANT=$v >> "$LOG" 2>&1; then bad "$v 編譯失敗（見 $LOG）"; continue; fi
  r=$(make -s VARIANT=$v run 2>&1 | grep -a '^RESULT'); echo "$v: $r" >> "$LOG"
  n=$(echo "$r" | tr ' ' '\n' | grep '^invoke_insts=' | cut -d= -f2)
  st=$(echo "$r" | tr ' ' '\n' | grep '^status=' | cut -d= -f2)
  GOT[$v]="${n:-?}"
  if [ "$st" = PASS ] && [ "$n" = "${EXPECT[$v]}" ]; then
    ok "$v：$n 條指令，與參考答案逐位元相同"
  elif [ "$st" = PASS ]; then
    bad "$v：結果正確但指令數 $n ≠ 預期 ${EXPECT[$v]}"
  else
    bad "$v：$r"
  fi
done

if [ "$QUICK" = 0 ]; then
  step "4/4 X2 用 15 張圖驗證"
  out=$(VARIANT=x2 bash "$ROOT/scripts/verify_images.sh" 2>&1); echo "$out" >> "$LOG"
  echo "$out" | tail -1 | grep -q "FAIL 0" && ok "$(echo "$out" | tail -1)" || bad "$(echo "$out" | tail -1)"
else
  step "4/4 跳過（--quick）"
fi

echo
echo "================ 摘要 ================"
printf "%-4s %16s %16s %9s\n" 版本 推論指令數 預期 相對B0
for v in b0 b1 x1 x2; do
  g="${GOT[$v]:-?}"
  if [[ "$g" =~ ^[0-9]+$ ]]; then sp=$(awk -v a="${EXPECT[b0]}" -v b="$g" 'BEGIN{printf "%.2fx", a/b}'); else sp="-"; fi
  printf "%-4s %16s %16s %9s\n" "$v" "$g" "${EXPECT[$v]}" "$sp"
done
echo "完整紀錄：build/reproduce_log.txt"
if [ "$fail" = 0 ]; then echo "全部通過"; else echo "有項目失敗，請看上面的 FAIL"; fi
exit $fail
