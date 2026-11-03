# X2：requant 自訂指令（Xrqnt）

## 1. 為什麼做這個指令（X1 的量測數據）

X1（`qmac8`）之後推論剩 996,356,423 條指令，內積已經很短，requant 變成主要成本：

| 運算 | X1 佔比 | X1 指令 / 輸出元素 | 說明 |
|---|---:|---:|---|
| FULLY_CONNECTED | 39.1% | 95.3 | 內積約 70 條，其餘約 25 條是 requant 與寫回 |
| BATCH_MATMUL | 18.2% | 98.2 | 同上（另有轉置、列和行和） |
| MUL（逐元素） | 17.0% | 40.1 | 每個元素只有 1 個乘法，其餘幾乎都是 requant |
| ADD + SUB（逐元素） | 12.0% | 42 | 兩個輸入的 requant 已查表，剩輸出的 requant |

requant 把 int32 累加值換回 int8（W8A8 每一層的最後一步）：

```text
y = clamp( MulByQuantMult(acc, M, shift) + zp , -128, 127 )
```

M（31 位元乘數）、shift 是離線算好的整數參數（實數 scale ≈ M · 2^(shift−31)）。
在 RV64IMC 上要做：64 位元乘法 → 加捨入常數 → 取高位 → 再一次四捨五入的右移（遮罩、比較）→
加 zp → 兩次比較飽和，約 15～25 條指令，而且有分支。

## 2. 指令定義

custom-0 opcode（`0001011`），R-type，**funct3 = 001**（X1 的 Xqmac 用 000）：

| 指令 | funct7 | 語意 |
|---|---|---|
| `rqd rd, rs1, rs2` | 0000000 | 兩次四捨五入（gemmlowp 版）+ zp + 飽和到 [-128, 127] |
| `rqs rd, rs1, rs2` | 0000001 | 一次四捨五入（per-channel FC 版）+ zp + 飽和到 [-128, 127] |
| `rqdm rd, rs1, rs2` | 0000010 | 同 rqd，但不加 zp、不飽和，回傳 int32（設計比較用） |
| `rqsm rd, rs1, rs2` | 0000011 | 同 rqs，但不加 zp、不飽和，回傳 int32（設計比較用） |

```text
rs1：int32 累加值（取低 32 位元）
rs2：打包的參數   bits[31:0] = M（int32）
                  bits[39:32] = shift（int8）
                  bits[47:40] = zp（int8）
rd ：結果，符號延伸到 64 位元
```

兩種捨入方式（都要與電腦版 LiteRT 逐位元相同）：

| | 公式 | 用在 |
|---|---|---|
| 兩次四捨五入（rqd） | `RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(acc · 2^left, M), right)` | BMM、CONV、MUL、ADD/SUB、MEAN |
| 一次四捨五入（rqs） | `(acc · M + 2^(t−1)) >> t`，t = 31 − shift | per-channel FC |

**設計考量**

- **為什麼打包參數**：R-type 只有兩個來源暫存器。M、shift、zp 合起來 48 位元，剛好放進一個 64 位元暫存器
  - per-tensor 的運算：在迴圈外打包一次，迴圈內不用再讀參數
  - per-channel 的 FC / CONV：初始化時把每個通道打包成 `uint64_t` 陣列，迴圈內一次 `ld` 拿到全部參數
    （原本要分別讀 M、shift）
- **為什麼飽和範圍寫死成 [-128, 127]**：DeiT 沒有 fused activation（ReLU 之類），每一層的輸出範圍都是完整的 int8，
  寫死就不需要第三個運算元。不是完整範圍時，kernel 保留原本的軟體 requant
- **為什麼兩種捨入各一條**：電腦版 LiteRT 的 per-channel FC 用一次捨入，其他運算用兩次捨入，
  兩者結果會差 1。只做一種會不符合逐位元相同的要求

## 3. Spike 實作

| 檔案 | 內容 |
|---|---|
| `spike/customext/xrqnt.cc` | 四條指令（照 LiteRT Micro 的 `fixedpoint.h`、`fully_connected.h` 寫），`REGISTER_EXTENSION(rqnt, …)` |
| `spike/customext/customext.mk.in` | 加入 `xrqnt.cc`（與 `xqmac.cc` 一起編進 `libcustomext.so`） |

```bash
spike --extlib=/work/spike/build/libcustomext.so --isa=rv64imc_zicsr_zicntr_xqmac_xrqnt <程式.elf>
```

程式端：`src/common/xrqnt.h`（C，測試與微基準）、`runtime/kernels/requant_x2.h`（C++，完整模型）。

## 4. 驗證

| 測試 | 指令 | 結果 |
|---|---|---|
| directed：acc = 0 / ±1 / INT32_MIN / INT32_MAX、M = INT32_MIN（飽和）、剛好 .5 的捨入（正負）、左移 / 右移 31、zp = ±128 邊界、輸出飽和（共 4,345 組 × 4 條指令） | `make test-xrqnt` | PASS |
| random：20,000 組（M ∈ [2^30, 2^31)、shift ∈ [-31, 8]、zp 隨機）× 4 條指令 | 同上 | PASS |
| 沒開 `_xrqnt` 時 → illegal instruction（mcause = 2） | 同上 | PASS |
| 微基準 FC（4 種尺寸，relu 情況走回 X1） | `make test-fc KERNEL=qfc_x2` | PASS |
| 完整模型：與 Python LiteRT 參考答案逐位元比對，15 張圖 | `VARIANT=x2 bash scripts/verify_images.sh` | 15 / 15 PASS |

參考模型是 RISC-V 上跑的 C 程式（照抄 LiteRT 的整數程式碼），指令是 Spike 裡的 C++ 實作，兩邊各自獨立。

**涵蓋率**：完整模型中 `rqs` 執行 4,085,992 次 = FC 的輸出元素數；`rqd` 執行 8,974,143 次 =
BMM + CONV + MUL + ADD + SUB + MEAN 的輸出元素數。也就是**所有 requant 都改用自訂指令**，沒有走回軟體版。

## 5. 結果

### 整體（B0 → B1 → X1 → X2）

| 指標 | B0 | B1 | X1 | **X2** |
|---|---:|---:|---:|---:|
| 推論指令數 | 12,617,764,559 | 4,360,280,610 | 996,356,423 | **655,046,648** |
| 相對 B0 | 1.00× | 2.89× | 12.66× | **19.26×** |
| MAC / 指令 | 0.099 | 0.288 | 1.258 | **1.914** |
| load / MAC | 2.488 | 0.817 | 0.166 | **0.150** |
| store / MAC | 0.045 | 0.023 | 0.022 | 0.020 |
| 自訂指令佔比 | – | – | 15.75% | 25.94%（qmac8 23.95%、rqd 1.37%、rqs 0.62%） |
| .text（bytes） | 176,496 | 194,748 | 210,600 | 224,784 |

X2 比 X1 快 1.52 倍。

### 各運算（X1 → X2）

| 運算 | X1 | X2 | 加速 | X2 指令 / 輸出元素 |
|---|---:|---:|---:|---:|
| FULLY_CONNECTED | 389,479,923 | 328,215,590 | 1.19× | 80.3 |
| BATCH_MATMUL | 181,796,281 | 103,011,564 | 1.76× | 55.7 |
| MUL | 169,718,702 | 46,961,468 | **3.61×** | 11.1 |
| ADD | 79,991,585 | 28,607,050 | 2.80× | 15.1 |
| SUB | 39,840,456 | 14,239,175 | 2.80× | 15.1 |
| CONV_2D | 10,122,712 | 8,888,372 | 1.14× | 236.2 |
| MEAN | 7,951,885 | 7,668,550 | 1.04× | 778.5 |

MUL 的內層迴圈（`results/workload_x2.md` 第 6 節）從 X1 的 20 條（其中大部分是 requant）降到 11 條：

```text
lb, lb, subw, subw, mulw, rqd, sb, 3 個指標遞增, bne
```

FC 只快 1.19 倍：FC 平均每個輸出元素要做 256 個 MAC，內積（約 70 條）仍是大宗，requant 只佔一小部分。

完整表格：`results/compare_all.md`；X2 的 workload 分析：`results/workload_x2.md`、`results/hot_loops_x2.md`。

## 6. 設計比較：zp 與飽和要不要併進指令

同一個 kernel，只換指令（`make VARIANT=x2 X2_INSN=rqdm`）：

| 版本 | 指令做什麼 | 推論指令數 | 相對 rqd |
|---|---|---:|---:|
| **rqd / rqs**（採用） | 乘 + 捨入 + 位移 + zp + 飽和 | **655,046,648** | — |
| rqdm / rqsm | 只做乘 + 捨入 + 位移；zp 與飽和用軟體 | 741,971,294 | 慢 13.3% |

- 逐元素運算差最多：MUL 慢 45%（46.96M → 68.15M），ADD / SUB 慢 33%
- zp 加法與飽和在硬體上只是一個加法器加兩個比較器，成本很小，卻省下每個元素 4～5 條指令和分支
- 結論：採用完整的 rqd / rqs

比較表：`results/compare_x2_design.md`。

## 7. X2 之後的瓶頸

| 運算 | X2 佔比 | 說明 |
|---|---:|---|
| FULLY_CONNECTED | 50.1% | 內積迴圈（35 條 / 128 MAC）佔全部推論的 43% |
| BATCH_MATMUL | 15.7% | 內積 + 轉置、補 0、列和行和 |
| SOFTMAX | 11.5% | 還沒有用自訂指令（查表 exp + 除法） |
| MUL / ADD / SUB | 13.7% | 每個元素 11～15 條，多數是 load / store 與指標 |

可能的下一步（期末再評估）：

- 內積迴圈：更大的分塊（減少 load）或更寬的 MAC
- softmax 專用指令
