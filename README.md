# RV64IMC Quantized DeiT-Tiny

EE6455 高等計算機結構 term project：在 **bare-metal RV64IMC**（Spike 模擬，期末為 CV-Wally）上執行
**完全 INT8（W8A8）的 DeiT-Tiny**，量測瓶頸，再設計自訂指令加速。

Quantized (W8A8) DeiT-Tiny running bare-metal on RV64IMC (LiteRT Micro + Spike), accelerated with
custom ISA extensions for packed INT8 MAC (`qmac8`) and requantization (`rqd` / `rqs`).

**期中簡報 / Midterm slides：** [Google Slides](https://docs.google.com/presentation/d/1UriBwf7xcfVLRa4dl0uA1kfRROGW6qB6/edit?usp=sharing)

## 結果

一次完整推論（1 張 224×224 圖片）的動態指令數（`instret`）：

| 版本 | 說明 | 推論指令數 | 相對 B0 | MAC / 指令 |
|---|---|---:|---:|---:|
| **B0** | LiteRT Micro 原本的 reference kernel | 12,617,764,559 | 1.00× | 0.099 |
| **B1** | 軟體優化（只用 RV64IMC 指令） | 4,360,280,610 | 2.89× | 0.288 |
| **X1** | B1 + 自訂指令 `qmac8`（一條指令 8 個 INT8 乘加） | 996,356,423 | 12.66× | 1.258 |
| **X2** | X1 + 自訂指令 `rqd` / `rqs`（一條指令做完 requant） | **655,046,648** | **19.26×** | **1.914** |

- 四個版本的輸出都與電腦版 LiteRT 的參考答案**逐位元相同**（15 張圖驗證）
- 整個程式（開機、初始化、推論）**沒有任何浮點運算**（`fp_calls_total=0`）
- 模型準確率（Imagenette 1000 張）：FP32 top-1 80.8% → INT8 **75.4%**（`results/accuracy.txt`）
- 各運算明細：`results/compare_all.md`；每個版本的瓶頸分析：`results/workload_<版本>.md`

## 從 GitHub 重現（Quick start）

需要：Docker（Mac Apple Silicon / Intel、Linux 皆可）。

```bash
git clone https://github.com/renenxie/rv64imc-quantized-deit.git
cd rv64imc-quantized-deit
docker build -t rv64-dev .                          # 只需一次，約 10～20 分鐘
docker run --rm -it -v "$PWD":/work rv64-dev bash   # 進入容器，以下都在容器內執行
bash /work/scripts/reproduce.sh                     # 一次重現所有主要結果
```

`reproduce.sh` 會依序：編譯專案內的 Spike（含自訂指令）→ 自訂指令驗證測試 → 微基準 →
B0 / B1 / X1 / X2 完整模型（編譯、執行、逐位元比對）→ X2 用 15 張圖驗證，
最後把每個版本的指令數與上表比對。全部通過時最後一行是 `全部通過`。
加 `--quick` 只跑四個版本的完整模型。

模型（`models/deit_tiny_int8.tflite`）、測試圖片與參考答案（`runtime/build/io*/`）都在 repo 裡，
不需要另外下載或安裝 Python 套件。

## 個別執行

### 完整模型（`cd /work/runtime`）

```bash
make -j8                       # B0；第一次會先在電腦端產生離線參數表 build/offline_params.bin
make run
make -j8 VARIANT=b1 && make VARIANT=b1 run
bash /work/scripts/build_spike.sh                  # X1 / X2 需要專案內的 Spike（只需一次）
make -j8 VARIANT=x1 && make VARIANT=x1 run
make -j8 VARIANT=x2 && make VARIANT=x2 run
```

預期輸出（最後一行）：

```text
B0  RESULT model=deit_tiny_int8 invoke_insts=12617764559 fp_calls_in_invoke=0 fp_calls_total=0 top1=0 golden_top1=0 mismatches=0 maxdiff=0 status=PASS
B1  RESULT ... invoke_insts=4360280610 ... status=PASS
X1  RESULT ... invoke_insts=996356423 ... status=PASS
X2  RESULT ... invoke_insts=655046648 ... status=PASS
```

| 欄位 | 意思 |
|---|---|
| `invoke_insts` | 一次推論的動態指令數（推論前後讀 `instret` 相減） |
| `fp_calls_in_invoke` / `fp_calls_total` | 推論中 / 整個程式的軟體浮點函式呼叫次數，必須是 0 |
| `mismatches` / `maxdiff` | 1000 個輸出中與參考答案不同的個數 / 最大差距 |

上面是預設圖片（評估集第 0 張）的數字。指令數會隨圖片些微變動（softmax 依數值跳過部分計算），
15 張圖的差距小於 0.07%（`results/verify_images_*.txt`）。

### 其他指令

| 指令（`runtime/` 下，都可加 `VARIANT=`） | 作用 | 輸出 |
|---|---|---|
| `make profile` | 各運算的指令數 | `results/runtime_<版本>_profile.md` |
| `make analysis` | PC 直方圖 → 熱點迴圈、指令組成、記憶體指令、MAC/指令、自訂指令頻率、code size（需先 `make profile`） | `results/hot_loops_<版本>.md`、`results/workload_<版本>.md` |
| `VARIANT=x2 bash ../scripts/verify_images.sh` | 15 張圖逐位元驗證 | 印在畫面上 |
| `make audit` | 目標端用浮點算一次初始化參數，逐筆與離線參數表比對 | 印在畫面上 |
| `make VARIANT=x1 X1_INSN=qmac4` / `qdot8` | X1 設計比較 | `build/deit_x1_qmac4.elf` 等 |
| `make VARIANT=x2 X2_INSN=rqdm` | X2 設計比較（zp 與飽和不放進指令） | `build/deit_x2_rqdm.elf` |

| 指令（專案根目錄 `/work`） | 作用 |
|---|---|
| `make test-xqmac` | `qmac8` / `qmac4` / `qdot8` 驗證（directed + 10,000 組 random，並確認沒開擴充時是非法指令） |
| `make test-xrqnt` | `rqd` / `rqs` / `rqdm` / `rqsm` 驗證（4,345 組 directed + 20,000 組 random） |
| `make test` | 微基準（FC + GELU / add / softmax / layernorm / attention matmul，B0） |
| `make test-fc KERNEL=qfc_b1` / `qfc_x1` / `qfc_x2` | FC 微基準的各版本 |

## 自訂指令

custom-0 opcode（`0001011`），R-type。在 Spike 以擴充實作（`spike/customext/`），
執行時加 `--extlib=spike/build/libcustomext.so --isa=rv64imc_zicsr_zicntr_xqmac_xrqnt`（Makefile 會自動處理）。

| 指令 | funct3 / funct7 | 語意 |
|---|---|---|
| `qmac8 rd, rs1, rs2` | 000 / 0000000 | rd += Σ_{i=0..7} sext8(rs1[i]) × sext8(rs2[i]) |
| `rqd rd, rs1, rs2` | 001 / 0000000 | rd = clamp(MulByQuantMult(rs1, M, shift)（兩次四捨五入）+ zp, −128, 127) |
| `rqs rd, rs1, rs2` | 001 / 0000001 | 同上，一次四捨五入（per-channel FC） |

`rs2` 打包 requant 參數：bits[31:0] = M、bits[39:32] = shift、bits[47:40] = zp。
設計理由、驗證與設計比較：`docs/X1_自訂指令設計.md`、`docs/X2_requant指令設計.md`。

## 模型怎麼來的（電腦端 Python，選用）

`models/deit_tiny_int8.tflite` 已在 repo 裡；要重新產生時需要 `pip install ai-edge-litert ai-edge-quantizer pillow pyarrow`：

1. 下載 FP32 模型：HuggingFace [`litert-community/deit_tiny_patch16_224`](https://huggingface.co/litert-community/deit_tiny_patch16_224) 的 `model.tflite`，存成 `models/deit_tiny_fp32.tflite`
2. 準備圖片：從 [`Multimodal-Fatima/Imagenette_validation`](https://huggingface.co/datasets/Multimodal-Fatima/Imagenette_validation) 下載 parquet，
   `python3 scripts/prepare_imagenette.py <parquet> --calib 20 --eval 100`（每類 20 / 100 張）
3. 量化：`python3 scripts/quantize_deit.py models/deit_tiny_fp32.tflite models/deit_tiny_int8.tflite --calib 200`
   （SQUEEZE → 等價 RESHAPE 使全部運算可量化；AI Edge Quantizer `static_wi8_ai8`；權重搬回 flatbuffer 內並 16-byte 對齊）
4. 檢查與評估：`python3 scripts/check_no_float.py models/deit_tiny_int8.tflite`、`python3 scripts/eval_tflite.py models/deit_tiny_int8.tflite`
5. 產生 RISC-V 用的輸入與參考答案：`python3 scripts/make_runtime_io.py models/deit_tiny_int8.tflite runtime/build/io`

## 設計重點

- **Bare-metal**：Spike 直接執行 ELF（不用 pk）。B0 / B1 只開 `rv64imc_zicsr_zicntr`，任何浮點或向量指令都會觸發例外
- **LiteRT Micro**：移植到 bare-metal（`runtime/bsp/`），補上 INT8 GELU kernel；修改處都標有 `[期中project 修改]`
- **無浮點初始化**：初始化需要的 requant 參數用同一份原始碼在電腦上離線算好（`runtime/build/offline_params.bin`），
  目標端只讀表（`docs/無浮點初始化說明.md`）
- **逐位元相同**：修正 per-channel FC 的捨入方式、BMM 乘數的計算方式，使結果與電腦版 LiteRT 一致
- **B1**：`runtime/kernels/*_b1.cc`（zero-point 移出迴圈、2×4 暫存器分塊、im2col、查表取代定點 exp 與 requant）
- **X1 / X2**：沿用 B1 的 kernel，以 `#if DEIT_X1 / DEIT_X2` 換掉內積（`gemm_x1.h`）與 requant（`requant_x2.h`）；B1 的程式碼不變

## Repo 結構

```text
runtime/      完整模型：LiteRT Micro（tflm/）、bare-metal 支援（bsp/）、GELU 與 B1/X1/X2 kernel（kernels/）、
              離線參數產生工具（tools/）、main.cc、Makefile；build/io*/ 是測試圖片與參考答案
src/          微基準：自己寫的單一 kernel（qfc_b0/b1/x1/x2 等）與測試、自訂指令的 C 介面與驗證測試
spike/        Spike 原始碼（commit 7ab2efd），customext/ 裡是自訂指令 xqmac.cc、xrqnt.cc
scripts/      量化、評估、驗證、分析工具；reproduce.sh 一鍵重現
models/       deit_tiny_int8.tflite
results/      量測結果（profile、熱點、workload、驗證、設計比較、準確率）
docs/         專案導覽（專案導覽.html）、X1 / X2 設計文件、無浮點初始化說明、程式架構筆記
```

沒有 Docker 的 Linux 工作站可用 `scripts/setup_workstation.sh` 安裝相同工具（不需 root）。
Git tag：`b0`、`b1`、`x1`、`x2` 對應各版本完成時的程式碼。

## AI 使用

依課程規定記錄於 `AI_USAGE.md`。
