# RV64IMC Quantized DeiT-Tiny

EE6455 高等計算機結構 term project：在 **bare-metal RV64IMC**（Spike 模擬，期末為 CV-Wally）上執行
**完全 INT8（W8A8）的 DeiT-Tiny**，量測瓶頸，再設計自訂指令（packed INT8 MAC、requant）加速。

Quantized (W8A8) DeiT-Tiny running bare-metal on RV64IMC (LiteRT Micro + Spike), as the baseline for
custom ISA extensions for packed INT8 MAC and requantization.

## 目前結果

一次完整推論（1 張 224×224 圖片）的動態指令數（`instret`）：

| 版本 | 說明 | 推論指令數 | 相對 B0 |
|---|---|---:|---:|
| **B0** | LiteRT Micro 原本的 reference kernel | **12,617,761,175** | 1.00× |
| **B1** | 軟體優化（只用 RV64IMC 指令）：FC、BMM、CONV、SOFTMAX、ADD/SUB/MUL/MEAN | **4,360,277,226** | **2.89×** |
| X1 | + packed INT8 MAC 指令 | 進行中 | |

- 兩個版本的輸出都與電腦版 LiteRT 的參考答案**逐位元相同**（15 張圖驗證）
- 整個程式（開機、初始化、推論）**沒有任何浮點運算**（`fp_calls_total=0`）
- 模型準確率（Imagenette 1000 張）：FP32 top-1 80.8% → INT8 **75.4%**（`results/accuracy.txt`）

各運算明細見 `results/compare_b0_b1.md`；瓶頸分析見 `results/workload_b0.md`、`results/workload_b1.md`。

## 環境

```bash
docker build -t rv64-dev .                          # 只需一次（RISC-V GCC 15.2、Spike、g++）
docker run --rm -it -v "$PWD":/work rv64-dev bash   # 進入容器，以下指令都在容器內執行
```

沒有 root 權限的 Linux 工作站可用 `scripts/setup_workstation.sh` 安裝相同工具。

## 執行完整模型（`runtime/`）

```bash
cd /work/runtime
make -j8                 # 第一次約 5～10 分鐘：先在電腦上產生離線參數表，再編譯 RISC-V 程式
make run                 # B0：在 Spike 上跑一次完整推論，與參考答案逐位元比對
make -j8 VARIANT=b1      # 編譯 B1
make VARIANT=b1 run      # B1
```

### 預期輸出

```text
# make run（B0）
初始化（AllocateTensors）：13378206 條指令，軟體浮點呼叫 0 次
RESULT model=deit_tiny_int8 invoke_insts=12617761175 fp_calls_in_invoke=0 fp_calls_total=0 top1=0 golden_top1=0 mismatches=0 maxdiff=0 status=PASS

# make VARIANT=b1 run（B1）
初始化（AllocateTensors）：40046756 條指令，軟體浮點呼叫 0 次
RESULT model=deit_tiny_int8 invoke_insts=4360277226 fp_calls_in_invoke=0 fp_calls_total=0 top1=0 golden_top1=0 mismatches=0 maxdiff=0 status=PASS
```

| 欄位 | 意思 |
|---|---|
| `invoke_insts` | 一次推論的動態指令數（推論前後讀 `instret` 相減） |
| `fp_calls_in_invoke` / `fp_calls_total` | 推論中 / 整個程式的軟體浮點函式呼叫次數，必須是 0 |
| `mismatches` / `maxdiff` | 1000 個輸出中與參考答案不同的個數 / 最大差距 |

上面是預設圖片（評估集第 0 張）的數字。指令數會隨圖片些微變動（softmax 等運算依數值跳過部分計算），
15 張圖的差距小於 0.07%（`results/verify_images_*.txt`）。

### 其他指令

| 指令 | 作用 | 輸出 |
|---|---|---|
| `make profile` | 各運算的指令數 | `results/runtime_<版本>_profile.md` |
| `make analysis` | Spike PC 直方圖 → 熱點迴圈、指令組成、記憶體指令、MAC/指令、code size、無浮點檢查（需先 `make profile`） | `results/hot_loops_<版本>.md`、`results/workload_<版本>.md` |
| `bash ../scripts/verify_images.sh` | 15 張圖逐位元驗證 | 印在畫面上 |
| `make audit` | 目標端用浮點算一次初始化參數，逐筆與離線參數表比對 | 印在畫面上 |
| `make dump` | 除錯：印出每個運算輸出的檢查碼（搭配 `scripts/dump_ref_tensors.py`） | 印在畫面上 |
| `make OFFLINE=0` | 對照：初始化時用軟體浮點計算參數（原本做法） | `build/deit_float.elf` |

以上都可加 `VARIANT=b1`。用專案內的 Spike：`make run SPIKE=/work/spike/build/spike`
（先執行 `bash /work/scripts/build_spike.sh` 編譯）。

比較各版本：

```bash
python3 ../scripts/compare_profiles.py B0=../results/runtime_b0_profile_ops.csv \
    B1=../results/runtime_b1_profile_ops.csv -o ../results/compare_b0_b1.md
```

## 模型怎麼來的（電腦端 Python，需要 `ai-edge-litert`、`ai-edge-quantizer`）

`models/deit_tiny_int8.tflite` 已放在 repo 裡；要重新產生時：

1. 下載 FP32 模型：HuggingFace [`litert-community/deit_tiny_patch16_224`](https://huggingface.co/litert-community/deit_tiny_patch16_224) 的 `model.tflite`，存成 `models/deit_tiny_fp32.tflite`
2. 準備圖片：從 [`Multimodal-Fatima/Imagenette_validation`](https://huggingface.co/datasets/Multimodal-Fatima/Imagenette_validation) 下載 parquet，
   `python3 scripts/prepare_imagenette.py <parquet> --calib 20 --eval 100`
3. 量化：`python3 scripts/quantize_deit.py models/deit_tiny_fp32.tflite models/deit_tiny_int8.tflite --calib 200`
   （SQUEEZE → 等價 RESHAPE 使全部運算可量化；AI Edge Quantizer `static_wi8_ai8`；權重搬回 flatbuffer 內）
4. 檢查與評估：`python3 scripts/check_no_float.py models/deit_tiny_int8.tflite`、`python3 scripts/eval_tflite.py models/deit_tiny_int8.tflite`
5. 產生 RISC-V 用的輸入與參考答案：`python3 scripts/make_runtime_io.py models/deit_tiny_int8.tflite runtime/build/io`

詳細說明見 `docs/程式架構筆記.md`。

## 設計重點

- **Bare-metal**：Spike 直接執行 ELF（不用 pk），ISA 只開 `rv64imc_zicsr_zicntr`，任何浮點或向量指令都會觸發例外
- **LiteRT Micro**：移植到 bare-metal（`runtime/bsp/`），補上 INT8 GELU kernel；修改處都標有 `[期中project 修改]`
- **無浮點初始化**：LiteRT Micro 原本在初始化時用浮點換算 requant 參數；改成用同一份原始碼在電腦上離線算好
  （`runtime/build/offline_params.bin`），目標端只讀表（`docs/無浮點初始化說明.md`）
- **與參考答案逐位元相同**：修正 per-channel FC 的捨入方式、BMM 乘數的計算方式，使結果與電腦版 LiteRT 一致
- **B1**：B1 kernel 在 `runtime/kernels/*_b1.cc`，以註冊方式取代原本的 kernel，B0 保持不變
  （zero-point 移出迴圈、2×4 暫存器分塊、im2col、查表取代定點 exp 與 requant）

## Repo 結構

```text
runtime/      完整模型：LiteRT Micro（tflm/）、bare-metal 支援（bsp/）、GELU 與 B1 kernel（kernels/）、
              離線參數產生工具（tools/）、main.cc、Makefile；build/io*/ 是測試圖片與參考答案
src/          自己寫的單一 kernel（微基準）與測試：make test（見根目錄 Makefile）
spike/        Spike 原始碼（commit 7ab2efd），之後在這裡加自訂指令
scripts/      量化、評估、驗證、分析工具
models/       deit_tiny_int8.tflite
results/      量測結果（profile、熱點、workload、驗證、準確率）
docs/         程式架構筆記、無浮點初始化說明
```

## 微基準（`src/`，自己寫的 kernel）

在專案根目錄（`/work`）：

```bash
make test        # FC + 其他運算，逐位元比對 golden
make imix        # FC 的 instruction mix
make size        # code size
make nofp        # 確認沒有浮點指令
```

| 測試 | M×K×N | 動態指令 | MAC/inst |
|---|---|---:|---:|
| deit_fc1 | 16×192×768 | 19,556,686 | 0.120 |
| deit_qkv | 16×192×576 | 14,667,566 | 0.120 |

## AI 使用

依課程規定記錄於 `AI_USAGE.md`。
