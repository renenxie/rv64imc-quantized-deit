# AI Usage Log

依課程規定記錄 AI 使用的 prompt 與模型。

- 使用工具：Claude（Anthropic），模型 claude-opus-5-5，透過 Claude 桌面版 Cowork 模式
- 工作方式：Claude 撰寫程式、腳本與文件，並在雲端環境編譯、於 Spike 執行驗證；
  我負責決定方向與要求、閱讀與確認內容，並在自己的 Mac（Docker 容器）上重新編譯執行，確認結果可重現
- 下表的 Prompt 為摘要（原文多為中文口語）；9/28 之後的日期依檔案時間整理，可能有一兩天的出入

| 日期 | 模型 | Prompt（摘要） | 產出 / 用途 |
|---|---|---|---|
| 2026-09-28 | Claude (claude-opus-5-5) | 「幫我建立一個 docker file」 | Dockerfile（RISC-V GCC、Spike、pk 開發環境） |
| 2026-09-28 | Claude (claude-opus-5-5) | 「好那現在建立 baseline kernel」 | bare-metal 執行環境、INT8 FC + requant B0 kernel、測試資料/golden 產生器、instruction mix 腳本、Makefile |
| 2026-09-28 | Claude (claude-opus-5-5) | 「好你先開始進行」（實作剩餘運算） | GELU / 殘差相加 / Softmax / LayerNorm / Attention matmul 的 B0 kernel、Python 整數參考與測試、Makefile 擴充 |
| 2026-10（約） | Claude (claude-opus-5-5) | 「我先來建立工作站開發環境」 | `scripts/setup_workstation.sh`（不需 root 安裝 GCC、dtc、Spike） |
| 2026-10-21 | Claude (claude-opus-5-5) | 「那你幫我找」（量化模型）、「不能有任何的FP，改成完全 INT8 的版本」、「寫個程式確保裡面沒有浮點」 | 下載 FP32 DeiT-Tiny 與 Imagenette；`quantize_deit.py`（SQUEEZE→RESHAPE、AI Edge Quantizer）、`check_no_float.py`、`eval_tflite.py`、`inspect_tflite.py`、`prepare_imagenette.py`、`deit_data.py`；整理老師 Discord 說明 |
| 2026-10-21～22 | Claude (claude-opus-5-5) | 「好那繼續做 runtime model」 | LiteRT Micro 移植到 bare-metal RV64IMC（`runtime/`：bsp、GELU INT8 kernel、main.cc、Makefile）；`inline_tflite_buffers.py`、`make_runtime_io.py`；`dump_ref_tensors.py` 逐運算除錯，修正 per-channel FC 捨入差異 |
| 2026-10-22 | Claude (claude-opus-5-5) | 「繼續」（分析 FC 內層迴圈）、「先做補齊 workload 分析（規格 2.B）」 | `profile_report.py`、`hot_loops.py`、`count_macs.py`、`workload_analysis.py`；B0 profile、熱點、workload 分析 |
| 2026-10-28 | Claude (claude-opus-5-5) | 「初始化時有用到軟體浮點，不要有」 | 離線參數表（`offline_params.{h,cc}`、`tools/gen_offline_params.cc`、13 個 LiteRT Micro kernel 檔的修改）、`check_nofp.py`、`make audit`；`docs/無浮點初始化說明.md` |
| 2026-10-28 | Claude (claude-opus-5-5) | 「幫我把 spike 的 code 加進來」、「你更新一下程式筆記架構內容」 | Spike 原始碼放進 `spike/`、`build_spike.sh`；改寫 `docs/程式架構筆記.md` |
| 2026-10-28～29 | Claude (claude-opus-5-5) | 「好下一步」（多張圖驗證） | `verify_images.sh`；發現並修正 BATCH_MATMUL 乘數計算與電腦版 LiteRT 不一致（float vs double 相乘） |
| 2026-10-29 | Claude (claude-opus-5-5) | 「應該要先做 B1 軟體優化吧」、「好」 | B1 kernel（`runtime/kernels/*_b1.cc`、`gemm_b1.h`、`requant_b1.h`）、`VARIANT=b1`、`compare_profiles.py`；B1 profile、驗證與分析 |
| 2026-10-29 | Claude (claude-opus-5-5) | 「先幫我建立一個 repo push 到 github，我想做版本管理」 | `.gitignore`、初始 commit 內容與 git bundle（由我自己建立 GitHub repo 並 push） |
| 2026-11-03 | Claude (claude-opus-5-5) | 「先更新文件」 | 更新 `README.md`、`AI_USAGE.md`、`results/accuracy.txt` |
| 2026-11-03 | Claude (claude-opus-5-5) | 「先繼續做」（X1） | 自訂指令 `qmac8`/`qmac4`/`qdot8`：Spike 擴充 `spike/customext/xqmac.cc`（修正 `customext.mk.in`）、`src/common/xqmac.h`、`test_xqmac.c`、`runtime/kernels/gemm_x1.h`、BMM 補 0、模型權重 16-byte 對齊（`inline_tflite_buffers.py`）、`qfc_b1.c`/`qfc_x1.c`、`xqmac_dis.py`；X1 profile、workload 分析、設計比較、15 張圖驗證；`docs/X1_自訂指令設計.md` |
| 2026-11-03 | Claude (claude-opus-5-5) | 「requant 指令是？」、「你先做繼續做」（X2） | 自訂指令 `rqd`/`rqs`/`rqdm`/`rqsm`：`spike/customext/xrqnt.cc`、`src/common/xrqnt.h`、`test_xrqnt.c`、`runtime/kernels/requant_x2.h`、FC/BMM/CONV/ADD/SUB/MUL/MEAN kernel 的 X2 路徑、`qfc_x2.c`；X2 profile、workload 分析、設計比較、15 張圖驗證；`docs/X2_requant指令設計.md` |
| 2026-11-03 | Claude (claude-opus-5-5) | 「你寫個教學，讓我可以完全了解做了什麼」 | `docs/專案導覽.html`（環境、執行流程、檔案架構、B0→X2 每一步的說明） |
| 2026-11-03 | Claude (claude-opus-5-5) | 「老師說要能復現，從我 github 下載下來要能跑起來」 | 從 GitHub 全新 clone 驗證；`scripts/reproduce.sh`（一鍵重現與預期值比對）；Dockerfile 固定 Spike 版本；改寫 `README.md` |
