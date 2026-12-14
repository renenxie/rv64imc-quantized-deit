# runtime/Makefile — 用 LiteRT Micro 在 Spike 上執行完整 DeiT-Tiny（INT8）
# 在 Docker 容器 (rv64-dev) 的 /work/runtime 執行：
#
#   make io         # （在有 ai-edge-litert 的 Python 環境）產生輸入圖片與參考答案
#   make            # 編譯（第一次會先在電腦上產生離線參數表 build/offline_params.bin）
#   make run        # 在 Spike 上跑一次完整推論，與參考答案逐位元比對
#   make profile    # 同上，另外列出每個運算的指令數
#   make audit      # 測試：目標端照原本方式用浮點計算參數，逐筆與離線參數表比對
#   make analysis   # workload 分析（PC 直方圖 → 指令組成、熱點、code size），約 8 分鐘
#                   # 需要先 make profile（同一個 VARIANT）；輸出 results/{hot_loops,workload}_<VARIANT>.md
#   make clean
#
# 浮點：RV64IMC 沒有浮點硬體。LiteRT Micro 原本在初始化（Prepare）時用浮點把 scale 換算成
# 整數參數；這裡改成在電腦上離線算好（tools/gen_offline_params.cc，記錄模式），
# 目標端直接讀表（重播模式），因此整個程式執行期間沒有任何浮點運算。
#   OFFLINE=2  重播（預設）    OFFLINE=3  稽核（測試用）    OFFLINE=0  原本做法（對照用）
#
# 版本：VARIANT=b0（預設，LiteRT Micro 原本的 reference kernel）
#       VARIANT=b1（軟體優化的 kernel：kernels/*_b1.cc），執行檔 build/deit_b1.elf
#       VARIANT=x1（B1 + 自訂指令 qmac8 的 GEMM：kernels/gemm_x1.h），執行檔 build/deit_x1.elf
#         需要專案內的 Spike（bash ../scripts/build_spike.sh），以 _xqmac + --extlib 載入自訂指令
#         X1_INSN=qmac4 / qdot8：設計比較用（4 lanes / 不累加），執行檔 build/deit_x1_qmac4.elf 等
#       VARIANT=x2（X1 + 自訂指令 rqd / rqs 做 requant：kernels/requant_x2.h），執行檔 build/deit_x2.elf
#         X2_INSN=rqdm：設計比較用（指令只做乘 + 捨入 + 位移，zp 與飽和仍用軟體）
#   make VARIANT=b1 run / profile / analysis
#   WALLY=1：CV-Wally RTL 版（見下方說明與 ../scripts/run_wally_full.sh）

CC      := riscv-none-elf-gcc
CXX     := riscv-none-elf-g++
HOSTCXX ?= g++
SPIKE   ?= spike
SPIKE_FLAGS :=
ARCH    := rv64imc_zicsr
ABI     := lp64
SPIKE_ISA := rv64imc_zicsr_zicntr

OPT     ?= -O2
OFFLINE ?= 2
VARIANT ?= b0
BUILD   := build
MODEL   := ../models/deit_tiny_int8.tflite
IO_DIR  := $(BUILD)/io
PARAMS  := $(BUILD)/offline_params.bin

# 不同 OFFLINE 模式、不同版本的目的檔分開放，避免混用
ifeq ($(VARIANT),b0)
  VAR_DEFS :=
  VAR_TAG  :=
else ifeq ($(VARIANT),b1)
  VAR_DEFS := -DDEIT_B1
  VAR_TAG  := _b1
else ifeq ($(VARIANT),x1)
  X1_INSN  ?= qmac8
  ifeq ($(X1_INSN),qmac8)
    VAR_DEFS := -DDEIT_B1 -DDEIT_X1 -DXQMAC_MODE=8
    VAR_TAG  := _x1
  else ifeq ($(X1_INSN),qmac4)
    VAR_DEFS := -DDEIT_B1 -DDEIT_X1 -DXQMAC_MODE=4
    VAR_TAG  := _x1_qmac4
  else ifeq ($(X1_INSN),qdot8)
    VAR_DEFS := -DDEIT_B1 -DDEIT_X1 -DXQMAC_MODE=0
    VAR_TAG  := _x1_qdot8
  else
    $(error X1_INSN 只能是 qmac8、qmac4 或 qdot8)
  endif
  # 自訂指令在專案內的 Spike（spike/customext/xqmac.cc，編成 libcustomext.so）
  SPIKE_DIR   := $(abspath ../spike/build)
  SPIKE       := $(SPIKE_DIR)/spike
  SPIKE_ISA   := $(SPIKE_ISA)_xqmac
  SPIKE_FLAGS := --extlib=$(SPIKE_DIR)/libcustomext.so
else ifeq ($(VARIANT),x2)
  X2_INSN  ?= rqd
  ifeq ($(X2_INSN),rqd)
    VAR_DEFS := -DDEIT_B1 -DDEIT_X1 -DXQMAC_MODE=8 -DDEIT_X2 -DXRQNT_FULL=1
    VAR_TAG  := _x2
  else ifeq ($(X2_INSN),rqdm)
    VAR_DEFS := -DDEIT_B1 -DDEIT_X1 -DXQMAC_MODE=8 -DDEIT_X2 -DXRQNT_FULL=0
    VAR_TAG  := _x2_rqdm
  else
    $(error X2_INSN 只能是 rqd 或 rqdm)
  endif
  # 自訂指令 qmac8（xqmac.cc）+ requant（xrqnt.cc），都在專案內 Spike 的 libcustomext.so
  SPIKE_DIR   := $(abspath ../spike/build)
  SPIKE       := $(SPIKE_DIR)/spike
  SPIKE_ISA   := $(SPIKE_ISA)_xqmac_xrqnt
  SPIKE_FLAGS := --extlib=$(SPIKE_DIR)/libcustomext.so
else
  $(error VARIANT 只能是 b0、b1、x1 或 x2)
endif
# 結果檔名用的版本名稱（X1 的設計比較版本另外加上指令名稱）
RES_TAG := $(VARIANT)$(if $(filter x1,$(VARIANT)),$(if $(filter qmac8,$(X1_INSN)),,_$(X1_INSN)))$(if $(filter x2,$(VARIANT)),$(if $(filter rqd,$(X2_INSN)),,_$(X2_INSN)))
VAR_LABEL := $(if $(filter b0,$(VARIANT)),LiteRT Micro 原始 reference kernel,$(if $(filter b1,$(VARIANT)),軟體優化 kernel,$(if $(filter x1,$(VARIANT)),B1 + 自訂指令 $(X1_INSN),X1 + 自訂指令 $(X2_INSN))))
# CV-Wally（期末）：WALLY=1 → 加 -DWALLY（bsp/newlib_stubs.c 的印字改用 HTIF console putchar），
# 目的檔與執行檔另外加上 _wally，與 Spike 版分開。在 ic30 用 scripts/run_wally_full.sh 執行。
WALLY ?= 0
ifeq ($(WALLY),1)
  WALLY_DEFS := -DWALLY
  WALLY_TAG  := _wally
endif
OBJ     := $(BUILD)/obj-p$(OFFLINE)$(VAR_TAG)$(WALLY_TAG)
ifeq ($(OFFLINE),2)
  ELF_SUFFIX := $(VAR_TAG)
else ifeq ($(OFFLINE),3)
  ELF_SUFFIX := $(VAR_TAG)_audit
else
  ELF_SUFFIX := $(VAR_TAG)_float
endif
ELF_SUFFIX := $(ELF_SUFFIX)$(WALLY_TAG)
ELF     := $(BUILD)/deit$(ELF_SUFFIX).elf

TFLM    := tflm
INCLUDES := -I. -I$(TFLM) -I$(TFLM)/third_party/flatbuffers/include -I$(TFLM)/third_party/gemmlowp \
            -I$(TFLM)/third_party/ruy -I$(TFLM)/third_party/kissfft
DEFS    := -DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON -DNDEBUG
COMMON  := -march=$(ARCH) -mabi=$(ABI) -mcmodel=medany $(OPT) -ffunction-sections -fdata-sections $(WALLY_DEFS)
CXXFLAGS := $(COMMON) $(DEFS) $(VAR_DEFS) -DTFLM_OFFLINE_PARAMS=$(OFFLINE) -std=c++17 -fno-exceptions -fno-rtti \
            -fno-threadsafe-statics -fno-unwind-tables -fno-asynchronous-unwind-tables \
            -Wno-unused-parameter -Wno-unused-function -MMD -MP $(INCLUDES)
CFLAGS  := $(COMMON) -MMD -MP $(INCLUDES)

# 軟體浮點計數（fp_counter.c）
FP_FUNCS := __addsf3 __subsf3 __mulsf3 __divsf3 __eqsf2 __nesf2 __ltsf2 __lesf2 __gtsf2 __gesf2 __unordsf2 \
            __adddf3 __subdf3 __muldf3 __divdf3 __eqdf2 __nedf2 __ltdf2 __ledf2 __gtdf2 __gedf2 __unorddf2 \
            __fixsfsi __fixsfdi __fixunssfsi __fixunssfdi __fixdfsi __fixdfdi __fixunsdfsi __fixunsdfdi \
            __floatsisf __floatdisf __floatunsisf __floatundisf __floatsidf __floatdidf __floatunsidf __floatundidf \
            __extendsfdf2 __truncdfsf2 __negsf2 __negdf2 \
            sqrtf sqrt expf exp logf log tanhf tanh erfcf erfc roundf round \
            floorf floor ceilf ceil powf pow frexpf frexp ldexpf ldexp
null  :=
space := $(null) $(null)
comma := ,
WRAP  := -Wl,--wrap=$(subst $(space),$(comma)--wrap=,$(strip $(FP_FUNCS)))

LDFLAGS := -march=$(ARCH) -mabi=$(ABI) -nostartfiles -T bsp/link_tflm.ld -Wl,--gc-sections \
           -Wl,--no-warn-rwx-segments $(WRAP)

# LiteRT Micro 的原始碼（micro_time.cc 在目標端由 bsp/platform.cc 取代）
TFLM_ALL  := $(shell find $(TFLM)/tensorflow -name '*.cc')
TFLM_SRCS := $(filter-out %/micro_time.cc,$(TFLM_ALL))
APP_SRCS  := main.cc kernels/gelu_int8.cc bsp/platform.cc
B1_SRCS   := $(wildcard kernels/*_b1.cc) $(if $(filter x1 x2,$(VARIANT)),kernels/gemm_x1.cc)
C_SRCS    := bsp/newlib_stubs.c bsp/fp_counter.c

COMMON_OBJS := $(patsubst %.cc,$(OBJ)/%.o,$(TFLM_SRCS) kernels/gelu_int8.cc $(B1_SRCS) bsp/platform.cc) \
               $(patsubst %.c,$(OBJ)/%.o,$(C_SRCS)) $(OBJ)/crt0.o $(BUILD)/data.o
OBJS := $(COMMON_OBJS) $(OBJ)/main.o

.PHONY: all run profile dump audit analysis params io clean
all: $(ELF)

$(OBJ)/%.o: %.cc
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ)/crt0.o: ../src/common/crt0.S
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/data.o: data.S $(MODEL) $(IO_DIR)/input.bin $(IO_DIR)/golden.bin $(PARAMS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wa,-I$(dir $(MODEL)) -Wa,-I$(IO_DIR) -Wa,-I$(BUILD) -c $< -o $@

$(ELF): $(OBJS) bsp/link_tflm.ld
	$(CXX) $(OBJS) $(LDFLAGS) -o $@

# ---------------------------------------------------------------- 離線參數表（電腦端）
# 用同一份 LiteRT Micro 原始碼，以記錄模式（TFLM_OFFLINE_PARAMS=1）編成電腦上的程式，
# 執行 AllocateTensors() 把每個運算 Prepare 算出的整數參數存成 build/offline_params.bin。
HOST      := $(BUILD)/host
HOSTFLAGS := -O1 -std=c++17 $(DEFS) -DTFLM_OFFLINE_PARAMS=1 -fno-exceptions -fno-rtti \
             -Wno-unused-parameter -Wno-unused-function -MMD -MP $(INCLUDES)
HOST_OBJS := $(patsubst %.cc,$(HOST)/%.o,$(TFLM_ALL) kernels/gelu_int8.cc tools/gen_offline_params.cc)

$(HOST)/%.o: %.cc
	@mkdir -p $(dir $@)
	$(HOSTCXX) $(HOSTFLAGS) -c $< -o $@

$(HOST)/gen_offline_params: $(HOST_OBJS)
	$(HOSTCXX) $(HOST_OBJS) -o $@

$(PARAMS): $(HOST)/gen_offline_params $(MODEL)
	$(HOST)/gen_offline_params $(MODEL) $@

params: $(PARAMS)

# ---------------------------------------------------------------- 執行
run: $(ELF)
	$(SPIKE) $(SPIKE_FLAGS) --isa=$(SPIKE_ISA) $<

# 稽核：目標端照原本方式（軟體浮點）計算參數，逐筆與電腦算的離線參數表比對
audit:
	$(MAKE) OFFLINE=3 $(BUILD)/deit_audit.elf
	$(SPIKE) $(SPIKE_FLAGS) --isa=$(SPIKE_ISA) $(BUILD)/deit_audit.elf

$(BUILD)/deit$(ELF_SUFFIX)_profile.elf: $(COMMON_OBJS) main.cc bsp/link_tflm.ld
	$(CXX) $(CXXFLAGS) -DPROFILE -c main.cc -o $(OBJ)/main_profile.o
	$(CXX) $(COMMON_OBJS) $(OBJ)/main_profile.o $(LDFLAGS) -o $@

profile: $(BUILD)/deit$(ELF_SUFFIX)_profile.elf
	$(SPIKE) $(SPIKE_FLAGS) --isa=$(SPIKE_ISA) $< > $(BUILD)/profile_rv.txt; tail -1 $(BUILD)/profile_rv.txt
	python3 ../scripts/profile_report.py $(BUILD)/profile_rv.txt -o ../results/runtime_$(RES_TAG)_profile \
	    --label "$(RES_TAG)（$(VAR_LABEL)，-O2）"

# 除錯用：保留所有中間 tensor，印出每個運算輸出的檢查碼（make dump > build/dump_rv.txt）
$(BUILD)/deit$(ELF_SUFFIX)_dump.elf: $(COMMON_OBJS) main.cc bsp/link_tflm.ld
	$(CXX) $(CXXFLAGS) -DDUMP -DARENA_SIZE=268435456 -c main.cc -o $(OBJ)/main_dump.o
	$(CXX) $(COMMON_OBJS) $(OBJ)/main_dump.o $(LDFLAGS) -o $@

dump: $(BUILD)/deit$(ELF_SUFFIX)_dump.elf
	$(SPIKE) $(SPIKE_FLAGS) --isa=$(SPIKE_ISA) $<

# ---------------------------------------------------------------- workload 分析（規格 2.B）
# deit_noinvoke.elf：同一份程式，只把 g_do_invoke 設成 0（程式碼位址完全相同），
# 兩份 PC 直方圖相減 = 只屬於推論的指令。（連結順序必須與 deit.elf 相同）
$(BUILD)/deit$(ELF_SUFFIX)_noinvoke.elf: $(COMMON_OBJS) main.cc bsp/link_tflm.ld
	$(CXX) $(CXXFLAGS) -DDO_INVOKE=0 -c main.cc -o $(OBJ)/main_noinvoke.o
	$(CXX) $(COMMON_OBJS) $(OBJ)/main_noinvoke.o $(LDFLAGS) -o $@

analysis: $(ELF) $(BUILD)/deit$(ELF_SUFFIX)_noinvoke.elf
	$(SPIKE) $(SPIKE_FLAGS) -g --isa=$(SPIKE_ISA) $(ELF) > $(BUILD)/hist$(ELF_SUFFIX).txt 2>&1
	@# 跳過推論的版本沒有輸出可比對，必然回報 FAIL，所以忽略它的結束碼（行首的 -）
	-$(SPIKE) $(SPIKE_FLAGS) -g --isa=$(SPIKE_ISA) $(BUILD)/deit$(ELF_SUFFIX)_noinvoke.elf > $(BUILD)/hist$(ELF_SUFFIX)_noinvoke.txt 2>&1
	@# 自訂指令在 objdump 中是 .insn，經 xqmac_dis.py 換成 qmac8 等助記符（B0/B1 沒有自訂指令，內容不變）
	riscv-none-elf-objdump -d -C $(ELF) | python3 ../scripts/xqmac_dis.py > $(BUILD)/deit$(ELF_SUFFIX).dis
	riscv-none-elf-size -A $(ELF) > $(BUILD)/size$(ELF_SUFFIX).txt
	python3 ../scripts/hot_loops.py $(BUILD)/hist$(ELF_SUFFIX).txt $(BUILD)/deit$(ELF_SUFFIX).dis \
	    -o ../results/hot_loops_$(RES_TAG).md
	python3 ../scripts/check_nofp.py $(BUILD)/hist$(ELF_SUFFIX).txt $(BUILD)/deit$(ELF_SUFFIX).dis
	python3 ../scripts/workload_analysis.py --hist $(BUILD)/hist$(ELF_SUFFIX).txt \
	    --hist-base $(BUILD)/hist$(ELF_SUFFIX)_noinvoke.txt --dis $(BUILD)/deit$(ELF_SUFFIX).dis \
	    --size $(BUILD)/size$(ELF_SUFFIX).txt --macs ../results/model_macs.txt \
	    --profile ../results/runtime_$(RES_TAG)_profile_ops.csv -o ../results/workload_$(RES_TAG) \
	    --label "$(RES_TAG)（$(VAR_LABEL)，$(SPIKE_ISA)，-O2）"

# 產生輸入圖片（INT8）與 Python LiteRT 參考答案；需要 ai-edge-litert、pillow
io:
	python3 ../scripts/make_runtime_io.py $(MODEL) $(IO_DIR)

clean:
	rm -rf $(BUILD)/obj-p* $(BUILD)/host $(BUILD)/*.elf $(BUILD)/data.o $(BUILD)/data.d $(PARAMS)

-include $(OBJS:.o=.d) $(HOST_OBJS:.o=.d)
