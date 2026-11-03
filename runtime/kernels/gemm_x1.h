// gemm_x1.h — X1：用自訂指令 qmac8（packed INT8 MAC）的 INT8 內積核心
//
//   C[i][j] = Σ_k A[i][k] · B[j][k]      A：M×K，B：N×K（每列連續，列距 lda / ldb）
//
// 自訂指令（spike/customext/xqmac.cc、src/common/xqmac.h）：
//   qmac8 rd, rs1, rs2：rd += Σ_{t=0..7} sext8(rs1[t]) · sext8(rs2[t])
// 一次 ld 讀進 8 個 int8，一條 qmac8 做 8 個 MAC，取代 B1 的「lb + lb + mul + add」× 8。
//
// 迴圈結構與 B1 相同（2 列 A × 4 列 B = 8 個累加器），差別：
//   B1：每個 k → 6 次 lb + 8 次 mul + 8 次 add                  ≈ 3 條指令 / MAC
//   X1：每 8 個 k → 6 次 ld + 8 次 qmac8；展開 2 次後每 16 個 k 才遞增一次指標
//       → (12 ld + 16 qmac8 + 6 addi + 1 bne) / 128 MAC ≈ 0.27 條指令 / MAC
//
// 限制：ld 要 8-byte 對齊（RV64IMC 沒有 Zicclsm，未對齊的 ld 會觸發例外），所以要求
//   A、B 起點 8-byte 對齊、lda / ldb 是 8 的倍數、K 是 8 的倍數（多出來的部分由呼叫端補 0）。
//   不符合時 GemmInt8 改走 B1 的版本（b1::GemmInt8Rv64），結果相同，只是比較慢；
//   g_x1_fallback_calls 記錄走回 B1 的次數，用來確認 DeiT 的熱點都有用到自訂指令。
//
// 設計比較（編譯時 -DXQMAC_MODE=...，見 runtime/Makefile 的 X1_INSN）：
//   XQMAC_MODE=8  qmac8（預設）：8 lanes、累加（rd 同時是來源，暫存器檔需要 3 個讀取埠）
//   XQMAC_MODE=4  qmac4：只有 4 lanes（lw 讀 4 byte），乘法器陣列減半
//   XQMAC_MODE=0  qdot8：8 lanes、不累加（只需 2 個讀取埠），另外用一條 add 累加
#ifndef RUNTIME_KERNELS_GEMM_X1_H_
#define RUNTIME_KERNELS_GEMM_X1_H_

#include <cstdint>

#ifndef XQMAC_MODE
#define XQMAC_MODE 8
#endif

extern "C" unsigned long g_x1_fallback_calls;  // 定義在 kernels/gemm_x1.cc

namespace x1 {

#if XQMAC_MODE == 4
constexpr int kLanes = 4;
typedef uint32_t chunk_t;
#else
constexpr int kLanes = 8;
typedef uint64_t chunk_t;
#endif

// acc += dot(a, b)（依 XQMAC_MODE 選指令）
#if XQMAC_MODE == 8
#define X1_MAC(acc, a, b) __asm__(".insn r 0x0b, 0, 0, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b))
#elif XQMAC_MODE == 4
#define X1_MAC(acc, a, b) __asm__(".insn r 0x0b, 0, 1, %0, %1, %2" : "+r"(acc) : "r"(a), "r"(b))
#elif XQMAC_MODE == 0
#define X1_MAC(acc, a, b)                                                             \
  {                                                                                   \
    int64_t _d;                                                                       \
    __asm__(".insn r 0x0b, 0, 2, %0, %1, %2" : "=r"(_d) : "r"(a), "r"(b));           \
    acc += _d;                                                                        \
  }
#else
#error "XQMAC_MODE 只能是 8、4 或 0"
#endif

inline chunk_t Load(const int8_t* p) { return *reinterpret_cast<const chunk_t*>(p); }

inline bool Aligned8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7) == 0; }

// 呼叫端保證：A、B 8-byte 對齊；lda、ldb、K 都是 8 的倍數
template <typename Finalize>
inline void GemmInt8Aligned(const int8_t* __restrict A, int lda, const int8_t* __restrict B,
                            int ldb, int M, int N, int K, Finalize finalize) {
  constexpr int kStep = 2 * kLanes;  // 展開 2 次
  const int k_main = K - K % kStep;
  int i = 0;
  for (; i + 1 < M; i += 2) {
    const int8_t* a0 = A + i * lda;
    const int8_t* a1 = a0 + lda;
    int j = 0;
    for (; j + 3 < N; j += 4) {
      const int8_t* p0 = a0;
      const int8_t* p1 = a1;
      const int8_t* q0 = B + j * ldb;
      const int8_t* q1 = q0 + ldb;
      const int8_t* q2 = q1 + ldb;
      const int8_t* q3 = q2 + ldb;
      int64_t c00 = 0, c01 = 0, c02 = 0, c03 = 0;
      int64_t c10 = 0, c11 = 0, c12 = 0, c13 = 0;
#define X1_STEP_2x4(o)                                                                  \
  {                                                                                     \
    const chunk_t x0 = Load(p0 + (o)), x1 = Load(p1 + (o));                             \
    const chunk_t y0 = Load(q0 + (o)), y1 = Load(q1 + (o));                             \
    const chunk_t y2 = Load(q2 + (o)), y3 = Load(q3 + (o));                             \
    X1_MAC(c00, x0, y0); X1_MAC(c01, x0, y1); X1_MAC(c02, x0, y2); X1_MAC(c03, x0, y3); \
    X1_MAC(c10, x1, y0); X1_MAC(c11, x1, y1); X1_MAC(c12, x1, y2); X1_MAC(c13, x1, y3); \
  }
      const int8_t* const p_end = a0 + k_main;
      while (p0 != p_end) {
        X1_STEP_2x4(0) X1_STEP_2x4(kLanes)
        p0 += kStep; p1 += kStep; q0 += kStep; q1 += kStep; q2 += kStep; q3 += kStep;
      }
      while (p0 != a0 + K) {  // K 不是 kStep 的倍數時剩下的一組
        X1_STEP_2x4(0)
        p0 += kLanes; p1 += kLanes; q0 += kLanes; q1 += kLanes; q2 += kLanes; q3 += kLanes;
      }
#undef X1_STEP_2x4
      finalize(i, j, static_cast<int32_t>(c00)); finalize(i, j + 1, static_cast<int32_t>(c01));
      finalize(i, j + 2, static_cast<int32_t>(c02)); finalize(i, j + 3, static_cast<int32_t>(c03));
      finalize(i + 1, j, static_cast<int32_t>(c10)); finalize(i + 1, j + 1, static_cast<int32_t>(c11));
      finalize(i + 1, j + 2, static_cast<int32_t>(c12)); finalize(i + 1, j + 3, static_cast<int32_t>(c13));
    }
    for (; j < N; ++j) {  // 剩下不足 4 列的 B：2 × 1
      const int8_t* q = B + j * ldb;
      int64_t c0 = 0, c1 = 0;
      for (int k = 0; k < K; k += kLanes) {
        const chunk_t y = Load(q + k);
        X1_MAC(c0, Load(a0 + k), y);
        X1_MAC(c1, Load(a1 + k), y);
      }
      finalize(i, j, static_cast<int32_t>(c0));
      finalize(i + 1, j, static_cast<int32_t>(c1));
    }
  }
  for (; i < M; ++i) {  // 剩下的單一列 A：1 × 4、1 × 1
    const int8_t* a0 = A + i * lda;
    int j = 0;
    for (; j + 3 < N; j += 4) {
      const int8_t* q0 = B + j * ldb;
      const int8_t* q1 = q0 + ldb;
      const int8_t* q2 = q1 + ldb;
      const int8_t* q3 = q2 + ldb;
      int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (int k = 0; k < K; k += kLanes) {
        const chunk_t x = Load(a0 + k);
        X1_MAC(c0, x, Load(q0 + k)); X1_MAC(c1, x, Load(q1 + k));
        X1_MAC(c2, x, Load(q2 + k)); X1_MAC(c3, x, Load(q3 + k));
      }
      finalize(i, j, static_cast<int32_t>(c0)); finalize(i, j + 1, static_cast<int32_t>(c1));
      finalize(i, j + 2, static_cast<int32_t>(c2)); finalize(i, j + 3, static_cast<int32_t>(c3));
    }
    for (; j < N; ++j) {
      const int8_t* q = B + j * ldb;
      int64_t c0 = 0;
      for (int k = 0; k < K; k += kLanes) X1_MAC(c0, Load(a0 + k), Load(q + k));
      finalize(i, j, static_cast<int32_t>(c0));
    }
  }
}

#undef X1_MAC

}  // namespace x1

#endif  // RUNTIME_KERNELS_GEMM_X1_H_
