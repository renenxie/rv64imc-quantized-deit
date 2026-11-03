// requant_x2.h — X2：用自訂指令 rqd / rqs（spike/customext/xrqnt.cc）做 requant
//
// requant 把 int32 累加值換回 int8：y = clamp(MulByQuantMult(acc, M, shift) + zp, -128, 127)
// B1 / X1 用 RV64IMC 指令要約 15～25 條（64 位元乘法、兩次捨入、位移、加 zp、兩次比較）；
// X2 一條指令做完。參數（M、shift、zp）打包成一個 64 位元暫存器：
//   bits[31:0] = M、bits[39:32] = shift（int8）、bits[47:40] = zp（int8）
// per-tensor 的運算在迴圈外打包一次；per-channel 的 FC / CONV 在 Prepare 時把每個通道打包好。
//
//   rqd：兩次四捨五入（gemmlowp 版 MultiplyByQuantizedMultiplier）→ BMM、CONV、MUL、ADD/SUB、MEAN
//   rqs：一次四捨五入（per-channel FC 的 reference 寫法）          → FC
//
// 適用條件（Fits）：輸出範圍是完整的 [-128, 127]（DeiT 全部都是）、zp 是 int8、shift 在範圍內；
// 不符合時各 kernel 保留原本的軟體 requant。
//
// 設計比較（-DXRQNT_FULL=0，Makefile 的 X2_INSN=rqdm）：改用只做「乘 + 捨入 + 位移」的
// rqdm / rqsm，加 zp 與飽和仍用軟體 —— 用來量「把 zp 與飽和也併進指令」值不值得。
#ifndef RUNTIME_KERNELS_REQUANT_X2_H_
#define RUNTIME_KERNELS_REQUANT_X2_H_

#include <cstdint>

#ifndef XRQNT_FULL
#define XRQNT_FULL 1
#endif

namespace x2 {

inline uint64_t Pack(int32_t m, int shift, int32_t zp) {
  return static_cast<uint64_t>(static_cast<uint32_t>(m)) |
         (static_cast<uint64_t>(static_cast<uint8_t>(shift)) << 32) |
         (static_cast<uint64_t>(static_cast<uint8_t>(zp)) << 40);
}

// shift 的範圍：兩次捨入 -31..31；一次捨入的位移量 31 − shift 要在 1..62
inline bool Fits(int32_t zp, int shift, int32_t act_min, int32_t act_max, bool single) {
  return act_min == -128 && act_max == 127 && zp >= -128 && zp <= 127 && shift >= -31 &&
         shift <= (single ? 30 : 31);
}

inline int32_t Clamp8(int32_t v) { return v < -128 ? -128 : (v > 127 ? 127 : v); }

#if XRQNT_FULL
inline int8_t RqDouble(int32_t acc, uint64_t p) {
  int64_t r;
  __asm__(".insn r 0x0b, 1, 0, %0, %1, %2" : "=r"(r) : "r"(acc), "r"(p));
  return static_cast<int8_t>(r);
}
inline int8_t RqSingle(int32_t acc, uint64_t p) {
  int64_t r;
  __asm__(".insn r 0x0b, 1, 1, %0, %1, %2" : "=r"(r) : "r"(acc), "r"(p));
  return static_cast<int8_t>(r);
}
#else
inline int8_t RqDouble(int32_t acc, uint64_t p) {
  int64_t r;
  __asm__(".insn r 0x0b, 1, 2, %0, %1, %2" : "=r"(r) : "r"(acc), "r"(p));
  return static_cast<int8_t>(Clamp8(static_cast<int32_t>(r) + static_cast<int8_t>(p >> 40)));
}
inline int8_t RqSingle(int32_t acc, uint64_t p) {
  int64_t r;
  __asm__(".insn r 0x0b, 1, 3, %0, %1, %2" : "=r"(r) : "r"(acc), "r"(p));
  return static_cast<int8_t>(Clamp8(static_cast<int32_t>(r) + static_cast<int8_t>(p >> 40)));
}
#endif

}  // namespace x2

#endif  // RUNTIME_KERNELS_REQUANT_X2_H_
