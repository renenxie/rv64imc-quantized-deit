// [期中project 新增] xrqnt.cc — 自訂指令擴充 Xrqnt：INT8 requantization（X2）
//
// 啟用方式：spike --extlib=libcustomext.so --isa=rv64imc_zicsr_zicntr_xqmac_xrqnt <程式.elf>
// （沒有加 _xrqnt 時，這些編碼仍然是非法指令）
//
// requant：把 int32 累加值換回 int8 輸出（W8A8 每一層的最後一步）
//   y = clamp( MulByQuantMult(acc, M, shift) + zp, -128, 127 )
// 其中 M（31 位元乘數）與 shift 是離線算好的整數參數（實數 scale ≈ M · 2^(shift−31)）。
//
// 編碼：custom-0 opcode（0001011），R-type，funct3 = 001（Xqmac 用 000）
//
//   指令              funct7   語意
//   rqd  rd,rs1,rs2   0000000  兩次四捨五入（gemmlowp：SaturatingRoundingDoublingHighMul +
//                              RoundingDivideByPOT），加 zp，飽和到 [-128, 127]
//   rqs  rd,rs1,rs2   0000001  一次四捨五入（TFLite per-channel FC：(acc·M + 2^(t−1)) >> t，
//                              t = 31 − shift），加 zp，飽和到 [-128, 127]
//   rqdm rd,rs1,rs2   0000010  同 rqd，但不加 zp、不飽和，回傳 int32（設計比較用）
//   rqsm rd,rs1,rs2   0000011  同 rqs，但不加 zp、不飽和，回傳 int32（設計比較用）
//
//   rs1：int32 累加值（取低 32 位元）
//   rs2：打包的參數   bits[31:0] = M（int32）、bits[39:32] = shift（int8）、bits[47:40] = zp（int8）
//   rd ：結果（符號延伸到 64 位元）
//
// 每一步都照 LiteRT Micro 的整數程式碼（fixedpoint.h、fully_connected.h）實作，結果逐位元相同。
#include <cstdint>
#include <limits>

#include "decode_macros.h"
#include "disasm.h"
#include "extension.h"
#include "insn_macros.h"
#include "processor.h"

namespace {

constexpr uint32_t kOpcodeCustom0 = 0x0b;
constexpr uint32_t kFunct3 = 1;
constexpr uint32_t kMaskR = 0xfe00707f;  // funct7 + funct3 + opcode
constexpr uint32_t Match(uint32_t funct7) {
  return (funct7 << 25) | (kFunct3 << 12) | kOpcodeCustom0;
}

// ---- 與 LiteRT Micro fixedpoint.h 相同 ----
int32_t SaturatingRoundingDoublingHighMul(int32_t a, int32_t b) {
  const bool overflow = a == b && a == std::numeric_limits<int32_t>::min();
  const int64_t ab = static_cast<int64_t>(a) * static_cast<int64_t>(b);
  const int32_t nudge = ab >= 0 ? (1 << 30) : (1 - (1 << 30));
  const int32_t high = static_cast<int32_t>((ab + nudge) / (1ll << 31));
  return overflow ? std::numeric_limits<int32_t>::max() : high;
}

int32_t RoundingDivideByPOT(int32_t x, int exponent) {
  const int32_t mask = static_cast<int32_t>((1ll << exponent) - 1);
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

// 兩次四捨五入（MultiplyByQuantizedMultiplier，非 TFLITE_SINGLE_ROUNDING）
int32_t MulDouble(int32_t x, int32_t m, int shift) {
  const int left = shift > 0 ? shift : 0;
  const int right = shift > 0 ? 0 : -shift;
  const int32_t xs = static_cast<int32_t>(static_cast<uint32_t>(x) << left);  // x · 2^left（2 的補數繞回）
  return RoundingDivideByPOT(SaturatingRoundingDoublingHighMul(xs, m), right);
}

// 一次四捨五入（per-channel FC，reference_integer_ops::FullyConnected 的寫法）
int32_t MulSingle(int32_t x, int32_t m, int shift) {
  const int total = 31 - shift;
  const int64_t round = static_cast<int64_t>(1) << (total - 1);
  return static_cast<int32_t>((static_cast<int64_t>(x) * m + round) >> total);
}

template <bool kSingle, bool kFull>
int32_t Requant(reg_t a, reg_t p) {
  const int32_t x = static_cast<int32_t>(a);
  const int32_t m = static_cast<int32_t>(p);
  const int shift = static_cast<int8_t>(p >> 32);
  const int32_t zp = static_cast<int8_t>(p >> 40);
  int32_t v = kSingle ? MulSingle(x, m, shift) : MulDouble(x, m, shift);
  if (!kFull) return v;
  v += zp;
  if (v < -128) v = -128;
  if (v > 127) v = 127;
  return v;
}

template <bool kLogged, bool kSingle, bool kFull>
reg_t Exec(processor_t* p, insn_t insn, reg_t pc) {
  const reg_t a = p->get_state()->XPR[insn.rs1()];
  const reg_t b = p->get_state()->XPR[insn.rs2()];
  const reg_t v = static_cast<reg_t>(static_cast<int64_t>(Requant<kSingle, kFull>(a, b)));
  if (kLogged) p->get_state()->log_reg_write[insn.rd() << 4] = {v, 0};
  p->get_state()->XPR.write(insn.rd(), v);
  return pc + 4;
}

template <bool kSingle, bool kFull>
insn_desc_t Desc(uint32_t match) {
  auto f = Exec<false, kSingle, kFull>;
  auto g = Exec<true, kSingle, kFull>;
  return {match, kMaskR, f, f, f, f, g, g, g, g};
}

struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rd()]; }
} xrd;
struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rs1()]; }
} xrs1;
struct : public arg_t {
  std::string to_string(insn_t insn) const override { return xpr_name[insn.rs2()]; }
} xrs2;

class xrqnt_t : public extension_t {
 public:
  const char* name() const override { return "rqnt"; }

  std::vector<insn_desc_t> get_instructions(const processor_t&) override {
    return {Desc<false, true>(Match(0)),    // rqd
            Desc<true, true>(Match(1)),     // rqs
            Desc<false, false>(Match(2)),   // rqdm
            Desc<true, false>(Match(3))};   // rqsm
  }

  std::vector<disasm_insn_t*> get_disasms(const processor_t*) override {
    return {new disasm_insn_t("rqd", Match(0), kMaskR, {&xrd, &xrs1, &xrs2}),
            new disasm_insn_t("rqs", Match(1), kMaskR, {&xrd, &xrs1, &xrs2}),
            new disasm_insn_t("rqdm", Match(2), kMaskR, {&xrd, &xrs1, &xrs2}),
            new disasm_insn_t("rqsm", Match(3), kMaskR, {&xrd, &xrs1, &xrs2})};
  }
};

}  // namespace

REGISTER_EXTENSION(rqnt, []() {
  static xrqnt_t ext;
  return &ext;
})
